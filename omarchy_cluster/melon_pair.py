"""One model on a Mac with MelonDMA and a Linux machine with a ConnectX card, over RoCEv2.

  python -m omarchy_cluster.melon_pair plan  PAIR.json --model M --split 32,4   # print every command, run nothing
  python -m omarchy_cluster.melon_pair check PAIR.json                          # is the pair ready? over ssh
  python -m omarchy_cluster.melon_pair serve PAIR.json --model M --split 32,4   # check, then `omarchy-cluster serve`

`omarchy-cluster serve` starts and stops the ranks as for any other pair. This module gives it the environment that each
end of this pair needs, and starts nothing when `check` finds a fault. `check` changes no setting. It opens the RDMA
device on both ends and registers the buffer a rank registers, because a MelonDMA driver can be listed as enabled and
still refuse that (receipts/2026-12-23-studio-spark-roce-melondma-0606). It does not connect the two ends or send data:
the bench that `plan` prints does.

PAIR.json (docs/m1-rdma.md has an example) names both ends. The control traffic goes over `lan_ip`: while MelonDMA has
the card, the cable has no TCP interface. For the same reason the default transport is `roce` and not `auto`, which would
run the model over the LAN when the link does not come up.
"""

import argparse
import ipaddress
import json
import re
import shlex
import signal
import subprocess
import sys

from . import bootstrap, roce_transport

DEXT = "com.melondma.rdma.dext"
MTU_VERSION = (0, 606)  # the first driver with a run that asked for a path MTU above 1024 and passed
MTU_OVERHEAD = 96  # what Linux takes off a port's MTU before it picks the RoCE path MTU (iboe_get_mtu)
RANK_BUFFER = 16 << 20  # rank.py --roce-max-bytes
BENCH_PORT = 19485
REGISTER_TIMEOUT_S = 60
OK, FAIL = "ok", "fail"

_BOTH = ("node", "ssh", "lan_ip", "roce_ip", "roce_mac", "python", "src")
_FIELDS = {"mac": (_BOTH, ("melondma_lib", "shim")), "linux": (_BOTH + ("iface",), ("shim",))}
_MAC = re.compile(r"[0-9a-f]{2}(:[0-9a-f]{2}){5}")
_EXTENSION = re.compile(re.escape(DEXT) + r" \(([^/)]*)/[^)]*\).*\[([^\]]*)\]")


def load(path):
    with open(path, encoding="utf-8") as f:
        return validate(json.load(f))


def validate(pair):
    """The pair with its defaults filled in, or ValueError with the field that is wrong."""
    if not isinstance(pair, dict) or set(pair) - {"mac", "linux", "rank0", "path_mtu"}:
        raise ValueError('the pair file wants "mac", "linux" and, when they differ from the defaults, "rank0" and "path_mtu"')
    out = {"rank0": pair.get("rank0", "mac"), "path_mtu": pair.get("path_mtu", 1024)}
    if out["rank0"] not in tuple(_FIELDS):  # a JSON list or object cannot be looked up in a dict
        raise ValueError('rank0 must be "mac" or "linux", got %r' % (out["rank0"],))
    if type(out["path_mtu"]) is not int or out["path_mtu"] not in roce_transport.MTU_ENUM:  # 4096.0 == 4096
        raise ValueError("path_mtu must be one of %s, got %r" % (sorted(roce_transport.MTU_ENUM), out["path_mtu"]))
    for side, (required, optional) in _FIELDS.items():
        end = pair.get(side)
        if not isinstance(end, dict):
            raise ValueError("%s: missing" % side)
        for name in required:
            if name not in end:
                raise ValueError("%s.%s: missing" % (side, name))
        for name, value in end.items():
            if name not in required + optional:
                raise ValueError("%s.%s: unknown field" % (side, name))
            if not isinstance(value, str) or not value or value.startswith("-"):
                raise ValueError("%s.%s: expected text, got %r" % (side, name, value))
        end = dict(end, roce_mac=end["roce_mac"].lower())
        for name in ("lan_ip", "roce_ip"):
            try:
                ip = ipaddress.IPv4Address(end[name])
            except ValueError:
                raise ValueError("%s.%s: %r is no IPv4 address" % (side, name, end[name])) from None
            if ip.is_unspecified or ip.is_loopback or ip.is_multicast or ip.is_reserved:
                raise ValueError("%s.%s: %r is not the address of one machine" % (side, name, end[name]))
        if not _MAC.fullmatch(end["roce_mac"]):
            raise ValueError("%s.roce_mac: %r is no MAC address" % (side, end["roce_mac"]))
        if int(end["roce_mac"][:2], 16) & 1 or end["roce_mac"] == "00:00:00:00:00:00":  # bit 0: multicast
            raise ValueError("%s.roce_mac: %r is not the address of one card" % (side, end["roce_mac"]))
        for name in ("python", "src", "melondma_lib", "shim"):  # a remote shell would not expand ~ in a quoted word
            if name in end and not end[name].startswith("/"):
                raise ValueError("%s.%s: %r must be a full path" % (side, name, end[name]))
        out[side] = end
    for name in ("node", "lan_ip", "roce_ip", "roce_mac"):
        if out["mac"][name] == out["linux"][name]:
            raise ValueError("%s is %r on both ends" % (name, out["mac"][name]))
    for side in _FIELDS:
        if out[side]["lan_ip"] in (out["mac"]["roce_ip"], out["linux"]["roce_ip"]):
            raise ValueError("%s.lan_ip: %r is on the RoCE cable, which has no TCP interface while MelonDMA has the card" % (
                side, out[side]["lan_ip"]))
    return out


def side_env(pair, side):
    """What a process on this end needs to open the RDMA device. The MelonDMA driver answers no ARP and has no network
    interface, so its library is told both addresses."""
    end, env = pair[side], {}
    if side == "mac":
        env = {"MELONDMA_LOCAL_IP": end["roce_ip"], "MELONDMA_LOCAL_MAC": end["roce_mac"],
               "MELONDMA_REMOTE_MAC": pair["linux"]["roce_mac"]}
        if "melondma_lib" in end:
            env["DYLD_LIBRARY_PATH"] = end["melondma_lib"]
    if "shim" in end:
        env["OMARCHY_ROCE_SHIM"] = end["shim"]
    return env


def sides(pair):
    """The two ends in rank order."""
    return ("mac", "linux") if pair["rank0"] == "mac" else ("linux", "mac")


def serve_argv(pair, model, split, transport="roce", extra=()):
    """The `omarchy-cluster serve` command. `extra` comes last, so it wins over what is set here."""
    try:
        counts = [int(part) for part in split.split(",")]
    except ValueError:
        counts = []
    if len(counts) != 2 or min(counts) < 1:
        raise ValueError("--split wants two positive layer counts, one per rank, got %r" % split)
    order = sides(pair)
    argv = [sys.executable, "-m", "omarchy_cluster.cli", "serve", model,
            "--nodes", ",".join(pair[side]["node"] for side in order), "--split", split,
            "--python-mac", pair["mac"]["python"], "--python-linux", pair["linux"]["python"]]
    for side in order:
        argv += ["--ring-ip", "%s=%s" % (pair[side]["node"], pair[side]["lan_ip"])]
    env = ["OMARCHY_RANK_TRANSPORT=%s" % transport, "OMARCHY_ROCE_MTU=%d" % pair["path_mtu"]]
    for rank, side in enumerate(order):
        end = pair[side]
        own = dict(side_env(pair, side), OMARCHY_ROCE_LOCAL_IP=end["roce_ip"], PYTHONPATH=end["src"])
        env += ["%d:%s=%s" % (rank, name, value) for name, value in own.items()]
    for item in env:
        argv += ["--rank-env", item]
    return argv + list(extra)


def remote(pair, side, module, *args):
    """One shell command that runs a module of the checkout on this end."""
    end = pair[side]
    env = dict(side_env(pair, side), PYTHONPATH=end["src"])
    words = ["env"] + ["%s=%s" % item for item in env.items()] + [end["python"], "-m", "omarchy_cluster." + module]
    return " ".join(shlex.quote(str(word)) for word in [*words, *args])


def bench_commands(pair):
    """[(side, command)]: the server on the Mac first, then the client. Both ask for the same path MTU, since the link
    uses the smaller of the two."""
    def command(side, role, *more):
        return remote(pair, side, "roce_bench", "--role", role, "--host", pair["mac"]["lan_ip"], "--port", BENCH_PORT,
                      "--local-ip", pair[side]["roce_ip"], "--path-mtu", pair["path_mtu"], *more)
    return [("mac", command("mac", "server")), ("linux", command("linux", "client", "--json"))]


# -- is the pair ready? ---------------------------------------------------------------------------------------------------

def here(local_ip, path_mtu=1024, max_bytes=RANK_BUFFER, shim_loader=roce_transport.load_shim):
    """On one end: open the RDMA device, register the buffer of a rank and find the address in the GID table."""
    shim = shim_loader()
    if shim is None:
        return {"ok": False, "reason": "libroce_shim is missing, or the RDMA device did not open"}
    try:
        channel = roce_transport.RoceTensorChannel(shim, max_bytes=max_bytes, path_mtu=path_mtu, local_ip=local_ip)
    except (roce_transport.RoceUnavailable, OSError, ValueError) as e:
        shim.close()
        return {"ok": False, "reason": "the device opened, but gave no registered buffer: %s" % e}
    try:
        actual = channel.info["buf_len"]
        if actual != channel.buf_len:
            return {"ok": False, "reason": "registered %s bytes; the rank needs exactly %d" % (actual, channel.buf_len)}
        gid = ipaddress.IPv6Address(bytes.fromhex(channel.info["gid"]))
        index = channel.gid_index
        found = str(gid.ipv4_mapped or gid)
    except (TypeError, ValueError) as e:
        return {"ok": False, "reason": "the port reported an invalid GID: %s" % e}
    finally:
        channel.close()
    if found != local_ip:  # the lookup takes another address when this one is not there
        return {"ok": False, "reason": "the port has no GID for %s; the nearest is %s" % (local_ip, found)}
    return {"ok": True, "gid_index": index, "registered_bytes": actual}


def _version(text):
    """Read a dotted release, optionally followed by a separate build number."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)+)(?: \(build ([0-9]+)\))?", text.strip())
    if match is None:
        return None
    release, build = match.groups()
    return tuple(int(part) for part in release.split(".")) + ((int(build),) if build else ())


def _extension(pair, out):
    rows = _EXTENSION.findall(out)
    live = [version for version, state in rows if state == "activated enabled"]
    if not live:
        listed = ", ".join("%s [%s]" % row for row in rows) or "not listed"
        return FAIL, "%s is not activated and enabled: %s" % (DEXT, listed)
    if pair["path_mtu"] > 1024:
        version = _version(live[0])
        required = "a path MTU of %d needs 0.606 or later" % pair["path_mtu"]
        if version is None:
            return FAIL, "%s %r: cannot read the driver version; %s" % (DEXT, live[0], required)
        if version < MTU_VERSION:
            return FAIL, "%s %s: %s" % (DEXT, live[0], required)
    return OK, "%s %s" % (DEXT, live[0])


def _address(pair, out):
    end, links = pair["linux"], json.loads(out or "[]")
    port = next((link for link in links if link.get("ifname") == end["iface"]), None)
    if port is None or end["roce_ip"] not in [a.get("local") for a in port.get("addr_info", [])]:
        return FAIL, "%s has no address %s" % (end["iface"], end["roce_ip"])
    if "LOWER_UP" not in port.get("flags", []):  # the address can stay when the cable is out
        return FAIL, "%s has no link: the port is down, or the cable is out" % end["iface"]
    mac = port.get("address")
    if not isinstance(mac, str) or mac.lower() != end["roce_mac"]:
        return FAIL, "%s reports MAC %s; MelonDMA is configured to send to %s" % (end["iface"], mac or "unknown", end["roce_mac"])
    mtu = port.get("mtu", 0)
    if mtu < pair["path_mtu"] + MTU_OVERHEAD:
        return FAIL, "%s has MTU %d; a path MTU of %d needs %d or more" % (
            end["iface"], mtu, pair["path_mtu"], pair["path_mtu"] + MTU_OVERHEAD)
    return OK, "%s on %s, MTU %d" % (end["roce_ip"], end["iface"], mtu)


def _neighbour(pair, out):
    ip, want = pair["mac"]["roce_ip"], pair["mac"]["roce_mac"]
    rows = json.loads(out or "[]")
    if any(row.get("dst") == ip and row.get("lladdr", "").lower() == want and "PERMANENT" in row.get("state", []) for row in rows):
        return OK, "%s is pinned to %s" % (ip, want)
    return FAIL, "the Mac answers no ARP: run `sudo ip neigh replace %s lladdr %s dev %s nud permanent`" % (
        ip, want, pair["linux"]["iface"])


def _register(pair, out):
    report = json.loads(out.strip().splitlines()[-1])
    if report["ok"] is True:
        size, index = report["registered_bytes"], report["gid_index"]
        if type(size) is not int or size < RANK_BUFFER or type(index) is not int or index < 0:
            raise ValueError("invalid registration size or GID index")
        return OK, "registered %d bytes, GID index %d" % (size, index)
    if report["ok"] is False and isinstance(report["reason"], str) and report["reason"]:
        return FAIL, report["reason"]
    raise ValueError("invalid registration result")


def _probes(pair):
    iface = shlex.quote(pair["linux"]["iface"])

    def register(side):
        return remote(pair, side, "melon_pair", "here", "--local-ip", pair[side]["roce_ip"], "--path-mtu", pair["path_mtu"])
    return [("mac", "driver", "systemextensionsctl list", _extension),
            ("linux", "address", "ip -j addr show dev %s" % iface, _address),
            ("linux", "neighbour", "ip -j neigh show %s dev %s" % (pair["mac"]["roce_ip"], iface), _neighbour),
            ("mac", "register", register("mac"), _register),
            ("linux", "register", register("linux"), _register)]


def check(pair, ssh=bootstrap.ssh_run):
    """[{"side", "name", "status", "detail"}], one for each probe. Every probe runs, so one call names all that is wrong."""
    rows = []
    for side, name, command, read in _probes(pair):
        try:
            code, out, err = ssh(pair[side]["ssh"], command)
            last = (err.strip().splitlines() or ["no output"])[-1]
            if "No module named" in last and "omarchy_cluster" in last:
                status, detail = FAIL, "%s on %s has no melon_pair: update that checkout" % (pair[side]["src"], pair[side]["node"])
            elif code and name != "register":
                status, detail = FAIL, "`%s` exited %d: %s" % (command, code, last)
            else:
                try:
                    status, detail = read(pair, out)
                    if code and status == OK:
                        status, detail = FAIL, "`%s` exited %d despite reporting success: %s" % (command, code, last)
                except (ValueError, LookupError, AttributeError, TypeError):
                    status, detail = FAIL, "`%s` exited %d with output that cannot be read: %s" % (command, code, last)
        except bootstrap.BootstrapError as e:
            status, detail = FAIL, str(e)
        rows.append({"side": side, "name": name, "status": status, "detail": detail})
    return rows


def report(pair, rows):
    return "\n".join("%-4s  %s %s: %s" % (row["status"], pair[row["side"]]["node"], row["name"], row["detail"]) for row in rows)


def plan(pair, argv):
    lines = ["# 1. Is the pair ready? (`check` runs these)"]
    lines += ["%s$ %s" % (pair[side]["ssh"], command) for side, _, command, _ in _probes(pair)]
    lines += ["", "# 2. Measure the link. Start the first, then the second"]
    lines += ["%s$ %s" % (pair[side]["ssh"], command) for side, command in bench_commands(pair)]
    lines += ["", "# 3. Run the model (`serve` runs the checks, then this)", " ".join(map(shlex.quote, argv))]
    return "\n".join(lines)


def main(argv=None, ssh=bootstrap.ssh_run, call=subprocess.call):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, extra = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    parser = argparse.ArgumentParser(prog="python -m omarchy_cluster.melon_pair", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "print the commands and run nothing"), ("check", "check both ends over ssh"),
                       ("serve", "check both ends, then start the model; arguments after -- go to `omarchy-cluster serve`")):
        p = sub.add_parser(name, help=text)
        p.add_argument("pair", metavar="PAIR.json")
        if name != "check":
            p.add_argument("--model", required=True)
            p.add_argument("--split", required=True, metavar="N0,N1", help="layers per rank; rank 0 runs the last layers")
            p.add_argument("--transport", choices=("roce", "auto"), default="roce",
                           help="auto runs over the LAN when RoCE does not come up (default %(default)s)")
    p = sub.add_parser("here", help="on one end: open the device and register a buffer; `check` runs this over ssh")
    p.add_argument("--local-ip", required=True)
    p.add_argument("--path-mtu", type=int, default=1024)
    args = parser.parse_args(argv)
    if extra and args.cmd not in ("plan", "serve"):
        parser.error("%s takes no arguments after --" % args.cmd)
    if args.cmd == "here":
        signal.alarm(REGISTER_TIMEOUT_S)  # a driver that does not answer must not hold the check
        result = here(args.local_ip, args.path_mtu)
        signal.alarm(0)
        print(json.dumps(result))
        return 0 if result["ok"] else 1
    try:
        pair = load(args.pair)
    except (OSError, ValueError) as e:
        parser.error("%s: %s" % (args.pair, e))
    if args.cmd != "check":
        try:
            command = serve_argv(pair, args.model, args.split, args.transport, extra)
        except ValueError as e:
            parser.error(str(e))
    if args.cmd == "plan":
        print(plan(pair, command))
        return 0
    rows = check(pair, ssh)
    print(report(pair, rows), flush=True)
    if any(row["status"] == FAIL for row in rows):
        print("The pair is not ready." + (" Nothing was started." if args.cmd == "serve" else ""), file=sys.stderr)
        return 1
    return call(command) if args.cmd == "serve" else 0


if __name__ == "__main__":
    sys.exit(main())
