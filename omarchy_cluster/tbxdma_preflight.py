"""Before a BoltLink (tb_xdma) hardware run: is this node ready, is this pair
ready, and then the run itself, held to criteria written before it.

  python -m omarchy_cluster.tbxdma_preflight local                  # this node alone; reads sysfs, opens nothing
  python -m omarchy_cluster.tbxdma_preflight pair --addr IP:PORT    # the pair; the peer runs `tbxdma_bench serve`
  python -m omarchy_cluster.tbxdma_preflight run --addr IP:PORT --receipt DIR   # preflight, benchmark, verdict

``local`` answers the questions that stop a run before it starts: is this
Linux (the module is Linux only; a macOS node stays on TCP), does the kernel
show a Thunderbolt domain, is another host on the bus, is the module loaded
and with which parameters, is there a device this user may open, is the
cluster token here, is the machine free.

``pair`` connects to the peer and adds what only two ends can say: the
peer's own checks, module parameters that must match, whether each end's
sysfs names the other as the far end of its cable, whether SYNC and a nonce
probe proved it, link speed and lanes as both ends report them, the network
the control channel rides (interface, MTU, TCP segment size, and a warning
when it is Wi-Fi), a ping, an echo over the cable, and a recovery drill: the
cable is failed on purpose and must come back through SYNC. Counters on both
devices must not have moved.

``run`` is the pre-registered hardware run. It refuses to start unless the
pair is ready, runs ``tbxdma_bench`` with the configuration fixed in
``tbxdma_bench.PREREGISTERED``, applies ``tbxdma_bench.judge`` and writes a
receipt directory: preflight.json, bench.json, verdict.json, capture.json
(kernel, boot id, module parameters and kernel log lines for both ends, before
and after) and SHA256SUMS. preflight.json and capture.json carry Thunderbolt
ids and kernel log lines of both machines: read them before publishing.

A check is ok, warn, fail or skip. A node or a pair is ready when nothing
failed. Nothing here loads a module, changes a setting or writes outside the
receipt directory. Setup: docs/thunderbolt-boltlink.md.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import socket
import statistics
import struct
import subprocess
import sys
import time

from . import tbxdma_bench as bench
from . import tbxdma_transport as tbx

SCHEMA = "omarchy-cluster/tbxdma-preflight/1"
OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
ECHO_SIZES = (4097, 1 << 18)   # one frame and a byte; four chunks
LOAD_WARN = 0.9                # a receive busy-polls one CPU: anything already near a core shows in timings
SYS_NET = "/sys/class/net"
SIOCGIFADDR = 0x8915


def _check(name, status, detail, **extra):
    out = {"check": name, "status": status, "detail": detail}
    out.update(extra)
    return out


def ready(checks):
    return not any(c["status"] == FAIL for c in checks)


_HELD = {}  # lock path -> open file: a lock taken here stays held until this process exits


def take_locks(paths):
    """Try to take each flock-style lock without waiting, the way a machine's
    GPU or run lock is taken, and keep it: while this process lives, a job
    that honours the lock does not start beside the run. Returns {path:
    "taken" | "held by another job" | "cannot open: ..."}."""
    out = {}
    for path in paths:
        if path in _HELD:
            out[path] = "taken"
            continue
        try:
            f = open(os.open(path, os.O_RDONLY | os.O_CREAT, 0o666), "rb")
        except OSError as e:
            out[path] = "cannot open: %s" % tbx._errname(e)
            continue
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            out[path] = "held by another job"
        else:
            _HELD[path] = f
            out[path] = "taken"
    return out


def _peer_line(p):
    speed = " %s x %s lanes" % (p["rx_speed"], p["rx_lanes"]) if p.get("rx_speed") else ""
    return "%s: %s (%s)%s" % (p["name"], p.get("device_name") or "unnamed", p.get("vendor_name") or "?", speed)


# ---- one node ----------------------------------------------------------------

def local_checks(busy_files=(), locks=None, system=None, found=None, bus=None, peers=None, token_present=None,
                 load=None):
    """This node's checks, from sysfs alone: no device is opened. ``locks``
    is what ``take_locks`` returned. The other keyword arguments stand in for
    what the node would report, for tests."""
    system = system or platform.system()
    checks = []
    if system != "Linux":
        checks.append(_check("os", FAIL, "tb_xdma is a Linux kernel module: this node runs %s and stays on TCP"
                             % system))
        for name in ("thunderbolt-domain", "thunderbolt-peer", "module", "device"):
            checks.append(_check(name, SKIP, "not Linux"))
    else:
        checks.append(_check("os", OK, "Linux %s on %s" % (platform.release(), platform.machine())))
        found = tbx.detect() if found is None else found
        bus = tbx.thunderbolt() if bus is None else bus
        peers = tbx.device_peers() if peers is None else peers
        if bus["domains"]:
            checks.append(_check("thunderbolt-domain", OK, ", ".join(bus["domains"]), local_uuids=bus["local_uuids"]))
        else:
            checks.append(_check("thunderbolt-domain", FAIL, "the kernel shows no Thunderbolt domain (no domainN "
                                 "under %s): no cable can come up" % tbx.SYS_TB))
        others = "; also on the bus: " + ", ".join(d.get("device_name") or d["name"] for d in bus["devices"]) \
            if bus["devices"] else ""
        if bus["peers"]:
            odd = [p["name"] for p in bus["peers"] if p.get("rx_lanes") and (
                p.get("rx_lanes") != p.get("tx_lanes") or p.get("rx_speed") != p.get("tx_speed")
                or p["rx_lanes"] == "1")]
            checks.append(_check("thunderbolt-peer", WARN if odd else OK,
                                 "; ".join(_peer_line(p) for p in bus["peers"]) + others
                                 + ("; one lane or uneven directions on %s: check the cable" % ", ".join(odd)
                                    if odd else ""), peers=bus["peers"]))
        else:
            checks.append(_check("thunderbolt-peer", FAIL, "no other host is on the Thunderbolt bus: connect the "
                                 "cable and boot the other end into Linux" + others))
        params = found.get("params")
        if params is None:
            checks.append(_check("module", FAIL, found["reason"]))
        else:
            text = " ".join("%s=%s" % (k, params.get(k)) for k in ("hopid", "e2e", "rx_cached"))
            slow = params.get("rx_cached") is False
            checks.append(_check("module", WARN if slow else OK, text + (
                ": with rx_cached=0 the receive pool on an M1-class controller is uncached memory and reads "
                "are slow" if slow else ""), params=params))
        if found["available"]:
            checks.append(_check("device", OK, "; ".join(
                "%s, cable ends at %s" % (d, peers.get(d) or "an id sysfs does not give") for d in found["devices"]),
                devices=found["devices"], device_peers={d: peers.get(d) for d in found["devices"]}))
        else:
            checks.append(_check("device", FAIL if params is not None else SKIP, found["reason"]))
    if token_present is None:
        from . import token
        token_present = bool(token.read())
    checks.append(_check("token", OK if token_present else FAIL, "the cluster token is here" if token_present
                         else "no cluster token in ~/.config/omarchy-cluster/token: both nodes need the same one"))
    held = [p for p in busy_files if os.path.exists(p)]
    held += ["%s (%s)" % (p, state) for p, state in sorted((locks or {}).items()) if state != "taken"]
    if held:
        checks.append(_check("busy", FAIL, "another job owns this machine, and a run here would disturb it: %s"
                             % ", ".join(held)))
    elif busy_files or locks:
        checks.append(_check("busy", OK, "; ".join(
            (["holding %s for this run" % ", ".join(sorted(locks))] if locks else [])
            + (["none of %s exists" % ", ".join(busy_files)] if busy_files else []))))
    else:
        checks.append(_check("busy", SKIP, "no lock or busy file was named"))
    if load is None:
        try:
            load = os.getloadavg()[0]
        except OSError:
            load = None
    if load is not None:
        checks.append(_check("load", WARN if load > LOAD_WARN else OK, "1-minute load %.2f%s" % (load, (
            ": a receive busy-polls one CPU, and timings taken beside other work are suspect"
            if load > LOAD_WARN else "")), load=round(load, 2)))
    return checks


# ---- the link, as one end sees it ------------------------------------------------

def _iface_for(ip):
    """The interface that holds this IPv4 address, by asking each one (Linux)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for _, name in socket.if_nameindex():
                try:
                    got = fcntl.ioctl(s.fileno(), SIOCGIFADDR, struct.pack("256s", name.encode()[:15]))
                except OSError:
                    continue
                if socket.inet_ntoa(got[20:24]) == ip:
                    return name
    except (OSError, AttributeError):
        pass
    return None


def socket_facts(sock, sys_net=SYS_NET):
    """The network under the control channel: interface, MTU, whether it is
    Wi-Fi or the cable's own network, and the TCP segment size in use."""
    out = {"tcp": False}
    try:
        if sock.family not in (socket.AF_INET, socket.AF_INET6) or sock.type != socket.SOCK_STREAM:
            return out
        out.update(tcp=True, mss=sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG))
        iface = _iface_for(sock.getsockname()[0]) if sock.family == socket.AF_INET else None
    except OSError:
        return out
    if iface:
        base = os.path.join(sys_net, iface)
        mtu = tbx._attr(os.path.join(base, "mtu"))
        driver = os.path.basename(os.path.realpath(os.path.join(base, "device", "driver")))
        out.update(iface=iface, mtu=int(mtu) if mtu and mtu.isdigit() else None,
                   wireless=os.path.isdir(os.path.join(base, "wireless")),
                   driver=driver if driver != "driver" else None)
    return out


def code_version():
    """The commit this code runs from, when it runs from a git checkout: {"commit", "clean"}."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit, _ = _run_text(["git", "-C", here, "rev-parse", "HEAD"])
    dirty, _ = _run_text(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"])
    return {"commit": commit.strip() if commit else None, "clean": dirty == "" if dirty is not None else None}


def link_facts(link):
    """What this end knows about the link, for the peer to compare with its own."""
    out = {"path": link.path(), "tb_reason": link.tb_reason, "chunk_bytes": link.chunk, "code": code_version(),
           "local_uuids": tbx.thunderbolt()["local_uuids"], "socket": socket_facts(link.sock),
           "device": getattr(link.device, "path", None), "device_peer": None, "info": None}
    if link.device is not None:
        out["device_peer"] = tbx.device_peers().get(out["device"])
        try:
            out["info"] = link.device.info()
        except OSError as e:
            out["info"] = {"error": tbx._errname(e)}
    return out


# ---- the pair ----------------------------------------------------------------

def _params(checks):
    return next((c.get("params") for c in checks if c["check"] == "module"), None) or {}


def _echo(link, sizes, each=2):
    """Round trips over the cable; returns the number that were not intact or left the cable."""
    total, wrong = len(sizes) * each, 0
    bench._say(link, op="echo", n=total, cable=True)
    for size in sizes:
        for _ in range(each):
            payload = os.urandom(size)
            wrong += link.send(payload) != "tb_xdma"
            wrong += link.recv(bench.ECHO_WAIT) != payload
    paths = bench._hear(link, bench.STATUS_WAIT).get("paths")
    echoed = paths.get("tb_xdma") if isinstance(paths, dict) else None
    return wrong + (0 if echoed == total else 1), total  # the peer must say every echo went back on the cable


def pair_checks(link, local, drill=True, pings=5):
    """The checks that need both ends, over a handshaken Link whose peer runs
    ``tbxdma_bench.serve_link``. Returns {"checks", "peer_local", "link",
    "peer_link"}. Raises LinkError when the control channel is lost."""
    bench._say(link, op="preflight")
    peer = bench._hear(link, bench.STATUS_WAIT)
    # What the peer sent is taken for what it is only where it has the expected shape: a peer on
    # other code gets "sent no checks" and skipped comparisons, not a traceback here.
    peer_local = [c for c in peer.get("local") or [] if isinstance(c, dict)
                  and all(isinstance(c.get(k), str) for k in ("check", "status", "detail"))
                  and isinstance(c.get("params", {}), dict)] if isinstance(peer.get("local"), list) else []
    theirs = {k: v for k, v in (peer.get("link") if isinstance(peer.get("link"), dict) else {}).items()
              if not (k in ("socket", "info", "code") and not isinstance(v, dict))
              and not (k == "local_uuids" and not isinstance(v, list))}
    mine = link_facts(link)
    checks = []
    bad = ["%s: %s" % (c["check"], c["detail"]) for c in peer_local if c["status"] == FAIL]
    checks.append(_check("peer", FAIL if bad or not peer_local else OK,
                         "; ".join(bad) or ("the peer sent no checks" if not peer_local else
                                            "the peer's own checks found nothing that fails")))
    a, b = _params(local), _params(peer_local)
    differ = [k for k in ("hopid", "e2e") if a.get(k) is None or b.get(k) is None or a.get(k) != b.get(k)]
    if not a and not b:
        checks.append(_check("parameters", SKIP, "neither end has the module loaded"))
    else:
        checks.append(_check("parameters", FAIL if differ else OK, ("%s must be the same on both ends (here %s, "
                             "peer %s)" % (" and ".join(differ), {k: a.get(k) for k in differ},
                                           {k: b.get(k) for k in differ})) if differ else
                             "hopid=%s e2e=%s on both ends" % (a.get("hopid"), a.get("e2e"))))
    ends = (mine.get("device_peer"), [u for u in theirs.get("local_uuids") or [] if isinstance(u, str)],
            theirs.get("device_peer"), mine.get("local_uuids") or [])
    if not ends[0] or not ends[2] or not ends[1] or not ends[3]:
        checks.append(_check("cable-ends", SKIP, "sysfs does not give both ends' ids to compare"))
    elif ends[0] in ends[1] and ends[2] in ends[3]:
        checks.append(_check("cable-ends", OK, "each end's sysfs names the other as the far end of its cable"))
    else:
        checks.append(_check("cable-ends", WARN, "sysfs ids do not pair up (this cable ends at %s, the peer is %s): "
                             "the nonce probe is what counts" % (ends[0], ", ".join(ends[1]))))
    ca, cb = mine.get("code") or {}, theirs.get("code") or {}
    if not ca.get("commit") or not cb.get("commit"):
        checks.append(_check("code", SKIP, "one end does not run from a git checkout: commits not compared"))
    else:
        here, there = str(ca["commit"])[:12], str(cb["commit"])[:12]
        same, dirty = ca["commit"] == cb["commit"], ca.get("clean") is False or cb.get("clean") is False
        checks.append(_check("code", OK if same and not dirty else WARN, (
            "both ends run %s" % here if same else "the ends run different commits (%s here, %s at the peer)"
            % (here, there)) + ("; a checkout has uncommitted changes" if dirty else "")))
    up = link.tb_ok
    checks.append(_check("cable", OK if up else FAIL, "SYNC and a nonce probe confirmed by both ends: this cable "
                         "ends at the authenticated peer" if up else "the cable is not in use: %s" % link.tb_reason))
    ia, ib = mine.get("info") or {}, theirs.get("info") or {}
    if up and "link_speed_gbps" in ia and "link_speed_gbps" in ib:
        same = (ia["link_speed_gbps"], ia.get("link_width")) == (ib["link_speed_gbps"], ib.get("link_width"))
        gone = not ia.get("peer_ready") or not ib.get("peer_ready")
        checks.append(_check("link-speed", FAIL if gone else (OK if same else WARN), "%s Gb/s x %s here, %s Gb/s x %s "
                             "at the peer%s" % (ia["link_speed_gbps"], ia.get("link_width"), ib["link_speed_gbps"],
                                                ib.get("link_width"), "; a device reports its peer not ready"
                                                if gone else "")))
    else:
        checks.append(_check("link-speed", SKIP, "no device on both ends to ask"))
    sa, sb = mine.get("socket") or {}, theirs.get("socket") or {}
    if sa.get("tcp") and sb.get("tcp"):
        notes = []
        if sa.get("wireless") or sb.get("wireless"):
            notes.append("the control channel is on Wi-Fi: every message's head and confirmation ride it, so "
                         "expect its jitter in the link's times")
        if sa.get("mtu") and sb.get("mtu") and sa["mtu"] != sb["mtu"]:
            notes.append("the two interfaces differ in MTU: the smaller one sets every segment")
        checks.append(_check("control-channel", WARN if notes else OK, "here %s mtu %s mss %s; peer %s mtu %s mss %s%s"
                             % (sa.get("iface"), sa.get("mtu"), sa.get("mss"), sb.get("iface"), sb.get("mtu"),
                                sb.get("mss"), "; " + "; ".join(notes) if notes else ""), here=sa, peer=sb))
    else:
        checks.append(_check("control-channel", SKIP, "not a TCP socket on both ends"))
    times = sorted(link.ping() for _ in range(pings))
    checks.append(_check("ping", OK, "control channel round trip: median %.3f ms, worst %.3f ms of %d"
                         % (statistics.median(times) * 1e3, times[-1] * 1e3, pings)))
    if not up:
        for name in ("echo", "recovery-drill", "counters"):
            checks.append(_check(name, SKIP, "the cable is not in use"))
    else:
        before = (bench._errors(link.device), ib)
        wrong, total = _echo(link, ECHO_SIZES)
        checks.append(_check("echo", FAIL if wrong else OK, "%d of %d round trips over the cable were not intact or "
                             "left the cable" % (wrong, total) if wrong else "%d round trips of %s bytes crossed "
                             "the cable intact" % (total, " and ".join(str(s) for s in ECHO_SIZES))))
        if drill:
            t0 = time.monotonic()
            link.cable_failed("preflight drill")
            back = link.resync() and not _echo(link, ECHO_SIZES[:1], 1)[0]
            checks.append(_check("recovery-drill", OK if back else FAIL, "the cable was failed on purpose and "
                                 "carried a message again %.2f s later, after SYNC" % (time.monotonic() - t0)
                                 if back else "the cable did not come back after a deliberate failure: %s"
                                 % link.tb_reason))
        else:
            checks.append(_check("recovery-drill", SKIP, "left out on request"))
        bench._say(link, op="info")
        after = (bench._errors(link.device), bench._hear(link, bench.STATUS_WAIT).get("errors"))
        moved = {}
        for side, b4, now in (("here", before[0], after[0]), ("peer", before[1], after[1])):
            if isinstance(b4, dict) and isinstance(now, dict) and all(
                    type(d.get(k)) is int for d in (b4, now) for k in ("crc_errors", "overrun_errors")):
                moved[side] = {k: now[k] - b4[k] for k in ("crc_errors", "overrun_errors")}
        clean = len(moved) == 2 and not any(v for d in moved.values() for v in d.values())
        checks.append(_check("counters", OK if clean else FAIL, "0 CRC errors and 0 overruns on both devices during "
                             "these checks" if clean else "device counters moved or could not be read: %s"
                             % json.dumps(moved, sort_keys=True)))
    return {"checks": checks, "peer_local": peer_local, "link": mine, "peer_link": theirs}


def preflight(link, busy_files=(), drill=True, locks=None):
    """Local and pair checks as one report with its verdict."""
    local = local_checks(busy_files, locks)
    pair = pair_checks(link, local, drill)
    return {"schema": SCHEMA, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ready": ready(local) and ready(pair["checks"]), "local": local, "pair": pair["checks"],
            "peer_local": pair["peer_local"], "link": pair["link"], "peer_link": pair["peer_link"]}


def format_checks(title, checks):
    lines = [title] + ["  %-4s %-19s %s" % (c["status"], c["check"], c["detail"]) for c in checks]
    return "\n".join(lines)


def format_preflight(report):
    parts = [format_checks("this node", report["local"])]
    if report.get("peer_local"):
        parts.append(format_checks("the peer", report["peer_local"]))
    if report.get("pair"):
        parts.append(format_checks("the pair", report["pair"]))
    parts.append("READY" if report["ready"] else "NOT READY: " + "; ".join(
        "%s (%s)" % (c["check"], where) for where, key in (("this node", "local"), ("the pair", "pair"))
        for c in report.get(key) or [] if c["status"] == FAIL))
    return "\n".join(parts)


# ---- the run ------------------------------------------------------------------

def _run_text(argv, timeout=10):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return done.stdout if done.returncode == 0 else None, done.stderr.strip() or "exit %d" % done.returncode
    except (OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def capture():
    """The state a receipt needs beside the numbers. No host name, no address."""
    found = tbx.detect()
    out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "system": platform.system(),
           "release": platform.release(), "machine": platform.machine(), "python": platform.python_version(),
           "boot_id": tbx._attr("/proc/sys/kernel/random/boot_id"),
           "module": {"reason": found["reason"], "params": found.get("params"),
                      "srcversion": tbx._attr("/sys/module/tb_xdma/srcversion"),
                      "version": tbx._attr("/sys/module/tb_xdma/version")},
           "thunderbolt": tbx.thunderbolt()}
    try:
        out["loadavg"] = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        out["loadavg"] = None
    out["code"] = code_version()
    log, why = _run_text(["dmesg"])
    if log is None:
        out["kernel_log"] = {"error": "dmesg: %s" % why}
    else:
        lines = [line for line in log.splitlines() if "tb_xdma" in line or "thunderbolt" in line.lower()]
        out["kernel_log"] = {"lines": lines[-80:]}
    return out


def _both_captures(link):
    bench._say(link, op="capture")
    return {"here": capture(), "peer": bench._hear(link, bench.STATUS_WAIT).get("capture")}


def _write(directory, name, obj):
    with open(os.path.join(directory, name), "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def hardware_run(link, receipt, busy_files=(), label=None, cpu=None, progress=None, locks=None):
    """The pre-registered run. Returns 0 when the verdict is a pass, 1 when
    it is not, 2 when the pair was not ready and nothing was measured. The
    receipt directory must not hold an earlier run."""
    os.makedirs(receipt, exist_ok=True)
    if os.listdir(receipt):
        raise ValueError("%s is not empty: a receipt is written once" % receipt)
    say = progress or (lambda text: None)
    code, verdict = 2, {"measured": False, "passed": False, "preregistered": bench.PREREGISTERED,
                        "reason": "the pair was not ready: nothing was measured"}
    try:  # a link lost at any point still leaves a receipt that says so
        report = preflight(link, busy_files, locks=locks)
        _write(receipt, "preflight.json", report)
        say(format_preflight(report))
        if report["ready"]:
            captures = {"before": _both_captures(link)}
            result = bench.run_bench(link, label=label, cpu=cpu, progress=progress, bye=False, **{
                k: (tuple(v) if isinstance(v, list) else v) for k, v in bench.PREREGISTERED["config"].items()})
            _write(receipt, "bench.json", result)
            say(bench.format_table(result))
            verdict = dict(bench.judge(result), measured=True, preregistered=bench.PREREGISTERED)
            code = 0 if verdict["passed"] else 1
            try:
                captures["after"] = _both_captures(link)
            except tbx.LinkError as e:
                captures["after"] = {"error": str(e)}
            _write(receipt, "capture.json", captures)
        bench._say(link, op="bye")
    except tbx.LinkError as e:
        if not verdict.get("measured"):
            verdict["reason"] = "the link was lost before anything was measured: %s" % e
    _write(receipt, "verdict.json", verdict)
    for c in verdict.get("criteria", []):
        say("  %-4s %s: %s" % ("met" if c["met"] else "NOT", c["criterion"], c["seen"]))
    say("VERDICT: %s" % ("PASS" if code == 0 else "FAIL" if code == 1 else "NOT READY, nothing measured"))
    with open(os.path.join(receipt, "SHA256SUMS"), "w") as sums:
        for name in sorted(n for n in os.listdir(receipt) if n != "SHA256SUMS"):
            with open(os.path.join(receipt, name), "rb") as f:
                sums.write("%s  %s\n" % (hashlib.sha256(f.read()).hexdigest(), name))
    return code


# ---- command line ----------------------------------------------------------------

def main(argv=None):
    from . import token
    p = argparse.ArgumentParser(prog="python -m omarchy_cluster.tbxdma_preflight", description=(
        "Readiness checks for a BoltLink (tb_xdma) run, and the pre-registered run. local: this node, from "
        "sysfs. pair: both ends, against a peer running `tbxdma_bench serve`. run: preflight, the benchmark "
        "as pre-registered, and the verdict, into a receipt directory. Exit 0 ready or passed, 1 the run did "
        "not pass, 2 not ready."))
    p.add_argument("mode", choices=("local", "pair", "run"))
    p.add_argument("--addr", help="IP:PORT of the peer's `tbxdma_bench serve`")
    p.add_argument("--device", help="/dev/tb_xdmaN; default: the one whose cable ends at the peer")
    p.add_argument("--busy-file", action="append", default=[],
                   help="a path whose existence means another job owns this machine: not ready while it "
                        "exists. Repeatable.")
    p.add_argument("--lock-file", action="append", default=[],
                   help="a flock-style lock of this machine (its GPU or run lock). It is taken without waiting "
                        "and held until this command ends; not ready when another job holds it. Repeatable. "
                        "The file is created when missing, as flock(1) does. Do not also wrap this command in "
                        "the same lock.")
    p.add_argument("--no-drill", action="store_true", help="pair: leave out the deliberate failure and resync")
    p.add_argument("--receipt", help="run: a new or empty directory for the receipt")
    p.add_argument("--label", help="run: free text stored in the benchmark report")
    p.add_argument("--cpu", type=int, help="run: pin this process to one CPU (a performance core)")
    p.add_argument("--out", help="local, pair: also write the JSON report to this file")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    o = p.parse_args(argv)

    def progress(text):
        print(text, file=sys.stderr, flush=True)

    locks = take_locks(o.lock_file)
    if o.mode == "local":
        checks = local_checks(o.busy_file, locks)
        report = {"schema": SCHEMA, "ready": ready(checks), "local": checks}
    else:
        if not o.addr:
            p.error("--addr is required")
        if o.mode == "run" and not o.receipt:
            p.error("--receipt is required")
        key, cpu = token.read(), bench.pin_cpu(o.cpu)
        if not key:
            raise SystemExit("no cluster token in ~/.config/omarchy-cluster/token: both nodes need the same one")
        try:
            sock = socket.create_connection(tbx._endpoint(o.addr), timeout=10)
        except OSError as e:
            raise SystemExit("cannot connect to %s: %s" % (o.addr, e))
        sock.settimeout(None)
        try:
            link, why = tbx.connect_link(sock, key, True, o.device, min_cable_bytes=0)
        except tbx.LinkError as e:
            raise SystemExit("no link to %s: %s" % (o.addr, e))
        progress("path %s (%s; %s)" % (link.path(), link.tb_reason, why))
        try:
            if o.mode == "run":
                try:
                    return hardware_run(link, o.receipt, o.busy_file, o.label, cpu, progress, locks)
                except ValueError as e:
                    raise SystemExit(str(e))
            report = preflight(link, o.busy_file, not o.no_drill, locks)
            bench._say(link, op="bye")
        except tbx.LinkError as e:
            raise SystemExit("the link to %s was lost: %s" % (o.addr, e))
        finally:
            link.close()
    if o.out:
        _write(os.path.dirname(os.path.abspath(o.out)), os.path.basename(o.out), report)
    print(json.dumps(report, indent=2, sort_keys=True) if o.json else format_preflight(report))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
