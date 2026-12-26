"""omarchy-cluster CLI: agent, install-agent, discover, probe, status."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import urllib.request
import signal

from . import AGENT_VERSION
from . import client, discover, prefill_schedule, probe as probe_mod, roce_transport, tls

GB = 1024.0 ** 3


def _agent_src_dir():
    """Directory containing the omarchy_cluster package."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- agent ----

def cmd_models_list(args):
    from . import models
    rows = models.list_local()
    if not rows:
        print("no models in %s" % models.cache_dir())
        return 1
    for r in rows:
        print("%-60s %8.1f GB  %d weight files" % (r["repo"], r["bytes"] / 1e9, r["weights"]))
    return 0


def cmd_models_pull(args):
    from . import models

    def step(info):
        print("downloaded %s: %.1f GB, %d weight files" % (info["repo"], info["bytes"] / 1e9, info["weights"]))

    try:
        path = models.pull(args.repo, progress=step)
    except models.ModelsError as e:
        sys.exit(str(e))
    print(path)
    return 0


def cmd_models_delete(args):
    from . import models

    try:
        removed = models.delete(args.repo, revision=args.revision)
    except models.ModelsError as e:
        sys.exit(str(e))
    print("deleted %s" % removed)
    return 0


def cmd_models_load(args):
    from . import models

    try:
        path = models.snapshot_path(args.repo, revision=args.revision)
    except models.ModelsError as e:
        sys.exit(str(e))
    if path is None:
        sys.exit("%s is not in the cache (or its snapshot is incomplete)" % args.repo)
    print(path)
    return 0


def cmd_hub(args):
    from . import hub
    hub.main(["--port", str(args.port)])


def cmd_hub_verify(args):
    from . import dflash_edge_hub
    argv = ["--role", "hub", "--port", str(args.port), "--host", args.host]
    if args.verifier_url:
        argv += ["--verifier-url", args.verifier_url]
    if args.tap_layers:
        argv += ["--tap-layers", args.tap_layers]
    if args.hidden_dim is not None:
        argv += ["--hidden-dim", str(args.hidden_dim)]
    if args.block_size is not None:
        argv += ["--block-size", str(args.block_size)]
    if args.model:
        argv += ["--model", args.model]
    dflash_edge_hub.main(argv)


def cmd_agent(args):
    from . import agent
    agent.main(["--port", str(args.port)] + (["--name", args.name] if args.name else [])
               + (["--hub", args.hub] if args.hub else []))


# ---- install-agent ----

_UNIT_LINUX = """\
[Unit]
Description=omarchy-cluster agent
After=network-online.target

[Service]
ExecStart={python} -m omarchy_cluster.agent --port {port}
Environment=PYTHONPATH={src}
Restart=always
RestartSec=2
LimitNOFILE=8192

[Install]
WantedBy=default.target
"""

_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>dev.omarchy.cluster-agent</string>
  <key>ProgramArguments</key>
  <array>
    <string>{python}</string>
    <string>-m</string>
    <string>omarchy_cluster.agent</string>
    <string>--port</string>
    <string>{port}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict><key>PYTHONPATH</key><string>{src}</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>SoftResourceLimits</key>
  <dict><key>NumberOfFiles</key><integer>8192</integer></dict>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"""


def cmd_install_agent(args):
    import tempfile
    py_real = os.path.realpath(sys.executable or "")
    for tmp in {"/tmp", os.path.realpath(tempfile.gettempdir())}:
        if py_real.startswith(tmp.rstrip("/") + "/"):
            sys.exit("refusing: %s is under the temporary directory %s; the agent's boot unit "
                     "would break after a reboot. Install into a persistent venv." % (sys.executable, tmp))
    home = os.path.expanduser("~")
    src = os.path.join(home, ".local/share/omarchy-cluster/src")
    pkg_dst = os.path.join(src, "omarchy_cluster")
    pkg_src = os.path.join(_agent_src_dir(), "omarchy_cluster")
    if os.path.realpath(pkg_src) != os.path.realpath(pkg_dst):  # never delete the tree we copy from
        shutil.rmtree(pkg_dst, ignore_errors=True)
        os.makedirs(src, exist_ok=True)
        shutil.copytree(pkg_src, pkg_dst)
    else:
        # The installed wrapper's PYTHONPATH points at pkg_dst, so `omarchy-cluster install-agent`
        # run through it can never upgrade the package (a stale agent keeps serving whatever this
        # copy is). To update this node's code, bootstrap it from another machine.
        print("NOTE: package copy skipped - %s already is the installed copy. To upgrade this "
              "node run `omarchy-cluster bootstrap %s@%s` from another machine."
              % (pkg_dst, os.environ.get("USER", "user"), socket.gethostname()))

    # shared cluster token: agents only accept rank control from token holders
    tokdir = os.path.expanduser("~/.config/omarchy-cluster")
    os.makedirs(tokdir, exist_ok=True)
    tokpath = os.path.join(tokdir, "token")
    if args.token_file:
        with open(args.token_file) as f:
            tok = f.read().strip()
        with open(tokpath, "w") as f:
            f.write(tok)
    elif not os.path.exists(tokpath):
        import secrets
        with open(os.open(tokpath, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(32))
    os.chmod(tokpath, 0o600)
    tls.ensure_cert(tokdir)  # the key a joining machine reads over ssh and pins

    wrapper = os.path.join(home, ".local/bin/omarchy-cluster")
    os.makedirs(os.path.dirname(wrapper), exist_ok=True)
    py = sys.executable or "python3"
    with open(wrapper, "w") as f:
        f.write("#!/bin/sh\nPYTHONPATH=%s exec %s -m omarchy_cluster.cli \"$@\"\n" % (src, py))
    os.chmod(wrapper, 0o755)

    if platform.system() == "Darwin":
        log = os.path.join(home, ".local/share/omarchy-cluster/agent.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        plist = os.path.join(home, "Library/LaunchAgents/dev.omarchy.cluster-agent.plist")
        os.makedirs(os.path.dirname(plist), exist_ok=True)
        with open(plist, "w") as f:
            f.write(_PLIST.format(python=py, port=args.port, src=src, log=log))
        subprocess.run(["launchctl", "bootout", "gui/%d/dev.omarchy.cluster-agent" % os.getuid()],
                       capture_output=True)
        r = subprocess.run(["launchctl", "bootstrap", "gui/%d" % os.getuid(), plist],
                           capture_output=True, text=True)
        if r.returncode != 0:  # older macOS
            r = subprocess.run(["launchctl", "load", "-w", plist], capture_output=True, text=True)
        print("launchd: %s" % (r.stdout.strip() or r.stderr.strip() or "loaded %s" % plist))
    else:
        unit_dir = os.path.join(home, ".config/systemd/user")
        os.makedirs(unit_dir, exist_ok=True)
        unit = os.path.join(unit_dir, "omarchy-cluster-agent.service")
        with open(unit, "w") as f:
            f.write(_UNIT_LINUX.format(python=py, port=args.port, src=src))
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        r = subprocess.run(["systemctl", "--user", "restart", "omarchy-cluster-agent"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            r = subprocess.run(["systemctl", "--user", "enable", "--now",
                                "omarchy-cluster-agent"], capture_output=True, text=True)
        subprocess.run(["systemctl", "--user", "enable", "omarchy-cluster-agent"],
                       capture_output=True)
        linger = subprocess.run(["loginctl", "enable-linger"], capture_output=True, text=True)
        print("systemd user unit enabled; linger: %s" %
              ("on" if linger.returncode == 0 else "FAILED (%s)" % linger.stderr.strip()))

    print("agent installed; wrapper: %s" % wrapper)

    # Inbound accept self-test (Lead-requested): open a listener on the
    # same binary to expose macOS Application Firewall stalls. The firewall
    # drops inbound connections to binaries without an allow row (Homebrew
    # Python upgrades silently re-break this). Linux just accepts.
    _self_test_inbound(args.port, py)


def _self_test_inbound(port, py):
    """Bind an ephemeral listener and warn if the binary looks firewall-blocked."""
    import socket
    import threading
    test_port = port + 100
    try:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("", test_port))
        server.listen(1)
        server.settimeout(3.0)
        accepted = []

        def _accept():
            try:
                c, _ = server.accept()
                accepted.append(True)
                c.close()
            except socket.timeout:
                pass
            except OSError:
                pass  # the self-test closes the listener when the probe is
                      # done; an accept that loses that race just ends the
                      # daemon thread instead of dying on a bad fd

        threading.Thread(target=_accept, daemon=True).start()
        try:
            c = socket.socket()
            c.settimeout(2.0)
            c.connect(("127.0.0.1", test_port))
            c.close()
        except OSError:
            pass  # on macOS, the firewall blocks loopback too; the bind test is what we want
        server.close()
        if platform.system() == "Darwin" and not accepted:
            print("WARN: agent listener self-test did not accept. If peers cannot reach "
                  ":%d, the macOS Application Firewall may be blocking this python "
                  "binary. Fix: `sudo socketfilterfw --add %s --unblockapp` (run "
                  "`launchctl print-cache | grep %s` to confirm the executable path)." %
                  (port, py, py))
    except OSError as e:  # noqa: BLE001 - self-test failures are advisory
        print("WARN: inbound self-test bind failed: %s" % e)


def cmd_pin(args):
    from . import bootstrap
    failed = 0
    for target in args.targets:
        try:
            print("%s: pinned %s" % (target, bootstrap.pin(target, port=args.port)))
        except bootstrap.BootstrapError as e:
            failed += 1
            print("pin: %s" % e, file=sys.stderr)
    sys.exit(1 if failed else 0)


def cmd_bootstrap(args):
    from . import bootstrap
    token = None
    if args.token_file:
        try:
            with open(args.token_file) as f:
                token = f.read().strip()
        except OSError as e:
            sys.exit("bootstrap: cannot read --token-file: %s" % e)
    failed = 0
    for target in args.targets:
        try:
            bootstrap.bootstrap(target, token=token, port=args.port)
        except bootstrap.BootstrapError as e:
            print("bootstrap: %s" % e, file=sys.stderr)
            failed += 1
    if failed:
        sys.exit(1)


# ---- join ----

def cmd_join(args):
    from . import bootstrap
    token = None
    if args.token_file:
        try:
            with open(args.token_file) as f:
                token = f.read().strip()
        except OSError as e:
            sys.exit("join: cannot read --token-file: %s" % e)
        if not token:
            sys.exit("join: --token-file %s is empty; put the cluster token in it" % args.token_file)
    try:
        bootstrap.join(args.candidate, user=args.user, token=token, port=args.port, mode=args.auth)
    except bootstrap.BootstrapError as e:
        print("join: %s" % e, file=sys.stderr)
        sys.exit(1)


def cmd_leave(args):
    from . import bootstrap
    try:
        bootstrap.leave(args.candidate, user=args.user)
    except bootstrap.BootstrapError as e:
        print("leave: %s" % e, file=sys.stderr)
        sys.exit(1)


# ---- discover ----

def cmd_discover(args):
    nodes = discover.discover_nodes(mdns_timeout=args.mdns_timeout)
    for name in sorted(nodes):
        n = nodes[name]
        print("%-16s %-15s %-8s %s" % (name, n.get("ip"), n.get("source"),
                                       "ok" if n.get("facts") else n.get("error")))
    return nodes


def cmd_chat(args):
    from . import chat
    chat.main(args)


def cmd_app(args):
    from . import app
    if args.install_launcher:
        print(app.install_launcher())
        return 0
    app.main(args)


# ---- probe ----

def cmd_probe(args):
    nodes = {n: d for n, d in discover.discover_nodes().items() if d.get("facts")}
    if len(nodes) < 2:
        sys.exit("need at least 2 reachable nodes, found %d" % len(nodes))
    links = probe_mod.probe_all(nodes, seconds=args.seconds)
    path = probe_mod.save_links(links, args.out)
    print(links_table(links))
    print("wrote %s" % path)
    return links


def links_table(links):
    from . import tbxdma_transport
    lines = []
    for pair in links.get("pairs", []):
        lines.append("%s <-> %s" % (pair["a"], pair["b"]))
        if pair.get("error"):
            lines.append("  ERROR: %s" % pair["error"])
            continue
        m = pair.get("mcdma")
        if m:
            lines.append("  rdma: %s (%s)" % ("eligible" if m.get("eligible") else "not available", m.get("reason")))
        t = pair.get("tb_xdma")
        if t:
            cable = {True: "; cabled to each other", False: "; not cabled to each other"}.get(t.get("cabled"), "")
            if t.get("cabled") is True and t.get("cable") != tbxdma_transport.BOTH_ENDS:
                cable = "; cabled (%s)" % t.get("cable")  # one end's word: say whose
            elif cable and t.get("a_device") and t.get("b_device"):
                cable += " (%s, %s)" % (t["a_device"], t["b_device"])
            lines.append("  tb_xdma: %s (%s)%s%s" % ("eligible" if t.get("eligible") else "not available",
                                                     t.get("reason"), "; " + t["warning"] if t.get("warning") else "",
                                                     cable))
        pinned = pair.get("pinned") or {}
        for r in pair["routes"]:
            is_pin = bool(pinned and (r["a_ip"], r["b_ip"]) == (pinned.get("a_ip"), pinned.get("b_ip")))
            mark = "*" if is_pin else " "
            g1 = "%.2f" % r["gbps_a2b"] if r.get("gbps_a2b") else "  --  "
            g2 = "%.2f" % r["gbps_b2a"] if r.get("gbps_b2a") else "  --  "
            rtt = rtt_str(r)
            dec = "decode-ok" if r.get("eligible_for_decode") else "NO-DECODE"
            tags = ("  TB" if r.get("thunderbolt") else "")
            if r.get("other_cable"):
                tags += "  other-cable"  # through a Thunderbolt interface that is cabled to another machine
            if r.get("two_links"):
                tags += "  two-links"  # out over a cable and back over the network
            if r.get("rdma_capable"):
                tags += "  RDMA-verified" if r.get("roce_verify") == "verified" else "  RDMA"
            lines.append(" %s %-6s %s:%-15s -> %s:%-15s  %s/%s Gb/s  rtt %s  %s%s%s  %s" % (
                mark, r["media"], r["a_iface"], r["a_ip"], r["b_iface"], r["b_ip"],
                g1, g2, rtt, dec, tags,
                "" if not is_pin else "  PINNED",
                probe_mod.link_label(r)))
        if not pair["routes"]:
            lines.append("  (no routes)")
    return "\n".join(lines)


def cmd_check_links(args):
    """Hold the links the nodes report against links.json (link_discovery). Exit 2 when a check failed."""
    from . import link_discovery
    baseline = None
    if args.baseline:
        baseline = link_discovery.table(probe_mod.load_links(args.baseline))
        if baseline is None:  # a baseline the user named must be read; without it nothing is held to it
            sys.exit("--baseline %s: cannot read it as a links file" % args.baseline)
    nodes = discover.discover_nodes(mdns_timeout=args.mdns_timeout)
    report = link_discovery.check(nodes, probe_mod.load_links(args.links), baseline, strict=args.strict)
    print(json.dumps(report, indent=2) if args.json else link_discovery.format_report(report))
    if not report["ready"]:  # the same verdict the report carries, whichever way it was printed
        sys.exit(2)
    return report


def rtt_str(r):
    t, u = r.get("rtt_tcp_ms"), r.get("rtt_udp_ms")
    return "%s/%s ms" % (("%.2f" % t) if t is not None else "--",
                         ("%.2f" % u) if u is not None else "--")


# ---- status ----

def _rank_launches(nodes):
    """What each node's agent launched: the model slice and declared env of
    every rank it runs, so a receipt's --rank-env claim is checkable on the
    node (serve labels the chunk it asked for; this shows what it got)."""
    try:
        tok = _read_local_token()
    except OSError:
        return []
    out = []
    for name, node in sorted(nodes.items()):
        if not node.get("facts"):
            continue
        req = urllib.request.Request(
            client.agent_url(node["ip"], node.get("port", 8025), "/v1/rank/status"),
            headers={"X-Cluster-Token": tok})
        try:
            with client.urlopen(req, 4) as r:
                launches = json.loads(r.read()).get("launches", [])
        except Exception:  # noqa: BLE001 - an old agent has no such route
            continue
        out += [(name, l) for l in launches]
    return out


def cmd_status(args):
    nodes = discover.discover_nodes()
    print(node_table(nodes))
    launches = _rank_launches(nodes)
    if launches:
        print("\nranks:")
        for name, l in launches:
            env = " ".join("%s=%s" % kv for kv in sorted((l.get("env") or {}).items()))
            print("  %-16s rank %-3d pid %-7d %-5s model %s layers %s%s" % (
                name, l.get("rank"), l.get("pid"),
                "up" if l.get("alive") else "DEAD",
                l.get("model"), l.get("layers"), " " + env if env else ""))
    links = probe_mod.load_links(args.links)
    if links:
        print()
        print("pinned routes (links.json %s):" % links.get("generated"))
        print(links_table(links))
    else:
        print("\nno links.json yet; run: omarchy-cluster probe")
    hub_nodes = _hub_nodes(args.hub)
    if hub_nodes is not None:
        print("\nhub heartbeats:")
        for name, v in sorted(hub_nodes.items()):
            print("  %-16s %-8s age %5.1fs seq %d" % (name, "up" if v["up"] else "OUT", v["age_s"], v["seq"]))


def _hub_nodes(hub):
    if not hub:
        hub = os.environ.get("OMARCHY_CLUSTER_HUB")
    if not hub:
        return None
    try:
        with urllib.request.urlopen(hub.rstrip("/") + "/v1/nodes", timeout=3) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        print("hub unreachable (%s): %s" % (hub, e))
        return None


# ---- place ----

def cmd_place(args):
    from . import planner
    nodes = {n: d["facts"] for n, d in discover.discover_nodes().items() if d.get("facts")}
    if getattr(args, "nodes", None):
        keep = {n.strip() for n in args.nodes.split(",") if n.strip()}
        missing = keep - set(nodes)
        if missing:
            sys.exit("node(s) not discovered: %s" % ", ".join(sorted(missing)))
        nodes = {n: d for n, d in nodes.items() if n in keep}
    links = probe_mod.load_links(args.links)
    if not links:
        sys.exit("no links.json; run omarchy-cluster probe first")
    info = planner.model_info_or_hub(args.model)
    if not info:
        sys.exit("model not found locally or in HF cache: %s" % args.model)
    nodes = planner.credit_local_copy(nodes, platform.node().split(".")[0], info)
    plan = planner.plan_placement(nodes, links, info, ctx_tokens=args.ctx,
                                  no_decode=args.no_decode, max_stages=args.stages, tp=getattr(args, "tp", 1),
                                  sequences=getattr(args, "sequences", 1),
                                  prefix_snapshots=getattr(args, "prefix_snapshots", 0),
                                  index_cache=getattr(args, "csa_index_cache", "reference"))
    print(planner.plan_table(plan))
    if getattr(args, "json", False):
        print(json.dumps(plan, indent=2))
    return plan


# ---- serve ----

_LING_PLACEMENT_ONLY = "Ling-3.3-flash is placement-only; no omarchy-cluster serve backend implements its KDA + CSA layout"

def _launch_rank_via_agent(node, rank, model, layers, hostfile_content, args, facts_os):
    py = args.python_mac if "macOS" in (facts_os or "") else args.python_linux
    tok = _read_local_token()
    env = _rank_env(args, rank)
    # The agent sets PYTHONPATH from the launch field, not from env. Let a
    # rank use the exact checkout its preflight imported, and keep extra paths.
    pp = env.pop("PYTHONPATH", "~/.local/share/omarchy-cluster/src")
    if args.rank_pythonpath:
        pp += ":" + args.rank_pythonpath
    payload = {"rank": rank, "model": model, "layers": layers,
               "hostfile_content": hostfile_content,
               "engine_port": args.engine_port,
               "python": py,
               "pythonpath": pp,
               "env": env,
               "gpu_turn_minutes": args.gpu_turn if "macOS" not in (facts_os or "") else 0}
    if rank:
        payload["engine_url"] = args.engine_url
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        client.agent_url(node["ip"], node.get("port", 8025), "/v1/rank/start"),
        data=data, headers={"Content-Type": "application/json",
                            "X-Cluster-Token": tok})
    with client.urlopen(req, 30) as r:
        return json.loads(r.read())


def _stop_rank_via_agent(node, pid):
    tok = _read_local_token()
    req = urllib.request.Request(
        client.agent_url(node["ip"], node.get("port", 8025), "/v1/rank/stop"),
        data=json.dumps({"pid": pid, "ports": node.get("ports", [52100, 8031])}).encode(),
        headers={"Content-Type": "application/json", "X-Cluster-Token": tok})
    try:
        with client.urlopen(req, 15) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _read_local_token():
    with open(os.path.expanduser("~/.config/omarchy-cluster/token")) as f:
        return f.read().strip()


def _name_values(items, option):
    """NAME=VALUE option values as a dict; exits on a malformed entry."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            sys.exit("%s wants NAME=VALUE, got %r" % (option, item))
        out[name] = value
    return out


def _rank_env(args, rank):
    """--rank-env NAME=VALUE goes to every rank, RANK:NAME=VALUE to that rank only and over the shared value: two
    streaming ranks on one node keep different expert counts resident."""
    shared, own = {}, {}
    for name, value in _name_values(getattr(args, "rank_env", None), "--rank-env").items():
        head, sep, bare = name.partition(":")
        if not sep:
            shared[name] = value
        elif not head.isdecimal() or not bare:
            sys.exit("--rank-env wants NAME=VALUE or rank:NAME=VALUE, got %r" % name)
        elif int(head) == rank:
            own[bare] = value
    return {**shared, **own}


def _answers(ip, port):
    try:
        socket.create_connection((ip, port), timeout=2).close()
        return True
    except OSError:
        return False


class NoAddressAnswers(SystemExit):
    """Exits like sys.exit(message); a caller that has already started something catches it to clean up first."""


def _first_ip(node):
    """The address to use for a node when no probe pinned one: the first that accepts a connection to its agent port from here. A
    laptop has Wi-Fi and wired addresses and one may not be reachable from this machine. The address the node was found at goes first.
    Where none answers it exits with NoAddressAnswers naming each address tried. shortcut: this tests reachability from this machine
    only, not between two ranks; run omarchy-cluster probe to pin a route."""
    ips = [a["ip"] for ifc in node["facts"]["interfaces"] for a in ifc["ips"]]
    ips = list(dict.fromkeys(([node["ip"]] if node.get("ip") else []) + ips))
    if not ips:
        sys.exit("no IP for %s" % node.get("name", "a node"))
    port = node.get("port", 8025)
    for ip in ips:
        if _answers(ip, port):
            return ip
    raise NoAddressAnswers("no address of %s answers on port %d (tried: %s)" % (node.get("name", "a node"), port, ", ".join(ips)))


def _ring_ip(pick, *pick_args):
    """The ring address of a rank. No rank is started before the ring is planned, so a node with no answering address stops serve cleanly."""
    try:
        return pick(*pick_args)
    except NoAddressAnswers as e:
        sys.exit("%s; nothing was started" % e.code)


def _ring_diallers(world, rank, transport):
    """The ranks whose route to rank ``rank`` decides its ring address: the one that dials that address first,
    then its other ring neighbour (for a dialler on the same node, which every address reaches).

    One hostfile, two backends, opposite directions. In the upstream MLX ring (``mlx-ring``, the default) a rank
    listens at its own address and connects to rank + 1, wrapping round: its address is dialled by rank - 1
    (mlx/distributed/ring/ring.cpp). In ``PipelineGroup`` (any other ``OMARCHY_RANK_TRANSPORT`` with three ranks
    or more) a rank connects to rank - 1 and nothing wraps: its address is dialled by rank + 1, the last rank's
    by nobody (roce_distributed.connect_pipeline_group). With two ranks each is the other's only neighbour."""
    if transport == "mlx-ring":
        order = [(rank - 1) % world, (rank + 1) % world]
    else:
        order = [rank + 1, rank - 1]
    return [r for r in order if 0 <= r < world and r != rank]


def _ring_towards(args, stages, rank):
    """The nodes, most telling first, whose pinned route to this rank's node gives its ring address."""
    transport = _rank_env(args, rank).get("OMARCHY_RANK_TRANSPORT", "mlx-ring")
    return [stages[r]["node"] for r in _ring_diallers(len(stages), rank, transport)]


def _engine_ip(rank0_node, from_node, links_path, ring_ip0, first_ip0):
    """Where ``from_node`` reaches rank 0's engine. Every later rank polls that engine and the gateway calls it,
    and rank 0's ring address is its end of one route: a machine further along a row of cabled machines cannot
    reach it. So each gets rank 0's end of its own pinned route to rank 0's node. A rank on rank 0's node uses
    the ring address. So does everyone when the table does not hold rank 0's node at all: the ring address is
    then its first address that answers from this machine, as it always was. When the table holds rank 0's node
    but no route between the two (a node added since the probe), it is ``first_ip0()``, that same first address,
    and not the end of a route the asker is not on."""
    from . import planner
    if from_node == rank0_node:
        return ring_ip0
    links = probe_mod.load_links(links_path) or {}
    route = planner.pinned_route(links, rank0_node, from_node)
    for side in ("a", "b"):
        if route and route.get("%s_node" % side) == rank0_node:
            return route["%s_ip" % side]
    if not any(rank0_node in (p.get("a"), p.get("b")) for p in links.get("pairs", [])):
        return ring_ip0
    return first_ip0()


def _explicit_plan(args):
    """--nodes in rank order plus --split: no placement search. Rank r is nodes[r] and runs split[r] layers; rank 0
    runs the last layers. A node may appear more than once (one rank per process: a Vulkan process maps about 60 GiB, so a large laptop
    needs two ranks); the layers of all its ranks must fit its free memory together."""
    from . import planner
    names = [n.strip() for n in args.nodes.split(",") if n.strip()]
    counts = [int(c) for c in args.split.split(",")]
    if len(names) != len(counts):
        sys.exit("--nodes and --split need one entry per rank")
    found = {n: d["facts"] for n, d in discover.discover_nodes().items() if d.get("facts")}
    missing = sorted({n for n in names if n not in found})
    if missing:
        sys.exit("node(s) not discovered: %s" % ", ".join(missing))
    info = planner.model_info_or_hub(args.model)
    if not info:
        sys.exit("model not found locally or in HF cache: %s" % args.model)
    if info.get("ling33"):
        sys.exit(_LING_PLACEMENT_ONLY)
    if sum(counts) != info["layers"] or min(counts) < 1:
        sys.exit("--split %s does not cover the model's %d layers" % (args.split, info["layers"]))
    stages = []
    for r, (name, count) in enumerate(zip(names, counts)):
        free = found[name]["memory_free_bytes"]
        # a rank of a pipeline streams the routed experts it cannot hold (rank._stream_short_layers), beside the tables
        # it holds (the rank prunes with MLX_OMARCHY_PIPELINE_PRUNE=1 by default); one rank does not stream
        if len(names) > 1:
            prune = _rank_env(args, r).get("MLX_OMARCHY_PIPELINE_PRUNE", "1") == "1"  # the rank's default
            cap = planner.stage_cap(free - planner.table_bytes(info, r, len(names), prune) / 0.9, info, args.ctx)
        else:
            cap = planner.max_layers(free, info, args.ctx)
        first = sum(counts[r + 1:])
        print("rank %d  %-16s layers %d-%d (%d), free memory holds %d" % (r, name, first, first + count - 1, count, cap))
        stages.append({"node": name, "max_layers": cap})
    for name in dict.fromkeys(names):
        held = sum(c for n, c in zip(names, counts) if n == name)
        cap = next(s["max_layers"] for s in stages if s["node"] == name)
        if held > cap and getattr(args, "no_fit_check", False):
            print("OVERRIDE: %s holds %d layers, the planner's 90 percent rule allows %d" % (name, held, cap))
        elif held > cap:
            sys.exit("%s: %d layers do not fit its free memory (it holds %d)" % (name, held, cap))
        if info.get("stream") and names.count(name) > 1 and held > planner.max_layers(
                found[name]["memory_free_bytes"], info, args.ctx):
            # each streaming rank sizes its expert cache from the node's whole free memory
            if getattr(args, "no_fit_check", False):
                print("OVERRIDE: %s streams experts on %d ranks; bound each rank's cache yourself (--rank-env "
                      "OMARCHY_STREAM_MAX_PER_LAYER, OMARCHY_MEMORY_BUDGET_BYTES)" % (name, names.count(name)))
            else:
                sys.exit("%s: %d layers on %d ranks exceed what it holds resident, and ranks that stream experts "
                         "need a node each" % (name, held, names.count(name)))
    return {"mode": "pipeline" if len(stages) > 1 else "replica", "model": info["ref"], "layers": info["layers"],
            "ctx_tokens": args.ctx, "stages": stages, "boundaries": [], "decode_tail": names[0]}


def _apply_tuned_chunk(args):
    """serve --prefill-chunk-from: put the chunk a bench --observe --save-chunk run recorded into --rank-env, so every
    rank starts with the one value. Checked before the running serve is stopped, so a record that does not fit
    leaves it alone."""
    if args.engine != "mlx":
        sys.exit("--prefill-chunk-from tunes the mlx ring; --engine %s has none" % args.engine)
    if not args.split:
        sys.exit("--prefill-chunk-from checks the record against the ring's split: give --split")
    named = {n.rpartition(":")[2] for n in _name_values(args.rank_env, "--rank-env")}
    if prefill_schedule.CHUNK_ENV in named:
        sys.exit("%s is set by --rank-env and by --prefill-chunk-from: use one" % prefill_schedule.CHUNK_ENV)
    try:
        value = prefill_schedule.tuned_chunk_env(args.prefill_chunk_from, [int(c) for c in args.split.split(",")])
    except (OSError, ValueError) as e:
        sys.exit("--prefill-chunk-from: %s" % e)
    args.rank_env = list(args.rank_env or []) + ["%s=%s" % (prefill_schedule.CHUNK_ENV, value)]
    print("prefill chunk: %s on every rank (from %s)" % (value, args.prefill_chunk_from))


def _validate_rank_features(args, world):
    """Reject incompatible opt-ins before launching any rank."""
    from . import micro_prefill, wire

    envs = [_rank_env(args, rank) for rank in range(world)]
    try:
        codecs = [wire.wire_dtype(env) for env in envs]
        if "q6" in codecs and any(codec != "q6" for codec in codecs):
            raise ValueError("Q6 requires %s=q6 on every rank" % wire.WIRE_ENV)
        for env in envs:
            layers, _ = micro_prefill.config(env)
            if layers is not None and world != 1:
                raise ValueError("layer-sliced prefill is single-rank only")
    except ValueError as exc:
        sys.exit("--rank-env: %s" % exc)


def cmd_serve(args):
    if args.engine == "spec-split" and not getattr(args, "spec_profile", None):
        sys.exit("--engine spec-split requires --spec-profile")
    from . import planner
    if args.engine == "mlx" and planner.ling_placement_only(args.model):
        sys.exit(_LING_PLACEMENT_ONLY)
    if getattr(args, "prefill_chunk_from", None):
        _apply_tuned_chunk(args)
    if getattr(args, "adaptive_concurrency", False):
        os.environ["OMARCHY_ADAPTIVE_CONCURRENCY"] = "1"
    if getattr(args, "no_prompt_prefix_hash", False):
        os.environ["OMARCHY_PROMPT_PREFIX_HASH"] = "0"
    prev = os.path.expanduser("~/.local/state/omarchy-cluster/serve.json")
    if os.path.exists(prev):
        print("stopping previous serve state first")
        try:
            cmd_stop(args)
        except SystemExit:
            pass
    if args.engine == "llamacpp":
        return _serve_llamacpp(args)
    if args.engine == "sushi":
        return _serve_sushi(args)
    if args.engine == "joint":
        return _serve_joint(args)
    if args.engine == "edge-draft":
        return _serve_edge_draft(args)
    if args.engine == "spec-split":
        return _serve_spec_split(args)
    explicit = bool(args.split and getattr(args, "nodes", None))
    plan = _explicit_plan(args) if explicit else cmd_place(args)
    if plan["mode"] == "none":
        sys.exit("no feasible plan")
    if plan.get("placement_only"):
        sys.exit(_LING_PLACEMENT_ONLY)
    stages = plan["stages"]
    _validate_rank_features(args, len(stages))
    if plan["mode"] == "stream" and not explicit:
        sys.exit("a stream plan needs its split: serve --rank-env MLX_OMARCHY_PIPELINE_PRUNE=1 --nodes %s --split %s"
                 % (",".join(s["node"] for s in stages), ",".join(str(n) for n in plan["split"])))
    if len(stages) > 2 and not explicit:
        sys.exit("more than 2 ranks needs --nodes in rank order and --split (rank 0 runs the last layers)")
    if not explicit and len(stages) == 2 and plan.get("decode_tail") == stages[-1]["node"]:
        # Placement lists model order (decode last); the launcher lists rank
        # order (decode is rank 0). Explicit and streamed plans use rank order.
        stages = list(reversed(stages))
    hostfile = os.path.expanduser("~/.local/state/omarchy-cluster/ring-hostfile.json")
    os.makedirs(os.path.dirname(hostfile), exist_ok=True)
    nodes = {n: d for n, d in discover.discover_nodes().items() if d.get("facts")}
    local = platform.node().split(".")[0]
    unreachable = [s["node"] for s in stages if s["node"] != local and not nodes.get(s["node"], {}).get("ip")]
    if unreachable:  # the gateway reaches a remote engine at the node's address; with none, the serve would hang
        sys.exit("node %s advertises no address the gateway can reach; nothing was started" % ", ".join(unreachable))
    rank_ips = []
    ring_ip = _name_values(getattr(args, "ring_ip", None), "--ring-ip")
    unknown = sorted(set(ring_ip) - {s["node"] for s in stages})
    if unknown:
        sys.exit("--ring-ip names no node in this serve: %s" % ", ".join(unknown))
    multi_node = len({s["node"] for s in stages}) > 1
    for rank, s in enumerate(stages):
        node = nodes[s["node"]]
        if multi_node and node.get("ip", "").startswith("127."):
            node = dict(node, ip=None)  # discovery's control address for this machine; other nodes cannot dial it
        if s["node"] in ring_ip:
            cand = ring_ip[s["node"]]
        elif len(stages) == 1:
            cand = "127.0.0.1"
        else:  # this node's end of the pinned route to the rank that dials it; with no probe, its first address
            cand = _ring_ip(_pick_route_ip, node, stages, s["node"], args.links, _ring_towards(args, stages, rank))
        rank_ips.append(cand)
    seen = {}
    entries = []
    for s, ip in zip(stages, rank_ips):
        entries.append(["%s:%d" % (ip, 52100 + seen.get(s["node"], 0))])
        seen[s["node"]] = seen.get(s["node"], 0) + 1
    with open(hostfile, "w") as f:
        json.dump(entries, f)
    print("ring hostfile: %s" % rank_ips)
    with open(hostfile) as f:
        hostfile_content = f.read()

    # Where each rank and the gateway reach rank 0's engine, settled before any rank is started.
    rank0, found0 = stages[0]["node"], []

    def first_ip0():
        if not found0:
            node0 = nodes[rank0]
            if multi_node and node0.get("ip", "").startswith("127."):
                node0 = dict(node0, ip=None)
            found0.append(_ring_ip(_first_ip, dict(node0, name=rank0)))
        return found0[0]

    def engine_ip(from_node):
        if rank0 in ring_ip or len(stages) == 1:  # an address given by hand is the user's for every use
            return rank_ips[0]
        return _engine_ip(rank0, from_node, args.links, rank_ips[0], first_ip0)

    local_name = platform.node().split(".")[0]
    engine_ips = [engine_ip(s["node"]) for s in stages]
    gateway_ip = engine_ip(local_name)
    state = {"stages": [], "gateway_port": args.port, "engine_port": args.engine_port,
             "nodes": {s["node"]: nodes[s["node"]]["ip"] for s in stages}}
    for rank, s in enumerate(stages):
        node = nodes[s["node"]]
        args.engine_url = "http://%s:%d" % (engine_ips[rank], args.engine_port)
        res = _launch_rank_via_agent(node, rank, args.model, args.split or "",
                                     hostfile_content, args, node["facts"].get("os"))
        state["stages"].append({"node": node["ip"], "pid": str(res["pid"]),
                                "agent_port": int(node.get("port", 8025))})
        print("rank %d on %s pid %s (agent-reported, log: %s)"
              % (rank, node["ip"], res["pid"], res.get("log")))
        with open(os.path.expanduser("~/.local/state/omarchy-cluster/serve.json"), "w") as f:
            json.dump(state, f, indent=2)

    if stages[0]["node"] == local_name:
        engine_host = "127.0.0.1"
    elif len(stages) == 1:
        engine_host = nodes[stages[0]["node"]]["ip"]  # a one-rank ring is loopback on its own node, not here
    else:
        engine_host = gateway_ip
    engine = "http://%s:%d" % (engine_host, args.engine_port)
    print("gateway engine: %s" % engine)
    _start_gateway(state, args.port, engine, args.max_concurrent)


def _write_state(state):
    with open(os.path.expanduser("~/.local/state/omarchy-cluster/serve.json"), "w") as f:
        json.dump(state, f, indent=2)


def _spawn(cmd, log_name, env=None):
    """Start a local child in its own process group, logging to log_name."""
    log = os.path.expanduser("~/.local/share/omarchy-cluster/" + log_name)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as lf:
        child = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL,
                                 stdout=lf, stderr=subprocess.STDOUT, env=env)
    return child, log


def _start_gateway(state, port, engine, max_concurrent=4):
    from . import llamacpp_engine
    gateway_code = ("from omarchy_cluster.gateway import serve; serve(port=%d, engine=%r, max_concurrent=%d)"
                    % (port, engine, max_concurrent))
    gateway, gw_log = _spawn([sys.executable, "-c", gateway_code], "gateway.log")
    state["gateway_pid"] = gateway.pid
    _write_state(state)
    # serve returns to scripts that call the endpoint at once: be listening first
    try:
        llamacpp_engine.wait_http("http://127.0.0.1:%d/v1/models" % port, deadline_s=30.0, proc=gateway)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("gateway did not start (log: %s): %s" % (gw_log, e))
    print("gateway pid: %s (log: %s)" % (gateway.pid, gw_log))


def _serve_llamacpp(args):
    """GGUF model on this host through llama-server. A USB iPhone running the
    rpc-server app gets the last layers only when the model does not fit here."""
    from . import facts, iosnode, llamacpp_engine
    try:
        info = llamacpp_engine.gguf_info(args.model)
    except (OSError, ValueError) as e:
        sys.exit("cannot read GGUF %s: %s" % (args.model, e))
    if args.rpc_node:
        return _serve_llamacpp_nodes(args, info)
    phone = None
    if args.ios_bundle:
        try:
            phones = iosnode.list_devices(args.pm3)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            sys.exit("pymobiledevice3 usbmux list failed (%s): %s" % (args.pm3, e))
        phone = phones[0] if phones else None
        print("usb iPhone: %s" % (phone["name"] if phone else "none"))
    cap = int(args.phone_cap_gb * 1e9) if phone else 0
    try:
        k = llamacpp_engine.rpc_layers(info, facts.memory_free_bytes(), cap, args.ctx,
                                       force=args.rpc_layers)
    except ValueError as e:
        sys.exit(str(e))
    print("%s: %d layers, %.2f GB; %d on the iPhone" % (
        os.path.basename(args.model), info["n_layer"], info["total_bytes"] / 1e9, k))
    os.makedirs(os.path.expanduser("~/.local/state/omarchy-cluster"), exist_ok=True)
    state = {"engine": "llamacpp", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port}
    rpc = None
    if k:
        if not phone:
            sys.exit("%d layers need the iPhone but no USB iPhone was found "
                     "(pass --ios-bundle with the app plugged in)" % k)
        fwd = iosnode.start_forward(phone["udid"], args.rpc_port, iosnode.RPC_PORT, args.pm3)
        state["local_pids"].append(fwd.pid)
        _write_state(state)
        rpc = "127.0.0.1:%d" % args.rpc_port
        try:
            iosnode.launch(args.ios_bundle, iosnode.RPC_PORT, pm3=args.pm3)
            print("iPhone rpc-server: %s" % iosnode.wait_rpc("127.0.0.1", args.rpc_port))
        except (OSError, subprocess.SubprocessError) as e:
            sys.exit("iPhone rpc-server did not start (unlock the phone, check --ios-bundle; "
                     "run `omarchy-cluster stop` to drop the USB forward): %s" % e)
    cmd = [sys.executable, "-m", "omarchy_cluster.llamacpp_engine", "--model", args.model,
           "--llama-server", args.llama_server, "--port", str(args.engine_port),
           "--server-port", str(args.engine_port + 1), "--ctx", str(args.ctx),
           "--rpc-layers", str(k)] + ["--llama-arg=" + a for a in args.llama_arg]
    if rpc:
        cmd += ["--rpc", rpc]
    engine, log = _spawn(cmd, "llamacpp-engine.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("llama.cpp engine failed (log: %s): %s" % (log, e))
    print("llama.cpp engine pid %s (log: %s)" % (engine.pid, log))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _sushi_launch(args):
    """(`sushi serve` command or None, URL the proxy fronts). With --sushi-model this host
    launches sushi on --sushi-port and the proxy fronts that port, so --sushi-url is ignored;
    without it the proxy fronts the already-running server at --sushi-url."""
    if not args.sushi_model:
        return None, args.sushi_url
    cmd = [args.sushi, "serve", "--model", args.sushi_model, "--port", str(args.sushi_port)] + args.sushi_arg
    return cmd, "http://127.0.0.1:%d" % args.sushi_port


def _serve_sushi(args):
    """Sushi-quant model through the stand-alone sushi server on this host.
    Sushi is a single-host engine (custom Metal kernels, EXL3/NAX), so it cannot
    be sharded into ranks; one `sushi serve` plus the shared /generate proxy."""
    from . import llamacpp_engine, sushi_engine
    os.makedirs(os.path.expanduser("~/.local/state/omarchy-cluster"), exist_ok=True)
    state = {"engine": "sushi", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port}
    cmd, sushi_url = _sushi_launch(args)
    if cmd:
        server, log = _spawn(cmd, "sushi-serve.log")
        state["local_pids"].append(server.pid)
        _write_state(state)
        try:
            llamacpp_engine.wait_http(sushi_url + "/v1/models", deadline_s=3600.0, proc=server)
        except (TimeoutError, RuntimeError) as e:
            sys.exit("sushi serve failed (log: %s): %s" % (log, e))
        print("sushi serve pid %s (log: %s)" % (server.pid, log))
    engine, log = _spawn([sys.executable, "-m", "omarchy_cluster.sushi_engine",
                          "--sushi-url", sushi_url, "--port", str(args.engine_port)],
                         "sushi-engine.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("sushi engine failed (log: %s): %s" % (log, e))
    print("sushi engine pid %s (log: %s)" % (engine.pid, log))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _rdma_route_argv(prefill_kv):
    """`--rdma-route JSON` for the joint engine when the pinned route between
    the prefill node and this host is a live RoCE path (rdma_capable, measured
    sub-50 us hop). A missing links table or no qualifying route passes
    nothing - the engine then transports over the agent HTTP path as before."""
    if not prefill_kv or prefill_kv.startswith("local"):
        return []
    try:
        with open(probe_mod.links_path()) as f:
            links = json.load(f)
    except (OSError, ValueError):
        return []
    host = prefill_kv.rpartition(":")[0]
    local_host = socket.gethostname()
    for pair in links.get("pairs", []):
        for route in ([pair.get("pinned")] if pair.get("pinned") else pair.get("routes", [])):
            if not route or route.get("a_ip") is None or route.get("b_ip") is None:
                continue
            if host not in (route.get("a_ip"), route.get("b_ip")):
                continue
            if not roce_transport.prefer_roce(route):
                continue
            # the engine host's own RoCE address on this route: the GID
            # table lookup in the shim matches it (mlx_lat.c's rule)
            if route.get("a_node") == local_host:
                route = {**route, "local_ip": route["a_ip"]}
            elif route.get("b_node") == local_host:
                route = {**route, "local_ip": route["b_ip"]}
            else:
                continue
            return ["--rdma-route", json.dumps(route)]
    return []


def _serve_joint(args):
    """Phase-separated serving (CL08): a llama-server on another host — a CUDA
    box, a big CPU node — evaluates each prompt once and saves its slot KV;
    the file hops through the node agents and this host's decode llama-server
    generates every token from it. The joint engine fronts both and answers
    the gateway's /generate contract."""
    from . import facts, joint_engine, llamacpp_engine
    if not args.prefill_url:
        sys.exit("--engine joint needs --prefill-url http://HOST:PORT of the prefill "
                 "llama-server (start it with --slot-save-path DIR)")
    if not args.prefill_kv:
        sys.exit("--engine joint needs --prefill-kv ENDPOINT naming where the prefill "
                 "server's --slot-save-path dir is reachable: local[=DIR] on this host, "
                 "or HOST:PORT of that node's agent (its kv dir is %s)" % joint_engine.KV_DIR)
    try:
        info = llamacpp_engine.gguf_info(args.model)
    except (OSError, ValueError) as e:
        sys.exit("cannot read GGUF %s: %s" % (args.model, e))
    try:
        with urllib.request.urlopen(args.prefill_url.rstrip("/") + "/props", timeout=5) as r:
            props = json.loads(r.read())
    except (OSError, ValueError) as e:
        sys.exit("prefill llama-server at %s does not answer /props: %s" % (args.prefill_url, e))
    remote = os.path.basename(props.get("model_path") or "")
    if remote and remote != os.path.basename(args.model):
        print("warning: prefill loads %s but decode loads %s — slot restore needs "
              "the same model" % (remote, os.path.basename(args.model)))
    kv_dir = os.path.expanduser(args.kv_dir)
    os.makedirs(kv_dir, exist_ok=True)
    os.makedirs(os.path.expanduser("~/.local/state/omarchy-cluster"), exist_ok=True)
    state = {"engine": "joint", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port}
    decode_port = args.engine_port + 1
    # raw llama-server (not the llamacpp engine wrapper): it keeps its own GPU
    # backend and the joint engine drives it on /completion + /slots directly.
    cmd = [args.llama_server, "-m", args.model, "--host", "127.0.0.1", "--port", str(decode_port),
           "-c", str(args.ctx), "-t", str(facts.perf_cores()),
           "--slot-save-path", kv_dir] + list(args.llama_arg)
    server, log = _spawn(cmd, "joint-decode-llama.log", env=llamacpp_engine.server_env())
    state["local_pids"].append(server.pid)
    _write_state(state)
    decode_url = "http://127.0.0.1:%d" % decode_port
    try:
        llamacpp_engine.wait_http(decode_url + "/health", deadline_s=3600.0, proc=server)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("decode llama-server failed (log: %s): %s" % (log, e))
    print("decode llama-server pid %s on :%d (log: %s)" % (server.pid, decode_port, log))
    engine, log = _spawn([sys.executable, "-m", "omarchy_cluster.joint_engine",
                          "--prefill-url", args.prefill_url, "--decode-url", decode_url,
                          "--prefill-kv", args.prefill_kv, "--decode-kv", "local=" + kv_dir,
                          "--kv-dir", kv_dir, "--slot", str(args.joint_slot),
                          "--kv-name", args.joint_kv_name,
                          "--port", str(args.engine_port), "--model", os.path.basename(args.model)]
                         + _rdma_route_argv(args.prefill_kv),
                         "joint-engine.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("joint engine failed (log: %s): %s" % (log, e))
    print("joint engine pid %s (log: %s)" % (engine.pid, log))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _serve_spec_split(args):
    """Serve a calibrated split over already provisioned inference adapters."""
    from . import llamacpp_engine

    state = {"engine": "spec-split", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port}
    argv = [sys.executable, "-m", "omarchy_cluster.speculative_split",
            os.path.abspath(os.path.expanduser(args.spec_profile)), args.model, "--port", str(args.engine_port)]
    engine, log = _spawn(argv, "spec-split.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("spec-split engine failed (log: %s): %s" % (log, e))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _serve_edge_draft(args):
    """DFlash2 edge-draft: a compact FP8 drafter runs here; tap vectors go to
    a remote hub-verify service over LAN/TB5. The engine speaks /generate like
    joint/llamacpp so the gateway can front it unchanged."""
    from . import dflash_edge_hub, llamacpp_engine
    if not args.hub_verify_url:
        sys.exit("--engine edge-draft needs --hub-verify-url http://HOST:PORT of the "
                 "hub-verify service (omarchy-cluster hub-verify on the 128 GB node)")
    os.makedirs(os.path.expanduser("~/.local/state/omarchy-cluster"), exist_ok=True)
    state = {"engine": "edge-draft", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port, "hub_verify_url": args.hub_verify_url}
    model_label = args.model or "dflash2-fp8"
    argv = [sys.executable, "-m", "omarchy_cluster.dflash_edge_hub",
            "--role", "edge", "--port", str(args.engine_port),
            "--hub-verify-url", args.hub_verify_url, "--model", model_label]
    if args.tap_layers:
        argv += ["--tap-layers", args.tap_layers]
    if args.dflash_hidden_dim is not None:
        argv += ["--hidden-dim", str(args.dflash_hidden_dim)]
    if args.dflash_block_size is not None:
        argv += ["--block-size", str(args.dflash_block_size)]
    engine, log = _spawn(argv, "edge-draft.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("edge-draft engine failed (log: %s): %s" % (log, e))
    print("edge-draft engine pid %s -> hub %s (log: %s)"
          % (engine.pid, args.hub_verify_url, log))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _parse_rpc_nodes(values):
    """`--rpc-node NAME[=GB]` or `HOST:PORT[=GB]` values -> [(name, budget bytes or None)].
    HOST:PORT is an rpc-server started by something else. None means measure it."""
    out = []
    for v in values:
        name, _, gb = v.partition("=")
        try:
            out.append((name, int(float(gb) * 1e9) if gb else None))
        except ValueError:
            sys.exit("--rpc-node %s: expected NAME, NAME=GB, HOST:PORT or HOST:PORT=GB" % v)
    return out


def _parse_node_values(values, flag):
    """`NAME=VALUE` values -> {NAME: [VALUE, ...]}; VALUE may itself contain '='."""
    out = {}
    for v in values:
        name, sep, rest = v.partition("=")
        if not sep or not name or not rest:
            sys.exit("%s %s: expected NAME=VALUE" % (flag, v))
        out.setdefault(name, []).append(rest)
    return out


def _rpc_node_options(args):
    """Per-node rpc-server options from --rpc-env NAME=KEY=VALUE and --rpc-threads NAME=N."""
    envs = {}
    for name, items in _parse_node_values(args.rpc_env, "--rpc-env").items():
        for item in items:
            key, sep, val = item.partition("=")
            if not sep or not key:
                sys.exit("--rpc-env %s=%s: expected NAME=KEY=VALUE" % (name, item))
            envs.setdefault(name, {})[key] = val
    threads = {}
    for name, items in _parse_node_values(args.rpc_threads, "--rpc-threads").items():
        try:
            threads[name] = int(items[-1])
        except ValueError:
            sys.exit("--rpc-threads %s=%s: expected a number" % (name, items[-1]))
    return envs, threads


def _rpc_start_mismatch(req, res):
    """What an agent's /v1/rpc/start reply shows it did not do, or None. Agents older than
    the env/cache/threads fields ignore them without an error (and always add -c), so the
    reply's cmd and env are the only proof the server got what serve asked for."""
    cmd, why = res.get("cmd") or [], []
    missing = sorted(set(req.get("env") or {}) - set(res.get("env") or []))
    if missing:
        why.append("env %s not set" % ",".join(missing))
    if ("-c" in cmd) != bool(req.get("cache")):
        why.append("-c %s" % ("missing" if req.get("cache") else "added"))
    t = cmd[cmd.index("-t") + 1] if "-t" in cmd[:-1] else None
    if t is None or (req.get("threads") and t != str(req["threads"])):
        why.append("-t %s, got %s" % (req.get("threads") or "<performance cores>", t))
    return "; ".join(why) or None


def _agent_post(node, path, payload, timeout=30):
    req = urllib.request.Request(
        client.agent_url(node["ip"], node.get("port", 8025), path),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Cluster-Token": _read_local_token()})
    with client.urlopen(req, timeout) as r:
        return json.loads(r.read())


def _plan_devices(devs, info, ctx, host_ram_avail, host_layers=None):
    """Budgets and placement for the rpc devices. devs: dicts with name, ep, machine,
    budget (bytes, or None to measure), free_bytes and total_bytes (from the rpc hello),
    ram_avail and ram_total (the machine's, or None), va_cap (or None). A device whose
    llama.cpp total matches its machine's RAM is a CPU device; anything else is a GPU.
    Returns (devices in placement order with weights, host_layers, host_bytes,
    paged_bytes); devices that get no layer are dropped."""
    from . import llamacpp_engine as lce
    for d in devs:
        total, ram_total = d.get("total_bytes"), d.get("ram_total")
        d["gpu"] = not (total and ram_total and abs(total - ram_total) <= 0.03 * ram_total)
        d["measured"] = d["budget"] is None
        if d["measured"]:
            if d.get("free_bytes") is None:
                raise ValueError("--rpc-node %s: no =GB and the rpc-server did not report its memory" % d["name"])
            d["budget"] = lce.device_budget(d["free_bytes"], d.get("ram_avail"), d.get("va_cap"), d["gpu"])
    lce.pool_machines([d for d in devs if d["measured"]])
    host_cache = lce.host_budget(host_ram_avail, info)
    plan = lce.place(info, [d["budget"] for d in devs], host_cache, ctx,
                     host_layers=host_layers, keep_order=host_layers is not None)
    ordered = []
    for i, w in zip(plan["order"], plan["weights"]):
        if w:
            ordered.append(dict(devs[i], weight=w))
    return ordered, plan["host_layers"], plan["host_bytes"], plan["paged_bytes"]


def _stop_started_rpc_servers(state):
    """Stop every rpc-server serve has started (state["stages"]) and say what is left. The state file goes only if all were stopped,
    so `omarchy-cluster stop` can still finish the rest."""
    stages = state.get("stages", [])
    left = []
    for stage in stages:
        node = {"ip": stage["node"], "ports": [stage["port"]] if stage.get("port") else [52100, state.get("engine_port", 8031)]}
        if "error" in _stop_rank_via_agent(node, stage["pid"]):
            left.append("%s (pid %s)" % (stage["node"], stage["pid"]))
    if left:
        return "the rpc-server(s) still running: %s; run omarchy-cluster stop" % ", ".join(left)
    try:
        os.remove(os.path.expanduser("~/.local/state/omarchy-cluster/serve.json"))
    except FileNotFoundError:
        pass
    return "the %d rpc-server(s) it had started were stopped" % len(stages)


def _serve_llamacpp_nodes(args, info):
    """GGUF on this host's llama-server, every layer spread over llama.cpp RPC servers
    that each named node's agent starts (this host too, if listed) or that run already
    (HOST:PORT). Starts and greets every rpc-server first, then sizes and places."""
    from . import facts as facts_mod, iosnode, llamacpp_engine
    wanted = _parse_rpc_nodes(args.rpc_node)
    binaries = dict(v.split("=", 1) for v in args.rpc_binary)
    envs, threads = _rpc_node_options(args)
    nodes = {n: d for n, d in discover.discover_nodes().items() if d.get("facts")}
    by_ip = {d["ip"]: d for d in nodes.values()}
    local = platform.node().split(".")[0]
    os.makedirs(os.path.expanduser("~/.local/state/omarchy-cluster"), exist_ok=True)
    state = {"engine": "llamacpp", "stages": [], "local_pids": [], "gateway_port": args.port,
             "engine_port": args.engine_port}
    devs = []
    for name, budget in wanted:
        if ":" in name:  # started elsewhere: check it answers
            host, port = name.rsplit(":", 1)
            node, ep = by_ip.get(host), name
            try:
                hello = iosnode.wait_rpc(host, int(port), deadline_s=30.0)
            except OSError as e:
                sys.exit("rpc-server %s did not answer: %s" % (name, e))
        else:
            if name not in nodes:
                sys.exit("--rpc-node %s: not discovered (have %s)" % (name, ", ".join(sorted(nodes))))
            node = nodes[name]
            rpc_req = {"binary": binaries.get(name), "port": args.rpc_node_port, "cache": args.rpc_cache,
                       "env": envs.get(name, {}), "threads": threads.get(name)}
            res = _agent_post(node, "/v1/rpc/start", rpc_req)
            state["stages"].append({"node": node["ip"], "pid": str(res["pid"]), "port": args.rpc_node_port})
            _write_state(state)
            why = _rpc_start_mismatch(rpc_req, res)
            if why:
                try:
                    _agent_post(node, "/v1/rank/stop", {"pid": res["pid"]})
                except OSError:
                    pass
                sys.exit("agent on %s did not start the rpc-server as asked (%s); cmd %s. "
                         "Update it: omarchy-cluster install-agent on that node."
                         % (name, why, " ".join(map(str, res.get("cmd") or []))))
            try:
                ip = "127.0.0.1" if name == local else _pick_route_ip(node, [{"node": local}, {"node": name}], name, getattr(args, "links", None))
            except NoAddressAnswers as e:  # this and every earlier node's rpc-server is already running: stop them all
                sys.exit("%s; %s" % (e.code, _stop_started_rpc_servers(state)))
            ep, host = "%s:%d" % (ip, args.rpc_node_port), node["ip"]
            try:
                hello = iosnode.wait_rpc(ip, args.rpc_node_port, deadline_s=120.0)
            except OSError as e:
                sys.exit("rpc-server on %s (%s) did not answer; log %s on that node: %s"
                         % (name, ep, res.get("log"), e))
        print("rpc-server %s at %s: %s" % (name, ep, hello))
        f = (node or {}).get("facts") or {}
        va = None
        if budget is None and node and f.get("gpu_backend") == "vulkan":
            try:
                va = _agent_post(node, "/v1/gpu-cap", {}, timeout=320).get("alloc_cap_bytes")
            except OSError as e:
                print("  %s: no Vulkan allocation cap (%s); using the reported heap" % (name, e))
        devs.append({"name": name, "ep": ep, "machine": host, "budget": budget,
                     "free_bytes": hello.get("free_bytes"), "total_bytes": hello.get("total_bytes"),
                     "ram_avail": llamacpp_engine.node_ram_avail(f), "ram_total": f.get("memory_total_bytes"),
                     "va_cap": va})
    try:
        ordered, host_layers, host_bytes, paged = _plan_devices(
            devs, info, args.ctx, facts_mod.memory_free_bytes(), args.host_layers)
    except ValueError as e:
        sys.exit(str(e))
    print("%s: %d layers, %.2f GB in %d shard(s). Host: %s, %.2f GB, %.2f GB of it beyond the host's "
          "page cache" % (os.path.basename(args.model), info["n_layer"], info["total_bytes"] / 1e9, info["shards"],
                          "layers 0-%d" % (host_layers - 1) if host_layers else "no layers", host_bytes / 1e9,
                          paged / 1e9))
    first = host_layers
    for d in ordered:
        layers = min(d["weight"], info["n_layer"] - first)  # the last count also holds the output slot
        gb = sum(info["per_layer"][first:first + layers]) / 1e9 if info.get("per_layer") else 0.0
        print("  %s: layers %d-%d, %.1f of %.1f GB%s" % (
            d["name"], first, first + layers - 1, gb, d["budget"] / 1e9, " (measured)" if d["measured"] else ""))
        first += layers
    weights = [d["weight"] for d in ordered]
    cmd = [sys.executable, "-m", "omarchy_cluster.llamacpp_engine", "--model", args.model,
           "--llama-server", args.llama_server, "--port", str(args.engine_port),
           "--server-port", str(args.engine_port + 1), "--ctx", str(args.ctx),
           "--rpc", ",".join(d["ep"] for d in ordered), "--tensor-split", ",".join("%g" % w for w in weights),
           "--ngl", str(sum(weights))] + ["--llama-arg=" + a for a in args.llama_arg]
    engine, log = _spawn(cmd, "llamacpp-engine.log")
    state["local_pids"].append(engine.pid)
    _write_state(state)
    engine_url = "http://127.0.0.1:%d" % args.engine_port
    try:
        llamacpp_engine.wait_http(engine_url + "/health", deadline_s=3600.0, proc=engine)
    except (TimeoutError, RuntimeError) as e:
        sys.exit("llama.cpp engine failed (log: %s): %s" % (log, e))
    print("llama.cpp engine pid %s (log: %s)" % (engine.pid, log))
    _start_gateway(state, args.port, engine_url, args.max_concurrent)


def _sweep_listening_port(port):
    if not port:
        return
    from .agent import listener_pids
    for pid in listener_pids(port):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def cmd_stop(args):
    path = os.path.expanduser("~/.local/state/omarchy-cluster/serve.json")
    if not os.path.exists(path):
        sys.exit("no serve state")
    with open(path) as f:
        state = json.load(f)
    for pid in [state.get("gateway_pid")] + state.get("local_pids", []):
        if not pid:
            continue
        try:
            os.killpg(int(pid), signal.SIGTERM)
            print("stopped local process group %s" % pid)
        except ProcessLookupError:
            pass
    for stage in state.get("stages", []):
        node = {"ip": stage["node"],
                "ports": [52100, state.get("engine_port", 8031)] + ([stage["port"]] if stage.get("port") else [])}
        result = _stop_rank_via_agent(node, stage["pid"])
        print("stopped rank pid %s on %s: %s" % (stage["pid"], stage["node"], result))
    _sweep_listening_port(state.get("gateway_port"))
    try:
        os.remove(path)
    except FileNotFoundError:
        pass  # concurrent stop already tore the state down


GUARD_LINUX_MIN_BYTES = 2_000_000_000
GUARD_MAC_MIN_FREE_PCT = 15
GUARD_MAC_MIN_DATA_BYTES = 20_000_000_000


def guard_verdict(facts_by_node):
    """Reasons to stop a run, from each node's agent facts (None = could not be read).
    Linux: under 2 GB available. macOS: memory_pressure under 15 percent free, or the Data
    volume (where swap lives) under 20 GB free. A node that cannot be read is a reason too:
    a guard that skips what it cannot see is no guard."""
    reasons = []
    for node, f in sorted(facts_by_node.items()):
        if f is None:
            reasons.append("%s unreadable" % node)
        elif f.get("memory_free_pages_bytes") is not None:  # macOS
            pct, disk = f.get("memory_pressure_free_pct"), f.get("data_volume_free_bytes")
            if pct is not None and pct < GUARD_MAC_MIN_FREE_PCT:
                reasons.append("%s memory_pressure %d%% free" % (node, pct))
            if disk is not None and disk < GUARD_MAC_MIN_DATA_BYTES:
                reasons.append("%s Data volume %.1f GB free" % (node, disk / 1e9))
        elif (f.get("memory_free_bytes") or 0) < GUARD_LINUX_MIN_BYTES:
            reasons.append("%s %.1f GB available" % (node, (f.get("memory_free_bytes") or 0) / 1e9))
    return reasons


def _agent_facts(ip, port=8025, timeout=5):
    try:
        return client.fetch_facts(ip, port, timeout)
    except (OSError, ValueError):
        return None


def cmd_guard(args):
    """Watch every node of the running serve over its agent; stop the run when guard_verdict
    has reasons on two passes in a row. Run it on the gateway machine: there it can always
    stop the run, even when it cannot reach the other nodes. Exits when the run is gone."""
    import time as _time
    path = os.path.expanduser("~/.local/state/omarchy-cluster/serve.json")
    bad = 0
    while os.path.exists(path):
        with open(path) as f:
            nodes = sorted({s["node"] for s in json.load(f).get("stages", [])})
        reasons = guard_verdict({ip: _agent_facts(ip) for ip in nodes})
        bad = bad + 1 if reasons else 0
        if reasons:
            print("guard: %s" % "; ".join(reasons), flush=True)
        if bad >= 2:
            print("guard: stopping the run", flush=True)
            cmd_stop(args)
            sys.exit(3)
        _time.sleep(args.interval)
    print("guard: no running serve", flush=True)


def cmd_bench(args):
    """Time a stage of a streamed MoE split (or a dry stage of random weights), or combine stage reports into the
    pipeline's prefill and decode tok/s. Prints one JSON object."""
    from . import bench
    if args.decode < 1 or args.prompt < 1:  # checked before a model load that can take minutes
        sys.exit("bench needs --prompt and --decode of at least 1")
    if args.save_chunk and not (args.combine and args.observe):
        sys.exit("--save-chunk records what --observe fitted: it needs --combine with --observe")
    if args.combine:
        stages = []
        for path in args.combine:
            with open(path) as f:
                stages.append(json.loads(f.read().strip().splitlines()[-1]))
        out = dict(bench.combine(stages, args.hop_ms, args.chunk, args.chunk_overhead_ms, args.observe),
                   per_stage=stages)
        if args.save_chunk:
            prefill_schedule.save_tuning(args.save_chunk, prefill_schedule.tuning_record(
                out["autotune"], out["split"], out["prompt"]))
    elif args.dry:
        out = bench.dry(args.dry, layers=args.layers, experts=args.experts, top_k=args.top_k, hidden=args.hidden,
                        inter=args.inter, capacity=args.capacity, prompt=args.prompt, decode=args.decode,
                        seed=args.seed, cold=args.cold)
    elif args.model and args.split and args.rank is not None:
        split = [int(n) for n in args.split.split(",")]
        out = bench.stage(args.model, split, args.rank, prompt=args.prompt, decode=args.decode, seed=args.seed,
                          free_gb=args.free_gb, cold=args.cold, picks=args.picks)
    else:
        sys.exit("bench needs --dry DIR, or --model DIR --split N,M --rank R, or --combine FILE...")
    print(json.dumps(out), flush=True)


def cmd_drill(args):
    """Node-loss drill against the running serve: SIGKILL a node's RPC worker while a
    request is in flight, require the request to fail cleanly (a bounded error, not a
    hang), restart the worker, and replay the request. Prints the receipt JSON and
    exits non-zero unless every step passes."""
    from . import drill as drill_mod
    rc = drill_mod.run_cli(args)
    if rc:
        sys.exit(rc)


def _pick_route_ip(node_facts_dict, stages, node_name, links_path=None, towards=None):
    """IP of `node` on the pinned route to another stage's node: the first of ``towards`` that is another node,
    or with none given the first other node in stage order."""
    from . import planner
    others = [n for n in (towards if towards is not None else [s["node"] for s in stages]) if n != node_name]
    if others:
        links = probe_mod.load_links(links_path)
        if links_path is not None:  # a file the user named must choose the address; no silent first-interface fallback
            if links is None:
                sys.exit("--links %s: cannot read it as a links file" % links_path)
            if not any({pair.get("a"), pair.get("b")} == {node_name, others[0]} for pair in links.get("pairs", [])):
                sys.exit("--links %s has no probe for %s <-> %s" % (links_path, node_name, others[0]))
        links = links or {}  # no probe run yet: use the node's first address
        if any({pair.get("a"), pair.get("b")} == {node_name, others[0]} for pair in links.get("pairs", [])):
            p = planner.pinned_route(links, node_name, others[0])
            if p is None:
                sys.exit("no route between %s and %s carried traffic in both directions; "
                         "run omarchy-cluster probe" % (node_name, others[0]))
            if p.get("a_node") == node_name:
                return p["a_ip"]
            if p.get("b_node") == node_name:
                return p["b_ip"]
    return _first_ip(dict(node_facts_dict, name=node_name))



def node_table(nodes):
    lines = ["%-16s %-22s %-16s %-13s %-7s %-4s %s" % (
        "NODE", "OS", "CHIP", "MEM FREE/TOT", "BACKEND", "UP", "IP")]
    for name in sorted(nodes):
        n = nodes[name]
        f = n.get("facts")
        if not f:
            lines.append("%-16s %-22s %-16s %-13s %-7s %-4s %s" % (
                name, "?", "?", "?", "?", "DOWN", "%s (%s)" % (n.get("ip"), n.get("error"))))
            continue
        up = f.get("heartbeat_age_s", 99) < 3.0
        mem = "%.1f/%.0fGB" % (f["memory_free_bytes"] / GB, f["memory_total_bytes"] / GB)
        lines.append("%-16s %-22s %-16s %-13s %-7s %-4s %s" % (
            name, f["os"], f["chip"], mem, f["gpu_backend"], "up" if up else "stale", n.get("ip")))
    return "\n".join(lines)


def _at_least_one(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1, got %d" % n)
    return n


# ---- entry ----

def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy-cluster", description=__doc__)
    ap.add_argument("--version", action="version", version=AGENT_VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("agent", help="run the node agent")
    p.add_argument("--port", type=int, default=8025)
    p.add_argument("--name", default=None)
    p.add_argument("--hub", default=None, help="control-hub base URL for 1 s heartbeats")
    p.set_defaults(fn=cmd_agent)

    p = sub.add_parser("install-agent", help="install and start the agent daemon on this node")
    p.add_argument("--port", type=int, default=8025)
    p.add_argument("--token-file", default=None,
                   help="provision this shared cluster token instead of generating one")
    p.set_defaults(fn=cmd_install_agent)

    p = sub.add_parser("bootstrap", help="over ssh: install the agent and Avahi on new nodes and print their discover names")
    p.add_argument("targets", nargs="+", metavar="user@host")
    p.add_argument("--port", type=int, default=8025)
    p.add_argument("--token-file", default=None,
                   help="send this cluster token instead of this machine's own")
    p.set_defaults(fn=cmd_bootstrap)

    p = sub.add_parser("pin", help="over ssh: record the TLS key of a node whose agent is already installed")
    p.add_argument("targets", nargs="+", metavar="user@host")
    p.add_argument("--port", type=int, default=8025)
    p.set_defaults(fn=cmd_pin)

    p = sub.add_parser("join", help="one command: resolve a candidate from discover, refuse "
                                    "non-Omarchy peers, install the agent and journal the join")
    p.add_argument("candidate", metavar="CANDIDATE",
                   help="a name from `omarchy-cluster discover`, or user@host")
    p.add_argument("--user", default=None, help="ssh user for bare candidate names (default: this user)")
    p.add_argument("--port", type=int, default=8025)
    p.add_argument("--token-file", default=None,
                   help="send this cluster token instead of this machine's own")
    p.add_argument("--auth", choices=("approved-key", "one-time-code"), default="approved-key",
                   help="how the peer approves the join; one-time-code is issue 64")
    p.set_defaults(fn=cmd_join)

    p = sub.add_parser("leave", help="undo a join on the peer: stop and disable its agent, remove its "
                                     "token, journal the leave; safe to run twice")
    p.add_argument("candidate", metavar="CANDIDATE",
                   help="a name from `omarchy-cluster discover`, or user@host")
    p.add_argument("--user", default=None, help="ssh user for bare candidate names (default: this user)")
    p.set_defaults(fn=cmd_leave)

    p = sub.add_parser("discover", help="list discovered nodes")
    p.add_argument("--mdns-timeout", type=float, default=4.0)
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("chat", help="chat with a running serve through its gateway")
    p.add_argument("--gateway", default="http://127.0.0.1:8020", metavar="URL")
    p.add_argument("--model", default="omarchy-cluster", help="model id sent with each request (the gateway echoes it)")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--system", default=None, help="system prompt")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("app", help="open the native model browser and chat window")
    p.add_argument("--install-launcher", action="store_true",
                   help="install the desktop entry in this user's applications menu")
    p.set_defaults(fn=cmd_app)

    p = sub.add_parser("probe", help="measure every pair/route, write links.json")
    p.add_argument("--seconds", type=float, default=3.0,
                   help="bandwidth test length per direction (default 3)")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("check-links", help="hold the links the nodes report (RDMA ports, Thunderbolt cables) "
                       "against links.json; exit 2 when one is missing or dead")
    p.add_argument("--links", default=None)
    p.add_argument("--baseline", default=None, metavar="PATH",
                   help="a links.json saved when the cluster was as built: its fast links must still carry traffic")
    p.add_argument("--mdns-timeout", type=float, default=4.0)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--strict", action="store_true", help="count a warning as a failure")
    p.set_defaults(fn=cmd_check_links)

    p = sub.add_parser("status", help="show nodes and pinned routes")
    p.add_argument("--links", default=None)
    p.add_argument("--hub", default=None, help="hub base URL for heartbeat liveness")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("place", help="choose pipeline nodes and estimate Ling-3.3 TP/PP memory fit")
    p.add_argument("model")
    p.add_argument("--ctx", type=_at_least_one, default=2048)
    p.add_argument("--links", default=None)
    p.add_argument("--no-decode", action="append", default=[],
                   help="node name never used as a decode rank (e.g. a node shared with other GPU work)")
    p.add_argument("--nodes", default=None, metavar="N1,N2",
                   help="use exactly these discovered nodes (default: every node found)")
    p.add_argument("--stages", type=int, default=None,
                   help="force an exact pipeline stage count")
    p.add_argument("--tp", type=_at_least_one, default=1, help="Ling placement: ranks per same-backend TP group")
    p.add_argument("--sequences", type=_at_least_one, default=1, help="Ling placement: resident sequences per rank")
    p.add_argument("--prefix-snapshots", type=int, default=0,
                   help="Ling placement: extra recurrent-state snapshots per sequence")
    p.add_argument("--csa-index-cache", choices=("reference", "pooled"), default="reference",
                   help="Ling placement: raw reference features or packed pooled index keys")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_place)

    p = sub.add_parser("serve", help="plan, launch ranks, serve OpenAI on :8020")
    p.add_argument("model", help="MLX model (HF id or path), or a .gguf file with --engine llamacpp; "
                                 "with --engine sushi it is a label only (the pack is --sushi-model)")
    p.add_argument("--engine", choices=("mlx", "llamacpp", "sushi", "joint", "edge-draft", "spec-split"), default="mlx",
                   help="mlx: pipeline ranks across nodes; llamacpp: llama-server on this "
                        "host, plus a USB iPhone RPC device when the model does not fit here; "
                        "joint: a remote llama-server prefills, this host's llama-server "
                        "decodes from its saved slot KV; "
                        "edge-draft: local DFlash2 FP8 drafter, hub verifier over the network; "
                        "spec-split: calibrated remote draft and verifier adapters")
    p.add_argument("--spec-profile", metavar="JSON", help="spec-split calibration, topology and adapter endpoints")
    p.add_argument("--llama-server", default="llama-server", help="llama-server binary (llamacpp)")
    p.add_argument("--sushi", default="sushi", help="sushi binary (sushi)")
    p.add_argument("--sushi-model", default=None,
                   help="Sushi pack path to launch `sushi serve` with on this host (sushi)")
    p.add_argument("--sushi-url", default="http://127.0.0.1:12345",
                   help="running sushi server the engine fronts (sushi)")
    p.add_argument("--sushi-port", type=int, default=12345,
                   help="sushi serve port when --sushi-model launches it (sushi)")
    p.add_argument("--sushi-arg", action="append", default=[],
                   help="extra `sushi serve` argument, repeatable (sushi)")
    p.add_argument("--ios-bundle", default=None,
                   help="bundle id of the rpc-server app on a USB iPhone (llamacpp); "
                        "without it the iPhone is not used")
    p.add_argument("--pm3", default="pymobiledevice3",
                   help="pymobiledevice3 command, e.g. \"python3 -m pymobiledevice3\"")
    p.add_argument("--phone-cap-gb", type=float, default=2.2,
                   help="model + KV GB the iPhone may hold (2.2 measured on an 8 GB phone)")
    p.add_argument("--rpc-layers", type=int, default=None,
                   help="force this many of the last layers onto the iPhone (llamacpp)")
    p.add_argument("--rpc-port", type=int, default=50052, help="local port of the USB forward")
    p.add_argument("--rpc-node", action="append", default=[], metavar="NAME[=GB]",
                   help="llamacpp: a llama.cpp RPC server on this discovered node, or HOST:PORT for one "
                        "started elsewhere (repeat). Without =GB the budget is measured: what llama.cpp "
                        "reports free on the device, the node's RAM minus headroom, its Vulkan "
                        "allocation cap")
    p.add_argument("--rpc-binary", action="append", default=[], metavar="NAME=PATH",
                   help="llamacpp: ggml-rpc-server path on NAME (default: the node's PATH)")
    p.add_argument("--rpc-node-port", type=int, default=50060, help="llamacpp: rpc-server port on each node")
    p.add_argument("--rpc-env", action="append", default=[], metavar="NAME=KEY=VALUE",
                   help="llamacpp: environment for NAME's rpc-server, e.g. HK_SYSMEM=60000000000, "
                        "LLAMA_CACHE=/Volumes/ext/rpc-cache, GGML_METAL_SHARED_BUFFERS_DISABLE=1 (repeat)")
    p.add_argument("--rpc-threads", action="append", default=[], metavar="NAME=N",
                   help="llamacpp: CPU threads for NAME's rpc-server (-t)")
    p.add_argument("--rpc-cache", action="store_true",
                   help="llamacpp: rpc-servers keep received weights on local disk (-c) for faster reloads; "
                        "each node then needs disk for its whole share")
    p.add_argument("--llama-arg", action="append", default=[], metavar="ARG",
                   help="llamacpp: an extra llama-server argument, written with '=' because it starts with '-' "
                        "(--llama-arg=--no-warmup --llama-arg=-fa --llama-arg=on); repeat. The planner assumes the "
                        "default 4 slots (see receipts/2026-10-15-swa-kv-reservation)")
    p.add_argument("--host-layers", type=int, default=None,
                   help="llamacpp with --rpc-node: keep exactly the first N layers on this host's CPU "
                        "(mmapped from the GGUF) and the nodes in the given order. Default: choose the "
                        "order and N that page the fewest host bytes from disk, then use the fewest nodes")
    p.add_argument("--prefill-url", default=None, metavar="URL",
                   help="joint: base URL of the prefill llama-server, started there with "
                        "--slot-save-path DIR (same model and -c as here)")
    p.add_argument("--prefill-kv", default=None, metavar="ENDPOINT",
                   help="joint: where the prefill server's slot dir is reachable — "
                        "local[=DIR] or HOST:PORT of that node's agent")
    p.add_argument("--kv-dir", default="~/.local/state/omarchy-cluster/kv",
                   help="joint: this host's slot-save dir for the decode llama-server and "
                        "'local' kv endpoints (default %(default)s)")
    p.add_argument("--joint-slot", type=int, default=0,
                   help="joint: the llama-server slot used on both ends (default %(default)s); "
                        "keep other clients off it")
    p.add_argument("--joint-kv-name", default="joint-kv.bin",
                   help="joint: the slot file name inside the kv dirs (default %(default)s)")
    p.add_argument("--hub-verify-url", default=None, metavar="URL",
                   help="edge-draft: base URL of the hub-verify service on the verifier node")
    p.add_argument("--tap-layers", default=None,
                   help="edge-draft / hub-verify: comma-separated verifier tap layer ids "
                        "(default DFlash2 Inkling: 0,41,42,47,48)")
    p.add_argument("--dflash-hidden-dim", type=int, default=None,
                   help="edge-draft: tap hidden size (default 2304 -> ~23 KiB/token at five taps)")
    p.add_argument("--dflash-block-size", type=int, default=None,
                   help="edge-draft: speculative block including the verified root (default 8)")
    p.add_argument("--ctx", type=_at_least_one, default=2048)
    p.add_argument("--links", default=None)
    p.add_argument("--no-decode", action="append", default=[])
    p.add_argument("--nodes", default=None, metavar="N1,N2",
                   help="mlx engine: with --split, the nodes in rank order (rank 0 runs the last layers); "
                        "no placement search or links file, any number of ranks")
    p.add_argument("--ring-ip", action="append", default=[], metavar="NAME=IP",
                   help="mlx engine: the ring address of NAME (a node whose neighbours reach it on another "
                        "address than its first interface, for example a Wi-Fi address; repeat)")
    p.add_argument("--no-fit-check", action="store_true",
                   help="mlx engine, --nodes: print instead of refusing when a node holds more layers than the planner's "
                        "90 percent free-memory rule allows, or when two streaming ranks share a node; state the "
                        "headroom yourself (--rank-env OMARCHY_MEMORY_BUDGET_BYTES bounds each rank's share)")
    p.add_argument("--stages", type=int, default=None)
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--max-concurrent", type=_at_least_one, default=4, metavar="N",
                   help="requests the gateway passes to the engine at once; more wait for a slot. llamacpp "
                        "batches them in its slots; the mlx ring runs one at a time (default %(default)s)")
    p.add_argument("--adaptive-concurrency", action="store_true",
                   help="gateway sizes concurrency by Little's-Law queued share and throughput elasticity "
                        "(climb/step/trim over the same slots; Workbook #144)")
    p.add_argument("--no-prompt-prefix-hash", action="store_true",
                   help="gateway keeps prompt-prefix SHA-256 hashing in-process instead of the worker process "
                        "(Workbook #144)")
    p.add_argument("--engine-port", type=int, default=8031)
    p.add_argument("--python-mac", default=None,
                   help="python with mlx on macOS ranks (default: each node's agent picks its own)")
    p.add_argument("--python-linux", default=None,
                   help="python with mlx on Linux ranks (default: each node's agent picks its own)")
    p.add_argument("--rank-pythonpath", default=None,
                   help="extra PYTHONPATH entry for ranks (e.g. mlx-lm pkg dir)")
    p.add_argument("--rank-env", action="append", default=[], metavar="[RANK:]NAME=VALUE",
                   help="environment variable set for every rank, or with RANK: for that rank only (repeatable), for "
                        "example MLX_DISABLE_COMPILE=1 or 1:OMARCHY_STREAM_MAX_PER_LAYER=64")
    p.add_argument("--prefill-chunk-from", default=None, metavar="PATH",
                   help="start every rank with the prefill chunk a bench --combine --observe --save-chunk run recorded "
                        "for this --split (or off, when chunking did not pay); refused for another split")
    p.add_argument("--gpu-turn", type=int, default=0, metavar="MINUTES",
                   help="wrap Linux ranks in ~/bin/gpu-turn, an optional site-specific "
                        "GPU queue wrapper (off by default)")
    p.add_argument("--split", default=None, metavar="N0,N1",
                   help="decoder layers per rank in rank order (rank 0 runs the last "
                        "layers); default: chosen at rank start from measured ms/layer")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("stop", help="stop ranks started by serve")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("guard", help="watch the running serve's nodes; stop it when memory runs out "
                                     "or a node cannot be read (run on the gateway machine)")
    p.add_argument("--interval", type=float, default=10.0, help="seconds between passes")
    p.set_defaults(fn=cmd_guard)

    from . import drill as drill_mod
    p = sub.add_parser("drill", help="node-loss drill: SIGKILL a node's RPC worker mid-request, "
                                     "require a clean error, restart it, replay the request")
    drill_mod.add_drill_args(p)
    p.set_defaults(fn=cmd_drill)

    p = sub.add_parser("bench", help="time a stage of a streamed MoE split: prefill and decode tok/s and the time "
                                     "spent reading routed experts; --combine adds the stages into the pipeline's")
    p.add_argument("--model", help="model directory (this node's shards of it)")
    p.add_argument("--split", help="layers per rank in rank order, as serve --split (rank 0 runs the last layers)")
    p.add_argument("--rank", type=int, help="the rank of the split this node runs")
    p.add_argument("--free-gb", type=float, default=None,
                   help="memory budget the rank sizes its expert cache from (default: the node's free memory)")
    p.add_argument("--dry", metavar="DIR", help="build a stage of random MXFP4 experts in DIR and time it instead")
    p.add_argument("--layers", type=int, default=4, help="dry: MoE layers")
    p.add_argument("--experts", type=int, default=256, help="dry: routed experts per layer")
    p.add_argument("--top-k", type=int, default=8, help="dry: experts per token")
    p.add_argument("--hidden", type=int, default=1024, help="dry: hidden size")
    p.add_argument("--inter", type=int, default=1024, help="dry: expert intermediate size")
    p.add_argument("--capacity", type=int, default=16, help="dry: experts held per projection")
    p.add_argument("--prompt", type=int, default=64, help="prefill tokens")
    p.add_argument("--decode", type=int, default=8, help="decode steps (the median step is reported)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cold", action="store_true", help="drop the expert files from the page cache before the run")
    p.add_argument("--picks", metavar="FILE",
                   help="replay a routing trace ({picks: [{layer, inds}, ...]}): every streamed layer routes the "
                        "recorded expert ids instead of its gate's, so cache-policy A/Bs see real routing skew")
    p.add_argument("--combine", nargs="+", metavar="REPORT", help="stage reports (each the JSON line bench printed)")
    p.add_argument("--hop-ms", type=float, default=0.0,
                   help="combine: one exchange between two nodes, in ms (a token makes 3 per stage boundary)")
    p.add_argument("--chunk", type=int, default=None, metavar="TOKENS",
                   help="combine: also estimate the prefill overlapped across the stages in chunks of this many tokens")
    p.add_argument("--chunk-overhead-ms", type=float, default=0.0,
                   help="combine --chunk: what each stage pays per chunk (kernel launches, expert reads that do not shrink)")
    p.add_argument("--observe", action="append", type=prefill_schedule.parse_observation, metavar="CHUNK=SECONDS",
                   help="combine: a measured prefill wall of the live ring at that chunk size (repeatable, chunk "
                        "below the prompt); fits the per-chunk overhead and adds the chunk size it favours")
    p.add_argument("--save-chunk", default=None, metavar="PATH",
                   help="combine --observe: write the chunk it favours (or off) for serve --prefill-chunk-from")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("hub", help="run the heartbeat hub")
    p.add_argument("--port", type=int, default=8030)
    p.set_defaults(fn=cmd_hub)

    p = sub.add_parser("hub-verify", help="DFlash2 hub verifier: accept tap vectors from edge-draft")
    p.add_argument("--port", type=int, default=8032)
    p.add_argument("--host", default="0.0.0.0",
                   help="listen address (default all interfaces for LAN/TB5)")
    p.add_argument("--verifier-url", default=None, metavar="URL",
                   help="optional downstream verifier with POST /verify")
    p.add_argument("--tap-layers", default=None,
                   help="comma-separated tap layer ids (default 0,41,42,47,48)")
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--model", default=None, help="label on GET /status")
    p.set_defaults(fn=cmd_hub_verify)

    p = sub.add_parser("models", help="list, download, delete and load models for serve")
    msub = p.add_subparsers(dest="models_cmd", required=True)
    mp = msub.add_parser("list", help="list models in the local Hugging Face cache")
    mp.set_defaults(fn=cmd_models_list)
    mp = msub.add_parser("pull", help="download a Hugging Face repo into the cache (serves it with serve --model <repo>)")
    mp.add_argument("repo", help="repo id, e.g. mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit")
    mp.set_defaults(fn=cmd_models_pull)
    mp = msub.add_parser("delete", help="remove a model from the local cache (optionally one revision)")
    mp.add_argument("repo", help="repo id, e.g. mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit")
    mp.add_argument("--revision", default=None, help="one snapshot revision to remove (default: the whole repo)")
    mp.set_defaults(fn=cmd_models_delete)
    mp = msub.add_parser("load", help="print the serve --model argument for a cached model (what serve needs)")
    mp.add_argument("repo", help="repo id in the cache")
    mp.add_argument("--revision", default=None, help="one snapshot revision (default: the latest complete one)")
    mp.set_defaults(fn=cmd_models_load)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()