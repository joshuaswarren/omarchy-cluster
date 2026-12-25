"""Pairwise route enumeration, measurement, and the route table (links.json)."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

from .agent import DEFAULT_HTTP_PORT, DEFAULT_IPERF_PORT, DEFAULT_SINK_PORT
from . import client as _client
from .client import post

TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
STATE_DIR = os.path.expanduser("~/.local/state/omarchy-cluster")


def _is_tailscale(ip):
    try:
        return ipaddress.ip_address(ip) in TAILSCALE_NET
    except ValueError:
        return False


def iface_ips(node_facts):
    out = []
    interfaces = node_facts.get("interfaces") if isinstance(node_facts, dict) else None
    for ifc in interfaces if isinstance(interfaces, list) else ():
        ips = ifc.get("ips") if isinstance(ifc, dict) else None
        for a in ips if isinstance(ips, list) else ():
            if isinstance(a, dict) and isinstance(a.get("ip"), str):
                out.append((ifc, a["ip"]))
    return out


def _on_cable_to(ifc, bus, other_ids):
    """Whether this interface sits on a Thunderbolt cable to the other node: True or False when the node says
    which bus device the interface is on ("tb_peer"), lists that device on its bus, and the other node reports
    router ids to match it against. None when it cannot be told: no Thunderbolt interface, an agent that does
    not report "tb_peer", a device the node does not list, or an other node that reports no ids (macOS)."""
    port = ifc.get("tb_peer")
    if not ifc.get("thunderbolt") or not isinstance(port, str) or not port or not bus or not other_ids:
        return None
    entry = next((p for p in bus["peers"] if p.get("name") == port), None)
    return None if entry is None else entry["unique_id"] in other_ids


def _network_of(ifc, ip):
    """The network this address of the interface is in, or None when the agent gives no prefix (or 0) for it."""
    ips = ifc.get("ips")
    prefix = next((a.get("prefix") for a in ips if isinstance(a, dict) and a.get("ip") == ip), None) \
        if isinstance(ips, list) else None
    try:
        return ipaddress.ip_network("%s/%d" % (ip, int(prefix)), strict=False) if prefix else None
    except (ValueError, TypeError):
        return None


def _in_network(ip, net):
    """Whether this address is in the network. One that cannot be read is in none."""
    try:
        return ipaddress.ip_address(ip) in net
    except ValueError:
        return False


def _on_two_links(ifa, ipa, a, ifb, ipb, b):
    """Whether this address pair goes out on a Thunderbolt cable and comes back on another link. One end is a
    cable's interface and the other is not, and that other node is on the cable's network itself, but under
    another address than this one: it sends what is for the cable's address over the cable, and the answers to
    its own address come back over the network. A Mac's Thunderbolt Ethernet adapter reads as a Thunderbolt
    interface too, and its peers hold the very address of the pair in its network: that is one link."""
    if bool(ifa.get("thunderbolt")) == bool(ifb.get("thunderbolt")):
        return False
    cable, ip, other, theirs = (ifa, ipa, b, ipb) if ifa.get("thunderbolt") else (ifb, ipb, a, ipa)
    net = _network_of(cable, ip)
    if net is None or _in_network(theirs, net):
        return False
    return any(_in_network(addr, net) for _, addr in iface_ips(other))  # each by itself: a bad one hides no other


def usable(route):
    """False for an address pair the probe lists and marks as no link of its own between the two nodes: through
    an interface cabled to some other machine ("other_cable"), or on two links at once ("two_links")."""
    return not (route.get("other_cable") or route.get("two_links"))


def candidate_routes(a, b):
    """Every (interface, interface) route between two nodes, deduped by IP pair.

    A machine with two Thunderbolt cables has two thunderbolt-net interfaces, and by default both get an address
    in 169.254.0.0/16, as does every interface of every machine on the other ends. The addresses then say
    nothing about which interface reaches which machine. Where both nodes report which bus device each
    interface sits on, a route counts as the pair's Thunderbolt link only on the interfaces of the cable that
    joins them. An address pair through an interface that sits on a cable to some other machine is marked
    "other_cable": it is not this pair's cable, whatever answers on it (the kernel may carry it over another
    interface), so it is not eligible, not bandwidth-tested and never pinned.

    An address pair of one node's cable and the other's network is marked "two_links" and left alone likewise
    (see ``_on_two_links``). The probe binds its source address, so such a pair can answer it both ways where a
    program that binds none, as an engine does, gets no connection
    (receipts/2026-12-23-mixed-address-routes); and it goes when either link does."""
    from . import tbxdma_transport as tbx
    if not isinstance(a, dict) or not isinstance(b, dict):
        return []  # malformed node facts name no interfaces and no routes
    bus_a, bus_b = tbx.bus_of(a), tbx.bus_of(b)
    ids_a, ids_b = (bus_a or {}).get("local_uuids") or [], (bus_b or {}).get("local_uuids") or []
    routes = []
    seen = set()
    for ifa, ipa in iface_ips(a):
        on_a = _on_cable_to(ifa, bus_a, ids_b)
        for ifb, ipb in iface_ips(b):
            if (ipa, ipb) in seen:
                continue
            seen.add((ipa, ipb))
            on_b = _on_cable_to(ifb, bus_b, ids_a)
            elsewhere = on_a is False or on_b is False
            two_links = _on_two_links(ifa, ipa, a, ifb, ipb, b)
            wireless = bool(ifa.get("wireless") or ifb.get("wireless"))
            ts = _is_tailscale(ipa) or _is_tailscale(ipb)
            roce = bool(ifa.get("rdma") and ifb.get("rdma"))
            route = {
                "a_node": a.get("name"), "b_node": b.get("name"),
                "a_iface": ifa.get("name"), "a_ip": ipa,
                "b_iface": ifb.get("name"), "b_ip": ipb,
                "media": "tailscale" if ts else ("wifi" if wireless else "wired"),
                "eligible_for_decode": not (wireless or ts or elsewhere or two_links),
                "thunderbolt": bool(ifa.get("thunderbolt") and ifb.get("thunderbolt")) and not elsewhere,
                "rdma_capable": roce,
                "rtt_tcp_ms": None, "rtt_udp_ms": None,
                "gbps_a2b": None, "gbps_b2a": None,
                "latency_us": None, "path_mtu": None,
            }
            if elsewhere:
                route["other_cable"] = True
            if two_links:
                route["two_links"] = True
            route["link_class"] = link_class(route)
            routes.append(route)
    return routes


def link_class(route):
    """What the link is, in plain words: a direct cable, the wired network, or Wi-Fi."""
    if route.get("thunderbolt"):
        return "cable"
    if route.get("media") == "wifi":
        return "wifi"
    return "network"


_IB_MTU_BYTES = {1: 256, 2: 512, 3: 1024, 4: 2048, 5: 4096}


def _finite_us(x):
    """A positive finite timing, or nothing. Agent replies ride json.loads,
    which accepts NaN literals: a NaN is neither None nor a measurement, and
    max()/min() would spread it through the record as if the link had been
    timed - so the verify/iperf boundaries check this shape explicitly, the
    same way measured_gbps validates rates before min()."""
    return type(x) in (int, float) and 0 < x <= sys.float_info.max


def parse_ibv_port(devinfo_out):
    """ibv_devinfo text for one port -> {"active": bool, "path_mtu": bytes} or
    None when the port is not active. The mtu enum maps like ibv_mtu."""
    if not devinfo_out:
        return None
    active = "PORT_ACTIVE" in devinfo_out
    if not active:
        return None
    mtu = None
    m = re.search(r"active_mtu:\s*(\d+)", devinfo_out)
    if m:
        n = int(m.group(1))
        # verbs builds differ: some print the byte count, some the ibv_mtu enum.
        mtu = _IB_MTU_BYTES.get(n, n if n in (256, 512, 1024, 2048, 4096) else None)
    return {"active": True, "path_mtu": mtu}


# A number the tool could print: digits with at most one decimal point, and
# not the head of a longer dotted run - "1.2.3" must match nothing rather
# than raise in float() or parse a wrong "1.2".
_NUM = r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)(?![0-9.])"


def parse_mlx_lat_out(lat_out):
    """mlx_lat output -> {"latency_us", "gbps", "ops_s"} from its latency and
    goodput lines. The two numbers are matched independently: the tool's own
    print order is "ops/s" first with no comma, prose writes it the other
    way - neither order nor separator is assumed. A field whose number is
    not in that shape stays None: these facts are optional, a malformed
    line is no reason to refuse the whole measurement. The strict _NUM
    shape still admits an absurdly long digit run that float() overflows
    to inf, so each value passes the same finite gate."""
    def _number(text):
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    out = {"latency_us": None, "gbps": None, "ops_s": None}
    m = re.search(r"typical\s+" + _NUM, lat_out or "")
    if m:
        out["latency_us"] = _number(m.group(1))
    m = re.search(_NUM + r"\s*Gbit/s", lat_out or "")
    if m:
        out["gbps"] = _number(m.group(1))
    m = re.search(r"ops/s\s+" + _NUM + "|" + _NUM + r"\s*ops/s", lat_out or "")
    if m:
        value = _number(m.group(1) or m.group(2))
        out["ops_s"] = int(value) if value is not None else None
    return out


def roce_route_facts(devinfo_out, lat_out):
    """Live RoCE probe outputs -> route facts, or {} when the port is down
    (an inactive port proves nothing about the path)."""
    port = parse_ibv_port(devinfo_out)
    if not port:
        return {}
    facts = {"roce": True}
    facts.update(parse_mlx_lat_out(lat_out))
    facts["path_mtu"] = port["path_mtu"]
    return facts


def link_label(route):
    """One plain-words label for the link: class plus a measured-speed word.
    'Fastest' always requires a measurement, never an interface-name guess.
    A RoCE path whose measured latency is sub-50 us earns 'fastest': per-token
    pipeline hops are latency-bound, and 6.96 us beats TCP's ~350 us RTT."""
    if route.get("errors"):
        return "slow or broken — check the cable"
    cls = route.get("link_class") or link_class(route)
    if cls == "wifi":
        return "Wi-Fi — slower"
    if route.get("rdma_capable") and 0 < (route.get("latency_us") or 0) <= 50:
        return "network — fastest"
    if measured_gbps(route) <= 0:
        return cls
    return "cable — fastest" if cls == "cable" else "network — fast"


def _agent_addr(nodes, name):
    node = nodes[name]
    return node["ip"], node.get("port", DEFAULT_HTTP_PORT)


def check_live(route, nodes):
    """RTT from a's agent to b over this route. False (and an "unreachable" error) when
    no TCP connect succeeds; the agent gives up after one connect timeout."""
    a_ip, a_port = _agent_addr(nodes, route["a_node"])
    b_port = _agent_addr(nodes, route["b_node"])[1]
    rtt = post(a_ip, a_port, "/v1/rtt",
               {"ip": route["b_ip"], "port": b_port, "bind_ip": route["a_ip"]}, timeout=15)
    route["rtt_tcp_ms"] = rtt.get("tcp_ms")
    route["rtt_udp_ms"] = rtt.get("udp_ms")
    if route["rtt_tcp_ms"] is None:
        route.setdefault("errors", []).append("unreachable")
        return False
    return True


def _run_tool(cmd, timeout=30):
    """Run a local command; empty stdout on any failure - verbs numbers are
    optional facts, so an absent or failing binary is "" not an error."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _local_roce_probe(route):
    """Default RoCE probe: local verbs tools. ibv_devinfo lists the ports;
    mlx_lat times a small ping/put loop on this host. Live peer orchestration
    (Spark passive, Studio active) lands with the agent endpoint; absent or
    failing binaries return empty strings and the route keeps None."""
    return (_run_tool(["ibv_devinfo"]),
            _run_tool(["mlx_lat", "-n", "500", "-s", "64"]))


def _measure_roce(route, roce_probe):
    """Fill latency_us/path_mtu on an rdma_capable route from the probe's
    outputs; anything the probe raises degrades to None (w7Z's graceful
    fallback), so a tool-less host measures TCP exactly as before."""
    try:
        devinfo, lat = roce_probe(route)
    except Exception:  # noqa: BLE001 - optional facts, never a failure
        devinfo, lat = "", ""
    facts = roce_route_facts(devinfo, lat)
    route["latency_us"] = facts.get("latency_us")
    route["path_mtu"] = facts.get("path_mtu")


def measure_route(route, nodes, seconds=3.0, use_iperf=True, roce_probe=None):
    """Liveness, then bandwidth both ways if the route is up, then RoCE
    numbers for rdma_capable routes. Control plane runs from this CLI host."""
    if check_live(route, nodes):
        measure_bandwidth(route, nodes, seconds, use_iperf)
    if route.get("rdma_capable"):
        _measure_roce(route, roce_probe or _local_roce_probe)
    return route


VERIFY_BYTES = 256  # one framed chunk: the ack wait is a real RDMA round trip


def _kv_request(ip, port, name, data=None, method=None, timeout=30):
    """Raw-body POST or DELETE on an agent's /v1/kv (the JSON post() cannot
    carry an octet-stream body)."""
    path = "/v1/kv?name=" + urllib.parse.quote(name)
    req = urllib.request.Request(
        _client.agent_url(ip, port, path), data=data,
        headers=_client._headers({"Content-Type": "application/octet-stream"}),
        method=method)
    with _client.urlopen(req, timeout) as r:
        return json.loads(r.read())


def _roce_exchange(s_ip, s_port, r_ip, r_port, name, sender_ip, local_ip):
    """One verified RDMA transfer sender -> receiver through the agents:
    receiver arms a link (/v1/roce-listen), sender arms + sends the probe
    file (/v1/roce-arm + /v1/roce-go), receiver hashes what arrived. Any
    step that fails raises; the caller decides what that means for the route.

    Two times come back from the sender. ``write_us`` is one RDMA WRITE from
    its post to its completion: the link, with no software of the receiving
    host in it. ``hop_us`` is the sender's wait for the receiving agent to
    consume the chunk and ack it. That agent is started 0.3 s ahead and its
    receive loop sleeps 1 ms between polls by then, so ``hop_us`` is mostly
    that sleep and the agent's scheduling. The ``latency_us`` returned here
    is the first when the sending agent reports it, and the second from an
    agent that predates it; ``ack_us`` is the second, when there is one."""
    listen = post(r_ip, r_port, "/v1/roce-listen",
                  {"local_ip": local_ip, "path_mtu": 1024}, timeout=30)
    arm = post(s_ip, s_port, "/v1/roce-arm",
               {"name": name, "sender_ip": sender_ip,
                **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                          "vaddr", "buf_len", "path_mtu")}},
               timeout=30)
    recv_result = {}

    def recv():
        try:
            recv_result.update(post(
                r_ip, r_port, "/v1/roce-recv",
                {"token": listen["token"], "peer": arm, "name": name,
                 "seconds": 30}, timeout=45))
        except Exception as e:  # noqa: BLE001 - surfaced to the caller below
            recv_result["error"] = e

    th = threading.Thread(target=recv, daemon=True)
    th.start()
    time.sleep(0.3)  # the receiver's QP must reach RTS before the write lands
    go = post(s_ip, s_port, "/v1/roce-go",
              {"name": name, "seconds": 30,
               **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                         "vaddr", "buf_len", "path_mtu")}},
              timeout=45)
    th.join(50)
    if "sha256" not in recv_result:
        raise RuntimeError("receiver did not finish the verify transfer: %s"
                           % (recv_result.get("error") or "no response"))
    write_us = go.get("write_us")
    return {"bytes": go["bytes"], "ack_us": go.get("hop_us"),
            "latency_us": go.get("hop_us") if write_us is None else write_us,
            "sha256": recv_result["sha256"],
            "path_mtu": listen.get("path_mtu")}


def verify_roce(route, nodes):
    """Confirm an rdma_capable route with a real cross-host verbs exchange
    between the pair, in both directions. Advertised capability is not
    proof - Maya #1852 (a board reported P2P while the link was dead and
    trust-only gating wedged the run) - so latency_us/path_mtu are filled
    only from a measured transfer. Anything short of two verified hops
    leaves them None, and prefer_roce keeps the pair on TCP."""
    if not route.get("rdma_capable"):
        return
    a_ip, a_port = _agent_addr(nodes, route["a_node"])
    b_ip, b_port = _agent_addr(nodes, route["b_node"])
    name = ".verify-" + secrets.token_hex(8)
    payload = bytes((i * 37 + 19) & 0xFF for i in range(VERIFY_BYTES))
    want = hashlib.sha256(payload).hexdigest()
    try:
        _kv_request(a_ip, a_port, name, data=payload)
        ab = _roce_exchange(a_ip, a_port, b_ip, b_port, name,
                            route["a_ip"], route["b_ip"])
        _kv_request(b_ip, b_port, name, data=payload)
        ba = _roce_exchange(b_ip, b_port, a_ip, a_port, name,
                            route["b_ip"], route["a_ip"])
        if ab["bytes"] != VERIFY_BYTES or ba["bytes"] != VERIFY_BYTES:
            raise RuntimeError("verify transfer moved a wrong byte count")
        if ab["sha256"] != want or ba["sha256"] != want:
            raise RuntimeError("verify transfer corrupted the payload")
        # a one-direction timing is not a bidirectional latency bound:
        # without both, prefer_roce must not select the route
        if not _finite_us(ab["latency_us"]) or not _finite_us(ba["latency_us"]):
            raise RuntimeError("verify hop reported no measured latency")
        route["latency_us"] = max(ab["latency_us"], ba["latency_us"])
        route["path_mtu"] = ab["path_mtu"] or ba["path_mtu"]
        route["roce_verify"] = "verified"
        # how long the receiving agents took to answer, for whoever reads the table: not a property of the link
        acks = [d["ack_us"] for d in (ab, ba) if _finite_us(d["ack_us"])]
        route["roce_ack_us"] = max(acks) if acks else None
    except Exception as e:  # noqa: BLE001 - an unverified path stays TCP
        route["latency_us"] = None
        route["path_mtu"] = None
        route["roce_ack_us"] = None
        route["roce_verify"] = "failed: %s" % e
    finally:
        for ip, port in ((a_ip, a_port), (b_ip, b_port)):
            try:
                _kv_request(ip, port, name, method="DELETE", timeout=10)
            except Exception:  # noqa: BLE001 - a stale probe file is harmless
                pass


def measure_bandwidth(route, nodes, seconds=3.0, use_iperf=True):
    a_ip, a_port = _agent_addr(nodes, route["a_node"])
    b_ip, b_port = _agent_addr(nodes, route["b_node"])
    a_facts = nodes[route["a_node"]].get("facts") or {}
    b_facts = nodes[route["b_node"]].get("facts") or {}
    mac_involved = "macOS" in (a_facts.get("os") or "") or "macOS" in (b_facts.get("os") or "")
    iperf = (use_iperf and not mac_involved
             and a_facts.get("tools", {}).get("iperf3")
             and b_facts.get("tools", {}).get("iperf3"))
    route["method"] = "iperf3" if iperf else "builtin-tcp"

    for fwd, sender, receiver in (("gbps_a2b", (a_ip, a_port), (b_ip, b_port)),
                                  ("gbps_b2a", (b_ip, b_port), (a_ip, a_port))):
        s_ip, s_port = sender
        r_ip, r_port = receiver
        bind = route["a_ip"] if fwd == "gbps_a2b" else route["b_ip"]
        dst = route["b_ip"] if fwd == "gbps_a2b" else route["a_ip"]
        if iperf:
            th = threading.Thread(target=_iperf_round, args=(
                s_ip, s_port, r_ip, r_port, bind, dst, seconds, route, fwd))
        else:
            th = threading.Thread(target=_builtin_round, args=(
                s_ip, s_port, r_ip, r_port, bind, dst, seconds, route, fwd))
        th.start()
        time.sleep(0.3)  # let the receiver side start listening first
        th.join()
    return route


def _iperf_round(s_ip, s_port, r_ip, r_port, bind, dst, seconds, route, fwd):
    errs = []
    server_result = {}

    def server():
        try:
            server_result["r"] = post(r_ip, r_port, "/v1/iperf-server",
                                      {"bind_ip": dst, "seconds": seconds},
                                      timeout=seconds + 45)
        except Exception as e:  # noqa: BLE001
            errs.append("server: %s" % e)

    th = threading.Thread(target=server)
    th.start()
    time.sleep(0.5)
    try:
        res = post(s_ip, s_port, "/v1/iperf-client",
                   {"ip": dst, "bind_ip": bind, "seconds": seconds},
                   timeout=seconds + 45)
    except Exception as e:  # noqa: BLE001
        errs.append("client: %s" % e)
        res = None
    th.join()
    rates = (res.get("gbps_sent"), res.get("gbps_received")) if res else ()
    if res and res.get("ok") and all(_finite_us(r) for r in rates):
        route[fwd] = round(min(rates), 3)
    elif res is not None and res.get("ok"):
        # an ok reply whose rates are NaN or junk is no measurement: None
        # like the no-data case, with the reply kept for whoever reads errors
        route[fwd] = None
        errs.append("iperf: rates %r are not finite measurements" % (rates,))
    else:
        route[fwd] = None
        if errs:
            route.setdefault("errors", []).extend(errs)


def _builtin_round(s_ip, s_port, r_ip, r_port, bind, dst, seconds, route, fwd):
    errs = []
    sink = {}

    def sink_serve():
        try:
            sink["r"] = post(r_ip, r_port, "/v1/sink-serve",
                             {"seconds": seconds}, timeout=seconds + 45)
        except Exception as e:  # noqa: BLE001
            errs.append("sink: %s" % e)

    th = threading.Thread(target=sink_serve)
    th.start()
    time.sleep(0.5)
    sent = 0
    try:
        res = post(s_ip, s_port, "/v1/blast",
                   {"ip": dst, "bind_ip": bind, "seconds": seconds},
                   timeout=seconds + 45)
        sent = res.get("sent_bytes", 0)
    except Exception as e:  # noqa: BLE001
        errs.append("blast: %s" % e)
    th.join()
    recv = sink.get("r", {}).get("received_bytes", 0)
    elapsed = max(sink.get("r", {}).get("elapsed_s", seconds), 0.001)
    route[fwd] = round(min(sent, recv) * 8 / 1e9 / elapsed, 3) if min(sent, recv) > 0 else None
    if errs:
        route.setdefault("errors", []).extend(errs)


def measured_gbps(route):
    """Bottleneck Gb/s, or 0.0 unless both directions have positive finite measurements."""
    a2b, b2a = route.get("gbps_a2b"), route.get("gbps_b2a")
    # Validate each direction before min(): min(finite, NaN) returns the
    # finite operand, which would otherwise turn a bad reverse rate into a
    # usable edge. Compare without converting arbitrarily large JSON ints.
    if not all(type(rate) in (int, float) and 0 < rate <= sys.float_info.max for rate in (a2b, b2a)):
        return 0.0
    return min(a2b, b2a)


def rank_routes(routes):
    """Eligible routes first, then bottleneck Gb/s desc, then RTT asc."""
    def key(r):
        rtt = r.get("rtt_tcp_ms")
        return (
            1 if r.get("eligible_for_decode") else 0,
            measured_gbps(r),
            -(rtt if rtt is not None else 1e9),
        )
    return sorted((r for r in routes if measured_gbps(r) > 0 and usable(r)), key=key, reverse=True)


def pin_pair(routes):
    ranked = rank_routes(routes)
    return ranked[0] if ranked else None


def current_pin(pair, *, allow_pin_only=False):
    """Require a measured two-way route from a successful probe of the pair.

    Placement can explicitly opt into legacy tables that carry only the pin.
    """
    if pair.get("error"):
        return None
    stored, routes = pair.get("pinned"), pair.get("routes", [])
    if not routes and not allow_pin_only:
        return None
    if stored and routes:
        # The persisted pin is a copy; the route row has the current
        # measurements and cable classification.
        ips = (stored.get("a_ip"), stored.get("b_ip"))
        stored = next((r for r in routes if (r.get("a_ip"), r.get("b_ip")) == ips), None) if all(ips) else None
    if stored and usable(stored) and measured_gbps(stored) > 0:
        return stored
    return pin_pair(routes)


def mcdma_pair(fa, fb):
    """Whether MCDMA could carry this pair: only when both ends report it available. "soft_transport"
    is true when either end runs a software provider (rxe, siw).
    Recorded in links.json; route choice is unchanged (TCP) until MCDMA is measured."""
    for side, f in (("a", fa), ("b", fb)):
        m = (f or {}).get("transports", {}).get("mcdma")
        if m is None:
            return {"eligible": False, "reason": "%s: agent does not report transports" % side}
        if not m.get("available"):
            return {"eligible": False, "reason": "%s: %s" % (side, m.get("reason"))}
    out = {"eligible": True, "reason": "both ends report MCDMA"}
    if any(((f or {}).get("transports", {}).get("mcdma") or {}).get("soft_transport") for f in (fa, fb)):
        out["soft_transport"] = True
    return out


def pair_transports(fa, fb):
    """Per-pair transport eligibility recorded in links.json. Route choice is unchanged (TCP):
    these say what could carry the pair, not what does. tb_xdma eligibility uses usable devices
    and matching parameters, and excludes known cables whose usable devices lead elsewhere.
    "cabled" adds whether the two are cabled to each other (True, False, or None when an end
    reports no bus), and which device on each end sysfs places at the other."""
    from . import tbxdma_transport
    tb = tbxdma_transport.pair_eligible(fa, fb)
    cable = tbxdma_transport.pair_cable(fa, fb)
    tb.update(cabled=cable["cabled"], cable=cable["reason"])
    tb.update({k: cable[k] for k in ("a_device", "b_device") if cable[k]})
    return {"mcdma": mcdma_pair(fa, fb), "tb_xdma": tb}


def probe_all(nodes, seconds=3.0, names=None):
    """Probe every node pair; returns the links dict. Liveness for every route of every
    pair runs in parallel; bandwidth then runs one route at a time (parallel tests would
    share NICs and skew each other), on live decode-eligible routes only, or on the live
    routes of a pair that has no eligible one; never on a route that is no link of its own
    between the two (``usable``)."""
    from concurrent.futures import ThreadPoolExecutor
    keys = sorted(names or nodes.keys())
    pairs, todo = [], []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            fa, fb = nodes[a].get("facts"), nodes[b].get("facts")
            if not fa or not fb:
                pairs.append({"a": a, "b": b, "error": "missing agent facts", "routes": [],
                              "pinned": None})
                continue
            routes = candidate_routes(fa, fb)
            pairs.append({"a": a, "b": b, "routes": routes, "pinned": None, **pair_transports(fa, fb)})
            todo += routes

    def live(r):
        try:
            return check_live(r, nodes)
        except Exception as e:  # noqa: BLE001 - record and keep probing
            r.setdefault("errors", []).append(str(e))
            return False

    with ThreadPoolExecutor(max_workers=max(1, min(64, len(todo)))) as ex:
        up = {id(r) for r, ok in zip(todo, ex.map(live, todo)) if ok}
    for pair in pairs:
        alive = [r for r in pair["routes"] if id(r) in up]
        for r in [r for r in alive if r["eligible_for_decode"]] or [r for r in alive if usable(r)]:
            try:
                measure_bandwidth(r, nodes, seconds)
            except Exception as e:  # noqa: BLE001 - record and keep probing
                r.setdefault("errors", []).append(str(e))
        for r in alive:
            if r.get("rdma_capable"):
                verify_roce(r, nodes)
        if not pair.get("error"):
            pair["pinned"] = pin_pair(pair["routes"])
    return {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds_per_test": seconds, "pairs": pairs}


def links_path(out=None):
    return out or os.path.join(STATE_DIR, "links.json")


def save_links(links, out=None):
    """Write the links table, whole or not at all: to a file beside it, then
    renamed over it. The table is read while a probe runs (the hub's page
    asks for it every second, and plan, serve and check-links each read it
    once), and a probe is run again just when links are failing. Written in
    place, the file was empty from the moment it was opened until the dump
    finished, and stayed cut short if the dump did not finish: ``load_links``
    reads either as no table at all. A table that is a symlink is written
    where it points, and one that exists keeps its permissions."""
    path = links_path(out)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    target = os.path.realpath(path)
    part = os.path.join(os.path.dirname(target), ".%s.%d.part" % (os.path.basename(target), os.getpid()))
    try:
        with open(part, "w") as f:  # made as the table itself would be: the reader may be another user's
            json.dump(links, f, indent=2)
        if os.path.exists(target):
            shutil.copymode(target, part)
        os.replace(part, target)
    except BaseException:
        try:
            os.unlink(part)
        except OSError:
            pass
        raise
    return path


def load_links(out=None):
    try:
        with open(links_path(out)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
