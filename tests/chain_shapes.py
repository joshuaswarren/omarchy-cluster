"""Three machines on two Thunderbolt cables in a row, shaped as three lab machines reported themselves.

Read on 2026-12-23 from an M5 Max, an M2 Max and an M1 Max running Linux, with ``cat`` and ``ls`` of sysfs and
``/proc/net`` and nothing else: no command of this repo ran on them and nothing was sent over a cable. The
structure below is as read. Host names, addresses and router ids (but for one machine's, see below) are made
up.

- ``big`` - ``mid`` - ``lap``: a chain. No cable joins ``big`` and ``lap``.
- ``mid`` has three Thunderbolt domains and two thunderbolt-net interfaces: ``thunderbolt0`` sits on bus device
  ``1-1`` (``lap``) and ``thunderbolt1`` on ``2-1`` (``big``). NetworkManager gave both a 169.254/16 address,
  so ``mid`` has two routes for that network, metric 101 on ``thunderbolt0`` and 102 on ``thunderbolt1``.
- ``big``'s own router ids are all zero but for one byte. They are kept as read: ids like these are the case.
- Every bus entry says 2 lanes each way at 20.0 Gb/s, and every interface 40000 Mb/s.
- tb_xdma was loaded on none of them.

What the kernel does with that addressing was then run on Linux 7.0.14 in three network namespaces joined by
veth pairs, with these addresses and the metrics as read (TCP, one connection each; the script and its output
are in ``receipts/2026-12-23-two-cables-one-network``):

- ``mid`` to ``big``: no connection, plain or with the source address bound. ``mid`` asks for ``big`` on the
  cable to ``lap``.
- ``big`` to ``mid``: no connection. The request arrives; the reply leaves on the cable to ``lap``.
- ``mid`` and ``lap``: connect both ways. From ``mid`` with the source bound to its ``big``-facing address the
  connection also works, over the cable to ``lap``, with the kernel's default ``arp_ignore`` of 0. With 1 on
  ``mid``, as was later read on the middle machine, it does not. ``measured()`` models the default: the case
  in which such an address pair answers is the one the code has to refuse to pin.
- With a network of its own on the ``big`` cable (a /30), everything connects both ways.

``measured()`` fills a route table with what a probe finds under that behaviour. The Gb/s figures are of the
size one of these cables measured by hand that day over TCP (8.77 and 8.90) and the wired LAN (2.30); they are
not measurements of this chain.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import probe

BIG_IDS = ["00000000-0000-0000-ffff-ffffffffffff", "01000000-0000-0000-ffff-ffffffffffff"]  # as read
MID_IDS = ["21aaaaaa-0000-4000-ffff-ffffffffffff", "20aaaaaa-0000-4000-ffff-ffffffffffff",
           "22aaaaaa-0000-4000-ffff-ffffffffffff"]
LAP_IDS = ["10bbbbbb-0000-4000-ffff-ffffffffffff", "11bbbbbb-0000-4000-ffff-ffffffffffff"]
LL = {"big": "169.254.2.5", "mid-lap": "169.254.200.1", "mid-big": "169.254.25.1", "lap": "169.254.30.1"}
LAN = {"big": "10.20.10.109", "mid": "10.20.10.218", "lap": "10.20.10.244"}
OWN = {"big": "10.78.0.2", "mid-big": "10.78.0.1"}  # the big cable on a network of its own
FAST, SLOW, LAN_GBPS = 8.90, 8.77, 2.30


def _iface(name, ip, prefix, mbps=None, **flags):
    return dict({"name": name, "ips": [{"ip": ip, "prefix": prefix}], "speed_mbps": mbps, "wireless": False,
                 "thunderbolt": False, "rdma": False}, **flags)


def _cable(name, ip, prefix=16, tb_peer=None):
    ifc = _iface(name, ip, prefix, 40000, thunderbolt=True)
    if tb_peer:
        ifc["tb_peer"] = tb_peer
    return ifc


def _peer(name, unique_id):
    return {"name": name, "unique_id": unique_id, "rx_lanes": "2", "tx_lanes": "2", "rx_speed": "20.0 Gb/s",
            "tx_speed": "20.0 Gb/s"}


def _machine(name, kernel, interfaces, own_ids, peers):
    return {"name": name, "os": "Linux", "kernel": kernel, "boot_id": "boot-%s" % name, "interfaces": interfaces,
            "thunderbolt": {"local_uuids": list(own_ids), "device_peers": {}, "peers": peers},
            "transports": {"mcdma": {"available": False, "devices": [], "reason": "no /sys/class/infiniband devices"},
                           "tb_xdma": {"available": False, "devices": [], "reason": "tb_xdma module not loaded"}}}


def chain(faces=True, own_network=False):
    """(big, mid, lap). With ``faces`` each Thunderbolt interface says which bus device it sits on, as an agent
    with this change reports it; without, the facts of an agent from before. With ``own_network`` the big cable
    has 10.78.0.0/30 and no link-local address."""
    def port(name):
        return name if faces else None
    big_ip, mid_big = (OWN["big"], OWN["mid-big"]) if own_network else (LL["big"], LL["mid-big"])
    prefix = 30 if own_network else 16
    big = _machine("big", "7.3.0-k114c", [
        _iface("enP1p7s0", LAN["big"], 24, 2500), _iface("wlan0", "10.20.2.109", 23, wireless=True),
        _iface("tailscale0", "100.64.0.109", 32), _cable("thunderbolt0", big_ip, prefix, port("1-1"))],
        BIG_IDS, [_peer("1-1", MID_IDS[2])])
    mid = _machine("mid", "7.3.0-lab", [
        _iface("tailscale0", "100.64.0.218", 32), _iface("wlan0", "10.20.2.218", 23, wireless=True),
        _iface("enu1u1", LAN["mid"], 24, 2500), _iface("docker0", "172.17.0.1", 16),
        _cable("thunderbolt0", LL["mid-lap"], 16, port("1-1")), _cable("thunderbolt1", mid_big, prefix, port("2-1"))],
        MID_IDS, [_peer("1-1", LAP_IDS[0]), _peer("2-1", BIG_IDS[1])])
    lap = _machine("lap", "7.3.0-egpu", [
        _iface("wlan0", "10.20.2.244", 23, wireless=True), _iface("tailscale0", "100.64.0.244", 32),
        _iface("enu1", LAN["lap"], 24, 2500), _cable("thunderbolt0", LL["lap"], 16, port("0-1"))],
        LAP_IDS, [_peer("0-1", MID_IDS[1])])
    return big, mid, lap


def _wired(facts, name):
    return next(i["ips"][0]["ip"] for i in facts["interfaces"] if i["name"] == name)


def carries(fa, fb, route, own_network=False):
    """Whether TCP connects both ways on this address pair, by the namespace run in the module docstring."""
    ips = {route["a_ip"], route["b_ip"]}
    lan = {LAN[fa["name"]], LAN[fb["name"]]}
    if ips == lan:
        return LAN_GBPS
    pair = {fa["name"], fb["name"]}
    if pair == {"mid", "lap"}:
        # the cable itself, and mid's other Thunderbolt address reached over this same cable
        if LL["lap"] in ips and ips & {LL["mid-lap"], LL["mid-big"]}:
            return FAST
    if pair == {"mid", "big"} and own_network and ips == {OWN["big"], OWN["mid-big"]}:
        return FAST
    return None


def measured(fa, fb, own_network=False):
    """The pair's entry of links.json after a probe."""
    routes = probe.candidate_routes(fa, fb)
    for r in routes:
        gbps = carries(fa, fb, r, own_network)
        if gbps:
            r.update(rtt_tcp_ms=0.232, rtt_udp_ms=0.232, gbps_a2b=gbps, gbps_b2a=SLOW if gbps == FAST else gbps)
    return dict({"a": fa["name"], "b": fb["name"], "routes": routes, "pinned": probe.pin_pair(routes)},
                **probe.pair_transports(fa, fb))


def links(big, mid, lap, own_network=False):
    return {"generated": "by hand", "pairs": [measured(big, lap, own_network), measured(big, mid, own_network),
                                              measured(lap, mid, own_network)]}
