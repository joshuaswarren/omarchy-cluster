"""The cable matching and check-links on facts shaped as two lab machines report them.

The pretend cluster in ``hetero.py`` is tidy: one router id a node, a cable network of its own. Two Apple Silicon
laptops running Linux, joined by one Thunderbolt cable, were read with this repo's own ``facts`` code on
2026-12-23, and what they report is less tidy. The structure below is as read; host names, addresses and router
ids are made up:

- each has two Thunderbolt domains, so two router ids of its own, and its peer's bus entry carries the *second*
  of the other's two;
- both ends call the other "1-1";
- thunderbolt-net gave each end a 169.254/16 address and reports 40000 Mb/s, though the bus says 2 x 20 Gb/s
  and TCP over it measured under 10;
- beside the cable each has wired Ethernet, Wi-Fi and a VPN address, and one a docker bridge;
- tb_xdma was loaded on neither.

The figures put on the routes are of the size measured that day by hand (iperf3 and ping, MTU 1500): the cable's
network 8.77 and 8.90 Gb/s, the wired LAN 2.30. One machine's firewall dropped inbound TCP on the cable's
interface to every port but the agent's, so a probe there finds the route alive and then cannot fill it one way.
No probe was run on the two machines for this: the route tables here are built from ``candidate_routes``.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import link_discovery as ld
from omarchy_cluster import probe
from omarchy_cluster import tbxdma_transport as tbx

A_IDS = ["a1a1a1a1-0000-4000-8000-0000000000a1", "a0a0a0a0-0000-4000-8000-0000000000a0"]
B_IDS = ["b1b1b1b1-0000-4000-8000-0000000000b1", "b0b0b0b0-0000-4000-8000-0000000000b0"]
ELSEWHERE = "c0c0c0c0-0000-4000-8000-0000000000c0"
CABLE = {"lap16": "169.254.30.1", "lap14": "169.254.201.2"}
LAN = {"lap16": "10.20.10.16", "lap14": "10.20.10.14"}
PARAMS = {"hopid": 10, "e2e": False, "rx_cached": True}


def _iface(name, ip, prefix, mbps=None, **flags):
    return dict({"name": name, "ips": [{"ip": ip, "prefix": prefix}], "speed_mbps": mbps, "wireless": False,
                 "thunderbolt": False, "rdma": False}, **flags)


def laptop(name, kernel, vpn, wifi, own_ids, peer_id, docker=False):
    interfaces = [_iface("tailscale0", vpn, 32), _iface("wlan0", wifi, 23, wireless=True),
                  _iface("enu1", LAN[name], 24, 2500)]
    if docker:
        interfaces.append(_iface("docker0", "172.17.0.1", 16))
    interfaces.append(_iface("thunderbolt0", CABLE[name], 16, 40000, thunderbolt=True))
    return {"name": name, "os": "Linux", "kernel": kernel, "boot_id": "boot-%s" % name, "interfaces": interfaces,
            "thunderbolt": {"local_uuids": list(own_ids), "device_peers": {},
                            "peers": [{"name": "1-1", "unique_id": peer_id, "rx_lanes": "2", "tx_lanes": "2",
                                       "rx_speed": "20.0 Gb/s", "tx_speed": "20.0 Gb/s"}]},
            "transports": {"mcdma": {"available": False, "devices": [], "reason": "no /sys/class/infiniband devices"},
                           "tb_xdma": {"available": False, "devices": [], "reason": "tb_xdma module not loaded"}}}


def two_laptops():
    return (laptop("lap14", "7.3.0-lab", "100.64.0.14", "10.20.3.14", B_IDS, A_IDS[1], docker=True),
            laptop("lap16", "7.3.0-egpu", "100.64.0.16", "10.20.3.16", A_IDS, B_IDS[1]))


def is_cable(route):
    return (route["a_iface"], route["b_iface"]) == ("thunderbolt0", "thunderbolt0")


def is_lan(route):
    return (route["a_iface"], route["b_iface"]) == ("enu1", "enu1")


def table(fa, fb, firewall=False):
    """links.json for the pair. With `firewall`, lap14 (a) drops what lap16 (b) sends it on the cable's network."""
    routes = probe.candidate_routes(fa, fb)
    for r in routes:
        if is_cable(r):
            r.update(rtt_tcp_ms=0.232, rtt_udp_ms=0.232, gbps_a2b=8.90, gbps_b2a=None if firewall else 8.77)
            if firewall:
                r["errors"] = ["client: timed out"]
        elif is_lan(r):
            r.update(rtt_tcp_ms=0.263, rtt_udp_ms=0.263, gbps_a2b=2.30, gbps_b2a=2.30)
    pair = dict({"a": fa["name"], "b": fb["name"], "routes": routes, "pinned": probe.pin_pair(routes)},
                **probe.pair_transports(fa, fb))
    return {"generated": "by hand", "pairs": [pair]}


def report(fa, fb, links, baseline=None):
    return ld.check({fa["name"]: {"facts": fa}, fb["name"]: {"facts": fb}}, links, baseline=baseline)


def statuses(rep):
    return {c["check"]: c["status"] for c in rep["checks"]}


def details(rep, check):
    return [c["detail"] for c in rep["checks"] if c["check"] == check]


# -- which machines a cable joins --

def test_one_cable_is_found_between_machines_that_each_have_two_router_ids():
    fa, fb = two_laptops()
    cable = tbx.pair_cable(fa, fb)
    assert (cable["cabled"], cable["a_sees_b"], cable["b_sees_a"]) == (True, True, True)
    assert (cable["a_link"]["name"], cable["b_link"]["name"]) == ("1-1", "1-1")  # the same name on both ends
    assert (cable["a_device"], cable["b_device"]) == (None, None)  # no module, so no device to place
    assert tbx.pair_eligible(fa, fb) == {"eligible": False, "reason": "a: tb_xdma module not loaded"}


def test_either_of_a_machines_ids_names_it():
    fa, fb = two_laptops()
    fa["thunderbolt"]["peers"][0]["unique_id"] = A_IDS[0]
    fb["thunderbolt"]["peers"][0]["unique_id"] = B_IDS[0]
    assert tbx.pair_cable(fa, fb)["cabled"] is True


def test_a_cable_only_one_end_has_found_still_counts_and_the_reason_says_which_end_has_not():
    fa, fb = two_laptops()
    fa["thunderbolt"]["peers"][0]["unique_id"] = ELSEWHERE  # lap14's bus shows some other machine, not lap16
    cable = tbx.pair_cable(fa, fb)
    assert (cable["cabled"], cable["a_sees_b"], cable["b_sees_a"]) == (True, False, True)
    assert cable["reason"] == "only b's sysfs names the other end: a has not found it on its bus"
    fb["thunderbolt"]["peers"] = []  # and now lap16 has nothing plugged in either
    cable = tbx.pair_cable(fa, fb)
    assert (cable["cabled"], cable["reason"]) == (False, "neither end's sysfs names the other")


def test_with_the_module_loaded_each_device_is_placed_at_the_peer_through_the_second_id():
    fa, fb = two_laptops()
    for facts, peer_id in ((fa, A_IDS[1]), (fb, B_IDS[1])):
        facts["transports"]["tb_xdma"] = {"available": True, "devices": ["/dev/tb_xdma0"], "params": dict(PARAMS),
                                          "reason": "module loaded, 1 link(s)"}
        facts["thunderbolt"]["device_peers"] = {"/dev/tb_xdma0": peer_id}
    cable = tbx.pair_cable(fa, fb)
    assert (cable["cabled"], cable["a_device"], cable["b_device"]) == (True, "/dev/tb_xdma0", "/dev/tb_xdma0")
    links = table(fa, fb)
    assert links["pairs"][0]["tb_xdma"]["eligible"] is True
    rep = report(fa, fb, links)
    assert statuses(rep)["boltlink"] == "ok" and ld.carriers(links["pairs"][0])["bulk"] == "tb_xdma"


# -- the routes --

def test_of_twenty_address_pairs_only_the_cables_own_is_a_thunderbolt_route():
    fa, fb = two_laptops()
    routes = probe.candidate_routes(fa, fb)
    assert len(routes) == 20  # five addresses on one machine, four on the other
    cable = [r for r in routes if r["thunderbolt"]]
    assert len(cable) == 1 and is_cable(cable[0]) and cable[0]["link_class"] == "cable"
    assert {(r["a_ip"], r["b_ip"]) for r in cable} == {(CABLE["lap14"], CABLE["lap16"])}
    # a route from the cable's address to the other machine's Ethernet is not the cable, whatever path it takes
    mixed = [r for r in routes if "thunderbolt0" in (r["a_iface"], r["b_iface"]) and not is_cable(r)]
    assert len(mixed) == 7 and not any(r["thunderbolt"] for r in mixed)


# -- check-links --

def test_the_cable_carrying_tcp_both_ways_is_reported_as_found_and_the_idle_module_as_a_warning():
    fa, fb = two_laptops()
    links = table(fa, fb)
    pinned = links["pairs"][0]["pinned"]
    assert is_cable(pinned) and probe.measured_gbps(pinned) == 8.77
    rep = report(fa, fb, links)
    assert statuses(rep) == {"route": "ok", "direct-link": "ok", "boltlink": "warn", "connected": "ok"}
    assert "tb_xdma module not loaded" in details(rep, "boltlink")[0]
    assert ld.carriers(links["pairs"][0]) == {"hop": "tcp", "bulk": "tcp"}
    assert ld.format_report(rep).splitlines()[-1] == "LINKS AS DISCOVERED"


def test_a_firewall_that_drops_one_direction_on_the_cables_network_fails_the_direct_link():
    """The agent's port answers on the cable's network, so the route is alive; the bandwidth test's own port is
    dropped one way. The pair is then pinned to the LAN, a quarter of the speed, and check-links says why."""
    fa, fb = two_laptops()
    links = table(fa, fb, firewall=True)
    pinned = links["pairs"][0]["pinned"]
    assert is_lan(pinned) and probe.measured_gbps(pinned) == 2.30
    rep = report(fa, fb, links)
    assert statuses(rep) == {"route": "ok", "direct-link": "fail", "boltlink": "warn", "connected": "ok"}
    said = details(rep, "direct-link")[0]
    assert "did not carry traffic both ways" in said and "client: timed out" in said and LAN["lap14"] in said
    assert ld.format_report(rep).splitlines()[-1].startswith("NOT AS DISCOVERED: direct-link")


def test_against_a_table_from_before_the_firewall_the_lost_direction_is_named():
    fa, fb = two_laptops()
    before = table(fa, fb)
    rep = report(fa, fb, table(fa, fb, firewall=True), baseline=copy.deepcopy(before))
    assert statuses(rep)["baseline"] == "fail"
    said = details(rep, "baseline")[0]
    assert "8.77 Gb/s in the baseline" in said and "carries nothing now" in said
    same = report(fa, fb, table(fa, fb), baseline=before)
    assert statuses(same).get("baseline") == "ok" and ld.format_report(same).splitlines()[-1] == "LINKS AS DISCOVERED"
