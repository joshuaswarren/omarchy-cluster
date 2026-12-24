"""Link discovery: which two nodes share a Thunderbolt cable, by the ids both
report; and the checks that hold the links the nodes report against the
measured route table, on the four-node cluster of tests/hetero.py with each
thing that can be wrong with a link put there in turn."""
import copy
import json

import pytest

from hetero import ID, LAN, ROCE, WIFI_M5, Cluster, Relay, _peer, detail, status
from omarchy_cluster import cli, facts, link_discovery as ld, probe
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_preflight import HERE, OTHER, THERE, tb_sysfs, xdma_class

BOLT, FAST, BRIDGE = ("m2max", "m5"), ("spark", "studio"), ("m5", "studio")


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def pair_of(links, names):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == set(names))


def blank(links, names, keep=None, answered=True):
    """The table as it would be had the pair's routes carried nothing (all but those ``keep`` picks), or, with
    ``answered`` false, had they not answered at all."""
    out = copy.deepcopy(links)
    pair = pair_of(out, names)
    for r in pair["routes"]:
        if not (keep and keep(r)):
            r.update(gbps_a2b=None, gbps_b2a=None)
            if not answered:
                r.update(rtt_tcp_ms=None, rtt_udp_ms=None, errors=["unreachable"])
    pair["pinned"] = probe.pin_pair(pair["routes"])
    return out


# ---- which two nodes share a cable ----

def test_a_node_reports_its_own_ids_the_hosts_on_its_bus_and_where_each_device_ends(tmp_path, monkeypatch):
    sys_tb = tb_sysfs(tmp_path, peers=[("0-2", OTHER), ("0-3", THERE)])
    cls = xdma_class(tmp_path, sys_tb, [("tb_xdma0", "0-3")])
    bus = tbx.bus_facts(sys_tb, cls, "/dev")
    assert bus["local_uuids"] == [HERE] and bus["device_peers"] == {"/dev/tb_xdma0": THERE}
    assert bus["peers"] == [{"name": n, "unique_id": u, "rx_speed": "20.0 Gb/s", "tx_speed": "20.0 Gb/s",
                             "rx_lanes": "2", "tx_lanes": "2"} for n, u in (("0-2", OTHER), ("0-3", THERE))]
    # a node that is not Linux, or has no Thunderbolt domain, has no such sysfs and reports nothing
    assert tbx.bus_facts(str(tmp_path / "absent"), str(tmp_path / "absent"), "/dev") == {
        "local_uuids": [], "peers": [], "device_peers": {}}
    monkeypatch.setattr(tbx, "bus_facts", lambda: bus)
    assert facts.thunderbolt_bus() == bus


def test_two_nodes_share_a_cable_when_each_ends_sysfs_names_the_other():
    def node(uid, peers=(), devices=None):
        return {"thunderbolt": {"local_uuids": [uid] if uid else [], "peers": [_peer("0-%d" % i, u) for i, u in
                                                                              enumerate(peers, 1)],
                                "device_peers": devices or {}}}
    a = node(HERE, [OTHER, THERE], {"/dev/tb_xdma0": OTHER, "/dev/tb_xdma1": THERE})
    b = node(THERE, [HERE], {"/dev/tb_xdma0": HERE})
    both = tbx.pair_cable(a, b)
    assert both["cabled"] is True and both["reason"] == "each end's sysfs names the other"
    assert (both["a_device"], both["b_device"]) == ("/dev/tb_xdma1", "/dev/tb_xdma0")  # a's second cable, not its first
    assert (both["a_link"]["name"], both["b_link"]["name"]) == ("0-2", "0-1")
    # each has a cable, to some other host
    apart = tbx.pair_cable(a, node(OTHER[:-1] + "9", [OTHER]))
    assert apart["cabled"] is False and apart["reason"] == "neither end's sysfs names the other"
    assert apart["a_device"] is None and apart["a_sees_b"] is False
    # one end has not found the other on its bus: still a cable, and the report says whose view it is
    half = tbx.pair_cable(a, node(THERE))
    assert half["cabled"] is True and (half["a_sees_b"], half["b_sees_a"]) == (True, False)
    assert half["reason"] == "only a's sysfs names the other end: b has not found it on its bus"
    # an end that reports no ids (macOS, no domain, an older agent) leaves it open, whatever the other end sees
    for silent in (node(None), {}, {"thunderbolt": "garbage"}, None):
        got = tbx.pair_cable(a, silent)
        assert got["cabled"] is None and got["reason"] == "b reports no Thunderbolt bus"
    assert tbx.pair_cable({}, {})["reason"] == "a and b report no Thunderbolt bus"
    # what a peer sends is taken for what it is only where it has the expected shape
    odd = {"thunderbolt": {"local_uuids": [THERE, 7, None], "peers": ["x", {"unique_id": HERE}], "device_peers": []}}
    assert tbx.pair_cable(a, odd)["cabled"] is True and tbx.pair_cable(a, odd)["b_device"] is None


def test_the_probe_records_which_pairs_share_a_cable_and_the_table_prints_it(cluster):
    # studio as a third Linux Mac with the module loaded: three nodes each hold a tb_xdma device, and only sysfs
    # says which two a given cable joins
    def third_mac(base):
        base["studio"]["thunderbolt"] = {"local_uuids": [ID["studio"]], "peers": [_peer("0-1", ID["m5"])],
                                         "device_peers": {"/dev/tb_xdma0": ID["m5"]}}
        base["studio"]["transports"]["tb_xdma"] = copy.deepcopy(base["m2max"]["transports"]["tb_xdma"])
        base["m5"]["transports"]["tb_xdma"]["devices"].append("/dev/tb_xdma1")
        base["m5"]["thunderbolt"]["device_peers"]["/dev/tb_xdma1"] = ID["studio"]
    cluster.edit(third_mac)
    nodes, links = cluster.probe()
    tb = {(p["a"], p["b"]): p["tb_xdma"] for p in links["pairs"]}
    assert all(tb[k]["eligible"] for k in (BOLT, BRIDGE, ("m2max", "studio")))
    assert (tb[BOLT]["cabled"], tb[BRIDGE]["cabled"], tb[("m2max", "studio")]["cabled"]) == (True, True, False)
    assert (tb[BRIDGE]["a_device"], tb[BRIDGE]["b_device"]) == ("/dev/tb_xdma1", "/dev/tb_xdma0")
    assert tb[FAST]["cabled"] is None and tb[FAST]["cable"] == "a reports no Thunderbolt bus"
    table = cli.links_table(links)
    assert "  tb_xdma: eligible (both ends have a tb_xdma link); cabled to each other (/dev/tb_xdma1, /dev/tb_xdma0)" \
        in table
    assert "  tb_xdma: eligible (both ends have a tb_xdma link); not cabled to each other" in table
    report = ld.check(nodes, links)
    assert status(report, "boltlink") == ["ok", "skip", "ok"] and report["ready"]
    assert detail(report, "boltlink", ("m2max", "studio")) == [
        "each has a tb_xdma link, to another host: neither end's sysfs names the other"]
    carried = {(p["a"], p["b"]): p["bulk"] for p in report["pairs"]}
    assert (carried[BOLT], carried[BRIDGE], carried[("m2max", "studio")]) == ("tb_xdma", "tb_xdma", "tcp")
    assert status(report, "thunderbolt-guest") == []  # every host on a bus is now a node that reports its id


# ---- the checks, on the cluster as built ----

def test_the_cluster_as_built_has_every_link_its_nodes_report(cluster):
    nodes, links = cluster.probe()
    report = ld.check(nodes, links)
    assert report["ready"] and ld.ready(report["checks"], strict=True)
    assert {c["status"] for c in report["checks"]} == {"ok"}
    assert report["schema"] == ld.SCHEMA and report["nodes"] == ["m2max", "m5", "spark", "studio"]
    assert [c["check"] for c in report["checks"] if c.get("pair") and set(c["pair"]) == set(FAST)] == [
        "route", "direct-link", "rdma"]
    assert detail(report, "rdma") == [
        "enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 is verified by a transfer each way: hop 6.96 us, path MTU 1024"]
    assert [c["check"] for c in report["checks"] if c.get("pair") and set(c["pair"]) == set(BOLT)] == [
        "route", "direct-link", "boltlink", "control-channel"]
    assert detail(report, "boltlink") == [
        "a Thunderbolt cable joins them and tb_xdma can use it (/dev/tb_xdma0 on m2max, /dev/tb_xdma0 on m5)"]
    assert detail(report, "control-channel") == [
        "a tb_xdma link's TCP channel can ride enp3s0u2 192.168.2.40 -> enp4s0u1 192.168.2.30, which a pulled "
        "cable leaves standing"]
    # the cable to studio: macOS reports no ids, so m5's bus shows a host nobody claims; the route over it says who
    assert status(report, "thunderbolt-guest", node="m5") == ["ok"]
    assert "studio reports no ids and has a Thunderbolt route here that carried traffic" in detail(
        report, "thunderbolt-guest")[0]
    assert status(report, "direct-link") == ["ok", "ok", "ok"]  # the cable, the bridge to studio, the 100GbE link
    assert detail(report, "ring")[0].endswith("weakest hop spark -> m2max at 2.50 Gb/s")
    assert {(p["a"], p["b"]): (p["hop"], p["bulk"], p["cabled"]) for p in report["pairs"]} == {
        BOLT: ("tcp", "tb_xdma", True), ("m2max", "spark"): ("tcp", "tcp", None),
        ("m2max", "studio"): ("tcp", "tcp", None), ("m5", "spark"): ("tcp", "tcp", None),
        BRIDGE: ("tcp", "tcp", None), FAST: ("rocev2", "tcp", None)}
    text = ld.format_report(report)
    assert text.splitlines()[0].startswith("link discovery: 4 node(s), links.json 20")
    assert "  spark <-> studio: hops ride rocev2, bulk rides tcp" in text
    assert "  m2max <-> m5: hops ride tcp, bulk rides tb_xdma, Thunderbolt cable" in text
    assert text.splitlines()[-1] == "LINKS AS DISCOVERED"
    json.dumps(report)  # the report is plain data


def test_a_host_on_the_bus_that_no_node_accounts_for_is_reported(cluster):
    cluster.edit(lambda base: base["m2max"]["thunderbolt"]["peers"].append(_peer("1-1", OTHER)))
    report = ld.check(*cluster.probe())
    assert status(report, "thunderbolt-guest", node="m2max") == ["warn"] and report["ready"]
    assert detail(report, "thunderbolt-guest", node="m2max") == [
        "the host at 1-1 of its Thunderbolt bus (id %s) is no node that reports that id: it has not joined or its "
        "agent is down" % OTHER]
    assert ld.strangers({n: d["facts"] for n, d in cluster.discover().items()})[0] == {
        "node": "m2max", "bus_name": "1-1", "unique_id": OTHER}


def test_a_mac_that_reports_no_ids_stands_in_for_one_unknown_host_on_a_bus_and_not_for_two(cluster):
    """m5 has two cables: to the Studio, which reports no ids, and to m2max. With m2max's agent down, both
    are hosts on m5's bus that no node's ids account for. The Studio's route explains one. It used to be taken
    for both, so check-links had nothing to say of a machine that was cabled, powered and not answering."""
    built = cluster.probe()[1]
    cluster.kill("m2max")
    nodes, links = cluster.probe()
    report = ld.check(nodes, links, built)
    assert status(report, "thunderbolt-guest", node="m5") == ["warn"]
    assert detail(report, "thunderbolt-guest", node="m5") == [
        "2 hosts on its Thunderbolt bus are no nodes that report their ids (0-1: id %s, 1-1: id %s); studio, which "
        "reports no ids and has a Thunderbolt route here that carried traffic, can be 1 of them: the other 1 has "
        "not joined or its agent is down" % (ID["m2max"], ID["studio"])]
    cluster.revive("m2max")
    assert status(ld.check(*cluster.probe()), "thunderbolt-guest") == ["ok"]


# ---- a fast link that is there and is not used ----

def test_an_rdma_path_that_fails_its_verify_transfer_is_named_and_the_pair_stays_on_tcp(cluster):
    cluster.segments["100g"].rdma_status = 12  # Ethernet carries traffic; every RDMA WRITE ends retry-exceeded
    nodes, links = cluster.probe()
    pinned = pair_of(links, FAST)["pinned"]
    assert pinned["a_ip"] == ROCE["spark"] and pinned["rdma_capable"] and pinned["latency_us"] is None
    assert pinned["roce_verify"].startswith("failed: ")
    report = ld.check(nodes, links)
    assert status(report, "rdma", FAST) == ["warn"] and status(report, "direct-link", FAST) == ["ok"]
    assert detail(report, "rdma")[0].startswith("enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 is not verified (failed: ")
    assert detail(report, "rdma")[0].endswith("): hops stay on TCP")
    assert report["ready"] and not ld.ready(report["checks"], strict=True)
    assert [p["hop"] for p in report["pairs"] if (p["a"], p["b"]) == FAST] == ["tcp"]
    assert ld.format_report(report, strict=True).splitlines()[-1] == "NOT AS DISCOVERED: rdma (spark <-> studio)"
    assert ld.format_report(report).splitlines()[-1] == "LINKS AS DISCOVERED"


def test_an_rdma_path_that_works_one_way_only_is_not_verified(cluster):
    seg = cluster.segments["100g"]
    seg.rdma_status, seg.rdma_from = 12, ROCE["studio"]  # spark's WRITEs land; studio's do not
    cluster.send_wait_s = 0.5  # spark's first file gets no ack from studio: its sender waits this long for one
    nodes, links = cluster.probe()
    assert pair_of(links, FAST)["pinned"]["roce_verify"].startswith("failed: ")
    assert status(ld.check(nodes, links), "rdma", FAST) == ["warn"]


def test_a_verified_rdma_path_slower_than_the_bound_is_not_preferred(cluster):
    cluster.segments["100g"].hop_us = 180.0
    report = ld.check(*cluster.probe())
    assert detail(report, "rdma") == ["enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 is verified but its hop took 180.0 us, "
                                      "over the 50 us bound: hops stay on TCP"]
    assert status(report, "rdma") == ["warn"] and [p["hop"] for p in report["pairs"]].count("rocev2") == 0


def test_a_fast_link_that_measures_slower_than_the_lan_is_not_pinned_and_the_report_says_so(cluster):
    cluster.segments["100g"]._gbps = 5.0  # TCP through the Thunderbolt dock at half the LAN's rate
    nodes, links = cluster.probe()
    assert pair_of(links, FAST)["pinned"]["a_ip"] == LAN["spark"]
    report = ld.check(nodes, links)
    assert detail(report, "direct-link", FAST) == [
        "the RDMA link enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 carried 5.00 Gb/s; it is not the pinned route "
        "(5.00 Gb/s against 10.00 on enP7s7 192.168.2.20 -> en0 192.168.2.10)"]
    assert detail(report, "rdma", FAST) == [
        "enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 is verified (6.96 us) but is not the pinned route, and only the "
        "pinned route is offered to the engine: hops stay on TCP"]
    assert status(report, "direct-link", FAST) == status(report, "rdma", FAST) == ["warn"]
    assert [p["hop"] for p in report["pairs"] if (p["a"], p["b"]) == FAST] == ["tcp"]


def test_two_ends_of_a_link_that_report_different_speeds_are_flagged(cluster):
    def slower(base):
        next(i for i in base["spark"]["interfaces"] if i["name"] == "enp1s0f0np0")["speed_mbps"] = 25000
    cluster.edit(slower)
    report = ld.check(*cluster.probe())
    assert status(report, "direct-link", FAST) == ["warn"]
    assert detail(report, "direct-link", FAST)[0].endswith(
        "carried 12.30 Gb/s; the two ends report different speeds (25000 and 100000 Mb/s)")


@pytest.mark.parametrize("change,reason", [
    (lambda tb: tb.update(available=False, reason="tb_xdma module not loaded", devices=[], params=None) or tb.pop(
        "params"), "a: tb_xdma module not loaded"),
    (lambda tb: tb["params"].update(hopid=11), "hopid differs (a: 11, b: 10); it must match on both peers"),
    (lambda tb: tb.update(available=False, reason="no read/write access to /dev/tb_xdma0", devices=[]),
     "a: no read/write access to /dev/tb_xdma0"),
])
def test_a_cable_tb_xdma_cannot_use_is_reported_with_the_reason(cluster, change, reason):
    cluster.edit(lambda base: change(base["m2max"]["transports"]["tb_xdma"]))
    nodes, links = cluster.probe()
    report = ld.check(nodes, links)
    assert status(report, "boltlink", BOLT) == ["warn"] and report["ready"]
    assert detail(report, "boltlink", BOLT) == [
        "a Thunderbolt cable joins them but tb_xdma cannot use it (%s): the pair stays on TCP" % reason]
    assert status(report, "control-channel") == []  # nothing to put a control channel under
    assert [p["bulk"] for p in report["pairs"] if (p["a"], p["b"]) == BOLT] == ["tcp"]
    assert pair_of(links, BOLT)["pinned"]["thunderbolt"]  # thunderbolt-net on the same cable still carries the pair


def test_a_cable_on_one_lane_and_a_cable_only_one_end_sees_are_flagged(cluster):
    def one_lane(base):
        base["m5"]["thunderbolt"]["peers"][0].update(rx_lanes="1", tx_lanes="1")
    cluster.edit(one_lane)
    report = ld.check(*cluster.probe())
    assert detail(report, "thunderbolt-lanes", node="m5") == [
        "one lane or uneven directions on 0-1 (20.0 Gb/s x 1 in, 20.0 Gb/s x 1 out): check the cable"]
    cluster.edit(lambda base: base["m2max"]["thunderbolt"].update(peers=[], device_peers={}))
    nodes, links = cluster.probe()
    report = ld.check(nodes, links)
    assert status(report, "boltlink", BOLT) == ["warn"]
    assert detail(report, "boltlink", BOLT) == [
        "a Thunderbolt cable joins them and tb_xdma can use it; only b's sysfs names the other end: a has not "
        "found it on its bus"]
    # the probe's own table says whose word it is, and names no pair of devices it cannot place
    assert ("  tb_xdma: eligible (both ends have a tb_xdma link); cabled (only b's sysfs names the other end: a has "
            "not found it on its bus)\n") in cli.links_table(links)


def test_agents_that_report_no_bus_leave_the_cable_to_the_handshake(cluster):
    def older(base):
        for name in BOLT:
            del base[name]["thunderbolt"]
    cluster.edit(older)
    nodes, links = cluster.probe()
    assert pair_of(links, BOLT)["tb_xdma"]["cabled"] is None and "a_device" not in pair_of(links, BOLT)["tb_xdma"]
    report = ld.check(nodes, links)
    assert detail(report, "boltlink", BOLT) == [
        "both report a usable tb_xdma device but a and b report no Thunderbolt bus, so sysfs cannot place a cable "
        "between them: the handshake's nonce probe decides"]
    assert status(report, "boltlink", BOLT) == ["warn"]
    assert [p["bulk"] for p in report["pairs"] if (p["a"], p["b"]) == BOLT] == ["tb_xdma"]
    # in 169.254.0.0/16 the subnet proves nothing, but the route answered and carried traffic: that is a link
    assert status(report, "direct-link", BOLT) == ["ok"]
    assert "tb_xdma: eligible (both ends have a tb_xdma link)\n" in cli.links_table(links)


def test_link_local_addresses_alone_do_not_make_a_link():
    def node(name, ip, uid, peers=()):
        return {"name": name, "interfaces": [{"name": "thunderbolt0", "ips": [{"ip": ip, "prefix": 16}],
                                              "thunderbolt": True}],
                "thunderbolt": {"local_uuids": [uid], "peers": [_peer("0-1", u) for u in peers], "device_peers": {}}}
    fa, fb = node("a", "169.254.1.1", HERE, [OTHER]), node("b", "169.254.2.2", THERE, [OTHER])
    dead = probe.candidate_routes(fa, fb)[0]
    dead["errors"] = ["unreachable"]
    pair = {"a": "a", "b": "b", "routes": [dead], "pinned": None}
    assert ld.direct_routes(pair, fa, fb) == []  # each end's cable goes to some third host
    assert ld._direct_checks(pair, fa, fb, tbx.pair_cable(fa, fb)) == []
    # no ids to go by: the route counts only once it answers
    bare = [dict(f, thunderbolt={}) for f in (fa, fb)]
    assert [(kind, sure) for _, kind, sure in ld.direct_routes(pair, *bare)] == [("thunderbolt", False)]
    assert ld._direct_checks(pair, bare[0], bare[1], tbx.pair_cable(*bare)) == []
    answered = dict(dead, rtt_tcp_ms=0.2)
    assert [c["status"] for c in ld._direct_checks(dict(pair, routes=[answered]), bare[0], bare[1],
                                                   tbx.pair_cable(*bare))] == ["fail"]
    # sysfs names a cable between the two: a route over it that carries nothing is a fault
    fa, fb = node("a", "169.254.1.1", HERE, [THERE]), node("b", "169.254.2.2", THERE, [HERE])
    assert [(kind, sure) for _, kind, sure in ld.direct_routes(pair, fa, fb)] == [("thunderbolt", True)]
    assert ld._direct_checks(pair, fa, fb, tbx.pair_cable(fa, fb))[0]["detail"] == (
        "the Thunderbolt link thunderbolt0 169.254.1.1 -> thunderbolt0 169.254.2.2 did not carry traffic both ways "
        "(unreachable): the pair is on no route at all")
    # a second Thunderbolt port on a, cabled to some third host: its address shares 169.254.0.0/16 with b's, and
    # nothing says which of a's interfaces sits on the cable to b. One carried traffic: the other is no fault.
    fa["interfaces"].append({"name": "thunderbolt1", "ips": [{"ip": "169.254.9.9", "prefix": 16}], "thunderbolt": True})
    good, cross = probe.candidate_routes(fa, fb)
    good.update(gbps_a2b=18.0, gbps_b2a=18.0, rtt_tcp_ms=0.2)
    cross["errors"] = ["unreachable"]
    both = {"a": "a", "b": "b", "routes": [cross, good], "pinned": good}
    assert [(c["status"], c["detail"]) for c in ld._direct_checks(both, fa, fb, tbx.pair_cable(fa, fb))] == [
        ("ok", "the Thunderbolt link thunderbolt0 169.254.1.1 -> thunderbolt0 169.254.2.2 carried 18.00 Gb/s")]
    # neither carried traffic: the cable sysfs names is not working, and that is one fault, said once
    good.update(gbps_a2b=None, gbps_b2a=None, rtt_tcp_ms=None, errors=["unreachable"])
    neither = ld._direct_checks(dict(both, pinned=None), fa, fb, tbx.pair_cable(fa, fb))
    assert [(c["status"], c["detail"]) for c in neither] == [
        ("fail", "the Thunderbolt link thunderbolt1 169.254.9.9 -> thunderbolt0 169.254.2.2 did not carry traffic "
                 "both ways (unreachable), nor did the 1 other Thunderbolt route(s) between them in that subnet: "
                 "the pair is on no route at all")]


# ---- a link that is gone ----

def test_a_dead_100gbe_cable_fails_the_check_though_the_pair_still_works_over_the_lan(cluster):
    baseline = cluster.probe()[1]
    cluster.unplug("100g")
    # before the next probe: the table still pins the link, and the port under it is no longer an RDMA port
    stale = ld.check(cluster.discover(), baseline)
    assert detail(stale, "drift", FAST) == ["the pinned route was measured over an RDMA port that spark no longer "
                                            "reports as active: probe again"]
    assert status(stale, "drift") == ["warn"] and stale["ready"]
    nodes, links = cluster.probe()
    assert nodes["spark"]["ip"] == LAN["spark"]  # the control plane moved off the dead link too
    pinned = pair_of(links, FAST)["pinned"]
    assert (pinned["a_ip"], pinned["b_ip"], probe.measured_gbps(pinned)) == (LAN["spark"], LAN["studio"], 10.0)
    report = ld.check(nodes, links)
    assert not report["ready"] and status(report, "route", FAST) == ["ok"]
    assert detail(report, "direct-link", FAST) == [
        "the point-to-point link enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 did not carry traffic both ways "
        "(unreachable): the pair is on enP7s7 192.168.2.20 -> en0 192.168.2.10"]
    assert status(report, "rdma") == [] and status(report, "connected") == ["ok"]
    # A fresh LAN pin is still a usable edge even when the cable it replaced failed its check.
    trio = {name: nodes[name] for name in ("spark", "studio", "m5")}
    assert status(ld.check(trio, links), "ring") == [ld.OK]
    assert ld.format_report(report).splitlines()[-1] == "NOT AS DISCOVERED: direct-link (spark <-> studio)"
    held = ld.check(nodes, links, baseline)
    assert detail(held, "baseline", FAST) == [
        "enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 carried 12.30 Gb/s in the baseline and carries nothing now "
        "(unreachable)"]
    assert status(held, "baseline").count("fail") == 1 and held["baseline_generated"] == baseline["generated"]
    cluster.replug("100g")
    back = ld.check(*cluster.probe(), baseline=baseline)
    assert back["ready"] and {c["status"] for c in back["checks"]} == {"ok"}
    assert detail(back, "baseline", FAST) == ["enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 carries 12.30 Gb/s (baseline "
                                              "12.30)"]


@pytest.mark.parametrize("node", BOLT)
def test_a_pinned_address_on_a_different_thunderbolt_interface_does_not_close_a_ring(cluster, node):
    _, links = cluster.probe()
    trio = ("m2max", "m5", "studio")
    assert status(ld.check({n: v for n, v in cluster.discover().items() if n in trio}, links), "ring") == [ld.OK]

    def move_address(base):
        source = next(i for i in base[node]["interfaces"] if i["name"] == "thunderbolt0")
        base[node]["interfaces"].append(dict(source, name="tb-other", ips=source["ips"]))
        source["ips"] = []

    cluster.edit(move_address)
    report = ld.check({n: v for n, v in cluster.discover().items() if n in trio}, links)
    assert status(report, "drift", BOLT) == [ld.FAIL]
    assert "no longer on thunderbolt0" in detail(report, "drift", BOLT)[0]
    assert status(report, "connected") == [ld.OK]
    assert status(report, "ring") == [ld.WARN]
    assert not report["ready"]


def test_a_pulled_thunderbolt_cable_leaves_no_trace_in_the_facts_and_only_drift_and_the_baseline_show_it(cluster):
    baseline = cluster.probe()[1]
    cluster.unplug("tb-m5-m2max")
    stale = ld.check(cluster.discover(), baseline)
    assert detail(stale, "drift", BOLT) == [
        "links.json pins a route whose address is gone (169.254.10.2 on m2max, 169.254.10.1 on m5): probe again",
        "links.json was measured with a Thunderbolt cable between them and now neither end's sysfs names the other: "
        "probe again"]
    assert status(stale, "drift", BOLT) == ["fail", "warn"] and not stale["ready"]
    nodes, links = cluster.probe()
    entry = pair_of(links, BOLT)
    assert entry["pinned"]["a_ip"] == LAN["m2max"] and not entry["tb_xdma"]["eligible"]
    assert entry["tb_xdma"]["cabled"] is False and entry["tb_xdma"]["reason"] == (
        "a: module loaded, no Thunderbolt peer running it")
    # the interface, the host on the bus and the device went with the cable: nothing the nodes report is wrong
    alone = ld.check(nodes, links)
    assert alone["ready"] and {c["status"] for c in alone["checks"]} == {"ok"}
    assert detail(alone, "ring")[0].endswith("at 2.50 Gb/s")
    held = ld.check(nodes, links, baseline)
    assert not held["ready"] and detail(held, "baseline", BOLT) == [
        "thunderbolt0 169.254.10.2 -> thunderbolt0 169.254.10.1 carried 18.00 Gb/s in the baseline and carries "
        "nothing now",
        "tb_xdma could carry the pair in the baseline and cannot now (neither end's sysfs names the other)"]
    assert ld.format_report(held).splitlines()[0].endswith(", baseline %s" % baseline["generated"])
    cluster.replug("tb-m5-m2max")
    assert ld.check(*cluster.probe(), baseline=baseline)["ready"]


def test_the_baseline_also_holds_speed_rdma_and_module_state(cluster):
    baseline = cluster.probe()[1]
    cluster.segments["100g"]._gbps = 5.0
    cluster.segments["100g"].rdma_status = 12
    cluster.edit(lambda base: base["m5"]["transports"]["tb_xdma"]["params"].update(e2e=True))
    nodes, links = cluster.probe()
    held = ld.check(nodes, links, baseline)
    assert held["ready"]  # slower and off RDMA, not gone
    assert detail(held, "baseline", FAST) == [
        "enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 carries 5.00 Gb/s, under half the baseline's 12.30"]
    assert detail(held, "baseline", BOLT) == [
        "thunderbolt0 169.254.10.2 -> thunderbolt0 169.254.10.1 carries 18.00 Gb/s (baseline 18.00)",
        "tb_xdma could carry the pair in the baseline and cannot now (e2e differs (a: False, b: True); it must "
        "match on both peers)"]
    assert status(held, "baseline", BOLT) == ["ok", "warn"]
    cluster.segments["100g"]._gbps = 12.0
    held = ld.check(*cluster.probe(), baseline=baseline)
    assert status(held, "baseline", FAST) == ["warn"] and detail(held, "baseline", FAST)[0].startswith(
        "enp1s0f0np0 10.77.0.2 -> en24 10.77.0.1 was a verified RoCE path in the baseline and is not now (failed: ")
    # a node of the baseline that is not in the table now
    three = cluster.probe(names=["m2max", "m5", "studio"])[1]
    gone = ld.against_baseline(baseline, three)
    assert [tuple(c["pair"]) for c in gone if c["status"] == "fail"] == [("m2max", "spark"), ("m5", "spark"), FAST]
    assert gone[-1]["detail"] == "the baseline has links between them and links.json has no such pair"
    assert ld.against_baseline(baseline, baseline) and all(
        c["status"] == "ok" for c in ld.against_baseline(baseline, baseline))


# ---- the table and the nodes do not match ----

def test_a_pair_the_probe_never_measured_a_node_that_left_and_one_that_does_not_answer(cluster):
    nodes, _ = cluster.probe()
    three = cluster.probe(nodes, names=["m2max", "m5", "studio"])[1]
    report = ld.check(nodes, three)
    assert status(report, "probed") == ["fail"] * 3 and not report["ready"]
    assert detail(report, "probed", FAST) == ["not in links.json: run omarchy-cluster probe"]
    assert status(ld.check(nodes, None), "probed") == ["fail"] * 6 and not ld.check(nodes, None)["ready"]
    full = cluster.probe(nodes)[1]
    cluster.kill("spark")
    left = cluster.discover()
    assert "spark" not in left  # it no longer advertises
    report = ld.check(left, full)
    assert detail(report, "stale") == ["links.json names spark, not found now: probe again once the nodes are settled"]
    assert report["ready"] and status(report, "ring") == ["ok"]
    # a node the operator listed by hand is still asked, and its silence is reported
    silent = dict(left, spark={"name": "spark", "ip": LAN["spark"], "port": 8025, "facts": None,
                               "error": "URLError: <urlopen error timed out>"})
    report = ld.check(silent, full)
    assert detail(report, "facts", node="spark") == [
        "the agent did not answer (URLError: <urlopen error timed out>): its links cannot be checked"]
    assert not report["ready"] and report["nodes"] == ["m2max", "m5", "spark", "studio"]
    failed = copy.deepcopy(full)
    pair_of(failed, BOLT).update(error="missing agent facts", routes=[], pinned=None)
    assert detail(ld.check(left, failed), "probed", BOLT) == ["the probe failed: missing agent facts"]


def test_pairs_without_a_route_split_the_cluster_or_leave_the_ring_open(cluster):
    nodes, links = cluster.probe()
    cut = blank(links, ("m2max", "spark"))
    report = ld.check(nodes, cut)
    assert detail(report, "route", ("m2max", "spark")) == ["no route carried traffic both ways (4 tried)"]
    assert not report["ready"] and status(report, "connected") == ["ok"]
    assert detail(report, "ring")[0].startswith("m2max -> m5 -> spark -> studio -> m2max closes")  # the other way round
    for names in (("m2max", "studio"), ("m2max", "m5")):
        cut = blank(cut, names)
    report = ld.check(nodes, cut)
    assert detail(report, "connected") == ["no pinned route joins these groups: m2max | m5, spark, studio"]
    assert status(report, "connected") == ["fail"] and status(report, "ring") == []
    # three nodes in a line: connected, and no order closes a ring
    line = blank(links, ("m2max", "studio"))
    trio = {n: d for n, d in nodes.items() if n != "spark"}
    report = ld.check(trio, {"pairs": [p for p in line["pairs"] if "spark" not in (p["a"], p["b"])]})
    assert status(report, "connected") == ["ok"] and status(report, "ring") == ["warn"]
    assert detail(report, "ring") == ["no order of all 3 nodes closes a ring: a hop of every order has no pinned route"]
    assert status(ld.check({"studio": nodes["studio"]}, links), "connected") == ["skip"]


def test_a_pair_whose_only_link_is_the_cable_is_told_its_fallback_rides_the_cable_too(cluster):
    nodes, links = cluster.probe()
    only = blank(links, BOLT, keep=lambda r: r["thunderbolt"], answered=False)
    assert ld.control_route(pair_of(only, BOLT))["thunderbolt"]
    assert ld.control_route(pair_of(links, BOLT))["a_ip"] == LAN["m2max"]
    assert ld.control_route({"routes": [], "pinned": None}) is None
    report = ld.check(nodes, only)
    assert status(report, "control-channel", BOLT) == ["warn"] and report["ready"]
    assert "pulling the cable would end the link, not move it to TCP" in detail(report, "control-channel", BOLT)[0]
    # a route off the cable that answered is a place for the channel though nobody measured its speed
    unmeasured = blank(links, BOLT, keep=lambda r: r["thunderbolt"])
    route = ld.control_route(pair_of(unmeasured, BOLT))
    assert (route["a_ip"], route["b_ip"], route["gbps_a2b"]) == (LAN["m2max"], LAN["m5"], None)
    assert status(ld.check(nodes, unmeasured), "control-channel", BOLT) == ["ok"]
    wifi = blank(links, ("m5", "spark"), keep=lambda r: r["media"] == "wifi")
    for r in pair_of(wifi, ("m5", "spark"))["routes"]:
        if r["media"] == "wifi" and r["rtt_tcp_ms"] is not None:
            r.update(gbps_a2b=0.4, gbps_b2a=0.4)
    pair_of(wifi, ("m5", "spark"))["pinned"] = probe.pin_pair(pair_of(wifi, ("m5", "spark"))["routes"])
    report = ld.check(nodes, wifi)
    assert status(report, "route", ("m5", "spark")) == ["warn"]
    assert detail(report, "route", ("m5", "spark"))[0].endswith(": only Wi-Fi or overlay routes carried traffic")


def test_boltlink_control_does_not_reuse_a_pin_for_the_middle_nodes_other_cable():
    stale = {"a_ip": "10.77.1.2", "b_ip": "10.77.1.1", "thunderbolt": True,
             "eligible_for_decode": True, "gbps_a2b": 10.0, "gbps_b2a": 10.0}
    other_cable = dict(stale, other_cable=True)
    valid = dict(stale, a_ip="10.77.2.1", b_ip="10.77.2.2", gbps_a2b=8.0, gbps_b2a=8.0)
    pair = {"a": "m2max", "b": "m5", "pinned": stale, "routes": [other_cable, valid],
            "tb_xdma": {"eligible": True, "cabled": True}}
    assert ld.control_route(pair) is valid
    pair["routes"].pop()  # only the unusable row remains
    assert ld.control_route(pair) is None
    check = ld._control_check(pair)
    assert check["status"] == ld.WARN
    assert "no usable TCP route" in check["detail"]
    pair["routes"].clear()
    assert probe.current_pin(pair) is None
    assert ld.control_route(pair) is None


def test_what_another_machine_or_a_mangled_file_says_is_left_out_not_crashed_on(cluster):
    nodes, links = cluster.probe()

    def with_facts(name, **changed):
        return dict(nodes, **{name: dict(nodes[name], facts=dict(nodes[name]["facts"], **changed))})
    # every shape below is checked to the end; the report loses what could not be read, and nothing else
    for changed in ({"interfaces": {"x": 1}}, {"interfaces": [{"name": "en0", "ips": [{}]}, "x", {"ips": []}]},
                    {"interfaces": [{"name": "en0", "ips": "10.0.0.1"}]}, {"interfaces": None},
                    {"transports": "none"}, {"transports": {"tb_xdma": "yes", "mcdma": None}},
                    {"transports": {"tb_xdma": {"available": True, "params": "hopid=10"}}},
                    {"thunderbolt": {"local_uuids": "x", "peers": [{"unique_id": ["a"]}], "device_peers": {"d": 7}}}):
        report = ld.check(with_facts("m5", **changed), links)
        assert report["nodes"] == ["m2max", "m5", "spark", "studio"], changed
        if "interfaces" in changed:  # no readable addresses back m5's pins
            assert status(report, "connected") == [ld.FAIL] and status(report, "ring") == [], changed
        else:
            assert status(report, "ring") == [ld.OK], changed
    gone = ld.check(with_facts("m5", interfaces=None), links)  # with no interfaces, the addresses the table pins
    assert status(gone, "drift", BOLT)[0] == "fail"            # are not on the node
    garbled = dict(nodes, m5=dict(nodes["m5"], facts="not facts"))
    assert detail(ld.check(garbled, links), "facts", node="m5") == [
        "the agent did not answer (what it sent as its facts is no object): its links cannot be checked"]
    # a table that is no table is said to be none; one with pairs or routes that are not is read without them
    for bad in ({"pairs": None}, [], "links", {"generated": "x"}):
        report = ld.check(nodes, bad)
        assert detail(report, "probed")[0] == "links.json is not a links table: run omarchy-cluster probe"
        assert status(report, "probed") == ["fail"] * 7 and ld.table(bad) is None
    odd = {"pairs": ["x", {"a": "m5"}, {"a": "m2max", "b": "m5", "routes": None, "pinned": "x", "tb_xdma": []},
                     {"a": "spark", "b": "studio", "routes": ["x", {"a_ip": 1, "b_ip": None, "gbps_a2b": 9.0},
                                                               {"a_ip": ROCE["spark"], "b_ip": ROCE["studio"],
                                                                "gbps_a2b": "fast", "gbps_b2a": True,
                                                                "errors": "none"}]}]}
    assert [(p["a"], p["b"], len(p["routes"]), p["pinned"], p["tb_xdma"]) for p in ld.table(odd)["pairs"]] == [
        ("m2max", "m5", 0, None, None), ("spark", "studio", 1, None, None)]
    report = ld.check(nodes, odd)
    assert status(report, "route", BOLT) == status(report, "route", FAST) == ["fail"] and not report["ready"]
    # as a baseline nothing in it carried traffic, so it holds the cluster to nothing; held to a good one, every
    # link of the six pairs is gone (the cable pair's route and its tb_xdma, one route for each of the others)
    assert status(ld.check(nodes, links, odd), "baseline") == []
    assert status(ld.check(nodes, odd, links), "baseline") == ["fail"] * 7
    # a route whose addresses are no strings is no route, on either side of a comparison, and a pin that is none
    # of the pair's routes is no pin, however fast it says it was
    fast = {"a_ip": ["10.0.0.1"], "b_ip": {"x": 1}, "a_node": [], "gbps_a2b": 40.0, "gbps_b2a": 40.0,
            "thunderbolt": True}
    named = dict(pair_of(links, FAST)["pinned"], a_iface=["en0"], b_node=7)
    worse = {"pairs": [{"a": "m2max", "b": "m5", "routes": [fast], "pinned": fast},
                       {"a": "spark", "b": "studio", "routes": [], "pinned": named},
                       {"a": "m5", "b": "studio", "routes": [named], "pinned": named}]}
    assert [(len(p["routes"]), p["pinned"] is None) for p in ld.table(worse)["pairs"]] == [
        (0, True), (0, True), (1, False)]
    report = ld.check(nodes, worse, worse)
    assert status(report, "route", BOLT) == status(report, "route", FAST) == ["fail"]
    assert detail(report, "route", BRIDGE)[0].startswith("pinned wired None 10.77.0.2 -> en24 10.77.0.1, 12.30 Gb/s")
    assert status(ld.check(nodes, links, worse), "baseline", BOLT) == []  # it held no route to hold the pair to


def test_two_laptops_on_wifi_and_a_cable_keep_their_fallback_on_wifi_and_are_told_so(cluster):
    """m5 without its dock: Wi-Fi and the cable are all it has. The probe measures Wi-Fi only for a pair with
    nothing better, and this pair has the cable, so no route off the cable has a measured speed."""
    cluster.edit(lambda base: base["m5"]["interfaces"].pop(0))
    cluster.segments["lan"].ips.discard(LAN["m5"])
    nodes, links = cluster.probe()
    entry = pair_of(links, BOLT)
    wifi = [r for r in entry["routes"] if r["media"] == "wifi" and r["rtt_tcp_ms"] is not None]
    assert entry["pinned"]["thunderbolt"] and len(wifi) == 1 and wifi[0]["gbps_a2b"] is None
    assert not probe.rank_routes([r for r in entry["routes"] if not r["thunderbolt"]])  # nothing off it was measured
    route = ld.control_route(entry)
    assert (route["media"], route["a_ip"], route["b_ip"]) == ("wifi", LAN["m2max"], WIFI_M5)
    report = ld.check(nodes, links)
    assert status(report, "control-channel", BOLT) == ["warn"] and report["ready"]
    assert detail(report, "control-channel", BOLT) == [
        "the only route off the cable is enp3s0u2 192.168.2.40 -> wlan0 192.168.2.31 (wifi): a tb_xdma link's TCP "
        "channel on it outlives a pulled cable, and every message's head and confirmation ride it"]
    # and it does outlive the cable: the link opened on that route moves its bodies to TCP and carries on
    relay = Relay(cluster, links)
    try:
        assert relay.pair(*BOLT).control["media"] == "wifi"
        assert relay.hop("m2max", "m5", b"x" * 100000)[1]["path"] == "tb_xdma"
        cluster.unplug("tb-m5-m2max")
        got, rec = relay.hop("m2max", "m5", b"y" * 100000)
        assert got == b"y" * 100000 and (rec["path"], rec["fell_from"]) == ("tcp", "tb_xdma: failed: send: ENODEV")
    finally:
        relay.close()


def test_a_cable_put_back_under_other_addresses_is_the_same_link_to_the_baseline(cluster):
    baseline = cluster.probe()[1]
    cluster.unplug("tb-m5-m2max")
    # self-assigned addresses are not promised to come back, nor is the device's number
    cluster.replug("tb-m5-m2max", readdress={"m5": "169.254.77.1", "m2max": "169.254.77.2"},
                   renumber="/dev/tb_xdma1")
    stale = ld.check(cluster.discover(), baseline)
    assert detail(stale, "drift", BOLT) == [
        "links.json pins a route whose address is gone (169.254.10.2 on m2max, 169.254.10.1 on m5): probe again"]
    nodes, links = cluster.probe()
    pinned = pair_of(links, BOLT)["pinned"]
    assert (pinned["a_ip"], pinned["b_ip"], pinned["thunderbolt"]) == ("169.254.77.2", "169.254.77.1", True)
    held = ld.check(nodes, links, baseline)
    assert held["ready"] and {c["status"] for c in held["checks"]} == {"ok"}
    assert detail(held, "baseline", BOLT) == [
        "thunderbolt0 169.254.10.2 -> thunderbolt0 169.254.10.1, now thunderbolt0 169.254.77.2 -> thunderbolt0 "
        "169.254.77.1, carries 18.00 Gb/s (baseline 18.00)",
        "tb_xdma can carry the pair, as in the baseline"]
    # a link of another kind does not stand in for it: with the cable out, the LAN route between the two is no
    # Thunderbolt route, and the baseline's is still gone
    cluster.unplug("tb-m5-m2max")
    held = ld.check(*cluster.probe(), baseline=baseline)
    assert status(held, "baseline", BOLT) == ["fail", "fail"]
    # nor does one cable stand in for two: of two baseline routes of a kind, the one that still carries traffic
    # is itself, not the other under a new address
    two = copy.deepcopy(baseline)
    second = dict(pair_of(two, BOLT)["pinned"], a_ip="169.254.20.2", b_ip="169.254.20.1", a_iface="thunderbolt1",
                  b_iface="thunderbolt1")
    pair_of(two, BOLT)["routes"].append(second)
    assert [c["status"] for c in ld.against_baseline(two, baseline) if set(c["pair"]) == set(BOLT)] == [
        "ok", "fail", "ok"]


def test_a_stale_table_does_not_speak_for_what_the_nodes_report_now(cluster):
    built = cluster.probe()[1]
    cluster.unplug("tb-m5-m2max")
    stale = ld.check(cluster.discover(), built)
    # nothing is said of a cable the nodes no longer report, beyond telling that the table is out of date
    assert status(stale, "boltlink") == [] and status(stale, "drift", BOLT) == ["fail", "warn"]
    cluster.replug("tb-m5-m2max")
    cluster.edit(lambda base: base["m5"]["transports"]["tb_xdma"]["params"].update(hopid=12))
    stale = ld.check(cluster.discover(), built)  # the table says eligible; the module was reloaded since
    assert detail(stale, "boltlink", BOLT) == [
        "a Thunderbolt cable joins them but tb_xdma cannot use it (hopid differs (a: 10, b: 12); it must match on "
        "both peers): the pair stays on TCP"]
    assert detail(stale, "drift", BOLT) == [
        "tb_xdma could carry the pair when links.json was measured and cannot now (hopid differs (a: 10, b: 12); it "
        "must match on both peers): probe again"]


def test_a_middle_nodes_other_usable_cable_cannot_carry_this_pair(cluster):
    _, measured = cluster.probe()

    def only_the_other_end_is_usable(base):
        middle = base["m5"]
        middle["thunderbolt"]["device_peers"]["/dev/tb_xdma1"] = ID["studio"]
        middle["transports"]["tb_xdma"]["devices"] = ["/dev/tb_xdma1"]  # /dev/tb_xdma0 still exists but is unusable

    cluster.edit(only_the_other_end_is_usable)
    nodes = cluster.discover()
    a, b = (nodes[n]["facts"] for n in BOLT)
    tb = probe.pair_transports(a, b)["tb_xdma"]
    assert tb["cabled"] is True and tb["b_device"] == "/dev/tb_xdma0"
    assert tb["eligible"] is False and "only to other hosts" in tb["reason"]
    now = ld.check(nodes, measured)
    summary = next(p for p in now["pairs"] if (p["a"], p["b"]) == BOLT)
    assert summary["bulk"] == "tcp"
    assert any("only to other hosts" in line for line in detail(now, "drift", BOLT))
    assert "the pair stays on TCP" in detail(now, "boltlink", BOLT)[0]

    # A device with no observed endpoint remains for the live handshake to decide.
    b["thunderbolt"]["device_peers"].pop("/dev/tb_xdma1")
    assert probe.pair_transports(a, b)["tb_xdma"]["eligible"] is True


# ---- the command ----

def test_check_links_prints_the_report_and_exits_2_when_a_link_is_gone(cluster, tmp_path, capsys):
    good, now = str(tmp_path / "good.json"), str(tmp_path / "links.json")
    cli.main(["probe", "--seconds", "0.01", "--out", good])
    assert "RDMA-verified  PINNED" in capsys.readouterr().out
    cli.main(["check-links", "--links", good, "--strict"])
    assert capsys.readouterr().out.splitlines()[-1] == "LINKS AS DISCOVERED"
    cluster.unplug("tb-m5-m2max")
    cli.main(["probe", "--seconds", "0.01", "--out", now])
    capsys.readouterr()
    cli.main(["check-links", "--links", now])  # nothing the nodes report is wrong ...
    assert capsys.readouterr().out.splitlines()[-1] == "LINKS AS DISCOVERED"
    with pytest.raises(SystemExit) as e:  # ... and the cluster is not as it was built
        cli.main(["check-links", "--links", now, "--baseline", good])
    assert e.value.code == 2
    assert capsys.readouterr().out.splitlines()[-1] == (
        "NOT AS DISCOVERED: baseline (m2max <-> m5); baseline (m2max <-> m5)")
    with pytest.raises(SystemExit) as e:
        cli.main(["check-links", "--links", now, "--baseline", good, "--json"])
    report = json.loads(capsys.readouterr().out)
    assert e.value.code == 2 and report["ready"] is False and report["schema"] == ld.SCHEMA
    assert [c["pair"] for c in report["checks"] if c["status"] == "fail"] == [["m2max", "m5"]] * 2
    (tmp_path / "list.json").write_text("[]")
    for name in ("absent.json", "list.json"):  # a baseline that cannot be read, or is no table, is refused by name
        with pytest.raises(SystemExit) as e:
            cli.main(["check-links", "--links", now, "--baseline", str(tmp_path / name)])
        assert str(e.value) == "--baseline %s: cannot read it as a links file" % (tmp_path / name)
    with pytest.raises(SystemExit) as e:  # no table yet: every pair is unmeasured
        cli.main(["check-links", "--links", str(tmp_path / "none.json")])
    assert e.value.code == 2 and "links.json missing" in capsys.readouterr().out
    cluster.segments["100g"].rdma_status = 12
    cli.main(["probe", "--seconds", "0.01", "--out", now])
    cli.main(["check-links", "--links", now])
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:  # a warning fails only when asked to
        cli.main(["check-links", "--links", now, "--strict"])
    assert e.value.code == 2
    assert capsys.readouterr().out.splitlines()[-1] == "NOT AS DISCOVERED: rdma (spark <-> studio)"
    with pytest.raises(SystemExit) as e:  # and the report says what the exit code says, in either form
        cli.main(["check-links", "--links", now, "--strict", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert e.value.code == 2 and (report["ready"], report["strict"]) == (False, True)
    cli.main(["check-links", "--links", now, "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (report["ready"], report["strict"]) == (True, False)


def test_a_prefix_an_agent_cannot_read_hides_no_other_network_but_gives_this_node_none():
    """`prefix: 0` (or an unreadable one) is how an agent says it does not know: the address joins no
    network of its own, instead of a guess."""
    facts = {"interfaces": [{"ips": [{"ip": "169.254.2.1", "prefix": 0}]}]}
    assert ld._network(facts, "169.254.2.1") is None
    facts["interfaces"][0]["ips"][0]["prefix"] = "unreadable"
    assert ld._network(facts, "169.254.2.1") is None
    facts["interfaces"][0]["ips"][0]["prefix"] = 16
    assert str(ld._network(facts, "169.254.2.1")) == "169.254.0.0/16"


def test_a_pair_of_nodes_gets_connected_but_no_ring_check():
    """With fewer than three nodes there is no ring to order: `connected` says all, and no `ring` row
    pretends one was tried."""
    route = {"a_node": "big", "a_ip": "169.254.11.1", "b_node": "lap",
             "b_ip": "169.254.11.2", "gbps_a2b": 9.0, "gbps_b2a": 9.0,
             "rtt_tcp_ms": 0.2, "eligible_for_decode": True}
    links = {"generated": "by hand", "pairs": [
        {"a": "big", "b": "lap", "routes": [route], "pinned": probe.pin_pair([route])}]}
    checks = ld._cluster_checks({"big": {"interfaces": []}, "lap": {"interfaces": []}}, links, [])
    assert [(c["check"], c["status"]) for c in checks] == [("connected", "ok")]
