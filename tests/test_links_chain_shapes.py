"""Link discovery on three machines in a row, two Thunderbolt cables, shaped as three lab machines reported.

The shape and where it comes from are in ``chain_shapes``. The machine in the middle has two thunderbolt-net
interfaces in one link-local network. On Linux that leaves one of its two neighbours with no IPv4 path over
its cable, and the addresses no longer say which interface reaches which machine. What is checked here:

- the facts now say which bus device an interface sits on, and with them each cabled pair has exactly one
  Thunderbolt route, on the interfaces of its own cable;
- an address pair through an interface that sits on a cable to another machine is marked, not measured for
  bandwidth and never pinned, though something answers on it;
- check-links names the cause on the node and on the link that carried nothing, and is quiet once the cable
  has a network of its own;
- facts from an agent that does not report the bus device behave as they did.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import chain_shapes as cs
from omarchy_cluster import facts as facts_mod
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import probe
from omarchy_cluster import tbxdma_transport as tbx


def report(machines, links):
    return ld.check({f["name"]: {"facts": f} for f in machines}, links)


def checks(rep, name, where=None):
    return [c for c in rep["checks"] if c["check"] == name and where in (None, c.get("node"), c.get("pair"))]


def tb_routes(fa, fb):
    return [(r["a_iface"], r["a_ip"], r["b_iface"], r["b_ip"]) for r in probe.candidate_routes(fa, fb)
            if r["thunderbolt"]]


# -- which bus device an interface sits on --

def _sysfs(tmp_path, links):
    """A sysfs with one bus device per (interface, service path) and the class links as the kernel lays them."""
    net = tmp_path / "class" / "net"
    net.mkdir(parents=True)
    bus = tmp_path / "bus" / "thunderbolt"
    bus.mkdir(parents=True)
    for name, service in links.items():
        dev = tmp_path / "devices" / service
        (dev / "net" / name).mkdir(parents=True)
        if service.startswith("domain"):
            os.symlink(str(bus), str(dev / "subsystem"))
        os.symlink(str(dev), str(dev / "net" / name / "device"))
        os.symlink(str(dev / "net" / name), str(net / name))
    return str(net)


def test_an_interface_is_placed_on_the_bus_device_its_service_belongs_to(tmp_path):
    net = _sysfs(tmp_path, {"thunderbolt0": "domain1/1-0/1-1/1-1.0", "thunderbolt1": "domain2/2-0/2-1/2-1.0",
                            "thunderbolt2": "domain0/0-0/0-1/0-301/0-301.0", "enu1": "usb1/1-1/1-1:1.0",
                            "eth9": "platform/9-1/9-1.0"})
    assert facts_mod._linux_tb_peer("thunderbolt0", net) == "1-1"
    assert facts_mod._linux_tb_peer("thunderbolt1", net) == "2-1"
    assert facts_mod._linux_tb_peer("thunderbolt2", net) == "0-301"  # a machine reached through a hub
    assert facts_mod._linux_tb_peer("enu1", net) is None  # a USB adapter: its device is on another bus
    assert facts_mod._linux_tb_peer("eth9", net) is None  # named like a service, but not on the Thunderbolt bus
    assert facts_mod._linux_tb_peer("wlan0", net) is None  # no such interface


def test_a_device_that_is_no_service_of_its_parent_places_nothing(tmp_path):
    net = _sysfs(tmp_path, {"thunderbolt0": "domain1/1-0/odd"})
    assert facts_mod._linux_tb_peer("thunderbolt0", net) is None


# -- which machines a cable joins --

def test_the_chain_is_two_cables_and_the_ends_are_not_joined():
    big, mid, lap = cs.chain()
    assert tbx.pair_cable(big, mid)["cabled"] is True  # through router ids that are all zero but for one byte
    assert tbx.pair_cable(mid, lap)["cabled"] is True
    assert tbx.pair_cable(big, lap)["cabled"] is False
    assert (tbx.pair_cable(mid, big)["a_link"]["name"], tbx.pair_cable(mid, lap)["a_link"]["name"]) == ("2-1", "1-1")


# -- the routes --

def test_each_cabled_pair_has_one_thunderbolt_route_on_the_interfaces_of_its_own_cable():
    big, mid, lap = cs.chain()
    assert tb_routes(big, mid) == [("thunderbolt0", cs.LL["big"], "thunderbolt1", cs.LL["mid-big"])]
    assert tb_routes(mid, lap) == [("thunderbolt0", cs.LL["mid-lap"], "thunderbolt0", cs.LL["lap"])]
    assert tb_routes(big, lap) == []  # both have a Thunderbolt interface in 169.254/16, to mid


def test_an_address_pair_through_the_other_cables_interface_is_marked_and_not_eligible():
    big, mid, lap = cs.chain()
    routes = probe.candidate_routes(mid, lap)
    assert len(routes) == 24  # none is dropped: six addresses on mid, four on lap
    other = [r for r in routes if r.get("other_cable")]
    assert {r["a_iface"] for r in other} == {"thunderbolt1"} and len(other) == 4  # mid's interface to big
    assert not any(r["thunderbolt"] or r["eligible_for_decode"] for r in other)
    assert {r["link_class"] for r in other} == {"network", "wifi"}  # none is a "cable"
    # mid's cable address towards lap's Ethernet is no link of its own either: out on one, back on the other
    mixed = [r for r in routes if r["a_iface"] == "thunderbolt0" and r["b_iface"] == "enu1"]
    assert len(mixed) == 1 and mixed[0]["two_links"] and "other_cable" not in mixed[0]
    assert not mixed[0]["eligible_for_decode"] and not mixed[0]["thunderbolt"]
    # between the two ends every address pair with a Thunderbolt interface goes through a cable to mid
    ends = probe.candidate_routes(big, lap)
    assert sum(1 for r in ends if r.get("other_cable")) == 7 and len(ends) == 16


def test_a_route_that_answers_over_the_other_cable_is_never_pinned():
    """mid's address on the cable to big answers lap, over the cable to lap. Were it pinned, pulling the cable
    to big would take lap's route away with the address."""
    big, mid, lap = cs.chain()
    routes = probe.candidate_routes(mid, lap)
    stray = next(r for r in routes if (r["a_ip"], r["b_ip"]) == (cs.LL["mid-big"], cs.LL["lap"]))
    stray.update(rtt_tcp_ms=0.1, gbps_a2b=99.0, gbps_b2a=99.0)  # however fast it measures
    cable = next(r for r in routes if r["thunderbolt"])
    cable.update(rtt_tcp_ms=0.232, gbps_a2b=cs.FAST, gbps_b2a=cs.SLOW)
    assert probe.pin_pair(routes) is cable
    assert probe.pin_pair([stray]) is None


def test_the_probe_runs_no_bandwidth_test_on_another_cables_interface(monkeypatch):
    big, mid, lap = cs.chain()
    tested = []
    monkeypatch.setattr(probe, "check_live", lambda r, nodes: True)  # everything answers
    monkeypatch.setattr(probe, "measure_bandwidth", lambda r, nodes, seconds, *a: tested.append(r))
    links = probe.probe_all({f["name"]: {"facts": f} for f in (big, mid, lap)}, seconds=0.0)
    assert tested and not any(r.get("other_cable") for r in tested)
    assert sum(1 for p in links["pairs"] for r in p["routes"] if r.get("other_cable")) == 7 + 4 + 4
    # a pair with nothing but such routes alive is measured on none of them
    del tested[:]
    monkeypatch.setattr(probe, "check_live", lambda r, nodes: bool(r.get("other_cable")))
    probe.probe_all({f["name"]: {"facts": f} for f in (big, mid, lap)}, seconds=0.0)
    assert tested == []


def test_the_probes_printed_table_says_which_routes_go_through_another_cable():
    from omarchy_cluster import cli
    big, mid, lap = cs.chain()
    lines = cli.links_table({"pairs": [cs.measured(mid, lap)]}).splitlines()
    stray = [ln for ln in lines if "thunderbolt1:%s" % cs.LL["mid-big"] in ln]
    assert len(stray) == 4 and all("other-cable" in ln and "NO-DECODE" in ln and "  TB" not in ln for ln in stray)
    cable = [ln for ln in lines if "  TB" in ln]
    assert len(cable) == 1 and "PINNED" in cable[0] and "other-cable" not in cable[0]
    assert sum("other-cable" in ln for ln in lines) == 4


# -- check-links --

def test_as_addressed_the_cable_to_big_fails_and_the_report_says_why():
    big, mid, lap = cs.chain()
    links = cs.links(big, mid, lap)
    pins = {(p["a"], p["b"]): p["pinned"] for p in links["pairs"]}
    assert pins[("big", "mid")]["a_ip"] == cs.LAN["big"]  # the 2.5 Gb/s network, beside a 40 Gb/s cable
    assert pins[("lap", "mid")]["thunderbolt"] and probe.measured_gbps(pins[("lap", "mid")]) == cs.SLOW
    rep = report((big, mid, lap), links)
    told = checks(rep, "addresses")
    assert [(c["status"], c["node"]) for c in told] == [(ld.WARN, "mid")]
    assert "thunderbolt0 and thunderbolt1 each have an address in 169.254.0.0/16" in told[0]["detail"]
    assert "Give each cable a network of its own" in told[0]["detail"]
    failed = [c for c in rep["checks"] if c["status"] == ld.FAIL]
    assert [(c["check"], c["pair"]) for c in failed] == [("direct-link", ("big", "mid"))]
    said = failed[0]["detail"]
    assert "thunderbolt0 %s -> thunderbolt1 %s did not carry traffic both ways" % (
        cs.LL["big"], cs.LL["mid-big"]) in said
    assert said.endswith("mid has thunderbolt0 and thunderbolt1 in one network, 169.254.0.0/16, and sends what is "
                         "for it out of one of them only")
    assert "other Thunderbolt route" not in said  # one route is the cable; nothing is judged in a bunch
    # the cable that works is one link, reported once
    assert [(c["status"], c["detail"].split(" carried ")[1]) for c in checks(rep, "direct-link", ("lap", "mid"))] == [
        (ld.OK, "8.77 Gb/s")]
    assert ld.format_report(rep).splitlines()[-1] == "NOT AS DISCOVERED: direct-link (big <-> mid)"


def test_with_a_network_of_its_own_the_cable_to_big_carries_and_nothing_is_said():
    big, mid, lap = cs.chain(own_network=True)
    links = cs.links(big, mid, lap, own_network=True)
    pin = next(p["pinned"] for p in links["pairs"] if (p["a"], p["b"]) == ("big", "mid"))
    assert (pin["a_ip"], pin["b_ip"], pin["thunderbolt"]) == (cs.OWN["big"], cs.OWN["mid-big"], True)
    rep = report((big, mid, lap), links)
    assert checks(rep, "addresses") == []
    assert not [c for c in rep["checks"] if c["status"] == ld.FAIL]
    assert [c["status"] for c in checks(rep, "direct-link")] == [ld.OK, ld.OK]
    assert ld.format_report(rep).splitlines()[-1] == "LINKS AS DISCOVERED"


def test_two_cables_in_one_network_are_named_once_whatever_their_prefixes():
    big, mid, lap = cs.chain()
    assert ld.shared_networks(big) == [] and ld.shared_networks(lap) == []
    assert [(str(net), names) for net, names in ld.shared_networks(mid)] == [
        ("169.254.0.0/16", ["thunderbolt0", "thunderbolt1"])]
    mid["interfaces"][-1]["ips"] = [{"ip": "169.254.25.1", "prefix": 24}]  # a narrower net inside the other
    assert [(str(net), names) for net, names in ld.shared_networks(mid)] == [
        ("169.254.0.0/16", ["thunderbolt0", "thunderbolt1"])]
    mid["interfaces"][-1]["ips"] = [{"ip": "10.78.0.1", "prefix": 30}]
    assert ld.shared_networks(mid) == []
    # Ethernet and Wi-Fi on one LAN reach the same machines: that is not this fault
    mid["interfaces"][1]["ips"] = [{"ip": "10.20.10.9", "prefix": 24}]
    assert ld.shared_networks(mid) == []
    # an address with no known prefix places nothing
    mid["interfaces"][-1]["ips"] = [{"ip": "169.254.25.1", "prefix": 0}]
    assert ld.shared_networks(mid) == []


def test_the_fault_is_claimed_for_linux_only_where_it_was_observed():
    big, mid, lap = cs.chain()
    mid["os"] = "Darwin"
    rep = report((big, mid, lap), cs.links(big, mid, lap))
    assert checks(rep, "addresses") == []
    said = next(c["detail"] for c in rep["checks"] if c["status"] == ld.FAIL)
    assert "did not carry traffic both ways" in said and "in one network" not in said


# -- agents from before --

def test_without_the_bus_device_in_the_facts_routes_and_report_are_as_before():
    """An agent that does not say which bus device an interface sits on: every Thunderbolt interface pair of a
    cabled pair is a Thunderbolt route, they are judged in a bunch, and nothing is marked."""
    big, mid, lap = cs.chain(faces=False)
    assert len(tb_routes(big, mid)) == 2 and len(tb_routes(mid, lap)) == 2 and len(tb_routes(big, lap)) == 1
    assert not any(r.get("other_cable") for a, b in ((big, mid), (mid, lap), (big, lap))
                   for r in probe.candidate_routes(a, b))
    rep = report((big, mid, lap), cs.links(big, mid, lap))
    failed = [c for c in rep["checks"] if c["status"] == ld.FAIL]
    assert [(c["check"], c["pair"]) for c in failed] == [("direct-link", ("big", "mid"))]
    assert "nor did the 1 other Thunderbolt route(s) between them in that subnet" in failed[0]["detail"]
    assert "mid has thunderbolt0 and thunderbolt1 in one network" in failed[0]["detail"]  # the cause is still known
    assert [(c["status"], c["node"]) for c in checks(rep, "addresses")] == [(ld.WARN, "mid")]


def test_one_end_that_reports_the_bus_device_is_enough_to_place_its_side():
    big, mid, lap = cs.chain()
    for ifc in lap["interfaces"]:
        ifc.pop("tb_peer", None)  # lap runs an agent from before
    assert tb_routes(mid, lap) == [("thunderbolt0", cs.LL["mid-lap"], "thunderbolt0", cs.LL["lap"])]
    assert tb_routes(lap, big) == []  # big's interface is known to be on the cable to mid


def test_a_node_that_reports_no_router_ids_is_not_ruled_out_by_them():
    """macOS reports no ids, so no bus entry can be matched to it: an interface whose bus device is unmatched
    may be the cable to that node, and its routes stay."""
    big, mid, lap = cs.chain()
    studio = {"name": "studio", "os": "Darwin", "interfaces": [
        {"name": "bridge0", "ips": [{"ip": "169.254.77.1", "prefix": 16}], "speed_mbps": None, "wireless": False,
         "thunderbolt": True, "rdma": False}]}
    routes = probe.candidate_routes(mid, studio)
    assert len([r for r in routes if r["thunderbolt"]]) == 2 and not any(r.get("other_cable") for r in routes)


def test_a_second_cable_between_the_same_two_machines_is_theirs_too():
    """Two cables from mid to lap: both of mid's interfaces sit on a bus device that carries one of lap's ids, so
    neither is some other machine's, whichever of the two the cable matching names first."""
    big, mid, lap = cs.chain()
    mid["thunderbolt"]["peers"][1]["unique_id"] = cs.LAP_IDS[1]  # the device at 2-1 is lap's second domain
    lap["interfaces"].append(dict(lap["interfaces"][-1], name="thunderbolt1", tb_peer="1-1",
                                  ips=[{"ip": "169.254.31.7", "prefix": 16}]))
    lap["thunderbolt"]["peers"].append(dict(lap["thunderbolt"]["peers"][0], name="1-1", unique_id=cs.MID_IDS[2]))
    assert tbx.pair_cable(mid, lap)["a_link"]["name"] == "1-1"  # the first of the two
    routes = probe.candidate_routes(mid, lap)
    assert len([r for r in routes if r["thunderbolt"]]) == 4 and not any(r.get("other_cable") for r in routes)


def test_a_bus_device_the_node_does_not_list_rules_nothing_out():
    big, mid, lap = cs.chain()
    mid["interfaces"][-1]["tb_peer"] = "7-1"  # not among mid's bus entries
    routes = probe.candidate_routes(mid, lap)
    assert not any(r.get("other_cable") for r in routes if r["a_iface"] == "thunderbolt1")
    for junk in (7, "", None, ["2-1"]):
        mid["interfaces"][-1]["tb_peer"] = junk  # facts come from another machine
        mid["thunderbolt"]["peers"].append({"name": junk, "unique_id": "no-such-machine"})  # as does the bus
        routes = probe.candidate_routes(mid, lap)
        assert not any(r.get("other_cable") for r in routes if r["a_iface"] == "thunderbolt1"), junk
