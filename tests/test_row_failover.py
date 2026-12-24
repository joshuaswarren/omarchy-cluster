"""Three Macs in a row (M5 Max, M2 Max, M1 Max) as their Thunderbolt cables come and go: where each pair's
traffic goes, what the planner makes of it and what check-links says.

``test_links_chain_shapes`` checks the row as it was found, with everything plugged in. Here the cables, the
switch and the machines fail and return, and the probe runs again each time on a model of the kernel's routing
(``row_net``), which the first test holds against a recording from a real one. What each pair should be on is
written out by hand in ``expected``, from the cables alone, and not taken from the model.
"""
import itertools
import os
import re

import pytest

from omarchy_cluster import cli
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import planner, probe
from row_net import CABLES, PAIRS, Row
from test_serve_ring_links import Serve, dials
import chain_shapes as cs

RECEIPTS = [os.path.join(os.path.dirname(__file__), "..", "receipts", "2026-12-23-" + name, "results")
            for name in ("two-cables-one-network", "mixed-address-routes")]
FAULTS = [frozenset(f) for n in range(4) for f in itertools.combinations(("big-mid", "mid-lap", "lan"), n)]
ADDRESSED = {"own networks": {"own_network": True}, "one network": {},
             "one network, other metric": {"second": "mid-lap"}}


@pytest.fixture(params=list(ADDRESSED))
def row(request, monkeypatch):
    return Row(**ADDRESSED[request.param]).install(monkeypatch)


@pytest.fixture
def shared(monkeypatch):
    return Row().install(monkeypatch)


@pytest.fixture
def separate(monkeypatch):
    return Row(own_network=True).install(monkeypatch)


def cable_of(a, b):
    return next((c for c, ends in CABLES.items() if {a, b} == {node for node, _ in ends}), None)


def expected(row, a, b):
    """The link this pair belongs on: its cable when that is in and can carry IP, else the wired network, else
    Wi-Fi. With both cables in one network mid sends everything for it out of one of them, so while both are in
    the other one carries nothing."""
    own = row._base["big"]["interfaces"][-1]["ips"][0]["prefix"] == 30
    cable = cable_of(a, b)
    if cable and not row.dead(cable) and (own or cable != row.second or any(row.dead(c) for c in CABLES)):
        return cable
    return next((link for link in ("lan", "wifi") if link not in row.out), None)


def pins(links):
    return {(p["a"], p["b"]): p["pinned"] for p in links["pairs"]}


def rides(row, pin):
    """The link a pinned route runs on when each end dials the other as the engines do, with no source address
    bound; None when either cannot."""
    there, back = row.connect(pin["a_node"], pin["b_ip"]), row.connect(pin["b_node"], pin["a_ip"])
    return there.link if there and back and there.link == back.link else None


def status(row, links, check, **where):
    rep = ld.check(row.nodes(), links)
    return [c["status"] for c in rep["checks"] if c["check"] == check
            and all(set(c.get(k) or ()) == set(v) if k == "pair" else c.get(k) == v for k, v in where.items())]


# -- the model --

BIG, LAP, MID_LAP, MID_BIG = cs.LL["big"], cs.LL["lap"], cs.LL["mid-lap"], cs.LL["mid-big"]
OWN_BIG, OWN_MID, LAN = cs.OWN["big"], cs.OWN["mid-big"], cs.LAN
RECORDED = {  # the receipts' cases, from chain.sh and mixed.sh: (from, to address, how it is dialled)
    "T1": ("mid", BIG, {}), "T2": ("mid", BIG, {"src": MID_BIG}), "T3": ("big", MID_BIG, {}),
    "T4": ("mid", LAP, {}), "T5": ("lap", MID_LAP, {}), "T6": ("mid", LAP, {"src": MID_BIG}),
    "T7": ("mid", BIG, {"src": MID_BIG, "dev": "thunderbolt1"}), "T8": ("big", MID_BIG, {"listen_dev": "thunderbolt1"}),
    "T9": ("lap", MID_BIG, {}), "T10": ("big", LAP, {}), "T11": ("lap", BIG, {}),
    "A1": ("mid", BIG, {}), "A2": ("mid", BIG, {"src": MID_BIG}), "A3": ("big", MID_BIG, {}),
    "A4": ("mid", LAP, {}), "A5": ("lap", MID_LAP, {}),
    "B1": ("mid", OWN_BIG, {}), "B2": ("big", OWN_MID, {}), "B3": ("mid", OWN_BIG, {"src": OWN_MID}),
    "B4": ("mid", LAP, {}), "B5": ("lap", MID_LAP, {}),
    "M1": ("big", MID_BIG, {"src": LAN["big"]}), "M2": ("big", MID_BIG, {}),
    "M3": ("mid", LAN["big"], {"src": MID_BIG}), "M4": ("mid", LAN["big"], {}),
    "M5": ("big", LAN["mid"], {"src": BIG}), "M6": ("mid", BIG, {"src": LAN["mid"]}),
    "M7": ("lap", MID_LAP, {"src": LAN["lap"]}), "M8": ("lap", MID_LAP, {}),
    "M9": ("big", LAP, {"src": LAN["big"]}), "M10": ("big", LAN["lap"], {})}


@pytest.mark.parametrize("arp_ignore,name", [(0, "run-linux-7.0.14.txt"), (1, "run-linux-7.0.14-arp-ignore-1.txt")])
def test_the_model_connects_exactly_where_the_recorded_kernel_did(arp_ignore, name):
    seen = {}
    for receipt in RECEIPTS:
        with open(os.path.join(receipt, name)) as f:
            text = f.read()
        assert "mid arp_ignore %d" % arp_ignore in text
        for case, end, src in re.findall(r"^([TABM]\d+) .*?\s(OK|FAIL)\s+(?:from ([\d.]+):)?", text, re.M):
            seen[case] = (end, src)
    assert set(seen) == set(RECORDED)
    for case, (client, dst, how) in RECORDED.items():
        row = Row(own_network=case[0] == "B", arp_ignore=arp_ignore)
        if case[0] == "A":
            row.rules[("mid", MID_BIG)] = "thunderbolt1"
        conn = row.connect(client, dst, **how)
        assert (("OK", conn.src) if conn else ("FAIL", "")) == seen[case], case


# -- where each pair goes --

@pytest.mark.parametrize("out", FAULTS, ids=lambda out: "+".join(sorted(out)) or "all in")
def test_whatever_is_out_each_pair_is_pinned_to_the_best_link_that_still_carries_it(row, out):
    row.out |= out
    links = row.probe()
    for (a, b), pin in pins(links).items():
        assert rides(row, pin) == expected(row, a, b), (a, b)
        assert probe.usable(pin) and pin["thunderbolt"] == (expected(row, a, b) in CABLES)
    assert not any(r["gbps_a2b"] or r["gbps_b2a"] for p in links["pairs"] for r in p["routes"] if not probe.usable(r))
    assert pins(row.probe()) == pins(links)  # nothing in it depends on which agent answered first


@pytest.mark.parametrize("out", FAULTS, ids=lambda out: "+".join(sorted(out)) or "all in")
def test_the_control_route_of_a_cabled_pair_still_carries_it_once_the_cable_is_pulled(row, out):
    """What ``control_route`` is for: the TCP channel a cable link falls back to must not go with the cable."""
    row.out |= out
    links = row.probe()
    for entry in links["pairs"]:
        control = ld.control_route(entry)
        row.out = out | set(CABLES)
        assert rides(row, control) == ("wifi" if "lan" in out else "lan"), (entry["a"], entry["b"])
        row.out = set(out)


def test_an_address_pair_on_two_links_is_marked_and_a_routed_network_is_not(separate):
    big, mid = separate.facts("big"), separate.facts("mid")
    marked = {(r["a_iface"], r["b_iface"]) for r in probe.candidate_routes(big, mid) if r.get("two_links")}
    # big's other interfaces with mid's cable address, and big's cable address with mid's other interfaces. mid is
    # in 169.254.0.0/16 for its other cable, big is not: that pair is left to "other_cable".
    assert marked == {("enP1p7s0", "thunderbolt1"), ("wlan0", "thunderbolt1"), ("thunderbolt0", "enu1u1"),
                      ("thunderbolt0", "wlan0"), ("thunderbolt0", "docker0")}
    # a Mac's Thunderbolt Ethernet adapter reads as a Thunderbolt interface too. A peer in another subnet reaches
    # it through a router, over that one interface at each end: an ordinary route.
    adapter = {"name": "mac", "interfaces": [
        {"name": "en7", "thunderbolt": True, "ips": [{"ip": "10.20.10.15", "prefix": 24}]}]}
    far = {"name": "far", "interfaces": [{"name": "eth0", "ips": [{"ip": "10.20.3.91", "prefix": 24}]}]}
    only, = probe.candidate_routes(adapter, far)
    assert only["eligible_for_decode"] and "two_links" not in only
    # and a peer in the adapter's own subnet is simply on the same network
    near = {"name": "near", "interfaces": [{"name": "eth0", "ips": [{"ip": "10.20.10.91", "prefix": 24}]}]}
    only, = probe.candidate_routes(adapter, near)
    assert only["eligible_for_decode"] and "two_links" not in only
    # an address with no known prefix (0, or none given) says nothing about a network
    far["interfaces"][0]["ips"].append({"ip": "10.20.10.91", "prefix": 24})
    assert [r.get("two_links") for r in probe.candidate_routes(adapter, far)] == [True, None]
    for unknown in (0, None):
        adapter["interfaces"][0]["ips"][0]["prefix"] = unknown
        assert not any(r.get("two_links") for r in probe.candidate_routes(adapter, far))


def test_a_pair_on_two_links_is_not_pinned_however_fast_it_measured(shared):
    """A table can hold such a route with speeds on it: they are not what decides."""
    routes = probe.candidate_routes(shared.facts("big"), shared.facts("mid"))
    mixed = [r for r in routes if r.get("two_links")]
    for r in mixed:
        r.update(rtt_tcp_ms=0.1, gbps_a2b=99.0, gbps_b2a=99.0)
    assert mixed and probe.pin_pair(routes) is None


@pytest.mark.parametrize("bad", ["", "not-an-ip", "10.20.10.999", None])
@pytest.mark.parametrize("where", ["first", "last"])
@pytest.mark.parametrize("node", ["big", "mid"])
def test_an_address_that_cannot_be_read_hides_no_route_and_no_pair_on_two_links(shared, node, where, bad):
    """One agent reports an address that is none, on an interface before or after its cable's. The pairs of every
    other address are found and marked as without it."""
    nodes = {n: shared.facts(n) for n in ("big", "mid")}
    without = probe.candidate_routes(nodes["big"], nodes["mid"])
    assert any(r.get("two_links") for r in without)
    odd = {"name": "odd0", "ips": [{"ip": bad, "prefix": 24}]}
    nodes[node]["interfaces"].insert(0 if where == "first" else len(nodes[node]["interfaces"]), odd)
    routes = probe.candidate_routes(nodes["big"], nodes["mid"])
    assert [r for r in routes if "odd0" not in (r["a_iface"], r["b_iface"])] == without


def test_the_printed_table_says_which_address_pairs_are_on_two_links(shared):
    lines = [line for line in cli.links_table(shared.probe()).split("\n") if "two-links" in line]
    assert lines and all("NO-DECODE" in line and "PINNED" not in line for line in lines)


def test_with_nothing_left_a_pair_has_no_route_and_the_others_keep_theirs(separate):
    separate.out |= {"big-mid", "lan", "wifi"}
    pinned = pins(separate.probe())
    assert pinned[("big", "lap")] is None and pinned[("big", "mid")] is None
    assert rides(separate, pinned[("lap", "mid")]) == "mid-lap"


def test_the_middle_mac_off_leaves_the_ends_on_the_network_and_back_on_restores_both_cables(separate):
    built = pins(separate.probe())
    separate.off.add("mid")
    links = separate.probe()
    assert rides(separate, pins(links)[("big", "lap")]) == "lan"
    assert [p.get("error") for p in links["pairs"] if "mid" in (p["a"], p["b"])] == ["missing agent facts"] * 2
    assert not any(i["thunderbolt"] for n in ("big", "lap") for i in separate.facts(n)["interfaces"])
    separate.off.clear()
    assert pins(separate.probe()) == built


# -- both cables in one network --

@pytest.mark.parametrize("second,first,pair", [("big-mid", "mid-lap", ("big", "mid")),
                                              ("mid-lap", "big-mid", ("lap", "mid"))])
def test_pulling_one_cable_mends_the_other_and_putting_it_back_breaks_it_again(monkeypatch, second, first, pair):
    """The cable that lost out has the only route once the other is gone. A table probed then goes bad when the
    other cable returns: nothing it names has changed, so only the warning about the shared network says so."""
    row = Row(second=second).install(monkeypatch)
    links = row.probe()
    assert rides(row, pins(links)[pair]) == "lan"
    assert status(row, links, "direct-link", pair=pair) == [ld.FAIL]
    assert status(row, links, "addresses", node="mid") == [ld.WARN]

    row.out.add(first)
    links = row.probe()
    assert rides(row, pins(links)[pair]) == second
    assert status(row, links, "direct-link", pair=pair) == [ld.OK] and status(row, links, "addresses") == []

    row.out.clear()
    assert rides(row, pins(links)[pair]) is None  # the stored table still sends this pair over it
    assert status(row, links, "drift", pair=pair) == [] and status(row, links, "addresses", node="mid") == [ld.WARN]
    assert rides(row, pins(row.probe())[pair]) == "lan"


def test_a_network_for_each_cable_ends_the_dependence(separate):
    for out in ((), ("mid-lap",), ()):
        separate.out = set(out)
        links = separate.probe()
        assert rides(separate, pins(links)[("big", "mid")]) == "big-mid"
        assert status(separate, links, "addresses") == []


def test_a_source_rule_satisfies_the_probe_and_not_a_program_that_dials_plain(shared):
    """The other remedy in docs/thunderbolt-boltlink.md. The probe binds its source address, so it measures and
    pins the cable. An engine on mid that dials big without binding one still goes out of the wrong cable."""
    shared.rules[("mid", MID_BIG)] = "thunderbolt1"
    pin = pins(shared.probe())[("big", "mid")]
    assert (pin["a_ip"], pin["b_ip"], pin["thunderbolt"]) == (BIG, MID_BIG, True)
    assert shared.connect("big", pin["b_ip"]).link == "big-mid"
    assert shared.connect("mid", pin["a_ip"]) is None


# -- a table from before the fault --

@pytest.mark.parametrize("was", FAULTS, ids=lambda out: "+".join(sorted(out)) or "all in")
def test_a_table_older_than_the_fault_is_called_out_for_every_pair_whose_cable_went(separate, was):
    """For every state now, against a table probed in state ``was``. A pinned cable that is gone fails check-links
    for its pair (the address is gone) with a warning beside it (so is the cable). The switch dying leaves every
    address where it was: check-links cannot see that, a probe can."""
    separate.out = set(was)
    links = separate.probe()
    for now in FAULTS:
        separate.out = set(now)
        for pair, pin in pins(links).items():
            pinned_to = pin["thunderbolt"] and cable_of(*pair)
            lost = pinned_to in now
            told = [ld.FAIL, ld.WARN] if lost else []
            assert status(separate, links, "drift", pair=pair) == told, (pair, sorted(now))
            alive = rides(separate, pin) is not None
            assert alive == (not lost and (bool(pinned_to) or "lan" not in now or not pin["eligible_for_decode"]))
        assert {p: rides(separate, pin) for p, pin in pins(separate.probe()).items()} == {
            p: expected(separate, *p) for p in PAIRS}


# -- what serve starts --

@pytest.mark.parametrize("out", FAULTS, ids=lambda out: "+".join(sorted(out)) or "all in")
def test_every_address_serve_hands_out_is_one_its_dialler_gets_a_connection_to(row, out, tmp_path, monkeypatch):
    """``test_serve_ring_links`` reads "who can reach which address" off the route table. Here the kernel's routing
    answers, dialled plain as the backends do: for every order of the three, after every fault, once probed."""
    row.out |= out
    serve = Serve(tmp_path, monkeypatch)
    serve.stored = row.probe()
    serve.nodes = {name: {"name": name, "ip": cs.LAN[name], "port": 8025, "facts": dict(
        node["facts"], memory_free_bytes=64 << 30, memory_total_bytes=64 << 30)} for name, node in row.nodes().items()}
    for order, transport in itertools.product(itertools.permutations(serve.nodes), (None, "tcp")):
        ring = serve.run(list(order), transport)
        for frm, to in dials(3, transport or "mlx-ring"):
            conn = row.connect(order[frm], ring[to])
            assert conn, "%s cannot dial %s at %s (%s, %s)" % (order[frm], order[to], ring[to], order, transport)
            assert conn.link == expected(row, order[frm], order[to])
        for rank in (1, 2):
            assert row.connect(order[rank], serve.engines()[rank]), "rank %d cannot poll rank 0's engine" % rank


# -- the order of a pipeline --

@pytest.mark.parametrize("out", FAULTS, ids=lambda out: "+".join(sorted(out)) or "all in")
def test_the_planner_puts_as_many_hops_on_cables_as_an_order_from_that_end_can(row, out):
    row.out |= out
    links = row.probe()

    def on_cables(order):
        return sum(expected(row, a, b) in CABLES for a, b in zip(order, order[1:]))

    names = [n for n in ("big", "lap", "mid")]
    for anchor, at_end in itertools.product(names, (False, True)):
        order = planner.order_by_links(names, links, anchor=anchor, anchor_at_end=at_end)
        assert sorted(order) == names and order[-1 if at_end else 0] == anchor
        possible = [o for o in itertools.permutations(names) if o[-1 if at_end else 0] == anchor]
        assert on_cables(order) == max(on_cables(o) for o in possible)
        for a, b in zip(order, order[1:]):
            assert probe.measured_gbps(planner.pinned_route(links, a, b)) > 0
