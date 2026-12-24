"""The three laptops as a closed ring on three Thunderbolt cables, as the cables, the network and the machines go
and come back.

The lab's laptops (an M5 Max with 128 GB, an M2 Max with 96 and an M1 Max with 64: 288 GB fitted) were in a row on
2026-12-23, M5 to M2 to M1, on two cables. No third cable was read. This file says what one between the two ends
would give, and what it would not. ``test_row_failover`` is the row as it is.

In a row only the middle machine has two cables. In a ring every machine has, so the trouble of two cables in one
network (docs/thunderbolt-boltlink.md) is on all three. Each sends everything for 169.254.0.0/16 out of one of its
two cables, so a cable carries its pair only when both its ends chose it. Three machines have three choices and a
working cable takes two of them: at most one cable of the three works, and none when each chose the cable to the
next one round. A network of its own for each cable gives all three.

``Ring`` is ``row_net.Row`` with the third cable. The probe, the pins, check-links, the planner and ``serve`` are
real; the kernel's routing is the row's model, which ``test_row_failover`` holds against recordings of a real one.
No recording has three cables. The figures are the model's own. No machine was contacted.
"""
import itertools

import pytest

import chain_shapes as cs
import row_net
import test_fleet_placement as fleet
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import planner, probe
from row_net import PAIRS, Row
from test_placement_failover import hold, lab_model, ring_of
from test_row_failover import pins, rides, status
from test_serve_ring_links import Serve, dials

MEMORY = {"big": fleet.MEMORY["m5"], "mid": fleet.MEMORY["m2max"], "lap": fleet.MEMORY["m1max"]}
ENDS = dict(row_net.CABLES, **{"big-lap": (("big", "thunderbolt1"), ("lap", "thunderbolt1"))})
PAIR_OF = {cable: tuple(sorted(node for node, _ in ends)) for cable, ends in ENDS.items()}
CABLE_OF = {pair: cable for cable, pair in PAIR_OF.items()}
AT = {node: tuple(c for c in ENDS if node in PAIR_OF[c]) for node in ("big", "mid", "lap")}
FAULTS = [frozenset(f) for n in range(5) for f in itertools.combinations((*ENDS, "lan"), n)]
CHOICES = [dict(zip(AT, chosen)) for chosen in itertools.product(*AT.values())]
ROUND = [{"big": "big-mid", "mid": "mid-lap", "lap": "big-lap"}, {"big": "big-lap", "lap": "mid-lap", "mid": "big-mid"}]


class Ring(Row):
    """With ``first`` None each cable has a /30 of its own. Else all but those in ``own`` are in 169.254.0.0/16, and
    ``first`` is the cable of each machine's lower metric: the one it sends out of while both are in."""

    def __init__(self, first=None, own=()):
        super().__init__()
        self.first, self.own = first, tuple(ENDS) if first is None else own
        for node, bus, ip, peer in (("big", "2-1", "169.254.2.6", cs.LAP_IDS[1]),
                                    ("lap", "1-1", "169.254.30.2", cs.BIG_IDS[0])):
            self._base[node]["interfaces"].append(cs._cable("thunderbolt1", ip, tb_peer=bus))
            self._base[node]["thunderbolt"]["peers"].append(cs._peer(bus, peer))
        for net, cable in enumerate(self.own):
            for host, (node, iface) in enumerate(ENDS[cable], 1):
                port = next(i for i in self._base[node]["interfaces"] if i["name"] == iface)
                port["ips"] = [{"ip": "10.78.%d.%d" % (net, host), "prefix": 30}]

    def _metric(self, node, iface):
        link = self.link(node, iface)
        return super()._metric(node, iface) if link not in ENDS else 101 if link == (self.first or {}).get(node) else 102

    def install(self, monkeypatch):
        monkeypatch.setitem(row_net.CABLES, "big-lap", ENDS["big-lap"])
        monkeypatch.setitem(row_net.GBPS, "big-lap", 8.8)
        monkeypatch.setitem(row_net.RTT_MS, "big-lap", 0.2)
        return super().install(monkeypatch)


@pytest.fixture
def ring(monkeypatch):
    return Ring().install(monkeypatch)


def carrying(ring):
    """The cables that carry their pair, from the cables and the choices alone: not the model's routing."""
    live = {c for c in ENDS if not ring.dead(c)}
    shared = live - set(ring.own)

    def out_of(node):
        mine = [c for c in AT[node] if c in shared]
        return ring.first[node] if ring.first[node] in mine else mine[0]
    return live - shared | {c for c in shared if {out_of(node) for node in PAIR_OF[c]} == {c}}


def expected(ring):
    """{pair: the link it belongs on}: its cable, else the wired network, else Wi-Fi."""
    other = next(link for link in ("lan", "wifi") if link not in ring.out)
    return {pair: CABLE_OF[pair] if CABLE_OF[pair] in carrying(ring) else other for pair in PAIRS}


def ridden(ring, links):
    return {pair: rides(ring, pin) for pair, pin in pins(links).items()}


def named(out):
    return "+".join(sorted(out)) or "all in"


# -- each cable on a network of its own --

@pytest.mark.parametrize("out", FAULTS, ids=named)
def test_whatever_is_out_each_pair_is_on_the_best_link_left_and_all_is_as_built_when_it_is_back(ring, out):
    built = pins(ring.probe())
    assert {pair: rides(ring, pin) for pair, pin in built.items()} == CABLE_OF
    ring.out |= out
    links = ring.probe()
    assert ridden(ring, links) == expected(ring)
    assert status(ring, links, "addresses") == []
    ring.out.clear()
    assert pins(ring.probe()) == built


@pytest.mark.parametrize("off", list(AT))
def test_with_any_one_machine_off_the_other_two_keep_the_cable_between_them(ring, off):
    """What the third cable adds. In a row the ends are left on the network when the middle machine goes."""
    ring.off.add(off)
    pair, = (p for p in PAIRS if off not in p)
    assert rides(ring, pins(ring.probe())[pair]) == CABLE_OF[pair]


@pytest.mark.parametrize("cable", list(ENDS))
def test_a_table_from_before_a_cable_went_is_called_out_for_its_pair_alone(ring, cable):
    links = ring.probe()
    ring.out.add(cable)
    for pair, pin in pins(links).items():
        lost = pair == PAIR_OF[cable]
        assert rides(ring, pin) == (None if lost else CABLE_OF[pair])
        assert status(ring, links, "drift", pair=pair) == ([ld.FAIL, ld.WARN] if lost else [])
    assert status(ring, links, "connected") == [ld.OK]  # the two other pins still join all three
    assert status(ring, links, "ring") == [ld.WARN]
    assert status(ring, ring.probe(), "ring") == [ld.OK]  # a fresh probe proves the LAN fallback


@pytest.mark.parametrize("fault", ["missing addresses", "failed probe"])
def test_two_unusable_pins_cannot_claim_the_cluster_is_connected(ring, fault):
    links = ring.probe()
    if fault == "missing addresses":
        ring.out.update(("big-mid", "mid-lap"))
    else:
        for pair in links["pairs"]:
            if "mid" in (pair["a"], pair["b"]):
                pair["error"] = "probe failed after the pin was saved"
    assert status(ring, links, "connected") == [ld.FAIL]
    assert status(ring, links, "ring") == []
    assert status(ring, ring.probe(), "connected") == [ld.OK]


# -- all cables in one network, as the machines address them by themselves --

@pytest.mark.parametrize("first", CHOICES, ids=lambda first: ",".join(first.values()))
def test_in_one_network_at_most_one_cable_of_the_ring_works_and_each_other_pair_is_kept_off_its_own(
        monkeypatch, first):
    ring = Ring(first).install(monkeypatch)
    links = ring.probe()
    works = carrying(ring)
    assert len(works) == (0 if first in ROUND else 1)
    assert ridden(ring, links) == expected(ring)
    for pair, cable in CABLE_OF.items():
        assert status(ring, links, "direct-link", pair=pair) == [ld.OK if cable in works else ld.FAIL]
    for node in AT:
        assert status(ring, links, "addresses", node=node) == [ld.WARN]


@pytest.mark.parametrize("first", CHOICES, ids=lambda first: ",".join(first.values()))
def test_in_one_network_the_probe_still_finds_the_best_link_left_after_every_fault(monkeypatch, first):
    ring = Ring(first).install(monkeypatch)
    for out in FAULTS:
        ring.out = set(out)
        assert ridden(ring, ring.probe()) == expected(ring), named(out)


@pytest.mark.parametrize("cable", list(ENDS))
@pytest.mark.parametrize("first", ROUND, ids=["one way round", "the other way"])
def test_when_no_cable_of_the_ring_works_pulling_any_one_of_them_makes_another_work(monkeypatch, first, cable):
    """So a ring that is slow with every cable in and faster with one out is addressed wrong, not cabled wrong."""
    ring = Ring(first).install(monkeypatch)
    assert set(ridden(ring, ring.probe()).values()) == {"lan"}
    ring.out.add(cable)
    links = ring.probe()
    assert sorted(ridden(ring, links).values()).count("lan") == 2
    ring.out.clear()  # back in: the table of meanwhile names a route that is dead again
    stale, = (pair for pair, pin in pins(links).items() if pin["thunderbolt"])
    assert rides(ring, pins(links)[stale]) is None
    assert set(ridden(ring, ring.probe()).values()) == {"lan"}


@pytest.mark.parametrize("own", [c for n in (1, 2) for c in itertools.combinations(ENDS, n)], ids="+".join)
def test_a_network_for_one_cable_of_the_ring_gives_two_that_work_and_for_two_all_three(monkeypatch, own):
    """What was enough for the row, one cable with a network of its own, is not for the ring: the other two then
    meet at one machine, which sends out of one of them."""
    for first in CHOICES:
        ring = Ring(first, own).install(monkeypatch)
        links = ring.probe()
        assert len(carrying(ring)) == len(own) + 1 and set(own) < carrying(ring)
        assert ridden(ring, links) == expected(ring), first
        warned = [node for node in AT if status(ring, links, "addresses", node=node)]
        assert warned == [node for node in AT if not set(AT[node]) & set(own)], first


# -- what runs on it --

def machines(ring):
    return {name: {"name": name, "ip": cs.LAN[name], "port": 8025, "facts": dict(
        node["facts"], memory_total_bytes=MEMORY[name], memory_free_bytes=int(MEMORY[name] * 0.85),
        unified_memory=True)} for name, node in ring.nodes().items()}


@pytest.mark.parametrize("first", [None, *ROUND], ids=["own networks", "one way round", "the other way"])
@pytest.mark.parametrize("out", FAULTS, ids=named)
def test_every_address_serve_hands_out_connects_and_rides_the_link_its_pair_is_on(
        tmp_path, monkeypatch, first, out):
    """Dialled plain, as the backends do. The MLX ring has all three hops; ``PipelineGroup`` has two."""
    ring = Ring(first).install(monkeypatch)
    ring.out |= out
    serve = Serve(tmp_path, monkeypatch)
    serve.stored, serve.nodes = ring.probe(), machines(ring)
    for order, transport in itertools.product(itertools.permutations(AT), (None, "tcp")):
        given = serve.run(list(order), transport)
        for frm, to in dials(3, transport or "mlx-ring"):
            conn = ring.connect(order[frm], given[to])
            assert conn, "%s cannot dial %s at %s (%s, %s)" % (order[frm], order[to], given[to], order, transport)
            assert conn.link == expected(ring)[tuple(sorted((order[frm], order[to])))]
        for rank in (1, 2):
            assert ring.connect(order[rank], serve.engines()[rank]), "rank %d cannot poll rank 0's engine" % rank


@pytest.mark.parametrize("out", FAULTS, ids=named)
def test_a_model_that_needs_all_three_keeps_its_layers_and_loses_only_the_hop_whose_cable_went(ring, out):
    """220 GB is more than any two of them hold. The ring then runs at its slowest hop."""
    info = lab_model(220)
    nodes = {name: n["facts"] for name, n in machines(ring).items()}
    built, _ = hold(nodes, ring.probe(), info)
    assert sorted(ring_of(built)) == sorted(AT)
    ring.out |= out
    links = ring.probe()
    plan, _ = hold(nodes, links, info)
    assert sorted((s["node"], s["max_layers"]) for s in plan["stages"]) == sorted(
        (s["node"], s["max_layers"]) for s in built["stages"])
    order = ring_of(plan)
    hops = {tuple(sorted(h)): planner.pair_weight(links, *h)[0] for h in zip(order, order[1:] + order[:1])}
    assert hops == {pair: row_net.GBPS[link] for pair, link in expected(ring).items()}
    assert planner.ring_bottleneck(links, order) == min(hops.values())


@pytest.mark.parametrize("reason", ["other_cable", "two_links"])
def test_a_stored_pin_cannot_close_the_ring_if_the_probed_route_is_no_longer_usable(ring, reason):
    nodes = {name: n["facts"] for name, n in machines(ring).items()}
    info, links = lab_model(220), ring.probe()
    built = planner.plan_placement(nodes, links, info)
    order = ring_of(built)
    ends = {order[-1], order[0]}
    pair = next(p for p in links["pairs"] if {p["a"], p["b"]} == ends)
    old_pin = pair["pinned"]
    fallback = next(r for r in pair["routes"] if probe.measured_gbps(r) > 0 and not r["thunderbolt"])
    # The latest route classification is authoritative, including when the
    # persisted pin is a separate copy which still looks healthy.
    pair["routes"] = [dict(old_pin, **{reason: True}), fallback]
    assert planner.pinned_route(links, *ends) is fallback
    reduced = planner.plan_placement(nodes, links, info)
    assert ring_of(reduced) == order
    assert planner.ring_bottleneck(links, order) == probe.measured_gbps(fallback)

    pair["routes"].remove(fallback)
    assert planner.pinned_route(links, *ends) is None
    assert planner.plan_placement(nodes, links, info)["mode"] == "none"


def test_the_planner_weighs_the_hop_home_also_for_a_backend_that_has_none(ring):
    """A limit, held here so that a change to it is seen. Every order of three machines is the same ring, so with
    the big-mid cable out the planner keeps the order it had, and that is right for the MLX ring. ``PipelineGroup``
    has no hop home: there mid, lap, big would put both its hops on cables, and the order kept puts one on the
    network. The planner is not told which backend runs."""
    ring.out.add("big-mid")
    links = ring.probe()
    plan, _ = hold({name: n["facts"] for name, n in machines(ring).items()}, links, lab_model(220))
    link = expected(ring)

    def pipeline(order):
        return [link[tuple(sorted(hop))] for hop in zip(order, order[1:])]
    assert ring_of(plan) == ["lap", "mid", "big"] and pipeline(ring_of(plan)) == ["mid-lap", "lan"]
    assert pipeline(["mid", "lap", "big"]) == ["mid-lap", "big-lap"]


@pytest.mark.parametrize("off", list(AT))
def test_a_model_that_needs_all_three_has_no_plan_with_one_off(ring, off):
    ring.off.add(off)
    links = ring.probe()
    alive = {name: dict(ring.facts(name), memory_total_bytes=MEMORY[name], unified_memory=True,
                        memory_free_bytes=int(MEMORY[name] * 0.85)) for name in AT if name != off}
    plan, _ = hold(alive, links, lab_model(220))
    assert ring_of(plan) == []
    assert probe.pin_pair(next(p for p in links["pairs"] if off not in (p["a"], p["b"]))["routes"])["thunderbolt"]
