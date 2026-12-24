"""Placement when a cable is pulled or a machine loses power, and when it comes back.

``plan_placement`` decides which machines hold a model's layers and in what order the ring runs. It has no
memory of its own: it is given the machines that answer and the links table of the last probe. So what a
cluster does after a fault is what the planner makes of the table a probe writes then, and these tests hold
that against a search of every set of machines and every order (``placement_bench.best_pipeline``), for every
cable and every machine of each pretend cluster, one at a time and two at a time:

- there is a plan exactly when some set of the machines left could run the model, and it has the fewest
  stages any set could;
- no stage is on a machine that is gone, and every hop of the ring, the one home included, is on a route that
  carries traffic both ways now, which is the route the plan names;
- the ring through the machines chosen is the best ring those machines have;
- a fault on a cable that no hop of the ring rides changes nothing, and while the machines of the plan can
  still reach each other a cable pulled leaves each of them the stage it had;
- a fault never lets the model run on fewer machines, and where the same machines still run it, never on a
  faster ring; with every fault cleared the plan is the plan as built;
- a table whose pin still names the pulled cable gives the plan of a table pinned afresh.

Nothing here is a machine. The clusters are ``placement_bench``'s seeded ones and a four-node one laid out by
hand like the lab's (two large machines on a 100GbE cable, two laptops on a Thunderbolt cable, all on a
LAN); every figure in a table is made up. A "probe" here is ``probed()`` below: it writes what a real probe
records for a route that answers nothing, and pins each pair again. No probe ran.

How far the search is the planner's own judge: ``best_pipeline`` looks at every set and every order by
itself, and takes a machine's layer count from ``planner.max_layers`` and a pair's speed from
``planner.pair_weight``. So here a pair's speed is worked out a second time from the table's own figures
(``weight()``), and a stage's layers are held to the machine's free memory by plain arithmetic.
"""
import copy
import itertools

import pytest

from omarchy_cluster import placement_bench as pb
from omarchy_cluster import planner, probe

GB = pb.GB


# -- the faults, as a probe would record them --

def on_a_cable(route):
    return bool(route.get("thunderbolt") or route.get("rdma_capable"))


def cables(links):
    """The pairs joined by a direct cable (Thunderbolt or an RDMA port), as (a, b)."""
    return [(p["a"], p["b"]) for p in links["pairs"] if any(on_a_cable(r) for r in p["routes"])]


def probed(links, pulled=(), off=(), pin_again=True):
    """The table of a probe run with the cables of the pairs in ``pulled`` out and the machines in ``off``
    without power: a route that cannot carry traffic answers nothing, in either direction. With
    ``pin_again=False`` each pair keeps the pin it had, which for a pulled cable is then a pin on a route that
    carries nothing. (A probe of the machines that answer leaves a dead machine's pairs out, or records them
    with no routes: the test of machines going off tries both shapes as well.)"""
    out = copy.deepcopy(links)
    pulled = {frozenset(pair) for pair in pulled}
    for pair in out["pairs"]:
        ends = frozenset((pair["a"], pair["b"]))
        for route in pair["routes"]:
            if ends & set(off) or (ends in pulled and on_a_cable(route)):
                route.update(rtt_tcp_ms=None, rtt_udp_ms=None, gbps_a2b=None, gbps_b2a=None, latency_us=None,
                             path_mtu=None, errors=["unreachable"])
        if pin_again:
            pair["pinned"] = probe.pin_pair(pair["routes"])
    return out


def left(nodes, off=()):
    """The machines that still answer."""
    return {name: facts for name, facts in nodes.items() if name not in off}


# -- what a plan must be, whatever is broken --

def ring_of(plan):
    return [stage["node"] for stage in plan.get("stages", [])]


def carried(route):
    """What a route carries both ways by its own two figures: nothing unless both directions were measured."""
    a2b, b2a = route.get("gbps_a2b"), route.get("gbps_b2a")
    return min(a2b, b2a) if a2b and b2a else 0.0


def weight(links, a, b):
    """Gb/s of the pair's best route by the pin's rule (a route decode may use first, then the faster, then
    the shorter round trip), from the table's figures alone: not the planner's code and not the probe's."""
    best = (0, 0.0, 0.0)
    for pair in links["pairs"]:
        if {pair["a"], pair["b"]} == {a, b}:
            for route in pair.get("routes", []):
                if carried(route) > 0:
                    rtt = route.get("rtt_tcp_ms")
                    best = max(best, (1 if route.get("eligible_for_decode") else 0, carried(route),
                                      -(rtt if rtt is not None else 1e9)))
    return best[1]


def best_ring_gbps(links, names):
    """The highest weakest hop any ring through exactly these machines can have. A ring is the same ring
    from any of its machines, so the first stays put and the rest take every order."""
    first, rest = names[0], names[1:]
    return max(min(weight(links, a, b) for a, b in zip([first, *order], [*order, first]))
               for order in itertools.permutations(rest))


def stages_of(plan):
    return sorted((stage["node"], stage["max_layers"]) for stage in plan.get("stages", []))


def hold(nodes, links, info, off=()):
    """Plan on what is left and check the plan against the table it was made from. Returns (plan, verdict)."""
    alive = left(nodes, off)
    before = copy.deepcopy((alive, links, info))
    plan = planner.plan_placement(alive, links, info)
    assert (alive, links, info) == before, "plan_placement changed what it was given"
    verdict = pb.judge_pipeline(alive, links, info)
    assert verdict["verdict"] in ("best", "none"), (verdict, off)
    ring = ring_of(plan)
    if not ring:
        assert plan["mode"] == "none" and plan["reason"].startswith("no feasible plan"), plan
        return plan, verdict
    assert set(ring) <= set(alive) and len(set(ring)) == len(ring)
    assert plan["decode_tail"] == ring[-1] and plan["mode"] == ("pipeline" if len(ring) > 1 else "replica")
    assert sum(stage["max_layers"] for stage in plan["stages"]) >= info["layers"]
    for stage in plan["stages"]:  # at least a layer, and no more layers than the machine's free memory holds
        assert 1 <= stage["max_layers"]
        assert stage["max_layers"] * info["weights_bytes"] / info["layers"] <= alive[stage["node"]]["memory_free_bytes"]
    if len(ring) > 1:
        hops = list(zip(ring, ring[1:])) + [(ring[-1], ring[0])]
        for a, b in hops:
            route = planner.pinned_route(links, a, b)
            assert route is not None and probe.measured_gbps(route) > 0, (a, b)
            assert not route.get("errors"), (a, b, route)
        assert [(b["from"], b["to"]) for b in plan["boundaries"]] == hops[:-1]
        for boundary in plan["boundaries"]:
            route = planner.pinned_route(links, boundary["from"], boundary["to"])
            ends = {route[s + "_node"]: "%s:%s" % (route[s + "_iface"], route[s + "_ip"]) for s in ("a", "b")}
            assert boundary["route"] == "%s -> %s" % (ends[boundary["from"]], ends[boundary["to"]])
            assert boundary["gbps"] == probe.measured_gbps(route) and boundary["latency_us"] == route["latency_us"]
            assert boundary["gbps"] == weight(links, boundary["from"], boundary["to"])
        slowest = min(weight(links, a, b) for a, b in hops)
        assert planner.ring_bottleneck(links, ring) == slowest == best_ring_gbps(links, ring) > 0
    return plan, verdict


def rides(plan, links, pair):
    """Whether a hop of the plan's ring is on this pair's cable."""
    ring = ring_of(plan)
    if len(ring) < 2 or not set(pair) <= set(ring):
        return False
    hops = {frozenset(h) for h in list(zip(ring, ring[1:])) + [(ring[-1], ring[0])]}
    route = planner.pinned_route(links, *pair)
    return frozenset(pair) in hops and route is not None and on_a_cable(route)


def no_better(after, before, links_after, links_before):
    """A fault never lets the model run where it could not, nor on fewer machines; and where the same machines
    run it after as before, never on a faster ring. (On *other* machines the ring can be faster: the planner
    takes the larger machines before the better-linked ones, see the test of that below.)"""
    a, b = ring_of(after), ring_of(before)
    if not b:
        return not a
    if not a:
        return True
    if len(a) < len(b):
        return False
    if set(a) != set(b) or len(a) < 2:
        return True
    return planner.ring_bottleneck(links_after, a) <= planner.ring_bottleneck(links_before, b)


# -- the pretend clusters --

def bench_clusters():
    """placement_bench's cabled and sparse clusters, each with every one of its three models."""
    for family in ("cabled", "sparse"):
        for seed in range(12):
            for model in pb.MODELS:
                c = pb.cluster(seed, family)
                yield pytest.param(c["nodes"], c["links"], dict(model), id="%s-%d-%s" % (family, seed, model["ref"][6:]))


def _route(a, b, iface_a, iface_b, ip_a, ip_b, gbps, rtt_ms, **more):
    route = {"a_node": a, "b_node": b, "a_iface": iface_a, "a_ip": ip_a, "b_iface": iface_b, "b_ip": ip_b,
             "media": "wired", "eligible_for_decode": True, "thunderbolt": False, "rdma_capable": False,
             "rtt_tcp_ms": rtt_ms, "rtt_udp_ms": rtt_ms, "gbps_a2b": gbps, "gbps_b2a": round(gbps * 0.97, 3),
             "latency_us": None, "path_mtu": None}
    route.update(more)
    route["link_class"] = probe.link_class(route)
    return route


# GB of unified memory, made up: two large machines and two small ones. The lab's own sizes and cables are in
# test_fleet_placement.py.
LAB = {"studio": 128, "spark": 128, "m5": 32, "m2max": 64}


def lab():
    """Four machines with the lab's names and kinds of link, not its sizes: every pair on a LAN, Studio and Spark
    also on a 100GbE cable with a verified RDMA path, the two laptops also on a Thunderbolt cable, Studio and the
    M5 on a second one."""
    nodes = {name: {"unified_memory": True, "memory_total_bytes": gb * GB, "memory_free_bytes": int(gb * GB * 0.85)}
             for name, gb in LAB.items()}
    lan = {"studio": (10.0, "en0"), "spark": (10.0, "enP7s7"), "m5": (2.5, "enp4s0u1"), "m2max": (2.5, "enu1")}
    host = {name: 10 + i for i, name in enumerate(sorted(LAB))}
    extra = {("spark", "studio"): dict(gbps=12.3, rtt_ms=0.12, rdma_capable=True, latency_us=6.96, path_mtu=1024),
             ("m2max", "m5"): dict(gbps=18.0, rtt_ms=0.20, thunderbolt=True),
             ("m5", "studio"): dict(gbps=14.0, rtt_ms=0.20, thunderbolt=True)}
    pairs = []
    for i, (a, b) in enumerate(itertools.combinations(sorted(LAB), 2)):
        speed = min(lan[a][0], lan[b][0]) * 0.94
        routes = [_route(a, b, lan[a][1], lan[b][1], "192.168.2.%d" % host[a], "192.168.2.%d" % host[b], speed, 0.3)]
        if (a, b) in extra:
            more = dict(extra[(a, b)])
            routes.append(_route(a, b, "cable%d" % i, "cable%d" % i, "10.77.%d.1" % i, "10.77.%d.2" % i,
                                 more.pop("gbps"), more.pop("rtt_ms"), **more))
        pairs.append({"a": a, "b": b, "routes": routes, "pinned": probe.pin_pair(routes)})
    return nodes, {"pairs": pairs}


def lab_model(weights_gb, layers=64):
    return {"ref": "lab/%dg-%dl" % (weights_gb, layers), "layers": layers, "hidden": 5120, "kv_heads": 8,
            "head_dim": 128, "weights_bytes": weights_gb * GB}


def lab_clusters():
    for weights_gb in (40, 90, 180, 250):
        nodes, links = lab()
        yield pytest.param(nodes, links, lab_model(weights_gb), id="lab-%dg" % weights_gb)


CLUSTERS = list(bench_clusters()) + list(lab_clusters())


# -- every cable and every machine, one at a time and two at a time --

@pytest.mark.parametrize("nodes, links, info", CLUSTERS)
def test_with_any_one_cable_pulled_the_plan_is_the_best_the_rest_allows_and_comes_back_as_built(nodes, links, info):
    built, _ = hold(nodes, links, info)
    for pair in cables(links):
        now = probed(links, pulled=[pair])
        plan, _ = hold(nodes, now, info)
        assert no_better(plan, built, now, links), pair
        if not rides(built, links, pair):
            assert plan == built, "a cable no hop rides was pulled and the plan moved: %r" % (pair,)
        elif best_ring_gbps(now, ring_of(built)) > 0:  # its machines still reach each other: each keeps its stage
            assert stages_of(plan) == stages_of(built), pair
        # between two probes the table still pins the pulled cable: the planner must not ride it
        assert planner.plan_placement(nodes, probed(links, pulled=[pair], pin_again=False), info) == plan, pair
    assert planner.plan_placement(nodes, probed(links), info) == built  # all plugged back in and probed: as built


@pytest.mark.parametrize("nodes, links, info", CLUSTERS)
def test_with_any_two_cables_pulled_the_plan_is_still_the_best_the_rest_allows(nodes, links, info):
    built, _ = hold(nodes, links, info)
    for first, second in itertools.combinations(cables(links), 2):
        one = probed(links, pulled=[first])
        both = probed(one, pulled=[second])
        assert both == probed(links, pulled=[second, first])  # the table does not remember the order
        plan, _ = hold(nodes, both, info)
        assert no_better(plan, planner.plan_placement(nodes, one, info), both, one), (first, second)
        assert no_better(plan, built, both, links), (first, second)


@pytest.mark.parametrize("nodes, links, info", CLUSTERS)
def test_with_any_one_machine_off_the_plan_is_on_the_others_and_comes_back_as_built(nodes, links, info):
    built, _ = hold(nodes, links, info)
    for gone in sorted(nodes):
        now = probed(links, off=[gone])
        plan, _ = hold(nodes, now, info, off=[gone])
        assert gone not in ring_of(plan)
        assert no_better(plan, built, now, links), gone
        if gone not in ring_of(built):  # it held no stage: the plan stays (where there was none, the reason may change)
            assert plan == built or not ring_of(built) + ring_of(plan), "%s held no stage and the plan moved" % gone
        # a table from before it went off, read with the machines that answer now, gives the same plan
        assert planner.plan_placement(left(nodes, [gone]), links, info) == plan, gone
        # and one that leaves the machine's pairs out altogether, as a probe of the others writes it
        without = {"pairs": [p for p in now["pairs"] if gone not in (p["a"], p["b"])]}
        assert planner.plan_placement(left(nodes, [gone]), without, info) == plan, gone
        # and one that records them with no routes, as a probe given a machine without facts writes it
        no_facts = {"pairs": [p if gone not in (p["a"], p["b"]) else
                              {"a": p["a"], "b": p["b"], "error": "missing agent facts", "routes": [], "pinned": None}
                              for p in now["pairs"]]}
        assert planner.plan_placement(left(nodes, [gone]), no_facts, info) == plan, gone
    assert planner.plan_placement(nodes, links, info) == built


@pytest.mark.parametrize("nodes, links, info", CLUSTERS)
def test_with_a_machine_off_and_a_cable_pulled_together_the_plan_is_still_the_best_the_rest_allows(nodes, links, info):
    built, _ = hold(nodes, links, info)
    for gone in sorted(nodes):
        for pair in cables(links):
            if gone in pair:
                continue  # its cables went with it
            now = probed(links, pulled=[pair], off=[gone])
            plan, _ = hold(nodes, now, info, off=[gone])
            assert gone not in ring_of(plan) and no_better(plan, built, now, links), (gone, pair)


def test_rings_that_ride_the_same_hops_in_another_order_are_equal_and_the_first_in_list_order_wins():
    """Two pairs on a cable and the network between the rest. The rings x-y-p-q and p-x-y-q ride the same four
    hops: cable, network, cable, network, and network, cable, network, cable. Their totals were added up in
    ring order with a plain ``sum``, which rounds as it goes: 22.5 + 2.3 + 22.5 + 2.3 is one bit under
    2.3 + 22.5 + 2.3 + 22.5 on Python 3.11, and not on 3.13 where ``sum`` rounds differently. So the same table
    gave p-x-y-q on one and x-y-p-q on the other. (These tests found it: they passed on 3.9 and failed on
    3.13.) The total is exact now, the two are equal everywhere, and the first in list order wins."""
    names = ["x", "y", "p", "q"]
    pairs = []
    for i, (a, b) in enumerate(itertools.combinations(sorted(names), 2)):
        routes = [_route(a, b, "lan0", "lan0", "192.168.2.%d" % (10 + i), "192.168.2.%d" % (50 + i), 2.35, 0.3,
                         gbps_b2a=2.3)]
        if (a, b) in (("p", "q"), ("x", "y")):
            routes.append(_route(a, b, "roce%d" % i, "roce%d" % i, "10.77.%d.1" % i, "10.77.%d.2" % i, 23.0, 0.12,
                                 gbps_b2a=22.5, rdma_capable=True, latency_us=7.0, path_mtu=1024))
        pairs.append({"a": a, "b": b, "routes": routes, "pinned": probe.pin_pair(routes)})
    links = {"pairs": pairs}
    first, other = ["x", "y", "p", "q"], ["p", "x", "y", "q"]
    assert sorted(planner.ring_hops(links, first)) == sorted(planner.ring_hops(links, other)) == [2.3, 2.3, 22.5, 22.5]
    assert planner.order_ring_by_links(names, links, anchor="q", anchor_at_end=True) == first
    # and whichever of the equal rings is handed in first is the one kept
    assert planner.order_ring_by_links(["p", "x", "y", "q"], links, anchor="q", anchor_at_end=True) == other


def test_the_planner_takes_the_larger_machines_before_the_faster_ring_so_losing_one_can_leave_a_faster_ring():
    """Not a fault of failover: how the planner chooses among sets of the same size (docs/placement.md). It is
    here because it is why "no better after a fault" is only promised for the same machines."""
    c = pb.cluster(2, "cabled")
    nodes, links, info = c["nodes"], c["links"], dict(pb.MODELS[1])
    built = planner.plan_placement(nodes, links, info)
    now = probed(links, off=["n3"])
    plan, _ = hold(nodes, now, info, off=["n3"])
    assert "n3" in ring_of(built) and len(ring_of(plan)) == len(ring_of(built)) == 2
    assert planner.ring_bottleneck(now, ring_of(plan)) > planner.ring_bottleneck(links, ring_of(built))
    largest = max(nodes, key=lambda n: nodes[n]["memory_total_bytes"])
    assert largest in ring_of(built)


# -- the lab's four machines, by name --

def test_the_lab_as_built_runs_each_model_on_the_fewest_machines_with_a_cable_under_each_hop_it_can():
    nodes, links = lab()
    assert ring_of(planner.plan_placement(nodes, links, lab_model(40))) == ["studio"]  # ties: the first of the two
    two = planner.plan_placement(nodes, links, lab_model(180))
    assert ring_of(two) == ["studio", "spark"] and two["boundaries"][0]["latency_us"] == 6.96  # the 100GbE cable
    assert two["boundaries"][0]["path_mtu"] == 1024 and two["boundaries"][0]["gbps"] == 11.931
    four = planner.plan_placement(nodes, links, lab_model(250))
    assert ring_of(four) == ["m2max", "m5", "studio", "spark"]  # each cable carries a hop; the one home is the LAN's
    assert [b["gbps"] for b in four["boundaries"]] == [17.46, 13.58, 11.931]


def test_the_100gbe_cable_pulled_keeps_the_two_large_machines_and_moves_their_hop_to_the_lan():
    nodes, links = lab()
    info = lab_model(180)
    built = planner.plan_placement(nodes, links, info)
    now = probed(links, pulled=[("spark", "studio")])
    plan, _ = hold(nodes, now, info)
    assert ring_of(plan) == ring_of(built) == ["studio", "spark"]
    hop = plan["boundaries"][0]
    assert (hop["latency_us"], hop["path_mtu"]) == (None, None) and hop["route"].startswith("en0:")
    assert hop["gbps"] < built["boundaries"][0]["gbps"] and hop["per_token_ms"] > built["boundaries"][0]["per_token_ms"]
    assert planner.plan_placement(nodes, probed(links), info) == built


def test_a_large_machine_off_moves_a_two_machine_model_onto_the_three_that_are_left_or_says_it_cannot_run():
    nodes, links = lab()
    assert ring_of(planner.plan_placement(nodes, links, lab_model(150))) == ["studio", "spark"]
    for gone, other in (("studio", "spark"), ("spark", "studio")):
        now = probed(links, off=[gone])
        plan, _ = hold(nodes, now, lab_model(150), off=[gone])
        assert ring_of(plan) == ["m5", "m2max", other]  # the laptops' cable carries their hop; the large one decodes
        assert plan["boundaries"][0]["gbps"] == 17.46
        none, verdict = hold(nodes, now, lab_model(180), off=[gone])  # more than the three can hold
        assert none["mode"] == "none" and verdict["verdict"] == "none"
        assert none["reason"] == "no feasible plan: the candidate stages cannot hold the model in free memory"


def test_the_machine_that_decodes_going_off_hands_decode_to_one_that_may_and_to_nobody_when_none_may():
    nodes, links = lab()
    info = lab_model(90)
    laptops_cannot = ("m5", "m2max")
    built = planner.plan_placement(nodes, links, info, no_decode=laptops_cannot)
    assert ring_of(built) == ["studio"]
    spark_alone = planner.plan_placement(left(nodes, ["studio"]), probed(links, off=["studio"]), info,
                                         no_decode=laptops_cannot)
    assert ring_of(spark_alone) == ["spark"]
    nobody = planner.plan_placement(left(nodes, ["studio", "spark"]), probed(links, off=["studio", "spark"]), info,
                                    no_decode=laptops_cannot)
    assert nobody == {"mode": "none", "reason": "no decode-eligible nodes"}
    laptops = planner.plan_placement(left(nodes, ["studio", "spark"]), probed(links, off=["studio", "spark"]), info)
    assert ring_of(laptops) == [] and laptops["mode"] == "none"  # the two laptops cannot hold it either
    # the machine with the most memory left is not always one that may decode
    alive, now = left(nodes, ["studio"]), probed(links, off=["studio"])
    assert ring_of(planner.plan_placement(alive, now, lab_model(40))) == ["spark"]
    assert ring_of(planner.plan_placement(alive, now, lab_model(40), no_decode=("spark",))) == ["m2max"]
    three = planner.plan_placement(alive, now, lab_model(150), no_decode=("spark",))
    assert sorted(ring_of(three)) == ["m2max", "m5", "spark"] and three["decode_tail"] == "m2max"
    assert ring_of(planner.plan_placement(nodes, links, lab_model(150), no_decode=("spark",))) == ["spark", "studio"]


def test_a_stage_count_asked_for_by_hand_does_not_grow_when_a_machine_goes_off():
    """``--stages 2`` is an exact request. With a large machine off the model needs three machines; the plan
    of two says it cannot run, and the plan with no count asked for finds the three."""
    nodes, links = lab()
    info = lab_model(150)
    assert ring_of(planner.plan_placement(nodes, links, info, max_stages=2)) == ["studio", "spark"]
    alive, now = left(nodes, ["spark"]), probed(links, off=["spark"])
    asked = planner.plan_placement(alive, now, info, max_stages=2)
    assert asked == {"mode": "none", "reason": "no feasible plan: the candidate stages cannot hold the model in free memory"}
    assert ring_of(planner.plan_placement(alive, now, info)) == ["m5", "m2max", "studio"]
    assert ring_of(planner.plan_placement(alive, now, info, max_stages=3)) == ["m5", "m2max", "studio"]


def test_a_machine_that_answers_but_was_not_there_at_the_last_probe_is_given_no_stage():
    """It joined, or came back, after the table was written: it has memory and no measured link. For a model
    that needs more than one machine the planner tries the sets with it (it is as large as the largest), finds
    no route to it, and goes on to the machines it has routes for."""
    nodes, links = lab()
    joined = dict(nodes, newcomer={"unified_memory": True, "memory_total_bytes": 128 * GB,
                                   "memory_free_bytes": 110 * GB})
    for weights_gb in (150, 250):
        info = lab_model(weights_gb)
        built = planner.plan_placement(nodes, links, info)
        assert len(ring_of(built)) > 1 and planner.plan_placement(joined, links, info) == built, weights_gb
    # a model one machine holds needs no link at all: the newcomer, with the most free memory, gets it
    assert ring_of(planner.plan_placement(joined, links, lab_model(40))) == ["newcomer"]
    # and one that only fits with the newcomer's memory has no plan until a probe has measured its links
    assert sum(f["memory_free_bytes"] for f in nodes.values()) < 300 * GB < sum(
        f["memory_free_bytes"] for f in joined.values())
    waits = planner.plan_placement(joined, links, lab_model(300))
    assert waits == {"mode": "none", "reason": "no feasible plan: a boundary lacks a measured pinned route"}


def test_the_laptops_cable_pulled_keeps_all_four_in_a_ring_that_no_longer_rides_it():
    nodes, links = lab()
    info = lab_model(250)
    built, _ = hold(nodes, links, info)
    assert rides(built, links, ("m2max", "m5"))
    now = probed(links, pulled=[("m2max", "m5")])
    plan, _ = hold(nodes, now, info)
    assert sorted(ring_of(plan)) == sorted(LAB)
    assert planner.ring_bottleneck(now, ring_of(plan)) <= planner.ring_bottleneck(links, ring_of(built))
    assert all("cable" not in b["route"] or {b["from"], b["to"]} != {"m2max", "m5"} for b in plan["boundaries"])
