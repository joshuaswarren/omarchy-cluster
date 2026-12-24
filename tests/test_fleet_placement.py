"""Placement on the lab's five machines at their real memory sizes, as cables and machines come and go.

Offline: node facts and a links table, and the planner's arithmetic on them. No machine was contacted.

Memory is what each machine's agent reports as ``memory_total_bytes`` (``hw.memsize`` on macOS, ``MemTotal`` on
Linux), which on Linux is less than what is fitted:

  studio  M1 Ultra, 128 GB fitted
  spark   GB10, 128 GB fitted, 121 GiB reported
  m5      M5 Max, 128 GB fitted, 121.9 GiB reported
  m2max   M2 Max, 96 GB fitted, 94 GiB reported
  m1max   M1 Max, 64 GB fitted, 62 GiB reported

So three machines are of nearly one size, and the three laptops have 288 GB fitted between them. The Spark and M5
Max figures were written down rounded and are within a GiB of each other: which of the two reports more is not
known, and the test that turns on it tries both.

The cables, as read on 2026-12-23: Studio to Spark (100GbE), and the laptops in a row, M5 Max to M2 Max to M1 Max.
No cable was read between the M1 Max and the M5 Max. ``CLOSING`` is that third cable, which would make the row a
ring; the tests that use it say what it would change.

Speeds are of the size measured that day over TCP: 11.8 and 20.8 Gb/s on the Studio to Spark cable, 8.77 and 8.90
on one Thunderbolt cable, 2.30 on the wired LAN. Both Thunderbolt cables, and the third, are given the same
figures, and every pair the same LAN. That 85 % of a machine's memory is free is this file's own assumption.
"""
import itertools

import pytest

from omarchy_cluster import planner, probe
from test_placement_failover import _route, best_ring_gbps, hold, lab_model, ring_of, stages_of

GIB = 1 << 30
MEMORY = {"studio": 128 * GIB, "spark": 121 * GIB, "m5": int(121.9 * GIB), "m2max": 94 * GIB, "m1max": 62 * GIB}
LAPTOPS = ("m5", "m2max", "m1max")

STUDIO_SPARK = ("spark", "studio")
ROW = (("m2max", "m5"), ("m1max", "m2max"))
CLOSING = ("m1max", "m5")
AS_CABLED = (STUDIO_SPARK,) + ROW
RING = ROW + (CLOSING,)

LAN_GBPS, THUNDERBOLT_GBPS, STUDIO_SPARK_GBPS = 2.30, 8.77, 11.8  # the slower direction of each


def fleet(cables=AS_CABLED, names=tuple(MEMORY)):
    """The machines ``names`` and the table a probe writes with exactly ``cables`` plugged in."""
    nodes = {n: {"unified_memory": True, "memory_total_bytes": MEMORY[n], "memory_free_bytes": int(MEMORY[n] * 0.85)}
             for n in names}
    pairs = []
    for i, (a, b) in enumerate(itertools.combinations(sorted(names), 2)):
        host = sorted(MEMORY).index
        routes = [_route(a, b, "lan0", "lan0", "192.168.2.%d" % (10 + host(a)), "192.168.2.%d" % (10 + host(b)),
                         LAN_GBPS, 0.3, gbps_b2a=LAN_GBPS)]
        if (a, b) in cables:
            ends = (a, b, "cable%d" % i, "cable%d" % i, "10.77.%d.1" % i, "10.77.%d.2" % i)
            routes.append(_route(*ends, 20.8, 0.12, gbps_b2a=STUDIO_SPARK_GBPS) if (a, b) == STUDIO_SPARK else
                          _route(*ends, 8.90, 0.232, gbps_b2a=THUNDERBOLT_GBPS, thunderbolt=True))
        pairs.append({"a": a, "b": b, "routes": routes, "pinned": probe.pin_pair(routes)})
    return nodes, {"pairs": pairs}


def hops(plan, links):
    """{the pair of a hop: the Gb/s of the route it is on}, the hop home included."""
    ring = ring_of(plan)
    return {tuple(sorted(pair)): planner.pair_weight(links, *pair)[0] for pair in zip(ring, ring[1:] + ring[:1])}


def subsets(items):
    return [c for n in range(len(items) + 1) for c in itertools.combinations(items, n)]


@pytest.mark.parametrize("cables", subsets(AS_CABLED + (CLOSING,)), ids=lambda c: "+".join(map("-".join, c)) or "none")
def test_any_cables_in_and_any_machine_off_the_plan_is_the_best_the_rest_allows(cables):
    """Every combination of the four cables, with every machine on and with each one off."""
    nodes, links = fleet(cables)
    for weights_gb in (40, 150, 180, 250, 300, 400):
        for off in [()] + [(n,) for n in nodes]:
            hold(nodes, links, lab_model(weights_gb), off=off)


def test_an_exact_three_stage_request_does_not_shrink_after_a_laptop_goes_away():
    nodes, links = fleet(RING, ("m5", "m2max"))
    info = lab_model(150)  # the remaining two laptops can hold it, but a third was requested
    assert planner.plan_placement(nodes, links, info, max_stages=2)["mode"] == "pipeline"
    plan = planner.plan_placement(nodes, links, info, max_stages=3)
    assert plan["mode"] == "none"
    assert plan["reason"] == "no feasible plan: requested 3 stages but only 2 unified-memory nodes are available"


@pytest.mark.parametrize("requested", [0, -1])
def test_stage_counts_must_be_positive(requested):
    nodes, links = fleet(RING, LAPTOPS)
    info = lab_model(150)
    for plan in (planner.plan_placement, planner.plan_stream):
        assert plan(nodes, links, info, max_stages=requested) == {
            "mode": "none", "reason": "stage count must be a positive integer"}


def test_a_model_over_the_three_laptops_runs_at_the_lans_speed_while_they_are_in_a_row():
    """With three machines every pair is a hop of the ring, so the pair without a cable is always one of them."""
    nodes, links = fleet(ROW, LAPTOPS)
    plan, _ = hold(nodes, links, lab_model(180))
    assert sorted(ring_of(plan)) == sorted(LAPTOPS)
    assert hops(plan, links) == {ROW[0]: THUNDERBOLT_GBPS, ROW[1]: THUNDERBOLT_GBPS, CLOSING: LAN_GBPS}
    assert planner.ring_bottleneck(links, ring_of(plan)) == LAN_GBPS


@pytest.mark.parametrize("out", RING, ids="-".join)
def test_a_third_cable_puts_every_hop_on_thunderbolt_and_any_one_cable_out_puts_one_hop_on_the_lan(out):
    nodes, links = fleet(RING, LAPTOPS)
    info = lab_model(180)
    built, _ = hold(nodes, links, info)
    assert hops(built, links) == dict.fromkeys(RING, THUNDERBOLT_GBPS)

    _, now = fleet([c for c in RING if c != out], LAPTOPS)
    plan, _ = hold(nodes, now, info)
    assert stages_of(plan) == stages_of(built)  # no machine changes its layers
    assert hops(plan, now) == {**dict.fromkeys(RING, THUNDERBOLT_GBPS), out: LAN_GBPS}


@pytest.mark.parametrize("with_routes", [True, False])
def test_a_failed_pair_cannot_close_the_three_node_ring_even_with_a_stored_pin(with_routes):
    nodes, links = fleet(RING, LAPTOPS)
    info = lab_model(180)
    assert planner.plan_placement(nodes, links, info, max_stages=3)["mode"] == "pipeline"

    pair = next(p for p in links["pairs"] if (p["a"], p["b"]) == CLOSING)
    pair["error"] = "probe failed"
    if not with_routes:
        pair.pop("routes")
    assert planner.pinned_route(links, *CLOSING) is None
    assert planner.plan_placement(nodes, links, info, max_stages=3) == {
        "mode": "none", "reason": "no feasible plan: a boundary lacks a measured pinned route"}
    assert planner.plan_placement(nodes, links, lab_model(150), max_stages=2)["mode"] == "pipeline"


def test_the_laptops_alone_with_one_off_hold_what_the_other_two_have_memory_for():
    nodes, links = fleet(ROW, LAPTOPS)
    for off, holds_150 in (("m1max", ["m2max", "m5"]), ("m2max", []), ("m5", [])):
        plan, _ = hold(nodes, links, lab_model(150), off=[off])
        assert ring_of(plan) == holds_150, off
        too_big, _ = hold(nodes, links, lab_model(180), off=[off])
        assert too_big["reason"] == "no feasible plan: the candidate stages cannot hold the model in free memory"


@pytest.mark.parametrize("more, pair, gbps", [("m5", ["m5", "studio"], LAN_GBPS),
                                              ("spark", ["spark", "studio"], STUDIO_SPARK_GBPS)])
def test_a_two_machine_model_rides_the_100gbe_cable_only_if_spark_reports_more_memory_than_the_m5(more, pair, gbps):
    """What the planner does today, and not a fault: it takes memory before links (docs/placement.md). Studio is
    the largest. Next is the M5 Max or Spark, by less than a GiB, and only Spark has a cable to Studio."""
    nodes, links = fleet()
    nodes[more]["memory_total_bytes"] = max(MEMORY["m5"], MEMORY["spark"]) + 1
    plan, _ = hold(nodes, links, lab_model(150))
    assert ring_of(plan) == pair and set(hops(plan, links).values()) == {gbps}
    assert best_ring_gbps(links, ["studio", "spark"]) == STUDIO_SPARK_GBPS  # the cable is there either way

    without_m5, _ = hold(nodes, links, lab_model(150), off=["m5"])
    assert ring_of(without_m5) == ["spark", "studio"]


def test_a_model_that_needs_all_five_machines_has_no_plan_with_any_one_off():
    nodes, links = fleet()
    info = lab_model(400)
    plan, _ = hold(nodes, links, info)
    speeds = hops(plan, links)
    assert len(ring_of(plan)) == len(speeds) == len(MEMORY)
    assert {pair for pair, gbps in speeds.items() if gbps > LAN_GBPS} == set(AS_CABLED)  # each cable carries a hop
    for off in MEMORY:
        assert ring_of(hold(nodes, links, info, off=[off])[0]) == [], off
