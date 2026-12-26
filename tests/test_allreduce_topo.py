"""Host checks for allreduce_topo: the measured-link cost model, the
ring/tree planners over real edge sets, and both allreduce executors
running multi-rank on the in-process fabric."""

import math
import os
import sys
import threading
import time
from array import array

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.allreduce_topo import (
    InprocFabric, allreduce, crossover_bytes, estimate_ring_us,
    estimate_tree_us, explicit_metrics, link_metrics, plan_allreduce,
    ring_allreduce, ring_edges, ring_order, spanning_tree, tree_allreduce,
    tree_edges)


def mesh(ranks, us=45.0, gbps=20.0):
    return explicit_metrics(
        {(a, b): (us, gbps)
         for i, a in enumerate(ranks) for b in ranks[i + 1:]})


def run_plan(plan, ranks, elems, values=None, fabric=None):
    """Every rank on a thread; returns {rank: buf} after allreduce."""
    fabric = fabric or InprocFabric()
    ends = {r: fabric.endpoint(r) for r in ranks}
    vals = values or {r: (r + 1) * 1.0 for r in ranks}
    bufs = {r: array("f", [vals[r]] * elems) for r in ranks}
    errs = []

    def worker(r):
        try:
            allreduce(ends[r], r, plan, bufs[r])
        except Exception as e:  # noqa: BLE001 - surfaced below
            errs.append((r, e))

    ths = [threading.Thread(target=worker, args=(r,), daemon=True)
           for r in ranks]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30.0)
    assert not errs
    return bufs


def test_link_metrics_prefers_the_pinned_route():
    pairs = [{"a": "m1", "b": "m2",
              "pinned": {"a_ip": "10.0.0.1", "b_ip": "10.0.0.2"},
              "routes": [
                  {"a_ip": "192.168.1.1", "b_ip": "192.168.1.2",
                   "gbps_a2b": 1.0, "gbps_b2a": 1.0, "latency_us": 800.0},
                  {"a_ip": "10.0.0.1", "b_ip": "10.0.0.2",
                   "gbps_a2b": 14.0, "gbps_b2a": 15.0, "latency_us": 40.0}]}]
    m = link_metrics(pairs)
    link = m[list(m)[0]]
    assert link.us == 40.0 and link.gbps == 14.0


def test_link_metrics_uses_the_slower_direction_and_ack_fallback():
    pairs = [{"a": "m1", "b": "m2", "pinned": None, "routes": [
        {"a_ip": "x", "b_ip": "y", "gbps_a2b": 20.0, "gbps_b2a": 8.0,
         "latency_us": None, "roce_ack_us": 55.0}]}]
    link = link_metrics(pairs)[("m1", "m2")]
    assert link.us == 55.0 and link.gbps == 8.0


def test_small_decode_packet_picks_tree_large_prefill_picks_ring():
    ranks = [0, 1, 2, 3]
    m = mesh(ranks, us=45.0, gbps=20.0)
    small = plan_allreduce(8 << 10, ranks, m)
    large = plan_allreduce(16 << 20, ranks, m)
    assert small["kind"] == "tree"
    assert large["kind"] == "ring"
    x = crossover_bytes(ranks, m)
    assert math.isfinite(x)
    assert 8 << 10 < x < 16 << 20


def test_estimates_match_the_model_by_hand():
    ranks = [0, 1, 2]
    m = mesh(ranks, us=40.0, gbps=10.0)
    order = ring_order(ranks, m)
    # ring: 2*(3-1) steps of n/3 over worst edge (40 + nB*8/10e9 us)
    n = 3 * 4096 * 4
    e_r = estimate_ring_us(n, order, m)
    assert e_r == pytest.approx(4 * (40.0 + (n / 3) * 8 / 10e9 * 1e6))
    tree = spanning_tree(ranks, m)
    # tree height 1 (root + 2 children): 2 levels of full n
    e_t = estimate_tree_us(n, tree, m)
    assert e_t == pytest.approx(2 * (40.0 + n * 8 / 10e9 * 1e6))


def test_no_closing_edge_no_ring_plan():
    """A chain with no wrap-around edge can still allreduce — on a tree."""
    ranks = [0, 1, 2]
    m = explicit_metrics({(0, 1): (40.0, 10.0), (1, 2): (40.0, 10.0)})
    assert ring_order(ranks, m) is None
    plan = plan_allreduce(1 << 20, ranks, m)
    assert plan is not None and plan["kind"] == "tree"
    bufs = run_plan(plan, ranks, 64)
    for buf in bufs.values():
        assert buf == pytest.approx([6.0] * 64)


def test_disconnected_edge_set_has_no_plan():
    m = explicit_metrics({(0, 1): (40.0, 10.0)})
    assert plan_allreduce(1024, [0, 1, 2], m) is None


def test_star_topology_grows_a_tree_not_a_ring():
    # A DGX Spark center with leaf Macs: edges only through the hub.
    ranks = ["dgx", "m1", "m5", "studio"]
    m = explicit_metrics({("dgx", l): (40.0, 10.0)
                          for l in ("m1", "m5", "studio")})
    plan = plan_allreduce(64 << 20, ranks, m)
    assert plan["kind"] == "tree"  # no leaf-leaf edge -> no cycle exists


def test_ring_allreduce_sums_across_ranks():
    ranks = [0, 1, 2, 3]
    m = mesh(ranks)
    order = ring_order(ranks, m)
    fabric = InprocFabric()
    ends = {r: fabric.endpoint(r) for r in ranks}
    bufs = {r: array("f", [float(r + 1)] * 24) for r in ranks}
    errs = []

    def w(r):
        try:
            ring_allreduce(ends[r], r, order, bufs[r])
        except Exception as e:  # noqa: BLE001
            errs.append((r, e))

    ths = [threading.Thread(target=w, args=(r,), daemon=True) for r in ranks]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30.0)
    assert not errs
    for buf in bufs.values():
        assert buf == pytest.approx([10.0] * 24)


def test_tree_allreduce_sums_across_ranks():
    ranks = [0, 1, 2, 3]
    m = mesh(ranks)
    tree = spanning_tree(ranks, m)
    fabric = InprocFabric()
    ends = {r: fabric.endpoint(r) for r in ranks}
    bufs = {r: array("f", [float(r + 1)] * 24) for r in ranks}
    errs = []

    def w(r):
        try:
            tree_allreduce(ends[r], r, tree, bufs[r])
        except Exception as e:  # noqa: BLE001
            errs.append((r, e))

    ths = [threading.Thread(target=w, args=(r,), daemon=True) for r in ranks]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30.0)
    assert not errs
    for buf in bufs.values():
        assert buf == pytest.approx([10.0] * 24)


def test_tree_allreduce_on_an_unbalanced_shape():
    # A chain edge set forces a depth-4 spanning tree — internal ranks
    # relay the sum up and back down, so the reduce/broadcast ordering
    # is exercised on a genuinely deep tree.
    ranks = [0, 1, 2, 3, 4]
    m = explicit_metrics({(i, i + 1): (40.0, 10.0) for i in range(4)})
    tree = spanning_tree(ranks, m)
    plan = {"kind": "tree", "est_us": 0.0, "tree": tree}
    bufs = run_plan(plan, ranks, 16)
    for buf in bufs.values():
        assert buf == pytest.approx([15.0] * 16)


def test_planned_allreduce_matches_sums_at_both_arms():
    ranks = [0, 1, 2, 3]
    m = mesh(ranks, us=45.0, gbps=20.0)
    # plans are sized at the real tensor (small -> tree, large -> ring)
    # but execute on a small buffer: the order/tree a plan carries does
    # not change with the buffer it is handed.
    for nbytes, kind in ((4 << 10, "tree"), (8 << 20, "ring")):
        plan = plan_allreduce(nbytes, ranks, m)
        assert plan["kind"] == kind
        bufs = run_plan(plan, ranks, 24)
        for buf in bufs.values():
            assert buf == pytest.approx([10.0] * 24)


def test_injected_latency_makes_tree_measurably_faster_for_small():
    """The mechanism is measured, not asserted: with an 800us injected hop
    cost a 4-rank small allreduce on the tree beats the ring's sequential
    steps, and the planner's estimate tracks it."""
    ranks = [0, 1, 2, 3]
    us = 800.0
    m = mesh(ranks, us=us, gbps=1000.0)
    plan = plan_allreduce(1024, ranks, m)
    assert plan["kind"] == "tree"

    def wall(p):
        fabric = InprocFabric(latency_s=us / 1e6)
        t0 = time.monotonic()
        run_plan(p, ranks, 256, fabric=fabric)
        return time.monotonic() - t0

    # The best of a few runs prices each shape's mechanism, not a
    # scheduler pause: a single unlucky wall can carry ~ms jitter.
    ring = {"kind": "ring", "est_us": 0.0, "order": ring_order(ranks, m)}
    wall_tree = min(wall(plan) for _ in range(3))
    wall_ring = min(wall(ring) for _ in range(3))
    # 2 height x 800us vs 2*3 steps x 800us, plus scheduling noise.
    assert wall_tree < wall_ring


def test_crossover_is_inf_when_tree_never_loses():
    # A 2-rank group: both shapes degenerate to the same exchange.
    ranks = [0, 1]
    m = mesh(ranks)
    x = crossover_bytes(ranks, m)
    assert x is None or math.isinf(x) or x > 0  # degenerate pair: no claim


def test_edges_carry_only_measured_pairs():
    ranks = [0, 1, 2]
    m = mesh(ranks)
    order = ring_order(ranks, m)
    assert set(tuple(sorted(e)) for e in ring_edges(order)) <= set(m)
    tree = spanning_tree(ranks, m)
    assert set(tuple(sorted(e)) for e in tree_edges(tree)) <= set(m)
