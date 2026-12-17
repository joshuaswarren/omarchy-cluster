"""The planner closes its ring over the strongest cycle and refuses an unrouted closing hop.

A pipeline or streamed plan is a ring: the last stage sends its tokens back to the first, so
the plan runs at its slowest hop and the hop home costs as much as any other. These tests
drive `plan_placement` and `plan_stream` with fake node facts and links (no agents, no
devices) and check the order they return and the plans they refuse.
"""
import itertools

import pytest

from omarchy_cluster import planner


def _route(a_ip, b_ip, gbps):
    return {"a_iface": "if0", "a_ip": a_ip, "b_iface": "if0", "b_ip": b_ip,
            "media": "wired", "thunderbolt": False, "rdma_capable": True,
            "rtt_tcp_ms": None, "rtt_udp_ms": None,
            "gbps_a2b": gbps, "gbps_b2a": gbps, "latency_us": 10.0, "path_mtu": 1024}


def _links(weights):
    """Pinned routes from {(a, b): Gb/s}; every pair gets its own link-local address pair."""
    return {"pairs": [
        {"a": a, "b": b, "pinned": _route(f"169.254.{i}.1", f"169.254.{i}.2", gbps)}
        for i, ((a, b), gbps) in enumerate(weights.items())]}


def _facts(read_bps, mem_total):
    return {"unified_memory": True, "memory_total_bytes": mem_total,
            "memory_free_bytes": 12 * 10**8, "model_volume_read_bps": read_bps,
            "model_volume_free_bytes": 200 * 10**9}


def _info():
    return {"ref": "m", "layers": 8, "kv_layers": 8, "kv_heads": 8, "head_dim": 128,
            "hidden": 2048, "weights_bytes": 2 * 10**9, "dense_bytes_per_layer": 10**8,
            "expert_bytes": 5 * 10**7, "moe_layers": 8, "experts": 8, "top_k": 2,
            "prunes_tables": True, "embed_bytes": 10**8, "head_bytes": 10**7}


# three nodes: the decode tail holds the most memory and the fastest storage
NODES3 = {"tail": _facts(3 * 10**9, 24 * 10**8),
          "x": _facts(3 * 10**9, 22 * 10**8),
          "y": _facts(2.5 * 10**9, 20 * 10**8)}
TRIANGLE = {("tail", "x"): 100.0, ("tail", "y"): 50.0, ("x", "y"): 20.0}

# four nodes: the decode tail is `head`, the embedding rank is `embed`, two ranks between them
NODES4 = {"head": _facts(3 * 10**9, 24 * 10**8),
          "mid1": _facts(3 * 10**9, 22 * 10**8),
          "mid2": _facts(2.5 * 10**9, 20 * 10**8),
          "embed": _facts(0.4 * 10**9, 19 * 10**8)}
SQUARE = {("head", "mid1"): 100.0, ("head", "mid2"): 50.0, ("head", "embed"): 30.0,
          ("mid1", "mid2"): 20.0, ("mid1", "embed"): 40.0, ("mid2", "embed"): 10.0}


def _without(weights, pair):
    return {k: v for k, v in weights.items() if k != pair}


def test_plan_stream_closes_the_ring_on_its_strongest_cycle():
    links = _links(SQUARE)
    plan = planner.plan_stream(NODES4, links, _info())
    assert plan["mode"] == "stream"
    order = [s["node"] for s in plan["stages"]]
    assert order[0] == "head" and order[-1] == "embed"
    # the best cycle by enumeration, the two ends fixed
    best = max(planner.ring_bottleneck(links, ["head", *perm, "embed"])
               for perm in itertools.permutations(["mid1", "mid2"]))
    assert planner.ring_bottleneck(links, order) == best == 20.0
    # chaining each rank to its best neighbour would have left the 10 Gb/s hop in the ring
    chain = planner.order_by_links(list(NODES4), links, anchor="head", keep_last="embed")
    assert planner.ring_bottleneck(links, chain) == 10.0


def test_plan_placement_closes_the_ring_on_its_strongest_cycle():
    links = _links(SQUARE)
    plan = planner.plan_placement(NODES4, links, _info(), max_stages=4)
    assert plan["mode"] == "pipeline"
    order = [s["node"] for s in plan["stages"]]
    best = max(planner.ring_bottleneck(links, [*perm, order[-1]])
               for perm in itertools.permutations(order[:-1]))
    assert planner.ring_bottleneck(links, order) == best


def test_plan_stream_refuses_a_ring_whose_last_rank_cannot_reach_rank_0():
    # every neighbouring pair of the open chain has a route: only the hop home is missing,
    # which the chain check never looks at
    plan = planner.plan_stream(NODES3, _links(_without(TRIANGLE, ("tail", "y"))), _info())
    assert plan["mode"] == "none"
    assert "no route back to rank 0" in plan["reason"]


def test_plan_stream_accepts_the_same_ring_once_the_hop_home_has_a_route():
    plan = planner.plan_stream(NODES3, _links(TRIANGLE), _info())
    assert plan["mode"] == "stream"
    order = [s["node"] for s in plan["stages"]]
    assert planner.pinned_route(_links(TRIANGLE), order[-1], order[0]) is not None


def test_plan_placement_refuses_a_ring_whose_last_stage_cannot_reach_the_first():
    # three stages are needed here; with the tail-y pair unrouted no order of the free
    # stages closes the ring over a measured hop
    links = _links(_without(TRIANGLE, ("tail", "y")))
    plan = planner.plan_placement(NODES3, links, _info(), max_stages=3)
    assert plan["mode"] == "none"
    assert "pinned route" in plan["reason"]


def test_plan_placement_still_runs_a_two_stage_ring_over_its_one_routed_pair():
    # the refusal above is specific to the unrouted closing hop: two stages share one
    # routed pair in both directions, so that ring closes
    links = _links(_without(TRIANGLE, ("tail", "y")))
    plan = planner.plan_placement(NODES3, links, _info(), max_stages=2)
    assert plan["mode"] == "pipeline"
    assert [s["node"] for s in plan["stages"]] == ["x", "tail"]


@pytest.mark.parametrize("missing", list(TRIANGLE))
def test_a_returned_pipeline_always_has_a_routed_closing_hop(missing):
    links = _links(_without(TRIANGLE, missing))
    for max_stages in (2, 3):
        plan = planner.plan_placement(NODES3, links, _info(), max_stages=max_stages)
        if plan["mode"] != "pipeline":
            continue
        order = [s["node"] for s in plan["stages"]]
        assert planner.pinned_route(links, order[-1], order[0]) is not None, (missing, order)
