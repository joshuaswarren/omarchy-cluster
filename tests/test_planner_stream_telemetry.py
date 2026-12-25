"""Link-aware stage ordering and stream-telemetry placement (issues: auto-optimise
placement so the hottest work lands on the fastest silicon and links).

Offline: fake node facts and links, no agents or devices. Facts are sized in the
streaming regime: ~1.2 GB free against 8 experts x 50 MB over an 8-layer dense
part of 100 MB, so the marginal streamed bytes per extra layer are real.
expert_hit_rate in these tests is the ORTHOGONAL I/O-cache hit rate (page cache /
device read cache on top of residency), not the residency rate."""
import itertools
import math

import pytest

from omarchy_cluster import planner


def route(a_ip, b_ip, gbps=100.0, latency_us=6.96, mtu=1024):
    return {"a_iface": "cx0", "a_ip": a_ip, "b_iface": "cx0", "b_ip": b_ip,
            "media": "wired", "thunderbolt": False, "rdma_capable": True,
            "rtt_tcp_ms": None, "rtt_udp_ms": None,
            "gbps_a2b": gbps, "gbps_b2a": gbps,
            "latency_us": latency_us, "path_mtu": mtu}


LINKS = {"pairs": [
    {"a": "studio", "b": "spark", "pinned": route("169.254.162.115", "169.254.162.106", 100.0, 6.96)},
    {"a": "studio", "b": "m2max", "pinned": route("169.254.1.1", "169.254.1.2", 50.0, 100.0)},
    {"a": "studio", "b": "m1max", "pinned": route("169.254.1.1", "169.254.1.3", 30.0, 120.0)},
    {"a": "spark", "b": "m2max", "pinned": route("169.254.162.106", "169.254.1.2", 20.0, 130.0)},
    {"a": "spark", "b": "m1max", "pinned": route("169.254.162.106", "169.254.1.3", 40.0, 140.0)},
    {"a": "m2max", "b": "m1max", "pinned": route("169.254.1.2", "169.254.1.3", 10.0, 150.0)},
]}


def facts(read_bps, mem_total, mem_free=12 * 10**8):
    return {"unified_memory": True,
            "memory_total_bytes": mem_total,
            "memory_free_bytes": mem_free,
            "model_volume_read_bps": read_bps,
            "model_volume_free_bytes": 200 * 10**9}


NODES = {"studio": facts(3 * 10**9, 24 * 10**8),
         "spark": facts(3 * 10**9, 22 * 10**8),
         "m2max": facts(2.5 * 10**9, 20 * 10**8),
         "m1max": facts(0.4 * 10**9, 19 * 10**8)}


def _info():
    return {"ref": "m", "layers": 8, "kv_layers": 8, "kv_heads": 8, "head_dim": 128,
            "hidden": 2048, "weights_bytes": 2 * 10**9,
            "dense_bytes_per_layer": 10**8,
            "expert_bytes": 5 * 10**7, "moe_layers": 8, "experts": 8, "top_k": 2,
            "prunes_tables": True, "embed_bytes": 10**8, "head_bytes": 10**7}


def test_order_by_links_chains_the_fastest_route_first():
    out = planner.order_by_links(["m1max", "m2max", "spark", "studio"], LINKS, anchor="studio")
    assert out[0] == "studio"
    # studio->spark is 100 Gb/s / 6.96 us, studio->m2max 50 Gb/s, studio->m1max 30 Gb/s
    assert out[1] == "spark"
    # then spark->m1max 40 Gb/s beats spark->m2max 20 Gb/s and m1max->m2max 10 Gb/s
    assert out[2:] == ["m1max", "m2max"]


def test_order_by_links_anchor_at_end_is_the_pipeline_decode_tail():
    out = planner.order_by_links(["m1max", "m2max", "spark", "studio"], LINKS,
                                 anchor="studio", anchor_at_end=True)
    assert out[-1] == "studio"
    # predecessors of studio: spark 100 Gb/s beats m2max 50 and m1max 30
    assert out[-2] == "spark"
    # predecessors of spark: m2max 20 vs m1max 40 -> m1max
    assert out[:-2] == ["m2max", "m1max"]


def test_order_by_links_without_routes_keeps_the_list_order():
    out = planner.order_by_links(["a", "b", "c"], {"pairs": []}, anchor="a")
    assert out == ["a", "b", "c"]


def test_plan_stream_pins_the_decode_tail_on_the_fastest_storage():
    nodes = {"studio": facts(3 * 10**9, 24 * 10**8),
             "spark": facts(3 * 10**9, 22 * 10**8),
             "slow-usb": facts(0.05 * 10**9, 24 * 10**8)}
    links = {**LINKS, "pairs": LINKS["pairs"] + [
        {"a": "studio", "b": "slow-usb", "pinned": route("169.254.1.1", "169.254.1.4", 2.0, 500.0)},
        {"a": "spark", "b": "slow-usb", "pinned": route("169.254.162.106", "169.254.1.4", 1.0, 600.0)},
    ]}
    plan = planner.plan_stream(nodes, links, _info())
    assert plan["mode"] == "stream"
    # studio and spark measure 3 GB/s, slow-usb 0.05 GB/s: the decode tail
    # (rank 0, which streams and answers every token) must not be the USB node
    assert plan["decode_tail"] == "studio"


def test_plan_stream_orders_stages_by_their_links():
    plan = planner.plan_stream(NODES, LINKS, _info())
    assert plan["mode"] == "stream"
    order = [s["node"] for s in plan["stages"]]
    # the decode tail (studio, fastest storage) stays rank 0; the embedding rank
    # (m1max) is pinned last; the middle ranks chain by their best measured links
    assert order[0] == "studio" and order[-1] == "m1max"
    assert set(order) == set(NODES)


def test_plan_stream_feeds_measured_telemetry_into_the_split():
    plain = planner.plan_stream(NODES, LINKS, _info())
    assert plain["mode"] == "stream"
    hot = {**NODES, "spark": {**NODES["spark"], "stream_ms_per_layer": 20.0,
                              "expert_hit_rate": 0.9}}
    with_tel = planner.plan_stream(hot, LINKS, _info())
    assert with_tel["mode"] == "stream"
    plain_split = dict(zip([s["node"] for s in plain["stages"]], plain["split"]))
    tel_split = dict(zip([s["node"] for s in with_tel["stages"]], with_tel["split"]))
    # spark's 20 ms/layer makes it the worst streamed rank untelemetered; the
    # 90 % hit rate cuts its effective read to a tenth, so layers move onto it
    assert plain_split["spark"] < tel_split["spark"]
    stage = next(s for s in with_tel["stages"] if s["node"] == "spark")
    assert stage["stream_ms_per_layer"] == 20.0 and stage["expert_hit_rate"] == 0.9


def test_choose_stream_split_hit_rate_attracts_layers():
    layer_ms = [0.0, 20.0]
    free = [12 * 10**8, 12 * 10**8]
    caps = [8, 8]
    read = [10**9, 10**9]
    info = _info()
    base = planner.choose_stream_split(layer_ms, free, caps, read, info)
    biased = planner.choose_stream_split(layer_ms, free, caps, read, info,
                                         hit_rates=[None, 0.9])
    # rank 1 measures 20 ms/layer and rank 0 misses everything it streams: rank 0
    # wins the streaming layers untelemetered. With a measured 90 % hit rate on
    # rank 1 its effective read is a tenth of the misses, and once the marginal
    # miss bytes pass ~22 ms the layers move onto rank 1
    assert base[0] > base[1]
    assert biased[1] > base[1]


def test_choose_stream_split_hit_rate_is_clamped_and_none_safe():
    info = _info()
    args = ([0.0, 20.0], [12 * 10**8, 12 * 10**8], [8, 8], [10**9, 10**9], info)
    base = planner.choose_stream_split(*args)
    clamped = planner.choose_stream_split(*args, hit_rates=[1.5, None])
    honest = planner.choose_stream_split(*args, hit_rates=[1.0, None])
    # a clamped 1.5 hit rate must behave exactly like the honest 1.0
    assert clamped == honest
    # an unmeasured rank keeps the miss-everything default: identical to base
    unmeasured = planner.choose_stream_split(*args, hit_rates=[None, None])
    assert unmeasured == base


def test_plan_placement_pipeline_orders_stages_for_the_ring():
    nodes = {n: facts(read, mem) for n, read, mem in
             (("studio", 3 * 10**9, 24 * 10**8),
              ("spark", 3 * 10**9, 22 * 10**8),
              ("m2max", 2.5 * 10**9, 20 * 10**8),
              ("m1max", 0.4 * 10**9, 19 * 10**8))}
    plan = planner.plan_placement(nodes, LINKS, _info(), max_stages=4)
    assert plan["mode"] == "pipeline"
    order = [s["node"] for s in plan["stages"]]
    # the decode tail is the largest-memory node and stays last; the ring it closes runs
    # at its slowest hop, so the other stages take the order whose closed cycle (last stage
    # sends back to the first) has the highest weakest hop. Chaining each stage to its best
    # neighbour left a 10 Gb/s pair in the ring; the best cycle never uses it.
    assert order[-1] == max(nodes, key=lambda n: nodes[n]["memory_total_bytes"])
    assert sorted(order) == sorted(nodes)
    best = max(planner.ring_bottleneck(LINKS, [*perm, order[-1]])
               for perm in itertools.permutations(order[:-1]))
    hops = planner.ring_hops(LINKS, order)
    assert min(hops) == best == 20.0 and sum(hops) == 140.0



def test_plan_stream_treats_a_bogus_read_rate_as_unmeasured():
    # model_volume_read_bps is remote telemetry: a node reporting a negative,
    # non-numeric or non-finite rate used to feed it into the split's divide
    # and the stage receipt's stream_ms_per_token - a negative rate made the
    # broken rank look infinitely fast, a NaN made it unschedulable. Either is
    # treated like the missing-report default, so studio's honest 3 GB/s
    # still wins the decode tail.
    for bogus in (-4 * 10**9, float("nan"), float("inf"), "fast"):
        nodes = {**NODES, "spark": {**NODES["spark"], "model_volume_read_bps": bogus}}
        plan = planner.plan_stream(nodes, LINKS, _info())
        assert plan["mode"] == "stream"
        spark = next(s for s in plan["stages"] if s["node"] == "spark")
        assert math.isfinite(spark["stream_ms_per_token"])
        assert spark["stream_ms_per_token"] >= 0
        assert plan["decode_tail"] == "studio"


def test_plan_stream_treats_bogus_layer_and_hit_telemetry_as_unmeasured():
    # stream_ms_per_layer and expert_hit_rate are the same remote telemetry:
    # a negative layer cost or a NaN hit rate used to poison step_ms the same
    # way — `or 0.0` keeps nan and min(max(nan, 0), 1) keeps nan, so the
    # broken rank's step never compared honestly.
    for key in ("stream_ms_per_layer", "expert_hit_rate"):
        for bogus in (-3.0, float("nan"), float("inf"), "hot"):
            nodes = {**NODES, "spark": {**NODES["spark"], key: bogus}}
            plan = planner.plan_stream(nodes, LINKS, _info())
            assert plan["mode"] == "stream", (key, bogus)
            for stage in plan["stages"]:
                assert math.isfinite(stage["stream_ms_per_token"])
                assert stage["stream_ms_per_token"] >= 0
