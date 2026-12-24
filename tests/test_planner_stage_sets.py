"""plan_placement on clusters where its first choice of nodes cannot run: a
link that flapped between the two largest machines, a machine busy with
something else, links that do not join every pair. It used to try one set of
nodes per stage count, the largest; these pin that it now goes on to the sets
that can, and that nothing changes where the first set could.

Fake facts and links only, as in the other planner tests; the corpus is the
placement benchmark's pretend clusters.
"""
import pytest

from omarchy_cluster import placement_bench as pb
from omarchy_cluster import planner

GB = 10 ** 9
INFO = {"ref": "m", "layers": 40, "kv_layers": 40, "kv_heads": 8, "head_dim": 128, "hidden": 4096,
        "weights_bytes": 100 * GB}


def node(total_gb, free_gb):
    return {"unified_memory": True, "memory_total_bytes": total_gb * GB, "memory_free_bytes": free_gb * GB}


def route(i, gbps, **kw):
    r = {"a_iface": "if0", "a_ip": "10.0.%d.1" % i, "b_iface": "if0", "b_ip": "10.0.%d.2" % i, "media": "wired",
         "thunderbolt": False, "rdma_capable": False, "rtt_tcp_ms": 0.3, "rtt_udp_ms": 0.3, "gbps_a2b": gbps,
         "gbps_b2a": gbps, "latency_us": None, "path_mtu": None}
    r.update(kw)
    return r


def links(weights):
    return {"pairs": [{"a": a, "b": b, "pinned": route(i, g)} for i, ((a, b), g) in enumerate(weights.items())]}


def stages(nodes, lk, info=INFO, **kw):
    plan = planner.plan_placement(nodes, lk, info, **kw)
    return [s["node"] for s in plan.get("stages", [])], plan.get("reason")


# a 100 GB model: any two of these three hold it, none holds it alone
THREE = {"studio": node(128, 110), "m2": node(96, 80), "m1max": node(64, 55)}
ROUTED = {("studio", "m2"): 10.0, ("studio", "m1max"): 10.0, ("m2", "m1max"): 2.5}


def without(weights, *pairs):
    return {k: v for k, v in weights.items() if k not in pairs}


def test_the_two_largest_nodes_are_still_the_plan_when_they_can_run_it():
    assert stages(THREE, links(ROUTED)) == (["m2", "studio"], None)


def test_a_link_that_flapped_between_the_two_largest_nodes_moves_the_plan_to_the_next_pair():
    """This used to be "no feasible plan: a boundary lacks a measured pinned route": three stages need the
    flapped pair as well, and no other pair was looked at."""
    assert stages(THREE, links(without(ROUTED, ("studio", "m2")))) == (["m1max", "studio"], None)
    # and with the largest node cut off from both others, the two that are left
    cut_off = without(ROUTED, ("studio", "m2"), ("studio", "m1max"))
    assert stages(THREE, links(cut_off)) == (["m1max", "m2"], None)


def test_a_fourth_node_is_not_drawn_in_to_get_round_a_link_two_stages_can_avoid():
    """This used to come back as four stages through a 16 GB machine on a 1 Gb/s link."""
    nodes = dict(THREE, m1=node(16, 12))
    weights = without(ROUTED, ("studio", "m2"))
    weights.update({("studio", "m1"): 1.0, ("m2", "m1"): 1.0, ("m1max", "m1"): 1.0})
    assert stages(nodes, links(weights)) == (["m1max", "studio"], None)


@pytest.mark.parametrize("busy", ["m5", "studio"])
def test_a_large_node_that_is_busy_with_something_else_is_left_out_not_fatal(busy):
    """A node with no room for one layer was kept in every set of every size, so the answer used to be
    "the candidate stages cannot hold the model in free memory" while two free nodes could hold it."""
    nodes = {"m5": node(128, 110), "studio": node(127, 110), "m2": node(96, 80), "m1max": node(64, 55)}
    nodes[busy] = node(nodes[busy]["memory_total_bytes"] // GB, 1)
    lk = links({(a, b): 10.0 for a in nodes for b in nodes if a < b})
    other = "studio" if busy == "m5" else "m5"
    assert stages(nodes, lk) == (["m2", other], None)


def test_the_decode_tail_is_the_largest_eligible_node_of_whichever_set_is_chosen():
    lk = links(ROUTED)
    assert stages(THREE, lk, no_decode={"studio"}) == (["studio", "m2"], None)
    assert stages(THREE, links(without(ROUTED, ("studio", "m2"))), no_decode={"studio"}) == (["studio", "m1max"], None)
    only = without(ROUTED, ("studio", "m2"), ("studio", "m1max"))
    assert stages(THREE, links(only), no_decode={"studio"}) == (["m1max", "m2"], None)
    assert stages(THREE, lk, no_decode={"studio", "m2"}) == (["studio", "m1max"], None)
    assert stages(THREE, lk, no_decode=set(THREE)) == ([], "no decode-eligible nodes")


def test_an_exact_stage_count_looks_past_its_first_set_too():
    assert stages(THREE, links(without(ROUTED, ("studio", "m2"))), max_stages=2) == (["m1max", "studio"], None)
    got, why = stages(THREE, links(without(ROUTED, ("studio", "m2"))), max_stages=3)
    assert got == [] and "pinned route" in why  # three stages need every pair of the three


def test_an_explicit_stage_count_cannot_exceed_the_number_of_layers():
    info = dict(INFO, layers=2, kv_layers=2, weights_bytes=20 * GB)
    lk = links(ROUTED)
    assert stages(THREE, lk, info, max_stages=2)[0] == ["m2", "studio"]
    chosen, reason = stages(THREE, lk, info, max_stages=3)
    assert not chosen and "2 layers" in reason


def test_pipeline_table_labels_the_decode_tail_as_rank_zero():
    plan = planner.plan_placement(THREE, links(ROUTED), INFO, max_stages=3)
    rows = [line.split()[:3] for line in planner.plan_table(plan).splitlines() if line.startswith("  rank ")]
    assert rows == [["rank", str(rank), stage["node"]] for rank, stage in enumerate(reversed(plan["stages"]))]
    assert rows[0][2] == plan["decode_tail"]


def test_the_reason_names_what_is_missing():
    assert stages(THREE, links({}))[1] == "no feasible plan: a boundary lacks a measured pinned route"
    small = {name: node(64, 20) for name in THREE}
    assert stages(small, links(ROUTED))[1] == "no feasible plan: the candidate stages cannot hold the model in free memory"
    # nodes that could not hold it however they were joined: the links are not what is missing
    assert stages(small, links({}))[1] == "no feasible plan: the candidate stages cannot hold the model in free memory"


def test_the_search_is_bounded(monkeypatch):
    eight = {"n%d" % i: node(64, 58) for i in range(8)}  # any two hold the model; nothing joins them
    calls, real = [], planner.order_ring_by_links

    def counted(names, *args, **kw):
        calls.append(len(names))
        return real(names, *args, **kw)

    monkeypatch.setattr(planner, "order_ring_by_links", counted)
    assert stages(eight, links({}))[1] == "no feasible plan: a boundary lacks a measured pinned route"
    # per stage count: every set, up to the rings RING_ORDERS_PER_SIZE allows (7 sets of seven, 1 of eight);
    # the planner runs twice when it finds nothing (once more without the disk limit)
    assert [calls.count(k) for k in range(2, 9)] == [2 * n for n in (28, 56, 70, 56, 28, 7, 1)]
    del calls[:]
    monkeypatch.setattr(planner, "RING_ORDERS_PER_SIZE", 1)
    assert stages(THREE, links(without(ROUTED, ("studio", "m2"))))[0] == []  # one set per size: the old planner
    assert calls.count(2) == 2
    monkeypatch.setattr(planner, "RING_ORDERS_PER_SIZE", 5040)
    monkeypatch.setattr(planner, "STAGE_SETS_PER_SIZE", 1)
    assert stages(THREE, links(without(ROUTED, ("studio", "m2"))))[0] == []


def before(nodes, lk, info, ctx_tokens=planner.DEFAULT_CTX_TOKENS):
    """The stages plan_placement chose when it tried one set of nodes per stage count: the largest."""
    ranks = sorted(nodes, key=lambda n: nodes[n]["memory_total_bytes"])
    caps = {n: planner.max_layers(nodes[n]["memory_free_bytes"], info, ctx_tokens) for n in ranks}
    for k in range(1, len(ranks) + 1):
        if k == 1:
            whole = [n for n in sorted(ranks, key=lambda n: -nodes[n]["memory_free_bytes"]) if caps[n] >= info["layers"]]
            if whole:
                return whole[:1]
            continue
        chosen = planner.order_ring_by_links(ranks[-k:], lk, anchor=ranks[-1], anchor_at_end=True)
        if (planner.pinned_route(lk, chosen[-1], chosen[0]) is not None and min(caps[n] for n in chosen) >= 1
                and sum(caps[n] for n in chosen) >= info["layers"] and planner._boundaries(lk, chosen, info) is not None):
            return chosen
    return []


def corpus():
    for family in pb.FAMILIES:
        for seed in range(40):
            yield pb.cluster(seed, family)


def test_where_the_first_set_could_run_nothing_changed_and_elsewhere_the_plan_only_got_better():
    same = fewer = found = 0
    for c in corpus():
        nodes, lk, info = c["nodes"], c["links"], c["info"]
        old, new = before(nodes, lk, info), stages(nodes, lk, info)[0]
        where = (c["family"], c["seed"], old, new)
        if not old:
            found += bool(new)
        elif len(new) == len(old):
            assert new == old, where
            same += 1
        else:
            assert 0 < len(new) < len(old), where
            fewer += 1
    assert (same, fewer, found) == (151, 17, 7)


def test_every_plan_has_room_for_the_model_and_a_measured_route_on_every_hop_of_its_ring():
    plans = 0
    for c in corpus():
        nodes, lk, info = c["nodes"], c["links"], c["info"]
        plan = planner.plan_placement(nodes, lk, info)
        order = [s["node"] for s in plan.get("stages", [])]
        best = pb.best_pipeline(nodes, lk, info)
        where = (c["family"], c["seed"], order)
        assert (len(order) if order else None) == (best and best["stages"]), where  # the fewest stages any set can run
        if not order:
            continue
        plans += 1
        caps = [planner.max_layers(nodes[n]["memory_free_bytes"], info) for n in order]
        assert len(set(order)) == len(order) and min(caps) >= 1 and sum(caps) >= info["layers"], where
        assert plan["decode_tail"] == order[-1]
        assert nodes[order[-1]]["memory_total_bytes"] == max(nodes[n]["memory_total_bytes"] for n in order), where
        if len(order) > 1:
            for i, n in enumerate(order):  # the hop home too
                hop = planner.pinned_route(lk, n, order[(i + 1) % len(order)])
                assert hop is not None and hop["gbps_a2b"] and hop["gbps_b2a"], where
        for b in plan["boundaries"]:  # a boundary reports the route in use now, its path MTU with it
            hop = planner.pinned_route(lk, b["from"], b["to"])
            assert (b["path_mtu"], b["latency_us"]) == (hop["path_mtu"], hop["latency_us"]), where
    assert plans == 175


def test_a_boundary_follows_a_stale_pin_to_the_route_that_still_works_and_reports_that_routes_mtu():
    """The pin was a RoCE cable at path MTU 4096; it lost one direction after it was stored. The pair's
    network route carries on, and the boundary no longer claims an MTU or a microsecond latency."""
    two = {"a": node(96, 80), "b": node(96, 80)}
    cable = route(0, 46.0, rdma_capable=True, latency_us=7.0, path_mtu=4096)
    lan = route(1, 2.35)
    lk = {"pairs": [{"a": "a", "b": "b", "routes": [cable, lan], "pinned": cable}]}
    plan = planner.plan_placement(two, lk, INFO)
    assert [(b["gbps"], b["path_mtu"], b["latency_us"]) for b in plan["boundaries"]] == [(46.0, 4096, 7.0)]
    cable["gbps_b2a"] = None
    plan = planner.plan_placement(two, lk, INFO)
    assert [(b["gbps"], b["path_mtu"], b["latency_us"]) for b in plan["boundaries"]] == [(2.35, None, None)]
    lan["gbps_a2b"] = None
    assert planner.plan_placement(two, lk, INFO)["reason"] == "no feasible plan: a boundary lacks a measured pinned route"
