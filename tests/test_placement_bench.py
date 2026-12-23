"""The placement benchmark: its pretend clusters repeat, its pipeline verdicts
agree with a search of every set of nodes, and its tensor-parallel model does
the arithmetic its docstring states. Nothing here measures a machine."""
import json

import pytest

from omarchy_cluster import placement_bench as pb
from omarchy_cluster import planner, probe
from omarchy_cluster import rank as rank_mod

GB = 10 ** 9
INFO = {"ref": "m", "layers": 40, "kv_layers": 40, "kv_heads": 8, "head_dim": 128, "hidden": 4096,
        "weights_bytes": 100 * GB}


def node(total_gb, free_gb):
    return {"unified_memory": True, "memory_total_bytes": total_gb * GB, "memory_free_bytes": free_gb * GB}


def route(i, gbps, **kw):
    r = {"a_iface": "if%d" % i, "a_ip": "10.0.%d.1" % i, "b_iface": "if%d" % i, "b_ip": "10.0.%d.2" % i,
         "media": "wired", "eligible_for_decode": True, "thunderbolt": False, "rdma_capable": False,
         "rtt_tcp_ms": 0.3, "rtt_udp_ms": 0.3, "gbps_a2b": gbps, "gbps_b2a": gbps, "latency_us": None,
         "path_mtu": None}
    r.update(kw)
    return r


def roce(i, gbps=9.4, mtu=1024):
    return route(i, gbps, rdma_capable=True, latency_us=7.0, path_mtu=mtu)


def pair(a, b, *routes):
    return {"a": a, "b": b, "routes": list(routes), "pinned": probe.pin_pair(list(routes))}


@pytest.fixture(scope="module")
def report():
    """The benchmark as documented: 40 seeds of every family."""
    return pb.run(seeds=40)


# ---- the pretend clusters ----

def test_a_seed_names_one_cluster_and_the_families_are_what_they_say():
    for family in pb.FAMILIES:
        assert json.dumps(pb.cluster(7, family), sort_keys=True) == json.dumps(pb.cluster(7, family), sort_keys=True)
        assert pb.cluster(7, family) != pb.cluster(8, family)
    with pytest.raises(ValueError, match="unknown family"):
        pb.cluster(0, "ring")
    kinds = {family: set() for family in pb.FAMILIES}
    for family in pb.FAMILIES:
        for seed in range(40):
            c = pb.cluster(seed, family)
            names = sorted(c["nodes"])
            assert 3 <= len(names) <= 7
            routed = {frozenset((p["a"], p["b"])) for p in c["links"]["pairs"] if planner.pinned_route(c["links"], p["a"], p["b"])}
            every = len(names) * (len(names) - 1) // 2
            kinds[family].add("all routed" if len(routed) == every else "some unrouted")
            for p in c["links"]["pairs"]:
                for r in p["routes"]:
                    assert r["path_mtu"] in ((1024, 4096) if r["rdma_capable"] else (None,))
            if family == "lan":
                assert all(len(p["routes"]) == 1 and not p["routes"][0]["rdma_capable"] for p in c["links"]["pairs"])
            if family == "busy":
                assert min(f["memory_free_bytes"] / f["memory_total_bytes"] for f in c["nodes"].values()) <= 0.03
            if family == "flapped":  # the stored pin of the two largest nodes went stale after it was stored
                big = sorted(names, key=lambda n: (-c["nodes"][n]["memory_total_bytes"], n))[:2]
                stored = next(p for p in c["links"]["pairs"] if {p["a"], p["b"]} == set(big))
                assert probe.measured_gbps(stored["pinned"]) == 0.0
    assert kinds["lan"] == kinds["cabled"] == kinds["busy"] == {"all routed"}
    assert kinds["flapped"] == kinds["sparse"] == {"all routed", "some unrouted"}


def test_the_report_is_the_same_on_every_run_and_holds_no_clock_unless_asked():
    one, two = pb.run(seeds=6), pb.run(seeds=6)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    assert "plan_ms" not in json.dumps(one)
    timed = pb.run(seeds=2, families=("flapped",), timed=True, repeats=2)
    assert all(s["plan_ms"] >= 0 for s in timed["scenarios"]) and "plan_ms_median" in timed["pipeline"]["all"]
    for s in timed["scenarios"]:
        s.pop("plan_ms")
    assert timed["scenarios"] == pb.run(seeds=2, families=("flapped",))["scenarios"]


# ---- pipeline placement ----

def test_the_search_of_every_set_finds_the_fewest_stages_and_the_best_ring_of_that_size():
    nodes = {"a": node(128, 110), "b": node(96, 80), "c": node(64, 55), "d": node(16, 12)}
    slow, fast = route(0, 1.0), route(1, 20.0)
    links = {"pairs": [pair("a", "b", slow), pair("b", "c", fast), pair("a", "d", slow)]}
    assert pb.best_pipeline(nodes, links, INFO) == {"stages": 2, "gbps": 20.0}  # b + c, not the two largest
    assert pb.best_pipeline(nodes, {"pairs": []}, INFO) is None
    assert pb.best_pipeline({"a": node(192, 180)}, {"pairs": []}, INFO) == {"stages": 1, "gbps": None}
    # three stages: the best ring is the one whose weakest hop is highest, wherever it starts
    small = {n: node(64, 40) for n in "abcd"}  # 14 of the 40 layers each
    ring = {"pairs": [pair("a", "b", route(0, 9.0)), pair("b", "c", route(1, 8.0)), pair("a", "c", route(2, 7.0)),
                      pair("c", "d", route(3, 20.0)), pair("a", "d", route(4, 20.0)), pair("b", "d", route(5, 1.0))]}
    assert pb.best_pipeline(small, ring, INFO) == {"stages": 3, "gbps": 7.0}


def test_the_planner_is_judged_against_that_search(monkeypatch):
    nodes = {"a": node(128, 110), "b": node(96, 80), "c": node(64, 55)}
    links = {"pairs": [pair("a", "b", route(0, 1.0)), pair("a", "c", route(1, 1.0)), pair("b", "c", roce(2, 46.0, 4096))]}
    got = pb.judge_pipeline(nodes, links, INFO)
    assert (got["verdict"], got["stages"], got["fewest_stages"]) == ("best", ["b", "a"], 2)
    assert (got["gbps"], got["best_gbps"], got["path_mtu"]) == (1.0, 46.0, [None])  # memory first: a weaker ring than b + c
    none = pb.judge_pipeline(nodes, {"pairs": []}, INFO)
    assert (none["verdict"], none["stages"], none["fewest_stages"]) == ("none", [], None)
    # a planner that finds nothing where a set could run counts as a miss, one with a longer ring as more stages
    monkeypatch.setattr(planner, "plan_placement", lambda *a, **k: {"mode": "none", "reason": "x"})
    assert pb.judge_pipeline(nodes, links, INFO)["verdict"] == "missed"
    monkeypatch.setattr(planner, "plan_placement", lambda *a, **k: {
        "mode": "pipeline", "stages": [{"node": n} for n in "cba"], "boundaries": []})
    assert pb.judge_pipeline(nodes, links, INFO)["verdict"] == "more stages"


def test_on_the_benchmarks_clusters_the_planner_misses_no_plan_and_adds_no_stage(report):
    rows = {family: (e["scenarios"], e["feasible"], e["best"], e["more_stages"], e["missed"])
            for family, e in report["pipeline"].items()}
    assert rows == {"lan": (40, 39, 39, 0, 0), "cabled": (40, 38, 38, 0, 0), "flapped": (40, 37, 37, 0, 0),
                    "busy": (40, 32, 32, 0, 0), "sparse": (40, 29, 29, 0, 0), "all": (200, 175, 175, 0, 0)}
    assert {s["pipeline"]["verdict"] for s in report["scenarios"]} == {"best", "none"}
    # memory comes first: the ring over the largest nodes is the best ring of its size in most cases, not all
    ring = report["pipeline"]["all"]
    assert (ring["ring_at_best"], ring["rings"], ring["ring_share_min"]) == (56, 86, 0.011)
    table = pb.format_table(report)
    assert "no machine and no link was measured" in table and "200 scenarios" in table
    assert len(table.splitlines()) == 2 + 1 + 2 + 6 + 1 + 2 + 6 * len(pb.POLICIES)


# ---- tensor-parallel placement ----

def test_a_rank_fits_when_half_the_weights_and_half_the_kv_fit_in_nine_tenths_of_free_memory():
    kv = planner.kv_bytes_per_token(INFO) * pb.CTX_TOKENS
    need = (100 * GB + kv) / 2
    assert pb.tensor_fit(need / 0.9 + 1, INFO) and not pb.tensor_fit(need / 0.9 - 1e6, INFO)
    assert pb.tensor_fit(60 * GB, INFO) and not pb.tensor_fit(50 * GB, INFO)


def test_an_exchange_costs_what_the_planner_charges_a_pipeline_hop_over_the_same_route():
    lan, cable = route(0, 9.4), roce(1)
    bytes_per_token = 2 * INFO["hidden"] * 2
    assert pb.exchange_ms(lan, INFO) == round(bytes_per_token * 8 / 1e9 / 9.4 * 1000 + 0.3, 4)
    assert pb.exchange_ms(cable, INFO) == round(bytes_per_token * 8 / 1e9 / 9.4 * 1000 + 7.0 / 1000, 4)
    assert pb.exchange_ms(dict(lan, gbps_b2a=None), INFO) is None and pb.exchange_ms(None, INFO) is None
    # the same link speed; the microsecond hop is 15 times cheaper for traffic this small
    assert 14.9 < pb.exchange_ms(lan, INFO) / pb.exchange_ms(cable, INFO) < 15.1


def cabled():
    """Four nodes on a 10 GbE network. c and d also share a RoCE cable held to path MTU 1024, slower in Gb/s
    than a and b's Thunderbolt cable. e is too small to hold half the model."""
    nodes = {"a": node(128, 110), "b": node(128, 100), "c": node(96, 80), "d": node(96, 70), "e": node(16, 12)}
    names, pairs, i = sorted(nodes), [], 0
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            routes = [route(i, 9.9)]
            if (a, b) == ("a", "b"):
                routes.append(route(100, 18.0, thunderbolt=True, rtt_tcp_ms=0.25))
            if (a, b) == ("c", "d"):
                routes.append(roce(101))
            pairs.append(pair(a, b, *routes))
            i += 1
    return nodes, {"pairs": pairs}


def test_pairs_are_ranked_by_what_a_token_costs_and_a_pair_that_cannot_run_comes_last():
    nodes, links = cabled()
    ranked = pb.tensor_pairs(nodes, links, INFO)
    assert ranked[0]["pair"] == ["c", "d"] and ranked[0]["rdma"] and ranked[0]["latency_us"] == 7.0
    assert ranked[0]["per_token_ms"] == round(40 * 2 * pb.exchange_ms(roce(101), INFO), 3)
    assert ranked[1]["pair"] == ["a", "b"] and ranked[1]["gbps"] == 18.0
    assert [p["pair"] for p in ranked[-4:]] == [["a", "e"], ["b", "e"], ["c", "e"], ["d", "e"]]
    assert not any(p["fits"] for p in ranked[-4:]) and all(pb.usable(p) for p in ranked[:-4])
    # the pin of c and d is their network route: faster in Gb/s than the cable, and 14 times dearer per token
    pinned = pb.tensor_pairs(nodes, links, INFO, any_route=False)
    cd = next(p for p in pinned if p["pair"] == ["c", "d"])
    assert (cd["gbps"], cd["rdma"]) == (9.9, False) and cd["per_token_ms"] > 14 * ranked[0]["per_token_ms"]
    assert pinned[0]["pair"] == ["a", "b"]
    # no route that carried traffic both ways: not usable, whatever fits
    for r in links["pairs"][0]["routes"]:
        r["gbps_a2b"] = None
    ab = next(p for p in pb.tensor_pairs(nodes, links, INFO) if p["pair"] == ["a", "b"])
    assert ab["fits"] and ab["exchange_ms"] is None and ab["per_token_ms"] is None and not pb.usable(ab)


def test_the_policies_differ_exactly_where_the_links_are_mixed():
    nodes, links = cabled()
    got = pb.judge_tensor(nodes, links, INFO)
    assert {policy: g["pair"] for policy, g in got.items()} == {
        "planner's two stages": ["a", "b"], "fastest link": ["a", "b"], "cheapest, pinned routes": ["a", "b"],
        "cheapest, any route": ["c", "d"]}
    assert [got[p]["rdma"] for p in pb.POLICIES] == [False, False, False, True]
    assert got["fastest link"]["per_token_ms"] > 10 * got["cheapest, any route"]["per_token_ms"]
    # the planner's pair holds a pipeline (one layer is enough for a stage) but not two halves
    lopsided = {"a": node(192, 100), "b": node(128, 20), "c": node(96, 80), "d": node(96, 80)}
    every = {"pairs": [pair(x, y, route(i, 9.9)) for i, (x, y) in enumerate(
        [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d")])]}
    got = pb.judge_tensor(lopsided, every, INFO)
    assert got["planner's two stages"] == {"pair": ["a", "b"], "usable": False, "per_token_ms": None, "rdma": False}
    assert got["cheapest, any route"]["pair"] == ["a", "c"] and got["cheapest, any route"]["usable"]
    with pytest.raises(ValueError, match="unknown policy"):
        pb.pick_tensor_pair("largest", nodes, links, INFO)
    alone = pb.judge_tensor({"a": node(128, 110)}, {"pairs": []}, INFO)
    assert all(g == {"pair": None, "usable": False, "per_token_ms": None, "rdma": False} for g in alone.values())


def test_on_the_benchmarks_clusters_only_the_any_route_policy_always_lands_on_the_cheapest_pair(report):
    tensor = report["tensor"]["all"]
    assert (tensor["scenarios"], tensor["placeable"]) == (200, 101)
    got = {policy: (p["usable"], p["on_rdma"], p["ratio_max"]) for policy, p in tensor["policies"].items()}
    assert got == {"planner's two stages": (89, 9, 209.21), "fastest link": (101, 21, 10.0),
                   "cheapest, pinned routes": (101, 25, 5.92), "cheapest, any route": (101, 26, 1.0)}


def test_tensor_parallelism_is_two_ranks_which_is_why_the_benchmark_places_a_pair(monkeypatch):
    """If rank.py learns to run tensor parallelism on more ranks, this fails and the model here is due a look."""
    monkeypatch.delenv("OMARCHY_MLX_DEVICE", raising=False)
    cfg = {"transport": "tcp", "parallel": "tensor", "hosts": ["127.0.0.1:1", "127.0.0.1:2", "127.0.0.1:3"]}
    with pytest.raises(ValueError, match="tensor parallel supports world=2, got 3"):
        rank_mod._init_group(object(), cfg, world=3)


# ---- the command ----

def test_the_command_prints_the_table_or_every_scenario(capsys):
    assert pb.main(["--seeds", "2", "--family", "sparse"]) == 0
    out = capsys.readouterr().out
    assert "Pipeline placement" in out and "Tensor-parallel pair" in out and "sparse" in out and "cabled" not in out
    assert pb.main(["--seeds", "2", "--family", "busy", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [s["seed"] for s in report["scenarios"]] == [0, 1] and report["families"] == ["busy"]
