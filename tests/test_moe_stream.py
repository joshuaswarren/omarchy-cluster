"""Placement of a mixture-of-experts model larger than the cluster's free memory: streamed routed experts."""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster import planner

GB = 10 ** 9
MB = 10 ** 6

# Amazon-FMR/Ergo config.json fields the planner reads (hub, 2026-12-02); total_size from its index: 625993710592.
ERGO = {"model_type": "ergo", "num_hidden_layers": 64, "hidden_size": 8192, "num_attention_heads": 64,
        "num_key_value_heads": 8, "head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 4096, "num_dense_blocks": 1, "quantization_config": {"quant_method": "mxfp4"}}


def test_ergo_mxfp4_experts_are_sized_from_its_config():
    info = planner._info("Amazon-FMR/Ergo", None, ERGO, 625993710592)
    # up and down only (ReLU^2), 4 bits plus one 8-bit scale per 32 weights
    assert info["expert_bytes"] == 2 * 8192 * 4096 * (4 + 8 / 32) / 8 == 35651584
    assert (info["experts"], info["top_k"], info["moe_layers"]) == (256, 8, 63)
    routed = 63 * 256 * info["expert_bytes"]
    assert 570 * GB < routed < 580 * GB  # the class PR measures 573 GB of routed experts on disk
    assert info["dense_bytes_per_layer"] * 64 == 625993710592 - routed  # ERGO here has no vocab_size


def test_swiglu_experts_and_affine_quantization_count_three_matrices_and_scale_and_bias():
    cfg = {"model_type": "qwen3_moe", "num_hidden_layers": 4, "hidden_size": 64, "num_experts": 8,
           "num_experts_per_tok": 2, "moe_intermediate_size": 32, "quantization": {"bits": 4, "group_size": 64}}
    assert planner.expert_shape(cfg) == (8, 2, int(3 * 64 * 32 * 4.5 / 8), 4)
    assert planner.expert_shape({"num_hidden_layers": 4, "hidden_size": 64}) is None  # dense


def tiny_info(layers=8, experts=16, top_k=2, expert_bytes=10 * MB, dense=20 * MB, weight_map=None):
    """A MoE whose layer 0 is dense; KV is negligible (1 head of 8 dims)."""
    info = {"ref": "t/moe", "path": None, "layers": layers, "hidden": 64, "kv_heads": 1, "head_dim": 8,
            "kv_layers": layers, "kv_pattern": [True] * layers, "kv_window_layers": [False] * layers, "kv_window": 0,
            "experts": experts, "top_k": top_k, "expert_bytes": expert_bytes, "moe_layers": layers - 1,
            "dense_bytes_per_layer": dense, "stream": True, "weights_bytes": layers * dense + (layers - 1) * experts * expert_bytes}
    return dict(info, weight_map=weight_map) if weight_map else info


def node(free, total=None, disk=None):
    f = {"memory_free_bytes": free, "memory_total_bytes": total or free, "unified_memory": True}
    if disk is not None:
        f["model_volume_free_bytes"] = disk
    return f


ROUTE = {"a_iface": "e", "a_ip": "1", "b_iface": "e", "b_ip": "2", "rtt_tcp_ms": 0.2, "gbps_a2b": 10, "gbps_b2a": 10}


def links(names):
    return {"pairs": [{"a": a, "b": b, "pinned": ROUTE} for a, b in itertools.combinations(names, 2)]}


def test_resident_experts_fill_what_the_dense_part_and_kv_leave():
    info = tiny_info()
    # 4 layers of 600 MB free: 540 MB usable, 80 MB dense, 3 x top_k experts in flight (60 MB), 1 KB of KV;
    # the 400 MB left less the KV holds 39 experts of 10 MB
    assert planner.resident_experts(600 * MB, 4, info, 16) == 39
    assert planner.resident_experts(10 * GB, 4, info, 16) == 4 * 16  # never more than the layers hold
    assert planner.stream_bytes_per_token(10 * GB, 4, info, 16) == 0
    # 4 MoE layers hold 64 experts; at 300 MB free 12 are resident, so each layer misses 2 x 52/64 per token
    assert planner.stream_bytes_per_token(300 * MB, 4, info, 16) == 2 * (64 - 12) / 16 * 10 * MB


def test_a_moe_that_no_node_set_holds_is_placed_with_streamed_experts():
    info = tiny_info(weight_map={"embed.weight": "m-1.st", "norm.weight": "m-1.st",
                                 **{"layers.%d.w" % i: "m-%d.st" % (i + 2) for i in range(8)}})
    nodes = {"small": node(200 * MB, disk=10 * GB), "big": node(600 * MB, disk=10 * GB), "mid": node(400 * MB)}
    plan = planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)
    assert [s["node"] for s in plan["stages"]] == ["big", "mid", "small"]  # rank 0 (the last layers) first
    assert plan["decode_tail"] == "big"
    assert sum(plan["split"]) == 8 and min(plan["split"]) >= 1
    spans = [s["layers"] for s in plan["stages"]]
    assert spans[0][1] == 7 and spans[-1][0] == 0
    assert all(a[0] == b[1] + 1 for a, b in zip(spans, spans[1:]))  # contiguous, rank 0 runs the last layers
    for s, n in zip(plan["stages"], plan["split"]):
        assert s["layers"][1] - s["layers"][0] + 1 == n <= s["max_layers"]
        assert 0 <= s["resident_experts"] <= s["experts_total"]
    first, last = plan["stages"][-1], plan["stages"][0]
    assert "m-1.st" in first["shards"] and "m-1.st" in last["shards"]  # embedding and head at the two ends
    assert "m-1.st" not in plan["stages"][1]["shards"]
    assert last["shards"][-1] == "m-9.st"
    assert "--split %s" % ",".join(map(str, plan["split"])) in planner.plan_table(plan)


def test_each_stage_holds_its_own_shard_files():
    info = tiny_info()  # 180 MB a layer on disk
    nodes = {"big": node(600 * MB, disk=400 * MB), "mid": node(400 * MB, disk=10 * GB), "small": node(200 * MB)}
    plan = planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)
    assert plan["stages"][0]["node"] == "big" and plan["split"][0] <= 2 == plan["stages"][0]["max_disk_layers"]
    short = {"big": node(600 * MB, disk=400 * MB), "mid": node(400 * MB, disk=400 * MB)}
    reason = planner.plan_placement(short, links(short), info, ctx_tokens=16)["reason"]
    assert "model volumes hold the files of 4 of 8" in reason and "big 2" in reason


def test_a_dense_model_that_does_not_fit_still_has_no_plan():
    info = tiny_info()
    for k in ("experts", "top_k", "expert_bytes", "moe_layers", "dense_bytes_per_layer", "stream"):
        info.pop(k)
    nodes = {"a": node(200 * MB), "b": node(300 * MB)}
    assert planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)["mode"] == "none"


def test_a_moe_that_fits_stays_a_resident_pipeline():
    info = tiny_info()
    nodes = {"a": node(10 * GB)}
    assert planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)["mode"] == "replica"


def test_the_stream_split_is_the_cheapest_split():
    info = tiny_info(layers=9)
    free, ms, bps = [700 * MB, 250 * MB, 400 * MB], [3.0, 1.0, 2.0], [2e9, 0.5e9, 1e9]
    caps = [planner.stream_layers(f, info, 16) for f in free]

    def cost(split):
        return sum(n * ms[r] + 1000 * planner.stream_bytes_per_token(free[r], n, info, 16) / bps[r]
                   for r, n in enumerate(split))

    split = planner.choose_stream_split(ms, free, caps, bps, info, 16)
    every = [s for s in itertools.product(range(1, 10), repeat=3)
             if sum(s) == 9 and all(n <= c for n, c in zip(s, caps))]
    assert abs(cost(split) - min(cost(s) for s in every)) < 1e-9
    assert planner.choose_stream_split(ms, free, [1, 1, 1], bps, info, 16) is None


def test_the_hub_index_names_the_shards_and_is_optional():
    ref = "example/moe"
    base = "https://huggingface.co/"
    files = {base + ref + "/resolve/main/config.json": json.dumps(ERGO).encode(),
             base + "api/models/" + ref + "?blobs=true":
                 json.dumps({"siblings": [{"rfilename": "model-00001-of-00001.safetensors", "size": 10 ** 12}]}).encode()}

    def fetch(url):
        if url not in files:
            raise OSError(url)
        return files[url]
    assert "weight_map" not in planner.model_info_or_hub(ref, fetch)
    files[base + ref + "/resolve/main/model.safetensors.index.json"] = json.dumps(
        {"weight_map": {"layers.0.w": "model-00001-of-00001.safetensors"}}).encode()
    assert planner.model_info_or_hub(ref, fetch)["weight_map"] == {"layers.0.w": "model-00001-of-00001.safetensors"}


def test_the_embedding_goes_to_the_smallest_node_that_can_hold_it_and_the_head_to_rank_0():
    info = dict(tiny_info(), embed_bytes=300 * MB, head_bytes=100 * MB, prunes_tables=True)
    nodes = {"big": node(600 * MB), "mid": node(450 * MB), "tiny": node(250 * MB)}
    plan = planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)
    assert plan["mode"] == "stream"
    # tiny cannot hold the 300 MB embedding beside a layer, so mid is the first stage (the last rank)
    assert [s["node"] for s in plan["stages"]] == ["big", "tiny", "mid"]
    assert plan["stages"][-1]["layers"][0] == 0
    small = {"big": node(900 * MB), "tiny": node(250 * MB)}
    assert planner.plan_placement(small, links(small), dict(info, embed_bytes=900 * MB), ctx_tokens=16)["mode"] == "none"


def test_ergo_charges_its_float32_embedding_and_bfloat16_head():
    info = planner._info("Amazon-FMR/Ergo", None, dict(ERGO, vocab_size=262144), 625993710592)
    assert (info["embed_bytes"], info["head_bytes"]) == (262144 * 8192 * 4, 262144 * 8192 * 2)


def test_streaming_needs_two_nodes_and_quantized_experts():
    one = {"a": node(500 * MB)}
    assert "two nodes" in planner.plan_placement(one, links(one), tiny_info(), ctx_tokens=16)["reason"]
    two = {"a": node(500 * MB), "b": node(400 * MB)}
    assert planner.plan_placement(two, links(two), dict(tiny_info(), stream=False), ctx_tokens=16)["mode"] == "none"
    bf16 = dict(ERGO, quantization_config={})
    assert planner._info("Amazon-FMR/Ergo-bf16", None, bf16, 2 * 10 ** 12)["stream"] is False
    assert planner._info("Amazon-FMR/Ergo", None, ERGO, 625993710592)["stream"] is True


def test_layer_shards_match_nested_layer_names():
    wm = {"model.language_model.layers.3.mlp.w": "a", "model.language_model.embed.w": "e", "lm_head.w": "e"}
    assert planner.layer_shards(wm, 3, 3, 8) == ["a"]
    assert planner.layer_shards(wm, 0, 3, 8) == ["a", "e"]


def test_a_node_too_small_for_a_streamed_layer_is_left_out():
    nodes = {"big": node(600 * MB), "mid": node(400 * MB)}
    plan = planner.plan_placement(nodes, links(nodes), tiny_info(), ctx_tokens=16)
    with_tiny = dict(nodes, tiny=node(10 * MB))
    again = planner.plan_placement(with_tiny, links(with_tiny), tiny_info(), ctx_tokens=16)
    assert again["mode"] == "stream" and again["split"] == plan["split"]
    assert [s["node"] for s in again["stages"]] == ["big", "mid"]


def test_a_requested_stage_count_holds_for_a_stream_plan():
    nodes = {"big": node(600 * MB), "mid": node(400 * MB), "small": node(300 * MB)}
    assert planner.plan_placement(nodes, links(nodes), tiny_info(), ctx_tokens=16, max_stages=1)["mode"] == "none"
    plan = planner.plan_placement(nodes, links(nodes), tiny_info(), ctx_tokens=16, max_stages=2)
    assert plan["mode"] == "stream" and [s["node"] for s in plan["stages"]] == ["big", "mid"]


def test_exact_streamed_stage_count_tries_another_measured_pair(monkeypatch):
    nodes = {"big": node(600 * MB), "mid": node(400 * MB), "small": node(300 * MB)}
    topology = links(["big", "small"])
    info = tiny_info()
    plan = planner.plan_placement(nodes, topology, info, ctx_tokens=16,
                                  max_stages=2, no_decode=("big",))
    assert plan["mode"] == "stream"
    assert [stage["node"] for stage in plan["stages"]] == ["small", "big"]
    assert plan["decode_tail"] == "small" and sum(plan["split"]) == info["layers"]

    monkeypatch.setattr(planner, "RING_ORDERS_PER_SIZE", 1)
    assert planner.plan_placement(nodes, topology, info, ctx_tokens=16,
                                  max_stages=2, no_decode=("big",))["mode"] == "none"


def test_a_class_that_does_not_prune_charges_both_tables_to_every_rank():
    info = dict(tiny_info(), embed_bytes=50 * MB, head_bytes=50 * MB)
    assert planner.table_bytes(info, 1, 3) == 100 * MB
    assert planner.table_bytes(dict(info, prunes_tables=True), 1, 3) == 0
    assert planner.table_bytes(dict(info, prunes_tables=True), 2, 3) == 50 * MB
    assert planner.table_bytes(dict(info, prunes_tables=True), 1, 3, prune=False) == 100 * MB
    nodes = {"big": node(600 * MB), "mid": node(400 * MB)}
    pruned = planner.plan_placement(nodes, links(nodes), dict(info, prunes_tables=True), ctx_tokens=16)
    both = planner.plan_placement(nodes, links(nodes), info, ctx_tokens=16)
    assert sum(s["resident_experts"] for s in both["stages"]) < sum(s["resident_experts"] for s in pruned["stages"])


def test_affine_tables_are_charged_at_their_quantized_size():
    cfg = {"model_type": "qwen3_moe", "num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 1000, "num_experts": 8,
           "num_experts_per_tok": 2, "moe_intermediate_size": 32, "quantization": {"bits": 4, "group_size": 64}}
    info = planner._info("q", None, cfg, 10 ** 7)
    assert info["head_bytes"] == info["embed_bytes"] == int(1000 * 64 * 4.5 / 8)
    assert info["prunes_tables"] is False
"""Append to tests/test_moe_stream.py: measured expert bytes override the formula on real shards."""


def test_measured_expert_bytes_replace_the_formula_on_a_real_checkpoint(tmp_path):
    """Ergo-Hybrid's per-layer mixed quant (3-bit, 4-bit, bespoke) makes bits_per_weight ~30 % off on
    average; with a local checkpoint the shard headers' real spans size the resident cache."""
    import struct
    cfg = {"model_type": "ergo", "num_hidden_layers": 4, "hidden_size": 64, "num_attention_heads": 4,
           "num_key_value_heads": 1, "head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
           "moe_intermediate_size": 32, "num_dense_blocks": 1,
           "quantization": {"bits": 4, "group_size": 64}}
    # three expert tensors for one MoE layer, sized so each expert is exactly 40 bytes on disk
    # (fc1.weight 4x40B + fc1.scales 4x10B + fc2.weight 4x40B + fc2.scales 4x10B = 4x100B total)
    names = [f"model.layers.{i}.mlp.switch_mlp.{p}.{part}"
             for i in (1, 2, 3) for p in ("fc1", "fc2") for part in ("weight", "scales")]
    sizes = [160, 40] * 6  # per projection: weight 160B (4x40/expert), scales 40B (4x10/expert)
    header = {}
    chunks = []
    off = 0
    for name, sz in zip(names, sizes):
        header[name] = {"dtype": "U8", "shape": [sz], "data_offsets": [off, off + sz]}
        chunks.append(b"\0" * sz)
        off += sz
    raw = json.dumps(header).encode()
    shard = tmp_path / "m.safetensors"
    shard.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(chunks))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    wm = {n: "m.safetensors" for n in names}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": off}, "weight_map": wm}))

    info = planner.model_info_from_index(str(tmp_path), "t/ergo")
    # formula would give 2*64*32*4.5/8 = 1152 bytes/expert; measured is 100
    assert info["expert_bytes"] == 100
    assert info["dense_bytes_per_layer"] >= 0
    # resident_experts now sizes the cache against the measured 100B, not the 1152B formula
    tiny = {"layers": 4, "kv_layers": 4, "kv_heads": 1, "head_dim": 16,
            "experts": 4, "top_k": 2, "moe_layers": 3,
            "dense_bytes_per_layer": info["dense_bytes_per_layer"],
            "weights_bytes": info["weights_bytes"], "expert_bytes": info["expert_bytes"],
            "kv_pattern": [True] * 4}
    got = planner.resident_experts(100 * MB, 3, tiny, 16)
    assert got == min(12, int((100 * MB * 0.9) // 100))


def test_a_malformed_shard_header_falls_back_to_the_formula(tmp_path):
    # a non-object JSON header (list, scalar, null) must not raise: the planner
    # keeps the bits_per_weight estimate instead of crashing the plan
    import struct
    cfg = {"model_type": "ergo", "num_hidden_layers": 4, "hidden_size": 64, "num_attention_heads": 4,
           "num_key_value_heads": 1, "head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
           "moe_intermediate_size": 32, "num_dense_blocks": 1,
           "quantization": {"bits": 4, "group_size": 64}}
    names = [f"model.layers.{i}.mlp.switch_mlp.{p}.{part}"
             for i in (1, 2, 3) for p in ("fc1", "fc2") for part in ("weight", "scales")]
    raw = json.dumps([1, 2, 3]).encode()
    shard = tmp_path / "m.safetensors"
    shard.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 64)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    wm = {n: "m.safetensors" for n in names}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 64}, "weight_map": wm}))

    info = planner.model_info_from_index(str(tmp_path), "t/ergo")
    assert info["expert_bytes"] == int(2 * 64 * 32 * 4.5 / 8)  # the formula value, not a crash


def test_zero_expert_bytes_means_every_expert_is_resident_not_a_crash():
    # a degenerate config (moe_intermediate_size 0, or quantization bits 0) sizes a routed
    # expert at 0 bytes: `left // expert_bytes` divided by zero and killed the streamed plan.
    # An expert that costs nothing is all resident, so nothing streams.
    info = tiny_info(expert_bytes=0)
    held = info["moe_layers"] * info["experts"]
    assert planner.resident_experts(1 * MB, info["layers"], info) == held
    assert planner.stream_bytes_per_token(1 * MB, info["layers"], info) == 0.0


def test_a_zero_measured_expert_mean_keeps_the_formula_bytes(tmp_path, monkeypatch):
    # expert tensors indexed but carrying no measured bytes give a zero mean: it is
    # no per-expert size to budget against, so the quant estimate stays
    wm = {"model.layers.0.mlp.switch_mlp.gate_proj.weight": "a.safetensors"}
    info = dict(tiny_info(), path=str(tmp_path), weight_map=wm)
    monkeypatch.setattr(planner, "_measured_expert_bytes", lambda *a: (0.0, info["moe_layers"]))
    out = planner._with_map(info, {"weight_map": wm})
    assert out["expert_bytes"] == 10 * MB


@pytest.mark.parametrize("field,bad", [("moe_intermediate_size", 0), ("moe_intermediate_size", -3),
                                       ("hidden_size", 0), ("hidden_size", -5)])
def test_a_broken_expert_config_is_refused_by_name(field, bad):
    # moe_intermediate_size or hidden_size of 0 or less is a broken config, not a free
    # expert: refusing it stops the plan where the size is computed
    cfg = {"num_hidden_layers": 4, "hidden_size": 64, "num_experts": 8,
           "num_experts_per_tok": 2, "moe_intermediate_size": 32}
    cfg[field] = bad
    with pytest.raises(ValueError, match=field):
        planner.expert_shape(cfg)
