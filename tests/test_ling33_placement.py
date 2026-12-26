"""Ling-3.3-flash placement from checkpoint metadata; no model or cluster required."""
import itertools
import json

import pytest

from omarchy_cluster import cli, ling33, models, planner

GB = 10**9
WEIGHTS = 566_700_000_000  # representative released FP8 checkpoint, not active-parameter size


def config():
    # Shape fields from inclusionAI/Ling-3.3-flash at dc830a57e4d00d675978946b7a48f33115a6af6c.
    return {
        "model_type": "bailing_moe_v3_vl",
        "text_config": {"model_type": "bailing_hybrid", "num_hidden_layers": 72, "hidden_size": 4096,
                        "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 128,
                        "layer_group_size": ([1] * 7 + [0]) * 9, "short_conv_kernel_size": 4,
                        "kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128,
                        "index_compress_ratio": 4, "index_weighted_pooling": True, "index_topk": 2048,
                        "max_position_embeddings": 1048576, "vocab_size": 157184, "first_k_dense_replace": 4,
                        "num_experts": 512, "num_experts_per_tok": 8, "moe_intermediate_size": 1280},
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }


@pytest.fixture
def info():
    return planner._info(ling33.RELEASE, None, config(), WEIGHTS)


def links(*pairs):
    return {"pairs": [{"a": a, "b": b, "pinned": {
        "a_iface": "if0", "a_ip": f"169.254.{i}.1", "b_iface": "if0", "b_ip": f"169.254.{i}.2",
        "media": "wired", "rdma_capable": True, "gbps_a2b": 80.0, "gbps_b2a": 80.0,
        "latency_us": 10.0, "path_mtu": 4096,
    }} for i, (a, b) in enumerate(pairs)]}


@pytest.fixture
def fleet():
    rows = (("apple-a", "metal", 200), ("apple-b", "metal", 195), ("spark-a", "cuda", 136), ("spark-b", "cuda", 132))
    return {n: {"unified_memory": True, "gpu_backend": backend, "memory_free_bytes": free * GB,
                "memory_total_bytes": free * GB, "model_volume_free_bytes": 600 * GB} for n, backend, free in rows}


def test_recognizes_nested_schedule_and_only_nine_per_token_layers(info):
    assert info["layers"] == 72
    assert [i for i, csa in enumerate(info["kv_pattern"]) if csa] == list(range(7, 72, 8))
    assert info["kv_layers"] == 9 and not info["stream"]
    assert planner.kv_bytes_per_token(info) == 9 * (512 + 64 + 2 * 64 + 2 * 128) * 2
    assert info["ling33"]["layer_weights"][4] > 20 * info["ling33"]["layer_weights"][3]
    assert ling33.stage_memory(info, 0, 72, 2048)["weights_bytes"] == WEIGHTS
    assert "ling33" not in planner._info("old", None, dict(config()["text_config"], index_compress_ratio=1), WEIGHTS)


def test_pure_kda_stage_state_is_constant_and_shards_by_heads(info):
    bytes_per_layer = 64 * (128**2 * 4 + 3 * 128 * 4 * 2)
    whole = ling33.stage_memory(info, 0, 7, 1024)
    longer = ling33.stage_memory(info, 0, 7, 1048576)
    split = ling33.stage_memory(info, 0, 7, 1024, tp=8, sequences=2, prefix_snapshots=2)
    assert whole["csa_layers"] == whole["csa_latent_bytes"] == whole["csa_index_bytes"] == 0
    assert whole["kda_state_bytes"] == longer["kda_state_bytes"] == 7 * bytes_per_layer
    assert split["kda_live_bytes"] == whole["kda_state_bytes"] * 2 // 8
    assert split["kda_snapshot_bytes"] == split["kda_live_bytes"] * 2
    assert split["kda_state_bytes"] == split["kda_live_bytes"] * 3
    assert split["disk_bytes"] == whole["disk_bytes"]  # no existing per-rank weight shard on disk


def test_csa_replicates_full_latent_and_indexes_only_completed_blocks(info):
    reference = ling33.stage_memory(info, 7, 8, 4099, tp=1, sequences=2, prefix_snapshots=3)
    sharded = ling33.stage_memory(info, 7, 8, 4099, tp=8, sequences=2)
    pooled = ling33.stage_memory(info, 7, 8, 4099, tp=8, sequences=2, index_cache="pooled")
    assert reference["kda_state_bytes"] == sharded["kda_state_bytes"] == pooled["kda_state_bytes"] == 0
    assert reference["csa_latent_bytes"] == sharded["csa_latent_bytes"] == pooled["csa_latent_bytes"] == 2 * 4099 * 576 * 2
    assert reference["csa_index_bytes"] == sharded["csa_index_bytes"] == 2 * 4099 * 384 * 2
    assert pooled["csa_index_bytes"] == 2 * (1024 * (128 + 4) + 4 * 128 * 2 * 2 + 48)
    assert pooled["csa_index_bytes"] < sharded["csa_index_bytes"]
    extra = ling33.stage_memory(info, 7, 8, 4100, tp=8, sequences=2, index_cache="pooled")
    assert extra["csa_index_bytes"] - pooled["csa_index_bytes"] == 2 * (128 + 4)


def test_two_connected_tp_islands_can_partition_the_heterogeneous_fleet(info, fleet):
    result = planner.plan_placement(fleet, links(*itertools.combinations(fleet, 2)), info, ctx_tokens=32768,
                                    tp=2, max_stages=2, no_decode=("apple-a", "apple-b", "spark-a"))
    assert result["mode"] == "ling-placement" and result["placement_only"]
    assert (result["tp"], result["pp"], result["decode_tail"]) == (2, 2, "spark-b")
    a, b = result["stages"]
    assert a["nodes"] == ["apple-a", "apple-b"] and b["nodes"] == ["spark-a", "spark-b"]
    assert a["layer_start"] == 0 and a["layer_end"] == b["layer_start"] and b["layer_end"] == 72
    assert a["kda_layers"] + b["kda_layers"] == 63 and a["csa_layers"] + b["csa_layers"] == 9
    assert a["disk_bytes"] + b["disk_bytes"] == WEIGHTS
    assert all(s["total_bytes"] <= min(fleet[n]["memory_free_bytes"] * 9 // 10 for n in s["nodes"]) for s in (a, b))
    assert [(edge["from"], edge["to"]) for edge in result["boundaries"]] == [("apple-a", "spark-b")]
    assert "not a serve plan" in planner.plan_table(result)


def test_full_context_can_exceed_fleet_memory_despite_weight_fit(info, fleet):
    topology = links(*itertools.combinations(fleet, 2))
    assert planner.plan_placement(fleet, topology, info, 32768, tp=2, max_stages=2)["mode"] == "ling-placement"
    # Per-rank all-layer CSA ownership sums to >18 GB extra across the two stages at 1M tokens.
    # The aggregate budget per representative rank is only 0.9 * (195 + 132) = 294.3 GB.
    assert planner.plan_placement(fleet, topology, info, 1048576, tp=2, max_stages=2)["mode"] == "none"


def test_tp_requires_same_backend_and_a_measured_link(info, fleet):
    only_cross = links(*itertools.product(("apple-a", "apple-b"), ("spark-a", "spark-b")))
    assert planner.plan_placement(fleet, only_cross, info, tp=2, max_stages=2)["mode"] == "none"
    no_pp = links(("apple-a", "apple-b"), ("spark-a", "spark-b"))
    assert planner.plan_placement(fleet, no_pp, info, tp=2, max_stages=2)["mode"] == "none"
    assert "divide" in planner.plan_placement(fleet, only_cross, info, tp=3)["reason"]


def test_disk_reserves_unsharded_sources_and_credits_existing_copy(info, fleet):
    topology = links(*itertools.combinations(fleet, 2))
    for facts in fleet.values():
        facts["model_volume_free_bytes"] = 0
    assert planner.plan_placement(fleet, topology, info, tp=2, max_stages=2)["mode"] == "none"
    for facts in fleet.values():
        facts["cached_models"] = {models.cache_key(info["ref"]): WEIGHTS}
    assert planner.plan_placement(fleet, topology, info, tp=2, max_stages=2)["mode"] == "ling-placement"


def test_partial_local_download_uses_full_index_size(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(config()))
    (tmp_path / "model-00001.safetensors").write_bytes(b"partial")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": WEIGHTS}}))
    info = planner.model_info(str(tmp_path))
    assert info["weights_bytes"] == WEIGHTS
    assert ling33.stage_memory(info, 0, 72, 1024)["disk_bytes"] == WEIGHTS


def test_place_cli_reports_the_selected_cache_policy(info, fleet, monkeypatch, capsys):
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda: {n: {"facts": f} for n, f in fleet.items()})
    monkeypatch.setattr(cli.probe_mod, "load_links", lambda path: links(*itertools.combinations(fleet, 2)))
    monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: info)
    cli.main(["place", ling33.RELEASE, "--ctx", "8192", "--tp", "2", "--stages", "2", "--sequences", "2",
              "--prefix-snapshots", "1", "--csa-index-cache", "pooled", "--json"])
    text, report = capsys.readouterr().out.split("\n{", 1)
    plan = json.loads("{" + report)
    assert "not a serve plan" in text
    assert (plan["tp"], plan["pp"], plan["sequences"], plan["prefix_snapshots"], plan["index_cache"]) == (2, 2, 2, 1, "pooled")
    assert sum(s["kda_snapshot_bytes"] for s in plan["stages"]) > 0
