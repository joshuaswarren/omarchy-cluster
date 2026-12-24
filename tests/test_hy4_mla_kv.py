"""hy_v4_flash (Hy4.1-Flash) planning: MLA latent KV, per-layer indexer cache,
and the mlp_layer_types dense count. Config shapes mirror tencent/Hy4.1-flash;
no weights are read."""
import json

from omarchy_cluster import planner

GB = 1_000_000_000
LATENT = 512 + 64          # kv_lora_rank + qk_rope_head_dim
INDEXER = 128                # compressed_indexer_head_dim — ONE shared key per token, not per head
DSA = (0, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)  # sparse-attention layer indices


def hy4_text(layers=42, window=512):
    """The language-model config of a Hy4.1-Flash checkpoint: every layer holds an MLA latent
    cache; the DSA layers (index 0, then every fourth from 5) keep indexer keys; the rest are
    sliding-window attention; one dense FFN up front, sparse experts after."""
    types = ["sliding_attention"] * layers
    for i in DSA:
        types[i] = "deepseek_sparse_attention"
    return {"model_type": "hy_v4_flash", "num_hidden_layers": layers, "hidden_size": 3072,
            "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 64,
            "intermediate_size": 13824, "vocab_size": 120128,
            "kv_lora_rank": 512, "qk_rope_head_dim": 64, "q_lora_rank": 1024,
            "qk_nope_head_dim": 192, "v_head_dim": 256, "sliding_window": window,
            "compressed_indexer_num_attention_heads": 16, "compressed_indexer_head_dim": 128,
            "compressed_indexer_candidate_topk": 2048,
            "n_routed_experts": 512, "num_experts_per_tok": 16, "moe_intermediate_size": 1536,
            "n_shared_experts": 1,
            "layer_types": types, "indexer_types": ["full"] * layers,
            "mlp_layer_types": ["dense"] + ["sparse"] * (layers - 1)}


def write_model(tmp_path, cfg, nested):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": cfg} if nested else cfg))
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1024)
    return planner.model_info(str(tmp_path))


def test_mla_profile_reads_the_latent_cache(tmp_path):
    info = write_model(tmp_path, hy4_text(), nested=True)
    assert info["latent_kv"] == LATENT
    assert info["indexer_kv"] == INDEXER
    assert sum(info["kv_indexer_pattern"]) == len(DSA)
    assert info["kv_layers"] == 42               # every layer holds the latent cache
    assert sum(info["kv_window_layers"]) == 31   # the sliding layers still cap their window
    assert info["kv_window"] == 512


def test_a_plain_mla_config_has_no_indexer_charge():
    """kv_lora_rank alone (deepseek-style MLA, no sparse indexer) prices only the latent vector."""
    cfg = dict(hy4_text())
    del cfg["compressed_indexer_num_attention_heads"], cfg["compressed_indexer_head_dim"]
    info = planner._info("m", None, {"text_config": cfg}, 1024)
    assert info["latent_kv"] == LATENT and "indexer_kv" not in info


def test_kv_per_token_is_latent_not_per_head(tmp_path):
    info = write_model(tmp_path, hy4_text(), nested=True)
    # 42 layers x latent + the 11 DSA layers' indexer keys, two bytes per element.
    assert planner.kv_bytes_per_token(info) == (42 * LATENT + len(DSA) * INDEXER) * 2
    # the per-head formula would have charged 32 heads x 64 dims x K and V instead
    assert planner.kv_bytes_per_token(dict(info, latent_kv=0)) == 2 * 42 * 32 * 64 * 2


def test_a_stage_is_charged_per_layer_indexer_and_window(tmp_path):
    info = write_model(tmp_path, hy4_text(), nested=True)
    ctx = 32768
    peak = 512 + planner.PREFILL_STEP - 1
    # The heaviest 4-layer slice holds one DSA layer: its latent + indexer keys on the
    # full context beside three sliding layers' latent capped at the window.
    dsa_slice = (LATENT + INDEXER) * 2 * ctx + 3 * LATENT * 2 * peak
    all_sliding = 4 * LATENT * 2 * peak  # layers [1..4]: no indexer
    assert planner._kv_bytes(info, 4, ctx) == max(dsa_slice, all_sliding) == dsa_slice
    # One layer alone: a DSA layer on the full context.
    assert planner._kv_bytes(info, 1, ctx) == (LATENT + INDEXER) * 2 * ctx


def test_windowed_latent_layers_cheaper_than_full(tmp_path):
    """A sliding layer's latent cache peaks at window + prefill step, never the context."""
    info = write_model(tmp_path, hy4_text(), nested=True)
    ctx = 32768
    no_window = dict(info, kv_window_layers=[False] * info["layers"])
    assert planner._kv_bytes(no_window, 8, ctx) > planner._kv_bytes(info, 8, ctx)


def test_expert_shape_counts_the_mlp_layer_types_dense_layer():
    shape = planner.expert_shape({"text_config": hy4_text()})
    experts, top_k, expert_bytes, moe_layers = shape
    assert (experts, top_k, moe_layers) == (512, 16, 41)  # 42 layers, 1 dense
    assert expert_bytes > 0


def test_deepseek_v2_keeps_per_head_pricing():
    """deepseek_v2 carries the same kv_lora_rank fields but caches expanded per-head K/V in
    mlx-lm — latent pricing would undercharge it ~9x, so it must not take the MLA path."""
    cfg = dict(hy4_text())
    cfg["model_type"] = "deepseek_v2"
    info = planner._info("m", None, {"text_config": cfg}, 1024)
    assert "latent_kv" not in info
    assert planner.kv_bytes_per_token(info) == 2 * 42 * 32 * 64 * 2


def test_deepseek_v3_takes_latent_pricing():
    cfg = dict(hy4_text())
    cfg["model_type"] = "deepseek_v3"
    info = planner._info("m", None, {"text_config": cfg}, 1024)
    assert info["latent_kv"] == LATENT
