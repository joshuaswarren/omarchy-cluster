"""Real mlx-lm replica boot, run on the CPU MLX CI lane."""

import copy
import json
import os

import numpy as np
import pytest

from omarchy_cluster import micro_prefill, rank, slot_state


@pytest.mark.skipif(os.environ.get("OMARCHY_TEST_CPU_MLX") != "1", reason="requires CPU MLX CI dependencies")
@pytest.mark.parametrize("model_type", ["qwen3_next", "qwen3_5", "qwen3_5_moe"])
def test_plain_replica_boots_and_prefills_a_real_hybrid(model_type, tmp_path, monkeypatch):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import utils

    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    text_config = {
        "model_type": model_type, "vocab_size": 32, "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 2, "head_dim": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "linear_num_value_heads": 2, "linear_num_key_heads": 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "num_experts": 0, "num_experts_per_tok": 0, "decoder_sparse_step": 1,
        "shared_expert_intermediate_size": 0, "mlp_only_layers": [], "moe_intermediate_size": 0,
        "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5, "full_attention_interval": 2,
    }
    config = (text_config if model_type == "qwen3_next" else
              {"model_type": model_type, "text_config": text_config})
    (tmp_path / "config.json").write_text(json.dumps(config))
    # Write random fixture weights locally; Engine._boot then uses the real
    # strict loader on the checkpoint without a model or tokenizer download.
    fixture_model, _ = utils.load_model(tmp_path, lazy=True, strict=False)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(fixture_model.parameters())))
    monkeypatch.setattr(utils, "load_tokenizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(rank.Engine, "_serve_jobs", lambda self: None)
    monkeypatch.setenv(micro_prefill.LAYERS_ENV, "8")
    monkeypatch.delenv(micro_prefill.CLONE_ENV, raising=False)

    worker = rank.Engine(str(tmp_path), 1, dist_cfg={"device": "cpu"})
    assert worker.ready.wait(20), "replica boot did not finish"
    worker.wait_ready()
    sliced = worker._sliced
    assert sliced.linear == (True, False)
    assert not hasattr(sliced.inner, "pipeline_size")  # plain load, no synthetic pipeline metadata

    prompt = [1, 2, 3, 4]
    steps = sliced.prefill(prompt, sliced.make_cache(worker.model))
    assert next(steps) is None
    with pytest.raises(StopIteration) as done:
        next(steps)
    actual = sliced.head(sliced.finish(done.value.value[:, -1:, :]))
    expected = worker.model(mx.array([prompt]), cache=sliced.make_cache(worker.model))[:, -1:, :]
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("OMARCHY_TEST_CPU_MLX") != "1", reason="requires CPU MLX CI dependencies")
@pytest.mark.parametrize("quantized", [False, True])
def test_mlx_hybrid_fork_keeps_kv_capacity_and_siblings_isolated(quantized):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, QuantizedKVCache

    mx.set_default_device(mx.cpu)
    mx.random.seed(31)
    prefix = 383
    keys = mx.random.normal((1, 2, prefix, 64))
    vals = mx.random.normal(keys.shape)
    next_k, next_v = keys[..., :1, :] * 2, vals[..., :1, :] * 2

    def new_kv(k, v):
        kv = QuantizedKVCache(group_size=32, bits=8) if quantized else KVCache()
        kv.update_and_fetch(k, v)
        return kv

    source = CacheList(new_kv(keys, vals), new_kv(vals, keys))
    gdn = ArraysCache(2)
    gdn[0] = mx.ones((1, 3, 16))
    gdn[1] = mx.full((1, 2, 16, 16), 3, dtype=mx.float32)
    mx.eval(source.state, gdn.state)
    identity = object()
    prompt = tuple(range(prefix + 1))
    opts = (identity, prompt[:-1], [source, gdn], copy.copy)
    old = slot_state.SlotCheckpoint.capture(*opts)
    saved = slot_state.SlotCheckpoint.capture(*opts, clone_cache=slot_state.make_mlx_cache_cloner())
    plain = old.fork(identity, prompt, copy.copy)
    first = saved.fork(identity, prompt, copy.copy)
    sibling = saved.fork(identity, prompt, copy.copy)

    def bits(cache):
        arrays = [mx.view(value, mx.uint8) for _, value in tree_flatten([c.state for c in cache])]
        mx.eval(arrays)
        return tuple(np.asarray(a).tobytes() for a in arrays)

    def backing(kv):
        return kv.keys[0] if quantized else kv.keys

    prefix_bits = bits(sibling)
    assert backing(first[0][0]).shape[-2] == 512
    assert backing(plain[0][0]).shape[-2] == prefix
    assert backing(first[0][0]) is not backing(sibling[0][0])
    assert backing(first[0][0]) is not backing(source[0])

    source[0].update_and_fetch(next_k * 4, next_v * 4)
    gdn[0][:] = mx.full(gdn[0].shape, 7, dtype=gdn[0].dtype)
    for cache in (plain, first):
        for kv in cache[0].caches:
            kv.update_and_fetch(next_k, next_v)
            assert kv.offset == prefix + 1
    assert backing(first[0][0]).shape[-2] == 512  # first append consumed reserved capacity
    assert bits(first) == bits(plain)
    first[1][1][:] = mx.full(first[1][1].shape, 11, dtype=first[1][1].dtype)
    assert bits(sibling) == prefix_bits
    assert bits(saved.fork(identity, prompt, copy.copy)) == prefix_bits
