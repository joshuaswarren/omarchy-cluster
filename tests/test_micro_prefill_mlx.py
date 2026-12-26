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


class _RecordingDetokenizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tokens = []
        self._buf = ""

    def add_token(self, token):
        self.tokens.append(token)
        self._buf += f"{token},"

    def finalize(self):
        pass

    @property
    def last_segment(self):
        out, self._buf = self._buf, ""
        return out


class _RecordingTokenizer:
    eos_token_ids = set()

    @property
    def detokenizer(self):
        return _RecordingDetokenizer()


def _finish_gen(gen):
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value


@pytest.mark.skipif(os.environ.get("OMARCHY_TEST_CPU_MLX") != "1", reason="requires CPU MLX CI dependencies")
def test_real_hybrid_live_cross_slot_clone_lcp_and_one_token_fast_join_parity(tmp_path):
    """Real 16-layer qwen3_5 hybrid (12 GDN + 4 full attention) parity check:
    1) Live serve_pair cross-slot KV+GDN clone while primary is decoding.
    2) Warm 1-token fast-join against a longer primary emits on turn 1.
    3) Forward LCP discovery across shared-system-prefix queries preserves exact
       KV+GDN state and greedy token sequences without trimming GDN."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import utils

    mx.set_default_device(mx.cpu)
    mx.random.seed(13)
    text_config = {
        "model_type": "qwen3_5", "vocab_size": 64, "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 16, "head_dim": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "linear_num_value_heads": 2, "linear_num_key_heads": 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6, "max_position_embeddings": 1024, "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5, "full_attention_interval": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": text_config}))
    model, _ = utils.load_model(tmp_path, lazy=True, strict=False)
    mx.eval(model.parameters())

    tok = _RecordingTokenizer()
    ref_sliced = micro_prefill.SlicedPrefill.load(model, 8, False)
    opt_sliced = micro_prefill.SlicedPrefill.load(model, 8, True)

    def cache_digest(cache_seq):
        arrays = [mx.view(v, mx.uint8) for _, v in tree_flatten([c.state for c in cache_seq])]
        mx.eval(arrays)
        return tuple(np.asarray(a).tobytes() for a in arrays)

    def split_reference(segments, max_tokens):
        """Exact non-cloned reference using the identical prefill split boundaries."""
        cache = ref_sliced.make_cache(model)
        h = None
        for seg in segments:
            h = _finish_gen(ref_sliced.prefill(seg, cache))
        out = []
        for idx in range(max_tokens):
            if idx:
                ids, h, mask, conv = ref_sliced._prepare([tok_id], cache)
                h = ref_sliced._layers(ids, h, mask, conv, cache, 0, len(ref_sliced.layers))
            logits = ref_sliced.head(ref_sliced.finish(h[:, -1:, :]))[:, -1, :]
            token = mx.argmax(logits, axis=-1)
            mx.eval(token, [c.state for c in cache])
            tok_id = token.item()
            out.append(f"{tok_id},")
        return "".join(out)

    # 1) Live cross-slot KV+GDN clone during serve_pair overlap while primary decodes.
    shared = [(i * 7 + 3) % 60 + 1 for i in range(40)]
    p_prompt = shared + [11]
    j_prompt = shared + [29]
    expected_p = split_reference([shared, [11]], 4)
    expected_j = split_reference([shared, [29]], 4)

    p_chunks, p_res, j_res = [], {}, {}

    def run_p():
        p_res.update((yield from opt_sliced.generate(p_prompt, 4, tok, None, p_chunks.append)))

    def run_j():
        j_res.update((yield from opt_sliced.generate(j_prompt, 4, tok, None, None)))

    admitted = False

    def take_j():
        nonlocal admitted
        if not admitted and len(p_chunks) == 1:
            admitted = True
            return run_j()
        return None

    micro_prefill.serve_pair(run_p(), take_j)
    assert admitted
    assert p_res["cloned_prompt_tokens"] == 0
    assert j_res["cloned_prompt_tokens"] == 40
    assert p_res["text"] == expected_p
    assert j_res["text"] == expected_j

    # Snapshot the retained KV+GDN checkpoint bits before further siblings run.
    shared_cp = opt_sliced.checkpoint
    cp_before = cache_digest(shared_cp._cache)

    # 2) Warm 1-token fast-join emits its first token after only 1 primary slice (16L, q=8 -> 2 slices).
    events = []
    j2_res = {}

    def run_long():
        long_prompt = [(i * 3 + 1) % 60 + 1 for i in range(96)]
        gen = opt_sliced.generate(long_prompt, 1, tok, None, None)
        s = 0
        for item in gen:
            s += 1
            events.append(("primary_slice", s))
            yield item

    def run_warm_join():
        j2_res.update((yield from opt_sliced.generate(
            shared + [37], 2, tok, None, lambda t: events.append(("join_tok", t)))))

    admitted = False

    def take_warm():
        nonlocal admitted
        if not admitted:
            admitted = True
            return run_warm_join()
        return None

    micro_prefill.serve_pair(run_long(), take_warm)
    assert j2_res["cloned_prompt_tokens"] == 40
    assert j2_res["text"] == split_reference([shared, [37]], 2)
    assert opt_sliced._checkpoints._entries[(id(opt_sliced.identity), tuple(shared))] is shared_cp
    assert cache_digest(shared_cp._cache) == cp_before
    first_tok_idx = next(i for i, e in enumerate(events) if e[0] == "join_tok")
    assert [e[1] for e in events[:first_tok_idx] if e[0] == "primary_slice"] == [1]

    # 3) Forward LCP discovery across fresh shared system prompt + distinct user queries.
    opt_sliced.checkpoint = None
    sys_b = [(i * 5 + 2) % 60 + 1 for i in range(32)]
    q0 = [1, 2, 3, 4, 5]
    q1 = [9, 8, 7, 6, 5]
    q2 = [15, 16, 17, 18, 19]
    r0 = _finish_gen(opt_sliced.generate(sys_b + q0, 3, tok, None, None))
    r1 = _finish_gen(opt_sliced.generate(sys_b + q1, 3, tok, None, None))
    sys_cp_key = (id(opt_sliced.identity), tuple(sys_b))
    sys_bits_before = cache_digest(opt_sliced._checkpoints._entries[sys_cp_key]._cache)
    r2 = _finish_gen(opt_sliced.generate(sys_b + q2, 3, tok, None, None))
    assert r0["cloned_prompt_tokens"] == 0
    assert r1["cloned_prompt_tokens"] == 0
    assert r2["cloned_prompt_tokens"] == 32
    assert r2["text"] == split_reference([sys_b, q2[:-1], q2[-1:]], 3)
    assert cache_digest(opt_sliced._checkpoints._entries[sys_cp_key]._cache) == sys_bits_before
