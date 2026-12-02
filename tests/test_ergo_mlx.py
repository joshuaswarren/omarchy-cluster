"""Amazon Ergo through the cluster's mlx path (CPU): the config-only timing copy and the per-rank pipeline load.

The MXFP timing test uses mlx-lm's own qwen3_moe class. The load tests need omarchy-mlx's Ergo adapter and its tiny
fixture weights: point OMARCHY_MLX_SERVE at an omarchy-mlx checkout's `serve` directory, or they skip.
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from omarchy_cluster import adapters, rank  # noqa: E402

np = pytest.importorskip("numpy")
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")


def _moe_cfg_dir(tmp_path, quantization_config):
    d = tmp_path / "cfg"
    d.mkdir()
    cfg = {"model_type": "qwen3_moe", "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32,
           "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "num_experts": 8, "num_experts_per_tok": 2, "decoder_sparse_step": 1, "mlp_only_layers": [],
           "norm_topk_prob": True, "vocab_size": 96, "rms_norm_eps": 1e-06, "rope_theta": 10000.0,
           "max_position_embeddings": 512, "tie_word_embeddings": False,
           "quantization_config": quantization_config}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


@pytest.mark.parametrize("method,bits", [("mxfp4", 4), ("mxfp8", 8)])
def test_a_released_mxfp_checkpoint_times_quantized_experts_and_float_attention(tmp_path, method, bits):
    """Released MXFP checkpoints (Ergo, gpt-oss) name only quant_method and quantize only the routed experts."""
    from mlx_lm.utils import load_model
    d = _moe_cfg_dir(tmp_path, {"quant_method": method})
    model, _ = load_model(d, lazy=True, strict=False)
    rank._quantize_random_like_checkpoint(model, d)
    layer = model.model.layers[0]
    gate = layer.mlp.switch_mlp.gate_proj
    assert (type(gate).__name__, gate.mode, gate.bits, gate.group_size) == ("QuantizedSwitchLinear", method, bits, 32)
    assert type(layer.self_attn.q_proj).__name__ == "Linear"
    assert type(layer.mlp.gate).__name__ == "Linear"  # the router stays float, as in the release
    assert not mx.any(gate.weight).item() and (gate.scales == 127).all().item()  # E8M0 1.0


def test_layer_timing_never_builds_the_embedding(tmp_path, monkeypatch):
    """Ergo's float32 embedding is 8.6 GB; the timing copy times decoder layers from a random hidden state."""
    from mlx_lm.utils import load_model
    d = _moe_cfg_dir(tmp_path, {"quant_method": "mxfp4"})
    model, _ = load_model(d, lazy=True, strict=False)
    rank._quantize_random_like_checkpoint(model, d)

    class Refuse:
        def __getattr__(self, name):
            raise AssertionError("the timing touched embed_tokens.%s" % name)

        def __call__(self, *a):
            raise AssertionError("the timing called embed_tokens")

    model.model.embed_tokens = Refuse()
    assert rank._layer_ms(model, n=3, steps=2) >= 0.0


def _ergo():
    serve = os.environ.get("OMARCHY_MLX_SERVE")
    fixtures = Path(serve or ".").parent / "tests" / "fixtures" / "ergo"
    if not serve or not (fixtures / "weights.py").is_file():
        pytest.skip("OMARCHY_MLX_SERVE does not name an omarchy-mlx serve directory with the Ergo adapter")
    adapters.register_adapters()
    sys.path.insert(0, str(fixtures))
    import weights
    return weights


def _tokenizer_files(d, vocab):
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"<unk>" if i == 0 else "t%d" % i: i for i in range(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))


def _ergo_checkpoint(tmp_path, weights):
    """The tiny Ergo weights in the Amazon-FMR/Ergo layout: MXFP4 experts, one shard per layer plus one for the rest."""
    d = tmp_path / "ergo"
    d.mkdir()
    _, mxfp4, _ = weights.make_weights()
    shards = {}
    for key, value in mxfp4.items():
        name = "model-%05d.safetensors" % (int(key.split(".")[1]) + 1 if key.startswith("layers.") else 0)
        shards.setdefault(name, {})[key] = value
    for name, state in shards.items():
        weights.write_safetensors(str(d / name), state)
    index = {"metadata": {"total_size": sum(v.nbytes for v in mxfp4.values())},
             "weight_map": {k: n for n, s in shards.items() for k in s}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    (d / "config.json").write_text(json.dumps({**weights.CONFIG, "quantization_config": {"quant_method": "mxfp4"}}))
    _tokenizer_files(d, weights.CONFIG["vocab_size"])
    return d


class FakeGroup:
    def __init__(self, rank_, size):
        self._rank, self._size = rank_, size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


@pytest.fixture
def fresh_pipeline(monkeypatch):
    from mlx_lm.models.pipeline import PipelineMixin
    monkeypatch.setattr(PipelineMixin, "pipeline", PipelineMixin.pipeline)  # _sharded_load replaces it for the process
    monkeypatch.delenv("MLX_OMARCHY_PIPELINE_PRUNE", raising=False)


def test_a_native_ergo_checkpoint_loads_whole_and_matches_a_direct_load(tmp_path, fresh_pipeline):
    from mlx_lm.utils import load_model
    weights = _ergo()
    d = _ergo_checkpoint(tmp_path, weights)
    model, tok, _, _ = rank._sharded_load(str(d), FakeGroup(0, 1), counts=[8])
    direct, _ = load_model(d)
    ids = mx.array(weights.make_weights()[2].tolist())[None]
    np.testing.assert_array_equal(np.array(model(ids)), np.array(direct(ids)))
    assert tok.encode("t5 t7", add_special_tokens=False) == [5, 7]


@pytest.mark.parametrize("rank_", [0, 1])
def test_each_rank_loads_only_its_layers_from_native_ergo_shards(tmp_path, fresh_pipeline, rank_):
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model
    weights = _ergo()
    d = _ergo_checkpoint(tmp_path, weights)
    model, _, _, _ = rank._sharded_load(str(d), FakeGroup(rank_, 2), counts=[3, 5])
    direct = dict(tree_flatten(load_model(d)[0].parameters()))
    params = dict(tree_flatten(model.parameters()))
    held = sorted({int(k.split(".")[2]) for k in params if k.startswith("model.layers.")})
    assert held == ([5, 6, 7] if rank_ == 0 else [0, 1, 2, 3, 4])
    for key in [k for k in params if k.startswith("model.layers.")]:
        np.testing.assert_array_equal(np.array(params[key]), np.array(direct[key]), err_msg=key)
    # rank 1 runs the first layers and needs the embedding; rank 0 computes the logits and keeps the head
    assert ("model.embed_tokens.weight" in params) == (rank_ == 1)
    assert callable(model.lm_head) and (rank_ == 0) == ("lm_head.weight" in params)


def test_a_rank_refuses_an_index_with_a_missing_layer_or_its_shard_file(tmp_path, fresh_pipeline):
    weights = _ergo()
    d = _ergo_checkpoint(tmp_path, weights)
    index = json.loads((d / "model.safetensors.index.json").read_text())
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {**index, "weight_map": {k: v for k, v in index["weight_map"].items() if not k.startswith("layers.6.")}}))
    with pytest.raises(ValueError, match=r"layers \[6\]"):
        rank._sharded_load(str(d), FakeGroup(0, 2), counts=[3, 5])
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    (d / "model-00007.safetensors").unlink()  # layer 6, held by rank 0
    with pytest.raises(FileNotFoundError, match="model-00007"):
        rank._sharded_load(str(d), FakeGroup(0, 2), counts=[3, 5])
    rank._sharded_load(str(d), FakeGroup(1, 2), counts=[3, 5])  # rank 1 holds layers 0-4 and never reads that file


def test_a_rank_short_of_memory_streams_its_experts_and_matches_a_direct_load(tmp_path, fresh_pipeline, monkeypatch):
    from mlx_lm.utils import load_model
    from omarchy_cluster import facts
    weights = _ergo()
    d = _ergo_checkpoint(tmp_path, weights)
    from omarchy_cluster import planner
    info = rank._split_info(str(d))
    free = 100_000
    while planner.stream_layers(free - planner.table_bytes(info, 0, 1) / 0.9, info) < 8:
        free += 100_000  # the least memory that serves the 8 layers with their experts streamed
    assert planner.max_layers(free, info) < 8
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: free)
    model, _, _, _ = rank._sharded_load(str(d), FakeGroup(0, 1), counts=[8])
    streamed = [layer.mlp.switch_mlp.fc1 for layer in model.model.layers[1:]]
    assert all(type(fc).__name__ == "StreamedSwitchLinear" for fc in streamed)
    direct, _ = load_model(d)
    ids = mx.array(weights.make_weights()[2].tolist())[None]
    np.testing.assert_array_equal(np.array(model(ids)), np.array(direct(ids)))
    assert sum(fc.cache.reads for fc in streamed) > 0
