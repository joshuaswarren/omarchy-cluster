"""Streamed routed experts compute what resident ones compute; needs MLX (CPU is enough)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.switch_layers import SwitchMLP  # noqa: E402

from omarchy_cluster import experts  # noqa: E402

E, D, H = 8, 64, 96  # experts, hidden, expert intermediate (multiples of the 32-wide MX blocks)


def relu2(x):
    return mx.square(nn.relu(x))


def quantized_switch(mode="mxfp4", bits=4):
    mx.random.seed(3)
    switch = SwitchMLP(D, H, E, activation=relu2)
    nn.quantize(switch, group_size=32, bits=bits, mode=mode)
    mx.eval(switch.parameters())
    return switch


def ergo_checkpoint(tmp_path, switch, layer=1):
    """The switch's experts as the released Ergo shards store them: uint8 codes and E8M0 scales, expert axis first."""
    names = {"fc1": "up_proj", "fc2": "down_proj"}
    tensors = {}
    for fc, stem in names.items():
        q = getattr(switch, fc)
        tensors["layers.%d.feed_forward.%s" % (layer, stem)] = q.weight.view(mx.uint8)
        tensors["layers.%d.feed_forward.%s_scale" % (layer, stem)] = q.scales
    mx.save_safetensors(str(tmp_path / "model-00003-of-00065.safetensors"), tensors)
    return {k: "model-00003-of-00065.safetensors" for k in tensors}


def routed(n_tokens, seed=0):
    mx.random.seed(seed)
    x = mx.random.normal((1, n_tokens, D)).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(1, n_tokens, E)), axis=-1)[..., :2]  # top 2 distinct experts
    return x, inds


@pytest.mark.parametrize("n_tokens", [1, 3, 40])  # 40 x 2 >= 64 picks takes SwitchMLP's sorted path
def test_streamed_experts_match_resident_ones(tmp_path, n_tokens):
    switch = quantized_switch()
    x, inds = routed(n_tokens)
    want = switch(x, inds)
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    assert experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=3, chunk=2) == 1
    assert not hasattr(switch.fc1, "weight")  # the resident copies are gone
    got = switch(x, inds)
    assert mx.array_equal(got, want).item()
    held = switch.fc1.cache
    assert len(held.held) <= 3
    assert held.reads == len(set(inds.flatten().tolist()))  # one read per distinct expert of the call


def test_the_cache_reads_an_expert_once_while_it_stays_held(tmp_path):
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), weight_map, capacity=2, chunk=2)
    x, _ = routed(1)
    pick = mx.array([[[1, 4]]])
    for _ in range(3):
        switch(x, pick)
    assert switch.fc1.cache.reads == 2 and switch.fc2.cache.reads == 2
    switch(x, mx.array([[[5, 4]]]))  # 5 is new; 1 is the least recently used and goes
    assert switch.fc1.cache.reads == 3 and list(switch.fc1.cache.held) == [4, 5]


def test_converted_mlx_checkpoints_stream_too(tmp_path):
    switch = quantized_switch(mode="affine", bits=4)
    x, inds = routed(3)
    want = switch(x, inds)
    tensors = {"model.layers.0.mlp.switch_mlp.%s.%s" % (fc, part): getattr(getattr(switch, fc), part)
               for fc in ("fc1", "fc2") for part in ("weight", "scales", "biases")}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([layer], str(tmp_path), {k: "model.safetensors" for k in tensors}, capacity=8, chunk=2)
    assert mx.array_equal(switch(x, inds), want).item()


def test_a_layer_whose_experts_the_index_does_not_name_is_refused(tmp_path):
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = quantized_switch()
    with pytest.raises(KeyError):
        experts.stream_experts([layer], str(tmp_path), {"layers.0.attention.wo.weight": "x"}, capacity=1, chunk=2)


def test_a_rank_streams_only_when_its_layers_do_not_fit(tmp_path, monkeypatch):
    from omarchy_cluster import facts, planner, rank
    switch = quantized_switch()
    weight_map = ergo_checkpoint(tmp_path, switch, layer=1)
    inner = nn.Module()
    dense, moe = nn.Module(), nn.Module()
    moe.mlp = nn.Module()
    moe.mlp.switch_mlp = switch
    inner.layers = [dense, moe]
    inner.pipeline_rank, inner.pipeline_size = 0, 2
    MB = 10 ** 6
    info = {"ref": "t/moe", "path": str(tmp_path), "layers": 2, "hidden": D, "kv_heads": 1, "head_dim": 8,
            "kv_layers": 2, "kv_pattern": [True, True], "kv_window_layers": [False, False], "kv_window": 0,
            "experts": E, "top_k": 2, "expert_bytes": 30 * MB, "moe_layers": 1, "dense_bytes_per_layer": 20 * MB,
            "weights_bytes": 40 * MB + E * 30 * MB, "weight_map": weight_map, "stream": True}
    monkeypatch.setattr(rank, "_split_info", lambda ref: info)
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 10 ** 10)
    assert rank._stream_short_layers(inner, "t/moe") == 0  # 280 MB fit in 10 GB: resident as before
    assert hasattr(switch.fc1, "weight")
    free = 300 * MB  # 270 MB usable: the dense layers (40 MB) and 2 x 2 in flight (120 MB) leave room for 3 experts
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: free)
    assert planner.max_layers(free, info) < 2 <= planner.stage_cap(free, info)
    assert rank._stream_short_layers(inner, "t/moe") == 1
    assert switch.fc1.cache.capacity == 3 and switch.fc1.chunk == 2


def test_a_prefill_reads_its_experts_a_chunk_at_a_time_and_matches(tmp_path):
    switch = quantized_switch()
    x, inds = routed(40, seed=1)  # every one of the 8 experts is picked
    want = switch(x, inds)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), ergo_checkpoint(tmp_path, switch), capacity=0, chunk=3)
    assert mx.array_equal(switch(x, inds), want).item()
    assert switch.fc1.cache.reads == E and len(switch.fc1.cache.held) == 0


def test_swiglu_experts_stream_too(tmp_path):
    from mlx_lm.models.switch_layers import SwitchGLU
    mx.random.seed(4)
    glu = SwitchGLU(D, H, E)
    nn.quantize(glu, group_size=32, bits=4)
    mx.eval(glu.parameters())
    x, inds = routed(5)
    want = glu(x, inds)
    tensors = {"model.layers.2.mlp.switch_mlp.%s.%s" % (p, part): getattr(getattr(glu, p), part)
               for p in ("gate_proj", "up_proj", "down_proj") for part in ("weight", "scales", "biases")}
    mx.save_safetensors(str(tmp_path / "m.safetensors"), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = glu
    n = experts.stream_experts([None, None, layer], str(tmp_path), {k: "m.safetensors" for k in tensors}, 2, 2)
    assert n == 1 and mx.array_equal(glu(x, inds), want).item()
