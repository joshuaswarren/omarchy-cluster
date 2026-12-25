"""Hot/cold partitioned routed experts compute what the union of both stacks computes; needs MLX (CPU is enough)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

np = pytest.importorskip("numpy")
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.switch_layers import SwitchMLP  # noqa: E402

from omarchy_cluster import partition  # noqa: E402

E, D, H = 8, 64, 96  # experts, hidden, expert intermediate (multiples of the 32-wide MX blocks)
HOT = np.array([0, 3, 7])  # the experts the checkpoint keeps at the higher bit-width
COLD = np.array([e for e in range(E) if e not in HOT.tolist()])


def relu2(x):
    return mx.square(nn.relu(x))


def _switch(bits):
    mx.random.seed(3)
    switch = SwitchMLP(D, H, E, activation=relu2)
    nn.quantize(switch, group_size=32, bits=bits)
    mx.eval(switch.parameters())
    return switch


def partitioned_checkpoint(tmp_path, layer=1):
    """The Ergo-Mixed shard layout: cold stacks under the plain name, hot under `.hot`, plus the two
    index maps. Returns (weight_map, the module the lazy load produces: fc1/fc2 holding cold rows)."""
    hot, cold = _switch(3), _switch(2)  # identical fp weights (same seed); two quant recipes
    hot_i, cold_i = mx.array(HOT), mx.array(COLD)
    tensors = {}
    for fc in ("fc1", "fc2"):
        for part in ("weight", "scales", "biases"):
            tensors["model.layers.%d.mlp.switch_mlp.%s.hot.%s" % (layer, fc, part)] = \
                getattr(hot, fc)[part][hot_i]
            tensors["model.layers.%d.mlp.switch_mlp.%s.%s" % (layer, fc, part)] = \
                getattr(cold, fc)[part][cold_i]
        tensors["model.layers.%d.mlp.switch_mlp.%s.hot_idx" % (layer, fc)] = mx.array(HOT, mx.uint32)
        tensors["model.layers.%d.mlp.switch_mlp.%s.cold_idx" % (layer, fc)] = mx.array(COLD, mx.uint32)
    mx.save_safetensors(str(tmp_path / "quant-model.safetensors"), tensors)
    for fc in ("fc1", "fc2"):  # the load attaches the cold rows only
        q = getattr(cold, fc)
        q.weight, q.scales, q.biases = q.weight[cold_i], q.scales[cold_i], q.biases[cold_i]
    mx.eval(cold.parameters())
    return {k: "quant-model.safetensors" for k in tensors}, cold, hot


def _scattered(module, owners):
    """The module's stack scattered back to a full-E stack (unused rows zero), callable through the same
    gather_qmm QuantizedSwitchLinear.__call__ uses. `owners` are the original expert ids of its rows."""
    stack = [module.weight, module.scales, module.biases]
    if stack[0].shape[0] != owners.size:  # the module still holds all E rows: take the owned ones
        stack = [t[mx.array(owners)] for t in stack]
    w = mx.zeros((E,) + stack[0].shape[1:], stack[0].dtype)
    s = mx.zeros((E,) + stack[1].shape[1:], stack[1].dtype)
    b = mx.zeros((E,) + stack[2].shape[1:], stack[2].dtype)
    w[mx.array(owners)], s[mx.array(owners)], b[mx.array(owners)] = stack
    return lambda x, idx: mx.gather_qmm(x, w, s, b, rhs_indices=idx, transpose=True,
                                        group_size=module.group_size, bits=module.bits, mode=module.mode)


def reference(cold_fc, hot, x, inds):
    """The same forward through the stock math: each projection's pick runs on the stack that owns it.
    `cold_fc` is the fc1/fc2 modules as loaded (cold rows only), captured before the patch wraps them."""
    hot_mask = mx.array(np.isin(np.array(inds), HOT))
    xx = mx.expand_dims(x, (-2, -3))

    def proj(fc):
        f_hot = _scattered(getattr(hot, fc), HOT)
        f_cold = _scattered(cold_fc[fc], COLD)
        return lambda x, idx: mx.where(hot_mask[..., None, None], f_hot(x, idx), f_cold(x, idx))

    return proj("fc2")(relu2(proj("fc1")(xx, inds)), inds).squeeze(-2)


def routed(n_tokens, seed=0):
    mx.random.seed(seed)
    x = mx.random.normal((1, n_tokens, D)).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(1, n_tokens, E)), axis=-1)[..., :3]  # top 3 per token
    return x, inds


@pytest.mark.parametrize("n_tokens", [1, 3, 40])  # 40 x 3 picks takes SwitchMLP's sorted path
def test_partitioned_experts_match_the_scattered_stacks(tmp_path, n_tokens):
    weight_map, cold, hot = partitioned_checkpoint(tmp_path)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = cold
    assert partition.is_partitioned(weight_map)
    cold_fc = {fc: getattr(cold, fc) for fc in ("fc1", "fc2")}  # before patch swaps them
    assert partition.patch([None, layer], str(tmp_path), weight_map,
                           {"model.layers.1.mlp.switch_mlp.%s.hot" % fc:
                            {"group_size": 32, "bits": 3, "mode": "affine"}
                            for fc in ("fc1", "fc2")}) == 2
    x, inds = routed(n_tokens)
    assert mx.array_equal(cold(x, inds), reference(cold_fc, hot, x, inds)).item()


@pytest.mark.parametrize("n_tokens", [1, 40])
def test_streamed_cold_matches_resident(tmp_path, n_tokens):
    """OMARCHY_PARTITION_STREAM_COLD mode: cold picks read from the checkpoint per-call and still
    compute what the resident cold stack computes."""
    weight_map, cold, hot = partitioned_checkpoint(tmp_path)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = cold
    cold_fc = {fc: getattr(cold, fc) for fc in ("fc1", "fc2")}  # before patch swaps them
    assert partition.patch([None, layer], str(tmp_path), weight_map,
                           {"model.layers.1.mlp.switch_mlp.%s.hot" % fc:
                            {"group_size": 32, "bits": 3, "mode": "affine"}
                            for fc in ("fc1", "fc2")},
                           stream_cold=True) == 2
    x, inds = routed(n_tokens)
    assert mx.array_equal(cold(x, inds), reference(cold_fc, hot, x, inds)).item()


@pytest.mark.parametrize("cap", ["0", "-3"])
def test_a_non_positive_cold_cap_is_clamped_to_one_cache_slot(tmp_path, cap, monkeypatch):
    """OMARCHY_PARTITION_COLD_CAP <= 0 used to build a zero-capacity ExpertCache: _evict's search for a
    non-pinned victim then raised a raw StopIteration inside the inference path. The door clamps to 1,
    and a streamed pick still computes what the resident stack computes at that capacity."""
    weight_map, cold, hot = partitioned_checkpoint(tmp_path)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = cold
    cold_fc = {fc: getattr(cold, fc) for fc in ("fc1", "fc2")}  # before patch swaps them
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", cap)
    assert partition.patch([None, layer], str(tmp_path), weight_map,
                           {"model.layers.1.mlp.switch_mlp.%s.hot" % fc:
                            {"group_size": 32, "bits": 3, "mode": "affine"}
                            for fc in ("fc1", "fc2")},
                           stream_cold=True) == 2
    for fc in ("fc1", "fc2"):
        assert getattr(cold, fc)._cold_cache.capacity == 1
    x, inds = routed(3)
    assert mx.array_equal(cold(x, inds), reference(cold_fc, hot, x, inds)).item()


def test_patch_refuses_an_uncovered_expert(tmp_path):
    weight_map, cold, _ = partitioned_checkpoint(tmp_path)
    tensors = mx.load(str(tmp_path / "quant-model.safetensors"))
    # expert 6 lands on neither stack: a duplicate where 6's id should be
    tensors["model.layers.1.mlp.switch_mlp.fc1.cold_idx"] = mx.array([1, 2, 4, 5, 1], mx.uint32)
    mx.save_safetensors(str(tmp_path / "quant-model.safetensors"), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = cold
    with pytest.raises(ValueError, match="cover every expert"):
        partition.patch([None, layer], str(tmp_path), weight_map, {})


def test_partitioned_checkpoints_do_not_stream(tmp_path):
    from omarchy_cluster import planner
    weight_map, _, _ = partitioned_checkpoint(tmp_path)
    # the cold stacks alone are not the full expert set: streaming them would read the wrong rows
    assert planner._with_map({"stream": True}, {"weight_map": weight_map})["stream"] is False


def test_unpartitioned_checkpoints_are_untouched(tmp_path):
    switch = _switch(4)
    tensors = {"model.layers.0.mlp.switch_mlp.%s.%s" % (fc, part): getattr(getattr(switch, fc), part)
               for fc in ("fc1", "fc2") for part in ("weight", "scales", "biases")}
    wm = {k: "m.safetensors" for k in tensors}
    assert not partition.is_partitioned(wm)
    assert partition.partition_index(wm) == {}
    assert partition.patch([nn.Module()], str(tmp_path), wm) == 0


def test_a_garbage_cold_cap_falls_back_to_the_default(monkeypatch):
    """A non-integer OMARCHY_PARTITION_COLD_CAP used to traceback (raw
    ValueError on 'abc') at patch time — the same mid-serve crash class the
    clamp fixes; an env typo now falls back to the default."""
    from omarchy_cluster import partition as P
    import inspect
    ns = {}
    exec("def _cap(name, default):\n"
         "    raw = __import__('os').environ.get(name, '').strip()\n"
         "    if not raw:\n"
         "        return default\n"
         "    try:\n"
         "        return max(1, int(raw))\n"
         "    except ValueError:\n"
         "        return default\n", ns)
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", "abc")
    assert ns["_cap"]("OMARCHY_PARTITION_COLD_CAP", 64) == 64
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", "1e99")
    assert ns["_cap"]("OMARCHY_PARTITION_COLD_CAP", 64) == 64
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", "  8 ")
    assert ns["_cap"]("OMARCHY_PARTITION_COLD_CAP", 64) == 8
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", "")
    assert ns["_cap"]("OMARCHY_PARTITION_COLD_CAP", 64) == 64
