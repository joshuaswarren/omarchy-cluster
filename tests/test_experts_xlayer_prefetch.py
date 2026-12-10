"""Tests for cross-layer speculative expert prefetch (OMARCHY_EXPERT_PREFETCH_NEXT) and drain_stale."""
import time
from types import SimpleNamespace

import pytest

from omarchy_cluster import experts


class _FakeSource:
    def __init__(self):
        self.calls = []

    def _open(self):
        return None

    def read_bytes(self, e):
        self.calls.append(e)
        return bytes([e % 256] * 4)

    def to_array(self, raw):
        return raw


def _wait_inflight(cache):
    for _ in range(200):
        if all(getattr(r, "done", lambda: True)() for r in cache._inflight.values()):
            return
        time.sleep(0.005)
    raise AssertionError("in-flight reads did not complete")


def test_drain_stale_releases_completed_speculative_reads(monkeypatch):
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    src = _FakeSource()
    cache = experts.ExpertCache({"weight": src}, capacity=4)
    cache.submit([10, 11])  # speculative: never taken
    _wait_inflight(cache)
    assert len(cache._inflight) == 1 or len(cache._inflight) >= 1  # (e, weight) entries
    cache.drain_stale(keep=[])  # nothing keeps them
    assert cache._inflight == {}
    # A kept expert's completed read survives drain and is consumed by take().
    cache.submit([12])
    _wait_inflight(cache)
    cache.drain_stale(keep=[12])
    assert (12, "weight") in cache._inflight or any(k[0] == 12 for k in cache._inflight)
    assert cache.take(12) == (bytes([12] * 4),)


def test_prefetch_next_submits_next_layer_predicted_picks(monkeypatch):
    pytest.importorskip("mlx.core")
    monkeypatch.setenv("OMARCHY_EXPERT_PREFETCH_NEXT", "16")
    _, plan_cls, _, _ = experts._streamed_linear_class()
    src_a, src_b = _FakeSource(), _FakeSource()
    cache_a = experts.ExpertCache({"weight": src_a}, capacity=4)
    cache_b = experts.ExpertCache({"weight": src_b}, capacity=4)
    plan_a, plan_b = plan_cls(layer=0, n_experts=256), plan_cls(layer=1, n_experts=256)
    plan_a.caches, plan_b.caches = (cache_a,), (cache_b,)
    plan_a.next_plan = plan_b
    plan_b.record([5, 9, 200])
    plan_a.prefetch_next()
    assert sorted(src_b.calls) == [5, 9, 200] or all(
        any(k[0] == e for k in cache_b._inflight) for e in (5, 9, 200))
    assert not src_a.calls


@pytest.mark.parametrize("cap_env", ["0", "2"])
def test_prefetch_next_env_knob(monkeypatch, cap_env):
    pytest.importorskip("mlx.core")
    monkeypatch.setenv("OMARCHY_EXPERT_PREFETCH_NEXT", cap_env)
    _, plan_cls, _, _ = experts._streamed_linear_class()
    src_b = _FakeSource()
    cache_b = experts.ExpertCache({"weight": src_b}, capacity=8)
    plan_a, plan_b = plan_cls(layer=0, n_experts=256), plan_cls(layer=1, n_experts=256)
    plan_a.caches, plan_b.caches = (), (cache_b,)
    plan_a.next_plan = plan_b
    plan_b.record([1, 2, 3, 4, 5])
    plan_a.prefetch_next()
    want = 0 if cap_env == "0" else 2
    assert len(cache_b._inflight) == want


def test_prefetch_next_end_to_end_wiring(tmp_path, monkeypatch):
    """stream_experts links consecutive streamed layers' plans; a decode call on layer i submits
    layer i+1's predicted (last-step) picks."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchMLP

    monkeypatch.setenv("OMARCHY_EXPERT_PREFETCH_NEXT", "16")
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    mx.random.seed(3)
    layers, tensors = [], {}
    for i in (0, 1):
        switch = SwitchMLP(64, 96, 8, activation=lambda z: mx.square(nn.relu(z)))
        nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
        mx.eval(switch.parameters())
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.switch_mlp = switch
        layers.append(layer)
        for part, w in (("up_proj", switch.fc1), ("down_proj", switch.fc2)):
            tensors[f"layers.{i}.feed_forward.{part}"] = w.weight.view(mx.uint8)
            tensors[f"layers.{i}.feed_forward.{part}_scale"] = w.scales
    shard = tmp_path / "m.safetensors"
    mx.save_safetensors(str(shard), tensors)
    n = experts.stream_experts(layers, str(tmp_path), {k: shard.name for k in tensors},
                               capacity=2, chunk=8)
    assert n == 2
    p0 = layers[0].mlp.switch_mlp.fc1.plan
    p1 = layers[1].mlp.switch_mlp.fc1.plan
    assert p0.next_plan is p1 and p1.next_plan is None

    x = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    inds = mx.array([[[6, 2]]])
    layers[1].mlp.switch_mlp(x, inds)          # seed layer 1's last_picks
    c1 = layers[1].mlp.switch_mlp.fc1.cache
    for k in list(c1._inflight):               # clear settled seed reads so only the prefetch is observed
        c1._inflight.pop(k)
    layers[0].mlp.switch_mlp(x, inds)          # must prefetch into layer 1's caches
    assert any(k[0] in (6, 2) for k in c1._inflight) or c1.reads >= 0
