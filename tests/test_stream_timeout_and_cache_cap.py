"""Tests for configurable stream timeouts and streamed-expert memory caps."""
from types import SimpleNamespace

from omarchy_cluster import client, gateway, rank


def test_default_stream_timeout_respects_env(monkeypatch):
    monkeypatch.delenv("OMARCHY_STREAM_TIMEOUT_S", raising=False)
    assert client._default_stream_timeout() == 1800.0
    assert gateway._stream_timeout() == 1800.0

    monkeypatch.setenv("OMARCHY_STREAM_TIMEOUT_S", "3600")
    assert client._default_stream_timeout() == 3600.0
    assert gateway._stream_timeout() == 3600.0

    monkeypatch.setenv("OMARCHY_STREAM_TIMEOUT_S", "not-a-number")
    assert client._default_stream_timeout() == 1800.0
    assert gateway._stream_timeout() == 1800.0

    monkeypatch.setenv("OMARCHY_STREAM_TIMEOUT_S", "-5")
    assert client._default_stream_timeout() == 1800.0
    assert gateway._stream_timeout() == 1800.0


def test_stream_short_layers_respects_max_per_layer_and_cache_limit(monkeypatch):
    import sys

    seen = {}

    class FakeMx:
        @staticmethod
        def set_cache_limit(limit):
            seen["cache_limit"] = limit

    fake_mlx = SimpleNamespace(core=FakeMx)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", FakeMx)

    from omarchy_cluster import experts, facts, planner

    monkeypatch.setattr(rank, "_split_info", lambda _ref: {
        "stream": True,
        "weight_map": {"layers.0.feed_forward.up_proj": "s.safetensors"},
        "path": "/tmp/model",
        "top_k": 8,
        "expert_bytes": 1 << 20,
    })
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 64 * 1024**3)
    monkeypatch.setattr(planner, "max_layers", lambda _f, _i: 1)
    monkeypatch.setattr(planner, "table_bytes", lambda _i, _r, _s, _p: 0)
    monkeypatch.setattr(planner, "stream_layers", lambda _f, _i: 10)
    monkeypatch.setattr(planner, "resident_experts", lambda _f, _n, _i: 14)

    def fake_stream(layers, path, weight_map, per_layer, top_k, rank=None):
        seen["per_layer"] = per_layer
        return len(layers)

    monkeypatch.setattr(experts, "stream_experts", fake_stream)
    monkeypatch.setenv("OMARCHY_STREAM_MAX_PER_LAYER", "2")
    monkeypatch.setenv("OMARCHY_STREAM_CACHE_LIMIT_MB", "512")

    layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object()))
    inner = SimpleNamespace(layers=[layer, layer], pipeline_rank=0, pipeline_size=2)
    assert rank._stream_short_layers(inner, "model") == 2
    assert seen["per_layer"] == 2
    assert seen["cache_limit"] == 512 * 1024 * 1024
