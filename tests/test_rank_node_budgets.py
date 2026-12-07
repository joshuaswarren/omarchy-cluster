"""Tests for the rank's memory budget under the kernel's per-client GPU limit and chunked parameter evals."""
from types import SimpleNamespace

from omarchy_cluster import facts, rank


def _write_gpu_memory(root, text, node="renderD128"):
    d = root / node / "device"
    d.mkdir(parents=True)
    (d / "gpu_memory").write_text(text)


def test_gpu_client_budget_reads_limit_minus_committed(tmp_path):
    _write_gpu_memory(tmp_path, "user_committed 1073741824\nclient_limit 3221225472\n")
    assert facts.gpu_client_budget_bytes(str(tmp_path)) == 2147483648


def test_gpu_client_budget_skips_zero_limit_and_missing_files(tmp_path):
    _write_gpu_memory(tmp_path, "client_limit 0\n", node="renderD128")
    _write_gpu_memory(tmp_path, "client_limit 4294967296\n", node="renderD129")
    assert facts.gpu_client_budget_bytes(str(tmp_path)) == 4294967296
    assert facts.gpu_client_budget_bytes(str(tmp_path / "absent")) is None


def test_gpu_client_budget_requires_a_limit_line(tmp_path):
    _write_gpu_memory(tmp_path, "user_committed 1024\n")
    assert facts.gpu_client_budget_bytes(str(tmp_path)) is None
    _write_gpu_memory(tmp_path, "client_limit not-a-number\n", node="renderD129")
    assert facts.gpu_client_budget_bytes(str(tmp_path)) is None


def test_memory_budget_caps_free_at_client_limit(monkeypatch):
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 64 * 1024**3)
    monkeypatch.setattr(facts, "gpu_client_budget_bytes", lambda: 10 * 1024**3)
    assert facts.memory_budget_bytes() == 10 * 1024**3
    monkeypatch.setattr(facts, "gpu_client_budget_bytes", lambda: None)
    assert facts.memory_budget_bytes() == 64 * 1024**3


def test_memory_budget_caps_free_at_the_vulkan_device_heap(monkeypatch):
    """M2 Max, 2026-12-07: MemAvailable 85.8 GB and client_limit 87.5 GB, but the system Vulkan ICD exposes a
    62 GiB heap and the allocator refused at ~91 percent of it, so the planner kept 70 GB of layers resident and
    the rank died loading. The heap only exists once mlx.core is loaded (the rank), never in the agent."""
    import sys
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 85_842_378_752)
    monkeypatch.setattr(facts, "gpu_client_budget_bytes", lambda: 87_571_061_328)
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(device_info=lambda: {"total_memory": 66_571_993_088}))
    assert facts.memory_budget_bytes() == int(66_571_993_088 * 0.85)
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(device_info=lambda: {}))
    assert facts.memory_budget_bytes() == 85_842_378_752
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    assert facts.memory_budget_bytes() == 85_842_378_752


def test_memory_budget_takes_an_explicit_cap_for_ranks_that_share_a_node(monkeypatch):
    """Two streaming ranks on one node each saw the whole free memory, so the shorter one loaded its experts resident
    and took 87 GB. OMARCHY_MEMORY_BUDGET_BYTES bounds each rank to its share."""
    monkeypatch.setattr(facts, "memory_free_bytes", lambda: 115 * 1024**3)
    monkeypatch.setattr(facts, "vulkan_heap_budget_bytes", lambda: None)
    monkeypatch.setattr(facts, "gpu_client_budget_bytes", lambda: None)
    monkeypatch.setenv("OMARCHY_MEMORY_BUDGET_BYTES", str(57 * 1024**3))
    assert facts.memory_budget_bytes() == 57 * 1024**3
    monkeypatch.setenv("OMARCHY_MEMORY_BUDGET_BYTES", str(200 * 1024**3))
    assert facts.memory_budget_bytes() == 115 * 1024**3
    monkeypatch.setenv("OMARCHY_MEMORY_BUDGET_BYTES", "\u00b2")
    assert facts.memory_budget_bytes() == 115 * 1024**3


def test_parameter_eval_chunks_group_layers_in_order():
    params = [("model.layers.10.mlp.up", "w10"), ("model.embed_tokens.weight", "emb"),
              ("model.layers.2.mlp.up", "w2"), ("lm_head.weight", "head")]
    assert rank._parameter_eval_chunks(params) == [["emb", "head"], ["w2"], ["w10"]]


def test_stream_short_layers_budgets_against_client_limit(monkeypatch):
    import sys

    seen = {}

    class FakeMx:
        @staticmethod
        def set_cache_limit(limit):
            seen["cache_limit"] = limit

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=FakeMx))
    monkeypatch.setitem(sys.modules, "mlx.core", FakeMx)

    from omarchy_cluster import experts, planner

    monkeypatch.setattr(rank, "_split_info", lambda _ref: {
        "stream": True,
        "weight_map": {"layers.0.feed_forward.up_proj": "s.safetensors"},
        "path": "/tmp/model",
        "top_k": 8,
        "expert_bytes": 1 << 20,
    })
    monkeypatch.setattr(facts, "memory_budget_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(planner, "max_layers", lambda _f, _i: 1)
    monkeypatch.setattr(planner, "table_bytes", lambda _i, _r, _s, _p: 0)
    monkeypatch.setattr(planner, "stream_layers", lambda _f, _i: 10)

    def fake_resident(free, _n, _i):
        seen["free"] = free
        return 4

    monkeypatch.setattr(planner, "resident_experts", fake_resident)

    def fake_stream(layers, path, weight_map, per_layer, top_k, rank=None):
        seen["per_layer"] = per_layer
        return len(layers)

    monkeypatch.setattr(experts, "stream_experts", fake_stream)

    layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object()))
    inner = SimpleNamespace(layers=[layer, layer], pipeline_rank=0, pipeline_size=2)
    assert rank._stream_short_layers(inner, "model") == 2
    assert seen["free"] == 10 * 1024**3
