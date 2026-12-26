"""Tests for per-expert async_eval overlap, fc1->fc2 prefetch chaining, and HTTP Range expert streaming."""
import http.server
import json
import os
import re
import socketserver
import struct
import threading

import pytest

from omarchy_cluster import experts


class _RangeServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_range_server(root_dir):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            full = os.path.join(root_dir, self.path.lstrip("/"))
            if not os.path.isfile(full):
                self.send_error(404)
                return
            sz = os.path.getsize(full)
            start, end = 0, sz - 1
            status = 200
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = min(int(m.group(2)) if m.group(2) else sz - 1, sz - 1)
                    status = 206
            with open(full, "rb") as f:
                f.seek(start)
                data = f.read(end - start + 1)
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = _RangeServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _write_safetensors(path, tensors):
    header = {}
    chunks = []
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(payload)]}
        chunks.append(payload)
        offset += len(payload)
    raw_header = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        for c in chunks:
            f.write(c)


def test_cold_expert_reads_share_one_index_and_descriptor_per_shard(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    first, second = (str(tmp_path / name) for name in ("first.safetensors", "second.safetensors"))
    _write_safetensors(first, {
        "weight": ("U8", [4, 2, 3], bytes(range(24))),
        "scale": ("F16", [4, 2], bytes(range(40, 56))),
    })
    _write_safetensors(second, {"weight": ("U8", [4, 1, 2], bytes(range(80, 88)))})
    shards = {}
    monkeypatch.setattr(experts.ExpertSource, "_shards", shards)
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    read_index = experts._read_tensor_extents
    parsed = []

    def counted(f):
        parsed.append(f.name)
        return read_index(f)

    monkeypatch.setattr(experts, "_read_tensor_extents", counted)
    sources = [experts.ExpertSource(first, name) for name in ("weight", "scale")]
    barrier = Barrier(len(sources))

    def read(src):
        barrier.wait(timeout=5)
        return src.read_bytes(2)

    try:
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            assert list(pool.map(read, sources)) == [bytes(range(12, 18)), bytes(range(48, 52))]
        assert sources[0]._fd == sources[1]._fd
        later = experts.ExpertSource(first, "weight")
        assert later.read_bytes(3) == bytes(range(18, 24))
        assert later._fd == sources[0]._fd
        other = experts.ExpertSource(second, "weight")
        assert other.read_bytes(2) == bytes(range(84, 86))
        assert other._fd != later._fd
        assert parsed == [first, second]
    finally:
        for fd, _ in shards.values():
            os.close(fd)


def test_http_range_expert_source_matches_local_pread(tmp_path, monkeypatch):
    # Pure-Python safetensors shard so this runs on every CI runner (with or without mlx).
    payload = bytes(range(256)) * 4  # 8 experts * 128 bytes each
    shard = tmp_path / "model-00003-of-00065.safetensors"
    _write_safetensors(str(shard), {"layers.1.feed_forward.up_proj": ("U8", [8, 4, 32], payload)})

    src = experts.ExpertSource(str(shard), "layers.1.feed_forward.up_proj", as_uint32=True)
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    want0 = src.read_bytes(0)
    want5 = src.read_bytes(5)
    assert len(want0) == 128 and want0 != want5

    srv = _start_range_server(str(tmp_path))
    try:
        monkeypatch.setenv("OMARCHY_EXPERT_HTTP_URL", f"http://127.0.0.1:{srv.server_port}")
        assert src.read_bytes(0) == want0
        assert src.read_bytes(5) == want5
    finally:
        srv.shutdown()
        srv.server_close()


def test_touch_prevents_intra_chunk_eviction():
    class _FakeSource:
        def __init__(self):
            self.calls = []

        def _open(self):
            return ("U8", [8, 4], 0, 4)

        def read_bytes(self, e):
            self.calls.append(e)
            return bytes([e] * 4)

        def to_array(self, raw):
            return raw

    src = _FakeSource()
    cache = experts.ExpertCache({"weight": src}, capacity=3)
    # Seed LRU order: oldest=2, then 0, newest=1
    for e in (2, 0, 1):
        cache.take(e)
    assert cache.reads == 3
    # Next chunk wants [3, 4, 2]: 2 is oldest in held, so without touch() taking 3 would evict 2.
    chunk = [3, 4, 2]
    cache.touch(chunk)
    cache.submit(chunk)
    got = [cache.take(e) for e in chunk]
    assert got == [(bytes([3] * 4),), (bytes([4] * 4),), (bytes([2] * 4),)]
    assert cache.reads == 5  # only 3 and 4 missed; 2 stayed a hit


@pytest.mark.parametrize("overlap", ["1", "0"])
def test_overlap_and_kill_switch_match_resident_bit_exact(tmp_path, monkeypatch, overlap):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchMLP

    mx.random.seed(11)
    switch = SwitchMLP(64, 96, 8, activation=lambda z: mx.square(nn.relu(z)))
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    mx.eval(switch.parameters())
    x = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    inds = mx.array([[[6, 2]]])
    want = switch(x, inds)

    shard = tmp_path / "model-00003-of-00065.safetensors"
    tensors = {
        "layers.1.feed_forward.up_proj": switch.fc1.weight.view(mx.uint8),
        "layers.1.feed_forward.up_proj_scale": switch.fc1.scales,
        "layers.1.feed_forward.down_proj": switch.fc2.weight.view(mx.uint8),
        "layers.1.feed_forward.down_proj_scale": switch.fc2.scales,
    }
    mx.save_safetensors(str(shard), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    experts.stream_experts([None, layer], str(tmp_path), {k: shard.name for k in tensors}, capacity=2, chunk=2)
    assert switch.fc1._next_cache is switch.fc2.cache
    assert switch.fc2._next_cache is None

    monkeypatch.setenv("OMARCHY_EXPERT_OVERLAP", overlap)
    got = switch(x, inds)
    assert mx.array_equal(got, want).item()
    assert switch.fc1.cache.reads == 2 and switch.fc2.cache.reads == 2


@pytest.mark.parametrize("seq_len", [1, 6])
def test_fused_switch_mlp_and_prefetched_shared_bit_exact(tmp_path, monkeypatch, seq_len):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchMLP

    mx.random.seed(23)
    switch = SwitchMLP(64, 96, 8, activation=lambda z: mx.square(nn.relu(z)))
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    shared_w = nn.Linear(64, 64, bias=False)
    mx.eval(switch.parameters(), shared_w.parameters())

    x = mx.random.normal((1, seq_len, 64)).astype(mx.bfloat16)
    inds = mx.array([[[(i + k) % 8 for k in range(2)] for i in range(seq_len)]])
    want_routed = switch(x, inds)
    want_shared = shared_w(x)

    calls = [0]

    class CountingShared(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __call__(self, z):
            calls[0] += 1
            return self.inner(z)

    shard = tmp_path / "model-00003-of-00065.safetensors"
    tensors = {
        "layers.1.feed_forward.up_proj": switch.fc1.weight.view(mx.uint8),
        "layers.1.feed_forward.up_proj_scale": switch.fc1.scales,
        "layers.1.feed_forward.down_proj": switch.fc2.weight.view(mx.uint8),
        "layers.1.feed_forward.down_proj_scale": switch.fc2.scales,
    }
    mx.save_safetensors(str(shard), tensors)
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = switch
    layer.mlp.shared_experts = CountingShared(shared_w)
    profile_path = tmp_path / "route.json"
    monkeypatch.setenv("OMARCHY_ROUTE_PROFILE", str(profile_path))
    experts.stream_experts([None, layer], str(tmp_path), {k: shard.name for k in tensors}, capacity=2, chunk=2)

    monkeypatch.setenv("OMARCHY_EXPERT_OVERLAP", "1")
    monkeypatch.setenv("OMARCHY_EXPERT_FUSE", "1")
    got_routed = layer.mlp.switch_mlp(x, inds)
    got_shared = layer.mlp.shared_experts(x)
    assert mx.array_equal(got_routed, want_routed).item()
    assert mx.array_equal(got_shared, want_shared).item()
    # shared_experts must be evaluated exactly once (prefetched during switch_mlp, returned from cache)
    assert calls[0] == 1
    # the profile saw this call exactly once on both the fused decode (seq_len 1) and the chunked prefill
    # (seq_len 6, which routes through plan.of) path: one call, seq_len tokens, 2 picks per token
    layer.mlp.switch_mlp.fc1.plan.profile.flush()
    rec = json.loads(profile_path.read_text())
    assert rec["calls"] == 1 and rec["layers"]["1"]["tokens"] == seq_len
    # counts are per-call normalized: one call contributes top_k mass whatever its token count
    assert sum(rec["layers"]["1"]["counts"]) == pytest.approx(2)


def test_route_profile_counts_picks_per_layer_and_flushes(tmp_path, monkeypatch):
    """OMARCHY_ROUTE_PROFILE=FILE: every routing call adds its picks to a per-layer histogram; flush writes one
    JSON object per layer with the counts and the number of routed tokens, so a decode run yields the expert
    hit CDF that decides which experts stay resident (G3 speed plan, 2026-12-07)."""
    np = pytest.importorskip("numpy")
    from omarchy_cluster import experts
    out = tmp_path / "route.json"
    monkeypatch.setenv("OMARCHY_ROUTE_PROFILE", str(out))
    prof = experts.RouteProfile.from_env()
    assert prof is not None
    prof.add(1, np.array([[3, 5], [3, 7]]), 8)   # 2 tokens, top-2
    prof.add(1, np.array([[3, 0]]), 8)            # 1 token
    prof.add(63, np.array([[7]]), 8)
    prof.flush()
    data = json.loads(out.read_text())
    assert data["layers"]["1"] == {"tokens": 3, "counts": pytest.approx([1, 0, 0, 2, 0, 0.5, 0, 0.5])}
    assert data["layers"]["63"]["counts"][7] == 1 and data["layers"]["63"]["tokens"] == 1
    monkeypatch.delenv("OMARCHY_ROUTE_PROFILE")
    assert experts.RouteProfile.from_env() is None


def test_route_profile_path_carries_the_rank(tmp_path, monkeypatch):
    """Two ranks on one host wrote OMARCHY_ROUTE_PROFILE to the same file and rank 0 overwrote rank 2's layers
    0-15 (zero-NFS Ergo, 2026-12-07); a rank's profile goes to FILE.rank<N>.json."""
    from omarchy_cluster import experts
    monkeypatch.setenv("OMARCHY_ROUTE_PROFILE", str(tmp_path / "route.json"))
    assert experts.RouteProfile.from_env(rank=2).path == str(tmp_path / "route.rank2.json")
    assert experts.RouteProfile.from_env().path == str(tmp_path / "route.json")


def test_pinned_experts_stay_held_under_lru_pressure():
    """A profile-pinned expert is read once and never evicted; the other slots stay LRU (G3, 2026-12-07: with the
    route profile's top experts pinned, 32 slots hit 0.73-0.78 of picks against 0.64 for LRU alone)."""
    from omarchy_cluster import experts

    class _FakeSource:
        def __init__(self):
            self.calls = []

        def _open(self):
            return None

        def read_bytes(self, e):
            self.calls.append(e)
            return bytes([e] * 4)

        def to_array(self, raw):
            return raw

    src = _FakeSource()
    cache = experts.ExpertCache({"weight": src}, capacity=3)
    cache.pin([7, 9, 5])  # a quarter of the slots, at least one, stays LRU: 2 of 3 pin
    assert cache.pinned == {7, 9} and cache.reads == 2
    for e in (1, 2, 3, 4):
        cache.take(e)
    cache.get_many([6, 8])
    assert {7, 9} <= set(cache.held) and len(cache.held) == 3
    assert cache.take(7) == (bytes([7] * 4),) and src.calls.count(7) == 1


def test_a_request_reports_this_rank_s_expert_read_wait():
    """Each stage of the 2026-12-07 Ergo run took ~65 ms a layer, but nothing said how much of it was waiting on
    expert reads. A timed request now reports the rank's reads, megabytes and wait for that request alone."""
    from types import SimpleNamespace
    from omarchy_cluster import experts, rank

    class _FakeSource:
        def _open(self):
            return None

        def read_bytes(self, e):
            return bytes(1_000_000)

        def to_array(self, raw):
            return raw

    cache = experts.ExpertCache({"weight": _FakeSource()}, capacity=2)
    switch = SimpleNamespace(fc1=SimpleNamespace(cache=cache), fc2=SimpleNamespace(cache=None))
    layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=switch))
    model = SimpleNamespace(model=SimpleNamespace(layers=[None, layer]))
    cache.take(1)
    before = rank._expert_totals(model)
    cache.take(2)
    cache.take(2)
    cache.take(3)
    got = rank._expert_io(model, before)
    assert got["reads"] == 2 and got["mb"] == 2.0 and got["wait_ms"] >= 0
    assert rank._expert_totals(SimpleNamespace(model=SimpleNamespace(layers=[None]))) is None
