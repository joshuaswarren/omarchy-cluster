"""CP-KV send-side unit tests: staged-batch planning, head-group rendezvous
routing, and the staged send path over FakeShim (hardware-free; the fake's
stage primitives mirror the real shim's flat ABI)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster.cp_kv import route_head_group, stage_batches
from omarchy_cluster.roce_transport import (FakeShim, RoceUnavailable,
                                           connect_endpoint,
                                           scatter_write_chunks,
                                           stage_gather_write)


def test_stage_batches_refuses_a_negative_chunk_offset():
    # the length was validated but not the offset: a corrupted chunk list
    # with a negative src_off staged a batch that reads before the source
    # buffer (the same out-of-bounds-read-before-base class the exo_pair
    # mock-server bound closed)
    with pytest.raises(ValueError, match="negative chunk offset -8"):
        stage_batches([(-8, 16)])
    # a zero offset is the base and stays legal
    batches = stage_batches([(0, 16)])
    assert batches == [{"chunks": [(0, 16)], "total": 16}]


def test_stage_batches_caps_at_16_chunks():
    chunks = [(i * 64, 64) for i in range(40)]
    batches = stage_batches(chunks)
    assert [len(b["chunks"]) for b in batches] == [16, 16, 8]
    flat = [c for b in batches for c in b["chunks"]]
    assert flat == chunks
    assert sum(b["total"] for b in batches) == 40 * 64


def test_stage_batches_split_by_stage_len():
    chunks = [(0, 60)] * 10
    batches = stage_batches(chunks, stage_len=100)
    assert all(b["total"] <= 100 for b in batches)
    assert [len(b["chunks"]) for b in batches] == [1] * 10


def test_stage_batches_chunk_larger_than_stage_len_raises():
    with pytest.raises(ValueError):
        stage_batches([(0, 200)], stage_len=100)


def test_stage_batches_negative_length_raises():
    with pytest.raises(ValueError):
        stage_batches([(0, -1)])


def test_stage_batches_zero_batch_raises():
    with pytest.raises(ValueError):
        stage_batches([(0, 8)], batch=0)


def test_stage_batches_empty_has_no_batches():
    assert stage_batches([]) == []


def test_route_head_group_is_deterministic():
    peers = ["n1", "n2", "n3", "n4"]
    lat = {p: 100 for p in peers}
    first = [route_head_group("hg-%d" % i, peers, lat) for i in range(50)]
    again = [route_head_group("hg-%d" % i, peers, lat) for i in range(50)]
    assert first == again


def test_route_head_group_empty_peers_is_none():
    assert route_head_group("hg", [], {}) is None


def test_route_head_group_survives_peer_removal():
    peers = ["n%d" % i for i in range(5)]
    lat = {p: 100 for p in peers}
    keys = ["hg-%d" % i for i in range(200)]
    before = {k: route_head_group(k, peers, lat) for k in keys}
    removed = "n0"
    survivors = [p for p in peers if p != removed]
    after = {k: route_head_group(k, survivors, lat) for k in keys}
    for k in keys:
        if before[k] != removed:
            assert after[k] == before[k], \
                "removing n0 reshuffled a group it did not own"
    assert set(after.values()) == set(survivors)


def test_route_head_group_prefers_the_faster_link():
    peers = ["fast", "slow"]
    lat = {"fast": 100, "slow": 10000}
    winners = [route_head_group("hg-%d" % i, peers, lat) for i in range(100)]
    assert winners.count("fast") > 90


def test_route_head_group_new_peer_takes_about_one_share():
    peers = ["n%d" % i for i in range(5)]
    lat = {p: 100 for p in peers}
    keys = ["hg-%d" % i for i in range(400)]
    before = {k: route_head_group(k, peers, lat) for k in keys}
    grown = peers + ["new"]
    grown_lat = dict(lat)
    grown_lat["new"] = 100
    after = {k: route_head_group(k, grown, grown_lat) for k in keys}
    new_keys = sum(1 for k in keys if after[k] == "new")
    assert 0.04 < new_keys / len(keys) < 0.30, "a 6th peer takes ~1/6"
    assert all(after[k] == before[k] for k in keys if after[k] != "new")


def test_route_head_group_unmeasured_peer_is_penalized_not_preferred():
    peers = ["n%d" % i for i in range(5)]
    lat = {p: 100 for p in peers}
    keys = ["hg-%d" % i for i in range(400)]
    before = {k: route_head_group(k, peers, lat) for k in keys}
    after = {k: route_head_group(k, peers + ["new"], lat) for k in keys}
    new_keys = sum(1 for k in keys if after[k] == "new")
    assert new_keys / len(keys) < 0.05, \
        "an unmeasured peer counts at NEUTRAL_LATENCY and stays disfavored"


def _pair_with_chunks(count, chunk=128):
    tx = FakeShim(qp=1, wire=bytearray(1 << 20))
    rx = FakeShim(qp=2, wire=bytearray(1 << 20))
    tx.open()
    rx.open()
    tx.register(1 << 20)
    rx.register(1 << 20)
    tx.peer = rx
    rx.peer = tx
    tx.qp_state = "RTS"
    rx.qp_state = "RTS"
    chunks = []
    for i in range(count):
        src = 4096 + i * chunk
        tx.wire[src:src + chunk] = bytes([i % 256]) * chunk
        chunks.append((src, chunk))
    return tx, rx, chunks


def test_stage_gather_write_lands_the_packed_layout_in_order():
    tx, rx, chunks = _pair_with_chunks(40, chunk=64)
    dst_base = 65536
    posts = stage_gather_write(tx, dst_base, chunks)
    assert posts == 3  # batches of 16 + 16 + 8
    for i in range(40):
        expect = bytes([i % 256]) * 64
        off = dst_base + i * 64
        assert rx.wire[off:off + 64] == expect, \
            "batch landing out of list order at chunk %d" % i
    stage_writes = [c for c in tx.calls
                    if isinstance(c, tuple) and c[0] == "stage_write"]
    assert [c[3] for c in stage_writes] == [16 * 64, 16 * 64, 8 * 64]


def test_stage_gather_write_needs_the_shim_opened():
    tx = FakeShim(qp=1, wire=bytearray(1 << 20))
    rx = FakeShim(qp=2, wire=bytearray(1 << 20))
    tx.peer = rx
    with pytest.raises(RoceUnavailable):
        stage_gather_write(tx, 0, [(64, 64)])


def test_scatter_write_chunks_sends_one_post_per_chunk():
    tx, rx, chunks = _pair_with_chunks(16)
    n = scatter_write_chunks(tx, 70000, chunks)
    assert n == 16
    posts = [c for c in tx.calls
             if isinstance(c, tuple) and c[0] == "post_write"]
    assert len(posts) == 16
    for i in range(16):
        off = 70000 + i * 128
        assert rx.wire[off:off + 128] == bytes([i % 256]) * 128


def test_connect_endpoint_passes_the_peer_rkey_and_vaddr():
    """swe2high catch on #266: the bench passed shim.rkey()/shim.vaddr()
    (our own buffer) to connect, so RDMA WRITEs targeted our own memory
    instead of the peer's staged window. The record's values must win."""
    shim = FakeShim(qp=1, wire=bytearray(1 << 20))
    shim.open()
    shim.register(1 << 20)
    ep = {"gid": "aa" * 16, "gid_index": 3, "qp": 9, "psn": 7,
          "rkey": 0xBEEF, "vaddr": 0xDEAD0000, "len": 1 << 20}
    connect_endpoint(shim, ep, gid_index=3, mtu_enum=3)
    assert shim.connect_args["rkey"] == 0xBEEF
    assert shim.connect_args["vaddr"] == 0xDEAD0000
    assert shim.connect_args["qp"] == 9
    assert shim.connect_args["gid"] == "aa" * 16
    assert shim.connect_args["self_psn"] == shim.psn()
    assert shim.connect_args["sgid_index"] == 3  # OUR gid, not the peer's
    assert shim.qp_state == "RTS"


def test_stage_gather_write_covers_the_same_bytes_as_scatter():
    tx, rx, chunks = _pair_with_chunks(16)
    scatter = FakeShim(qp=3, wire=bytearray(1 << 20))
    scatter.peer = FakeShim(qp=4, wire=bytearray(1 << 20))
    scatter.wire[:] = tx.wire[:]  # same source bytes, fresh pair
    scatter.qp_state = "RTS"
    dst = 100000
    stage_gather_write(tx, dst, chunks)
    scatter_write_chunks(scatter, dst, chunks)
    assert bytes(rx.wire[dst:dst + 16 * 128]) == \
        bytes(scatter.peer.wire[dst:dst + 16 * 128])

class _StageCountingLib:
    """Pure-python shim lib that counts calls per export — enough for the
    real Shim's stage_* ctypes path (every fn returns success)."""

    def __init__(self):
        self.counts = {}

    def __getattr__(self, name):
        def fn(*args):
            self.counts[name] = self.counts.get(name, 0) + 1
            return 0
        return fn


def test_real_shim_stage_free_forces_realloc_on_reuse():
    """w71 on #266: Shim.stage_free dropped the C staging MR but left
    shim._stage_len set, so the next stage_gather_write skipped stage_alloc
    and stage_fill'd freed memory. FakeShim resets its own _stage_len and
    hid it — this drives the REAL Shim over a counting lib: alloc must run
    again after stage_free."""
    from omarchy_cluster import roce_transport
    lib = _StageCountingLib()
    shim = roce_transport.Shim(lib)
    shim.open(0)
    chunks = [(i * 4096, 256) for i in range(16)]
    stage_gather_write(shim, 0, chunks, batch=16)
    assert lib.counts.get("roce_shim_stage_alloc") == 1
    shim.stage_free()
    stage_gather_write(shim, 0, chunks, batch=16)
    assert lib.counts.get("roce_shim_stage_alloc") == 2


def test_bench_roce_stage_has_no_undefined_names():
    """w71 on #266: a stage_batches NameError shipped because nothing
    scanned the tool. ruff F821/F811 is the check; skipped without ruff."""
    import shutil
    import subprocess
    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff not installed")
    tool = os.path.join(os.path.dirname(__file__), "..", "tools",
                        "bench_roce_stage.py")
    r = subprocess.run([ruff, "check", "--select", "F821,F811", tool],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_route_head_group_unmeasured_or_bogus_latency_counts_neutral():
    # probe rows keep latency None until measured: the map must not crash,
    # and a NaN/negative entry must not win or lose the whole ring.
    peers = ["a", "b"]
    for bad in (None, float("nan"), -1.0, "x"):
        lat = {"a": bad, "b": 100.0}
        keys = ["hg-%d" % i for i in range(4000)]
        wins = sum(1 for k in keys
                   if route_head_group(k, peers, lat) == "b")
        # b at 100us vs a at neutral 250us is a 2.5x score ratio, which
        # splits ~80/20 toward b (uniform rendezvous weights).
        assert 0.76 <= wins / len(keys) <= 0.84, (bad, wins)


def test_route_head_group_2x_latency_split_is_about_75_25():
    """w71 on #266: score = weight/latency, so a 2x-faster peer wins on
    score 2:1 — for uniform rendezvous weights that is ~75/25, not 'twice
    as often'. Pin the measured split (2.93:1 on the live bench)."""
    peers = ["slow", "fast"]
    lat = {"slow": 200.0, "fast": 100.0}
    keys = ["hg-%d" % i for i in range(4000)]
    wins = sum(1 for k in keys
               if route_head_group(k, peers, lat) == "fast")
    frac = wins / len(keys)
    assert 0.72 <= frac <= 0.78, frac

