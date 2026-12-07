"""io_uring reads: every range comes back byte-exact, past the queue depth, and a range past the end fails by name."""
import errno
import gc
import json
import os
import random
import resource
import struct
import tempfile
import threading

import pytest

from omarchy_cluster import experts, iobatch

pytestmark = pytest.mark.skipif(not iobatch.available(), reason="liburing-ffi is not installed")


@pytest.fixture(scope="module")
def blob():
    # O_DIRECT needs a real filesystem; tmpfs refuses it, so the file sits beside the tests.
    d = tempfile.TemporaryDirectory(dir=os.path.dirname(__file__))
    path = os.path.join(d.name, "blob.bin")
    data = random.Random(7).randbytes(3 * (1 << 20) + 12345)
    with open(path, "wb") as f:
        f.write(data)
    yield path, data
    d.cleanup()


@pytest.mark.parametrize("direct", [True, False])
def test_ranges_come_back_byte_exact_across_chunks_and_past_the_depth(blob, direct):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, direct=direct)
    rng = random.Random(3)
    spans = [(rng.randrange(0, len(data) - 70000), rng.randrange(1, 70000)) for _ in range(24)]
    spans.append((len(data) - 777, 777))  # ends at the file's end, mid-block
    reads = [ring.read(path, o, n) for o, n in spans]
    for (o, n), r in zip(reversed(spans), reversed(reads)):
        assert bytes(r.result()) == data[o:o + n]
        assert r.status is iobatch.Status.SUCCESS
    ring.close()


def test_a_range_past_the_end_fails_and_leaves_the_others_whole(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=2, chunk=4096, direct=True)
    bad = ring.read(path, len(data) + 8192, 100)
    good = ring.read(path, 5000, 9000)
    with pytest.raises(OSError):
        bad.result()
    assert bad.status is iobatch.Status.IO_ERROR
    assert bytes(good.result()) == data[5000:14000]
    ring.close()


@pytest.mark.parametrize("direct", [True, False])
def test_a_file_ending_inside_a_block_fails_the_range_past_it(direct):
    d = tempfile.TemporaryDirectory(dir=os.path.dirname(__file__))
    path = os.path.join(d.name, "short.bin")
    with open(path, "wb") as f:
        f.write(b"x" * 123)
    ring = iobatch.IoRing(depth=2, chunk=4096, direct=direct)
    r = ring.read(path, 0, 200)
    with pytest.raises(OSError):
        r.result()
    assert r.status is iobatch.Status.IO_ERROR
    assert bytes(ring.read(path, 100, 23).result()) == b"x" * 23
    ring.close()
    d.cleanup()


def test_a_filesystem_without_o_direct_reads_buffered(tmp_path):
    path = tmp_path / "blob.bin"
    data = random.Random(5).randbytes(50000)
    path.write_bytes(data)
    ring = iobatch.IoRing(depth=4, chunk=8192, direct=True)
    assert bytes(ring.read(str(path), 123, 40000).result()) == data[123:40123]
    ring.close()


def test_the_expert_cache_reads_on_the_ring_what_pread_reads(monkeypatch):
    # A safetensors data offset is 8 + header length, so expert slices start off the 4 KiB grid.
    d = tempfile.TemporaryDirectory(dir=os.path.dirname(__file__))
    path = os.path.join(d.name, "model.safetensors")
    payload = random.Random(9).randbytes(16 * 3 * 5000)
    header = json.dumps({"layers.0.mlp.switch_mlp.fc1.weight": {"dtype": "U8", "shape": [16, 3, 5000],
                                                                 "data_offsets": [0, len(payload)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header + payload)
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    src = experts.ExpertSource(path, "layers.0.mlp.switch_mlp.fc1.weight")
    cache = experts.ExpertCache({"weight": src}, capacity=2)
    picks = [3, 15, 0, 7]
    cache.submit(picks)
    assert all(isinstance(cache._inflight[(e, "weight")], iobatch.Read) for e in picks)
    for e in picks:
        assert bytes(cache._inflight.pop((e, "weight")).result()) == src.read_bytes(e)
    d.cleanup()


def test_a_refused_submit_neither_loses_its_reads_nor_wedges_the_ring(blob):
    path, data = blob

    class RefuseOnce:
        def __init__(self, lib):
            self._lib, self.left = lib, 1

        def __getattr__(self, name):
            return getattr(self._lib, name)

        def io_uring_submit(self, ring):
            if self.left:
                self.left -= 1
                return -errno.EBUSY
            return self._lib.io_uring_submit(ring)

    ring = iobatch.IoRing(depth=4, chunk=8192, direct=True)
    ring._lib = RefuseOnce(ring._lib)
    with pytest.raises(OSError):
        ring.read(path, 0, 20000)
    # The refused commands are still staged; waiting submits them, so close() drains instead of blocking forever.
    closer = threading.Thread(target=ring.close)
    closer.start()
    closer.join(10)
    assert not closer.is_alive()


def test_a_released_buffer_serves_the_next_read_of_its_size(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, direct=True, pool_bytes=1 << 20)
    first = ring.read(path, 4096, 20000)
    assert bytes(first.result()) == data[4096:24096]
    buf = first._buf
    first.release()
    with pytest.raises(TypeError):
        first.view()
    second = ring.read(path, 8192, 20000)
    assert second._buf is buf
    assert bytes(second.result()) == data[8192:28192]
    other = ring.read(path, 0, 5000)  # another size: a fresh buffer
    assert other._buf is not buf
    assert bytes(other.result()) == data[:5000]
    pending = ring.read(path, 0, 4096)  # not reaped until someone waits on it
    with pytest.raises(RuntimeError):
        pending.release()
    ring.close()


def test_expert_arrays_keep_their_bytes_after_the_buffer_is_reused(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    d = tempfile.TemporaryDirectory(dir=os.path.dirname(__file__))
    path = os.path.join(d.name, "model.safetensors")
    payload = random.Random(11).randbytes(8 * 4 * 2048)
    header = json.dumps({"layers.0.mlp.switch_mlp.fc1.weight": {"dtype": "U32", "shape": [8, 4, 512],
                                                                 "data_offsets": [0, len(payload)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header + payload)
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    src = experts.ExpertSource(path, "layers.0.mlp.switch_mlp.fc1.weight", as_uint32=True)
    want = {e: src.read(e) for e in range(8)}
    ring = experts._ring()
    taken = []
    take = ring._take
    monkeypatch.setattr(ring, "_take", lambda size: taken.append(take(size)) or taken[-1])
    cache = experts.ExpertCache({"weight": src}, capacity=8)
    got = [cache.take(e) for e in range(8)]  # one at a time: each read reuses the buffer the last one released
    assert len({id(b) for b in taken}) == 1
    for e in range(8):
        assert mx.array_equal(got[e][0], want[e]).item()
    d.cleanup()


def test_a_failed_read_keeps_its_buffer_until_the_kernel_lets_go(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, direct=True, pool_bytes=1 << 20)
    r = ring.read(path, 0, 16384)  # two chunks, both handed to the kernel, neither reaped yet
    assert r._kernel == 2
    r.status = iobatch.Status.IO_ERROR  # as _reap marks it when its first chunk fails
    r.release()
    assert ring._free_bytes == 0  # the second chunk may still be writing into it
    other = ring.read(path, 0, 16384)
    assert other._buf is not r._buf
    assert bytes(other.result()) == data[:16384]
    ring.poll()
    while r._kernel:
        ring._reap(True)
    assert ring._free_bytes == 16384  # handed back once both chunks were reaped
    ring.close()


@pytest.mark.parametrize("direct", [True, False])
def test_registered_buffers_read_byte_exact_and_stay_registered_across_reuse(blob, direct):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, direct=direct, pool_bytes=1 << 20, fixed_bytes=1 << 20)
    rng = random.Random(5)
    for _ in range(12):  # several chunks per read and more chunks than the depth
        off, n = rng.randrange(0, 4 * 8192), rng.randrange(1, 6 * 8192)
        r = ring.read(path, off, n)
        assert r._slot >= 0
        assert bytes(r.result()) == data[off:off + n]
        r.release()
    first = ring.read(path, 4096, 20000)
    slot, buf = first._slot, first._buf
    assert bytes(first.result()) == data[4096:24096]
    first.release()
    second = ring.read(path, 8192, 20000)  # the pooled buffer, still registered under the same slot
    assert (second._buf, second._slot) == (buf, slot)
    assert bytes(second.result()) == data[8192:28192]
    ring.close()


def test_a_buffer_past_the_budget_reads_unregistered(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, fixed_bytes=8192)
    small, big = ring.read(path, 0, 4096), ring.read(path, 100, 20000)
    assert small._slot >= 0 and big._slot == -1
    assert bytes(small.result()) == data[:4096] and bytes(big.result()) == data[100:20100]
    assert ring.registered_bytes == 4096
    ring.close()


def test_a_lock_limit_that_refuses_registration_reads_unregistered(blob):
    path, data = blob
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, hard))
    try:
        ring = iobatch.IoRing(depth=4, chunk=8192, fixed_bytes=1 << 20)
        r = ring.read(path, 0, 20000)
        assert r._slot == -1
        assert bytes(r.result()) == data[:20000]
        ring.close()
    finally:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (soft, hard))


def test_a_buffer_the_pool_drops_is_unregistered(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, pool_bytes=0, fixed_bytes=1 << 20)
    r = ring.read(path, 0, 20000)
    slot = r._slot
    assert slot >= 0 and bytes(r.result()) == data[:20000]
    r.release()
    assert ring.registered_bytes == 0 and ring._free_slots[-1] == slot
    again = ring.read(path, 4096, 20000)
    assert again._slot == slot and bytes(again.result()) == data[4096:24096]
    ring.close()


def test_a_buffer_the_lock_limit_refuses_leaves_room_for_a_smaller_one(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, fixed_bytes=1 << 20)
    real = ring._set_slot
    ring._set_slot = lambda slot, addr, size: -errno.ENOMEM if addr and size > 8192 else real(slot, addr, size)
    big, small = ring.read(path, 0, 20000), ring.read(path, 0, 4096)
    assert big._slot == -1 and small._slot >= 0
    assert bytes(big.result()) == data[:20000] and bytes(small.result()) == data[:4096]
    assert ring.registered_bytes == 4096
    ring.close()


def test_a_slot_the_kernel_will_not_release_stays_charged(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, pool_bytes=0, fixed_bytes=1 << 20)
    r = ring.read(path, 0, 20000)
    slot, size = r._slot, len(r._buf)
    assert slot >= 0 and bytes(r.result()) == data[:20000]
    real = ring._set_slot
    ring._set_slot = lambda s, addr, n: -errno.EBUSY if addr is None else real(s, addr, n)
    r.release()
    assert ring.registered_bytes == size and slot not in ring._free_slots
    assert len(ring._stuck) == 1  # its mapping stays, so no new buffer can take the slot's address
    ring.close()


def test_a_read_dropped_without_release_retires_its_buffer_and_its_view_keeps_its_bytes(blob):
    path, data = blob
    ring = iobatch.IoRing(depth=4, chunk=8192, pool_bytes=1 << 20, fixed_bytes=1 << 20)
    r = ring.read(path, 0, 20000)
    slot = r._slot
    view = r.result()  # the caller keeps the bytes; the Read itself goes away
    assert slot >= 0
    del r
    gc.collect()
    assert ring._free_bytes == 0 and ring.registered_bytes == 0 and slot in ring._free_slots
    other = ring.read(path, 4096, 20000)  # same size: must not land in the dropped read's buffer
    assert bytes(other.result()) == data[4096:24096]
    assert bytes(view) == data[:20000]
    ring.close()


def test_reserving_read_buffers_leaves_a_ring_without_registration_alone(monkeypatch):
    class Mtl:  # the macOS MTLIO queue has no fixed-buffer table
        pass

    monkeypatch.setattr(experts, "_rings", [Mtl()])
    experts.reserve_read_buffers(1 << 30)  # a streaming rank on macOS must not fail here
    ring = iobatch.IoRing(fixed_bytes=1 << 20)
    monkeypatch.setattr(experts, "_rings", [ring])
    experts.reserve_read_buffers(64 << 20)
    assert ring.fixed_bytes == 64 << 20
    ring.close()
