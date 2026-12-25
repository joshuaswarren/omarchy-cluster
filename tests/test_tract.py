"""TraCT protocol tests: visibility ordering, two-tiered lock correctness.

Each test either proves a protocol property (FP visibility, XW mutual
exclusion, grant/release acknowledgement) or proves the simulator can detect
the corruption the property prevents (stale reads, lost updates, cacheline
clobbering). Region uses the in-memory (bytearray) backend; the mmap path is
covered by the file-backed region test.
"""
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import tract

@pytest.fixture
def world():
    """A region + lock manager + 3 nodes; torn down after each test."""
    reg = tract.Region.create(None, n_nodes=3, n_groups=1, n_chunks=16,
                              chunk_size=4096, n_dir=32)
    mgr = tract.LockManager(reg, poll_s=0.0001)
    mgr.start()
    nodes = [tract.Node(reg, i) for i in range(3)]
    yield reg, mgr, nodes
    mgr.stop()
    mgr.join(timeout=5)


def test_write_invisible_without_flush(world):
    """The modeled hazard: a bare write never reaches the device."""
    reg, _, nodes = world
    off = reg.chunks_off
    nodes[0].reg.mem.write(0, off, b"secret-kv-block")
    assert reg.mem.device_read(off, 15) == bytes(15)
    assert reg.mem.read(1, off, 15) == bytes(15)  # node 1 sees stale


def test_fp_write_then_fp_read_is_visible(world):
    reg, _, nodes = world
    off = reg.chunks_off
    reg.mem.fp_write(0, off, b"secret-kv-block")
    assert reg.mem.device_read(off, 15) == b"secret-kv-block"
    assert reg.mem.fp_read(1, off, 15) == b"secret-kv-block"
    assert nodes[1].reg.mem.read(1, off, 15) == b"secret-kv-block"


def test_cached_copy_served_until_fp_read(world):
    """A node's clean cached copy goes stale; fp_read refreshes it."""
    reg, _, _ = world
    off = reg.chunks_off + 64
    reg.mem.fp_write(0, off, b"value-0001")
    assert reg.mem.fp_read(1, off, 10) == b"value-0001"
    reg.mem.fp_write(0, off, b"value-0002")
    assert reg.mem.read(1, off, 10) == b"value-0001"  # stale cache
    assert reg.mem.fp_read(1, off, 10) == b"value-0002"  # flush-fence-read


def test_unflushed_write_survives_readers_invalidation(world):
    """fp_read only sees what reached the device: a bare rewrite stays hidden."""
    reg, _, _ = world
    off = reg.chunks_off + 128
    reg.mem.fp_write(0, off, b"committed!")
    assert reg.mem.fp_read(1, off, 10) == b"committed!"
    reg.mem.write(0, off, b"inflight..")  # dirty in node 0's cache only
    assert reg.mem.fp_read(1, off, 10) == b"committed!"


def test_lock_mutual_exclusion_zero_lost_updates(world):
    """N nodes x T threads increment one shared counter under lock_guard."""
    reg, _, nodes = world
    off = reg.chunks_off
    reg.mem.fp_write(0, off, (0).to_bytes(8, "little"))
    holders = []
    hold_mu = threading.Lock()
    rounds, iters = 9, 40

    def worker(node):
        for _ in range(iters):
            with tract.lock_guard(node, 7, off, 64):
                cur = int.from_bytes(reg.mem.fp_read(node.id, off, 8),
                                     "little")
                with hold_mu:
                    holders.append(node.id)
                    assert len(holders) == 1, "two nodes inside one lock"
                time.sleep(0)  # widen the race window
                with hold_mu:
                    holders.pop()
                reg.mem.fp_write(node.id, off,
                                 (cur + 1).to_bytes(8, "little"))

    threads = [threading.Thread(target=worker, args=(nodes[n],))
               for n in range(3) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert int.from_bytes(reg.mem.device_read(off, 8), "little") == rounds * iters


def test_unlocked_counter_corrupts(world):
    """Counterexample: the same increments without the lock lose updates.

    Deterministic: a barrier guarantees every node reads the same value
    before any writes, so each round commits exactly one increment.
    """
    reg, _, nodes = world
    off = reg.chunks_off + 64
    reg.mem.fp_write(0, off, (0).to_bytes(8, "little"))
    bar = threading.Barrier(3)
    iters = 20

    def worker(node):
        for _ in range(iters):
            bar.wait()
            cur = int.from_bytes(reg.mem.fp_read(node.id, off, 8), "little")
            bar.wait()  # every node read the same v before any write
            reg.mem.fp_write(node.id, off, (cur + 1).to_bytes(8, "little"))
            bar.wait()  # all writes committed before the next round

    threads = [threading.Thread(target=worker, args=(nodes[n],))
               for n in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert int.from_bytes(reg.mem.device_read(off, 8), "little") == iters


def test_release_ack_clears_grant(world):
    """After release() returns, the device shows req and grant both clear."""
    reg, _, nodes = world
    n = nodes[0]
    n.acquire(5)
    assert tract._get_bit(reg.mem.device_read(reg.req_off(0, 0), 64), 5)
    assert tract._get_bit(reg.mem.device_read(reg.granted_off(0, 0), 64), 5)
    n.release(5)
    assert not tract._get_bit(reg.mem.device_read(reg.req_off(0, 0), 64), 5)
    assert not tract._get_bit(reg.mem.device_read(reg.granted_off(0, 0), 64), 5)
    assert not tract._get_bit(reg.mem.device_read(reg.alloc_off(0), 64), 5)


def test_rapid_reacquire_no_stale_grant(world):
    """Back-to-back acquire/release cycles can't confuse an old grant."""
    _, _, nodes = world
    n = nodes[0]
    for _ in range(20):
        n.acquire(3)
        n.release(3)


def test_lock_fairness_no_starvation(world):
    """Two nodes alternating on one lock both make progress."""
    _, mgr, nodes = world
    counts = {0: 0, 1: 0}
    stop = time.monotonic() + 3.0

    def worker(node):
        while time.monotonic() < stop:
            node.acquire(11)
            counts[node.id] += 1
            node.release(11)

    ts = [threading.Thread(target=worker, args=(nodes[k],)) for k in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert counts[0] > 0 and counts[1] > 0
    assert mgr.grants_issued >= counts[0] + counts[1]


def test_distinct_lock_ids_are_independent(world):
    """Different bits in a group grant independently and concurrently."""
    _, _, nodes = world
    mu = threading.Lock()
    held, peak = set(), 0

    def worker(node, lock_id):
        nonlocal peak
        node.acquire(lock_id)
        with mu:
            held.add(lock_id)
            peak = max(peak, len(held))
        time.sleep(0.01)
        with mu:
            held.discard(lock_id)
        node.release(lock_id)

    ts = [threading.Thread(target=worker, args=(nodes[k], 20 + k))
          for k in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert peak >= 2  # distinct locks held concurrently on distinct nodes


def test_guard_releases_on_exception(world):
    reg, _, nodes = world
    n = nodes[0]
    with pytest.raises(RuntimeError):
        with tract.lock_guard(n, 9):
            raise RuntimeError("boom")
    n.acquire(9)  # must be re-acquirable, not wedged
    n.release(9)
    assert not tract._get_bit(reg.mem.device_read(reg.req_off(0, 0), 64), 9)


def test_cicl_contexts_independent(world):
    """Two contexts on separate cachelines update without clobbering."""
    reg, _, _ = world
    a, b = reg.chunks_off, reg.chunks_off + 64
    reg.mem.fp_write(0, a, b"ctx-a")
    reg.mem.fp_write(1, b, b"ctx-b")
    assert reg.mem.fp_read(2, a, 5) == b"ctx-a"
    assert reg.mem.fp_read(2, b, 5) == b"ctx-b"


def test_packed_cacheline_clobbers(world):
    """Counterexample for CICL: two fields sharing one line lose writes.

    Node 1 cached the line before node 0's update; when node 1's dirty copy
    is written back, it carries the stale first-half bytes over node 0's.
    """
    reg, _, _ = world
    off = reg.chunks_off + 64
    reg.mem.read(1, off, 64)  # node 1 caches the (still empty) line
    reg.mem.fp_write(0, off, b"AAAA")  # field A lands on the device
    reg.mem.write(1, off + 32, b"BBBB")  # field B into node 1's stale copy
    reg.mem.clflush(1, off, 64)  # write-back clobbers field A
    line = reg.mem.device_read(off, 64)
    assert line[:4] != b"AAAA"
    assert line[32:36] == b"BBBB"


def test_chunk_allocator_disjoint(world):
    _, _, nodes = world
    alloc0 = tract.ChunkAllocator(nodes[0].reg, nodes[0])
    alloc1 = tract.ChunkAllocator(nodes[1].reg, nodes[1])
    c0 = [alloc0.allocate() for _ in range(8)]
    c1 = [alloc1.allocate() for _ in range(8)]
    assert len(set(c0 + c1)) == 16
    alloc0.free(c0[0])
    assert alloc1.allocate() == c0[0]
    with pytest.raises(MemoryError):
        alloc1.allocate()


def test_local_heap_no_shared_contention(world):
    _, _, nodes = world
    allocator = tract.ChunkAllocator(nodes[0].reg, nodes[0])
    heap = tract.LocalHeap(nodes[0].reg, nodes[0], allocator)
    offs = [heap.alloc_meta(64) for _ in range(20)]
    # 20 x 64B metadata objects fit in one 4096B chunk: no extra chunk grabs.
    base = nodes[0].reg.chunks_off
    assert len({(o - base) // nodes[0].reg.chunk_size for o in offs}) == 1
    flushes = nodes[0].reg.mem.stats["flushes"]
    heap.free_meta(offs[0], 64)
    assert heap.alloc_meta(64) == offs[0]  # local free-list reuse
    assert nodes[0].reg.mem.stats["flushes"] == flushes  # zero shared ops


def test_directory_portable_offset(world):
    _, _, nodes = world
    d0 = tract.ObjectDirectory(nodes[0].reg, nodes[0])
    d1 = tract.ObjectDirectory(nodes[1].reg, nodes[1])
    target = nodes[0].reg.chunks_off
    d0.register("prefix-index-root", target, 4096)
    got = d1.lookup("prefix-index-root")
    assert got == (target, 4096)
    assert d1.lookup("missing") is None
    # Re-register same name updates in place, not a duplicate slot.
    d0.register("prefix-index-root", target + 4096, 4096)
    assert d1.lookup("prefix-index-root") == (target + 4096, 4096)


def test_file_backed_region():
    """The mmap path: a file-backed region carries the same protocol."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tract-shm")
        reg = tract.Region.create(path, n_nodes=2, n_groups=1, n_chunks=4,
                                  chunk_size=4096, n_dir=8)
        mgr = tract.LockManager(reg, poll_s=0.0001)
        mgr.start()
        try:
            n0, n1 = tract.Node(reg, 0), tract.Node(reg, 1)
            n0.acquire(2)
            off = reg.chunks_off
            reg.mem.fp_write(0, off, b"file-backed")
            n0.release(2)
            n1.acquire(2)
            assert reg.mem.fp_read(1, off, 11) == b"file-backed"
            n1.release(2)
        finally:
            mgr.stop()
            mgr.join(timeout=5)


def test_manager_grants_only_one_node_per_lock(world):
    """Under churn, a lock is never granted to two nodes at once."""
    reg, _, nodes = world
    active = set()
    mu = threading.Lock()
    violations = []
    rounds = 15

    def worker(node, lock_id):
        for _ in range(rounds):
            node.acquire(lock_id)
            with mu:
                if lock_id in active:
                    violations.append(lock_id)
                active.add(lock_id)
            time.sleep(0)
            with mu:
                active.discard(lock_id)
            node.release(lock_id)

    ts = [threading.Thread(target=worker, args=(nodes[k], lock_id))
          for lock_id in (30, 31) for k in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not violations


def test_lock_id_outside_the_groups_is_refused_not_written(world):
    """A lock_id past the region's groups computes a req offset inside the
    directory (and a negative id a negative offset): the write lands in
    shared memory the lock does not own. Refuse before touching it."""
    reg, _, nodes = world
    n_locks = reg.n_groups * tract.LOCKS_PER_GROUP
    before = bytes(reg.mem._dev)
    for bad in (-1, n_locks, n_locks + 512, "5", None):
        with pytest.raises(ValueError):
            nodes[0].acquire(bad)
        with pytest.raises(ValueError):
            nodes[0].release(bad)
    assert bytes(reg.mem._dev) == before  # nothing was written
    # the boundary id still works
    nodes[0].acquire(n_locks - 1)
    nodes[0].release(n_locks - 1)
