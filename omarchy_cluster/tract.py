"""TraCT two-tiered lock + software visibility protocol over non-coherent shared memory.

Implements the coordination layer of TraCT (arXiv:2612.13607, "Disaggregated
LLM Serving with CXL Shared Memory KV Cache at Rack Scale"), sections
"Ensuring Mutually Exclusive Access", "Cache Coherence" and "Shared Object
Directory and Memory Allocator", for cross-host KV cache sharing on hosts
whose shared memory provides no hardware coherence and no cross-host atomics.

Three pieces, mirroring the paper:

* ``NonCoherentMemory`` - an mmap-backed shared region that models CXL
  semantics: every node keeps a private cache of 64-byte lines, so a write is
  invisible to other nodes until written back and a read can return a stale
  cached copy indefinitely. The flush/fence primitives the paper assumes
  (``clflush`` + store fence) are explicit operations here, which is what
  lets tests prove the visibility protocol rather than assume it. On a real
  CXL DAX device the same call sites bind to the real instructions.

* ``LockGroup`` + ``LockManager`` + ``Node`` - the two-tiered lock. Each node
  serializes its own processes on a DRAM-local ``local_lock`` (a
  ``threading.Lock``), then contends for the shared ``global_lock`` by
  setting its request bit in the group's ``req`` bitmap and polling the
  ``granted`` bitmap the manager alone writes. Groups pack 512 logical locks
  into (2 + 2N) cachelines and the manager grants in two passes (release,
  then rotating round-robin grant), so per-poll work is O(N) cachelines.

* The software coherence discipline, CICL + FP + XW:
    - CICL (context-isolated cacheline): every independently updated context
      occupies its own 64-byte line, so write-backs never clobber each other.
    - FP (flush protocol): writes use flush-fence-update-flush-fence, reads
      use flush-fence-read.
    - XW (exclusive writer): shared mutable state is only touched inside a
      ``lock_guard`` critical section. ``lock_guard`` acquires the two-tiered
      lock and issues the pre/post flush-fence pairs in one lexical scope,
      so FP + XW hold by construction.

* ``ObjectDirectory`` + ``ChunkAllocator`` - pointer-free naming (well-known
  objects resolved to stable offsets regardless of each node's mapping base)
  and a two-tiered allocator: a shared chunk bitmap under the lock for coarse
  chunks, plus a node-local heap for small metadata objects.

Cross-host use: any backend that gives the participating hosts a common
shared region satisfies the contract - the mmap backend here already shares
correctly across processes on one host; a DAX file or replicated slot
transport can stand in across hosts. The only assumption is the paper's:
plain loads/stores plus explicit flush operations, no atomics, no coherence.
"""

import hashlib
import mmap
import os
import struct
import tempfile
import threading
import time

CACHELINE = 64
LOCKS_PER_GROUP = 512  # one 64-byte bitmap per node per group
_MAGIC = b"TRACTv1\x00"
_HEADER_FMT = "<8sIIIQI"
_HEADER_SIZE = CACHELINE
_DIR_ENTRY_FMT = "<40sQQQ"
_DIR_ENTRY_SIZE = CACHELINE
MANAGER_NODE_ID = -1  # reserved cache identity for the lock manager thread


class NonCoherentMemory:
    """Shared region with per-node private caches: the modeled hazard.

    A node reads and writes through its own cacheline table, so device state
    and a node's cached view diverge exactly the way non-coherent CXL memory
    diverges across hosts. ``clflush`` writes a dirty line back and drops it
    (the real instruction's invalidate+writeback); ``invalidate`` drops a
    clean or dirty line without writeback (models "discard stale copy");
    ``fence`` is the ordering barrier - synchronous here since write-back is
    synchronous, and counted so tests can assert the protocol ran.
    """

    def __init__(self, buf, n_nodes):
        self._dev = buf  # the "device": mmap or bytearray
        self.size = len(buf)
        self.caches = {n: {} for n in list(range(n_nodes)) + [MANAGER_NODE_ID]}
        self._lock = threading.Lock()  # sim bookkeeping only, never data
        self.stats = {"flushes": 0, "fences": 0}

    def _lines(self, off, n):
        return range(off // CACHELINE, (off + n - 1) // CACHELINE + 1)

    def _cached(self, node, line):
        ent = self.caches[node].get(line)
        if ent is None:
            base = line * CACHELINE
            ent = [bytearray(self._dev[base:base + CACHELINE]), False]
            self.caches[node][line] = ent
        return ent[0]

    def read(self, node, off, n):
        """Read through the node's cache: stale copies return as-is."""
        out = bytearray(n)
        for line in self._lines(off, n):
            data = self._cached(node, line)
            lo = off - line * CACHELINE if line * CACHELINE < off else 0
            start = line * CACHELINE + lo
            take = min(CACHELINE - lo, n - (start - off))
            out[start - off:start - off + take] = data[lo:lo + take]
        return bytes(out)

    def write(self, node, off, data):
        """Write into the node's cache only: invisible until a flush."""
        n = len(data)
        for line in self._lines(off, n):
            ent = self.caches[node].get(line)
            if ent is None:
                base = line * CACHELINE
                ent = [bytearray(self._dev[base:base + CACHELINE]), False]
                self.caches[node][line] = ent
            lo = off - line * CACHELINE if line * CACHELINE < off else 0
            take = min(CACHELINE - lo, n - ((line * CACHELINE + lo) - off))
            ent[0][lo:lo + take] = data[(line * CACHELINE + lo) - off:
                                      (line * CACHELINE + lo) - off + take]
            ent[1] = True

    def clflush(self, node, off, n):
        """clflush over a range: write back dirty lines, then invalidate."""
        with self._lock:
            self.stats["flushes"] += 1
            for line in self._lines(off, n):
                ent = self.caches[node].pop(line, None)
                if ent is not None and ent[1]:
                    self._dev[line * CACHELINE:line * CACHELINE + CACHELINE] = ent[0]

    def invalidate(self, node, off, n):
        """Drop cached lines without write-back (discard stale copies)."""
        for line in self._lines(off, n):
            self.caches[node].pop(line, None)

    def fence(self, node):
        with self._lock:
            self.stats["fences"] += 1

    # --- Flush Protocol (FP) sequences, paper section "Cache Coherence" ---

    def fp_read(self, node, off, n):
        """flush-fence-read: discard the local copy, then fetch the real one."""
        self.clflush(node, off, n)
        self.fence(node)
        return self.read(node, off, n)

    def fp_write(self, node, off, data):
        """flush-fence-update-flush-fence."""
        self.clflush(node, off, len(data))
        self.fence(node)
        self.write(node, off, data)
        self.clflush(node, off, len(data))
        self.fence(node)

    def fp_write_owned(self, node, off, data):
        """Bulk FP store for exclusive, unpublished object bytes.

        The file-backed model can store the range directly instead of
        staging it as Python dirty cachelines. Pre-flush preserves adjacent
        bytes in a partial line; the post-fence still precedes publication.
        """
        n = len(data)
        self.clflush(node, off, n)
        self.fence(node)
        self._dev[off:off + n] = data
        self.clflush(node, off, n)
        self.fence(node)

    def fp_snapshot(self, node, off, n):
        """FP read of streamed object bytes, without filling the node cache."""
        self.clflush(node, off, n)
        self.fence(node)
        # Take an owning copy, not an mmap view: the exact same bytes go
        # into the destination and the digest even if this chunk is recycled.
        return bytes(self._dev[off:off + n])

    def fp_rmw(self, node, off, fn):
        """Read-modify-write under FP: returns the fn-produced bytes written."""
        self.clflush(node, off, CACHELINE)
        self.fence(node)
        old = self.read(node, off, CACHELINE)
        new = fn(old)
        assert len(new) == CACHELINE
        self.write(node, off, new)
        self.clflush(node, off, CACHELINE)
        self.fence(node)
        return new

    def device_read(self, off, n):
        """Bypass all caches: ground truth for tests."""
        return bytes(self._dev[off:off + n])

    def device_write(self, off, data):
        """Direct write to the device, bypassing every node's cache.

        Used for one-time initialization (the region header) before any
        node starts participating in the protocol.
        """
        self._dev[off:off + len(data)] = data


class Region:
    """Shared-region layout: header, lock groups, directory, chunk space."""

    def __init__(self, mem, n_nodes, n_groups=1, n_chunks=64, chunk_size=65536,
                 n_dir=256):
        self.mem = mem
        self.n_nodes = n_nodes
        self.n_groups = n_groups
        self.n_chunks = n_chunks
        self.chunk_size = chunk_size
        self.n_dir = n_dir
        self.group_stride = 2 * CACHELINE + n_nodes * 2 * CACHELINE
        self.locks_off = _HEADER_SIZE
        self.dir_off = self.locks_off + n_groups * self.group_stride
        bm_bytes = (n_chunks + 7) // 8
        self.bitmap_off = self.dir_off + n_dir * _DIR_ENTRY_SIZE
        self.bitmap_size = (bm_bytes + CACHELINE - 1) // CACHELINE * CACHELINE
        self.chunks_off = self.bitmap_off + self.bitmap_size
        self.total = self.chunks_off + n_chunks * chunk_size

    @classmethod
    def create(cls, path, n_nodes, n_groups=1, n_chunks=64, chunk_size=65536,
               n_dir=256):
        dummy = cls(NonCoherentMemory(bytearray(CACHELINE), n_nodes),
                    n_nodes, n_groups, n_chunks, chunk_size, n_dir)
        total = dummy.total
        if path is None:
            buf = bytearray(total)
            f = None
        else:
            if not os.path.exists(path) or os.path.getsize(path) < total:
                with open(path, "wb") as f:
                    f.truncate(total)
            f = open(path, "r+b")
            buf = mmap.mmap(f.fileno(), 0)
        mem = NonCoherentMemory(buf, n_nodes)
        reg = cls(mem, n_nodes, n_groups, n_chunks, chunk_size, n_dir)
        # Keep the fd alive for the region's lifetime; some platforms
        # touch it when the mapping is torn down.
        reg._file = f
        header = struct.pack(_HEADER_FMT, _MAGIC, n_nodes, n_groups,
                             n_chunks, chunk_size, n_dir)
        mem.device_write(0, header + bytes(CACHELINE - len(header)))
        return reg

    @classmethod
    def open(cls, path):
        """Attach to a region file another host created. The layout comes
        from the on-disk header so every mapper computes identical offsets."""
        with open(path, "rb") as f:
            hdr = f.read(CACHELINE)
        if len(hdr) < struct.calcsize(_HEADER_FMT):
            raise TractUnavailable("short region header in %s" % path)
        magic, n_nodes, n_groups, n_chunks, chunk_size, n_dir = \
            struct.unpack(_HEADER_FMT, hdr[:struct.calcsize(_HEADER_FMT)])
        if magic != _MAGIC:
            raise TractUnavailable("bad region magic in %s" % path)
        reg = cls(NonCoherentMemory(bytearray(CACHELINE), n_nodes),
                  n_nodes, n_groups, n_chunks, chunk_size, n_dir)
        if os.path.getsize(path) < reg.total:
            raise TractUnavailable("region file %s smaller than layout" % path)
        f = open(path, "r+b")
        buf = mmap.mmap(f.fileno(), 0)
        reg = cls(NonCoherentMemory(buf, n_nodes), n_nodes, n_groups,
                  n_chunks, chunk_size, n_dir)
        reg._file = f
        return reg

    def group_off(self, g):
        return self.locks_off + g * self.group_stride

    def alloc_off(self, g):
        return self.group_off(g) + CACHELINE

    def req_off(self, g, node):
        return self.group_off(g) + 2 * CACHELINE + node * 2 * CACHELINE

    def granted_off(self, g, node):
        return self.req_off(g, node) + CACHELINE

    def dir_slot_off(self, slot):
        return self.dir_off + slot * _DIR_ENTRY_SIZE

    def chunk_off(self, idx):
        return self.chunks_off + idx * self.chunk_size


def _set_bit(buf, i):
    b = bytearray(buf)
    b[i // 8] |= 1 << (i % 8)
    return bytes(b)


def _clr_bit(buf, i):
    b = bytearray(buf)
    b[i // 8] &= ~(1 << (i % 8))
    return bytes(b)


def _get_bit(buf, i):
    return (buf[i // 8] >> (i % 8)) & 1


class LockManager(threading.Thread):
    """Grants global locks: two passes per poll (release, then rotating grant).

    The only writer of every node's ``granted`` bitmap and the group alloc
    bitmap - those fields satisfy XW by having a unique designated writer
    while requesters only poll (the paper's stated exception).
    """

    def __init__(self, region, poll_s=0.0002):
        super().__init__(daemon=True, name="tract-lock-manager")
        self.reg = region
        self.poll_s = poll_s
        self._stop_ev = threading.Event()
        self._rr = 0
        self.grants_issued = 0

    def stop(self):
        self._stop_ev.set()

    def run(self):
        mem, reg = self.reg.mem, self.reg
        while not self._stop_ev.is_set():
            for g in range(reg.n_groups):
                self._poll_group(g)
            self._rr = (self._rr + 1) % max(1, reg.n_nodes)
            time.sleep(self.poll_s)

    def _poll_group(self, g):
        mem, reg, mgr = self.reg.mem, self.reg, MANAGER_NODE_ID
        n = reg.n_nodes
        reqs = [mem.fp_read(mgr, reg.req_off(g, k), CACHELINE)
                for k in range(n)]
        grants = [bytearray(mem.fp_read(mgr, reg.granted_off(g, k), CACHELINE))
                  for k in range(n)]
        alloc = bytearray(mem.fp_read(mgr, reg.alloc_off(g), CACHELINE))
        dirty = [False] * n
        # Release pass: a cleared request bit releases the grant.
        for k in range(n):
            new_g = bytes(a & b for a, b in zip(grants[k], reqs[k]))
            if new_g != bytes(grants[k]):
                for i in range(LOCKS_PER_GROUP):
                    if _get_bit(grants[k], i) and not _get_bit(new_g, i):
                        alloc = bytearray(_clr_bit(alloc, i))
                grants[k][:] = new_g
                dirty[k] = True
        # Grant pass: unheld locks go to requesting nodes, round-robin
        # from a starting node that rotates between poll iterations.
        for step in range(n):
            k = (self._rr + step) % n
            for i in range(LOCKS_PER_GROUP):
                if _get_bit(reqs[k], i) and not _get_bit(alloc, i):
                    alloc = bytearray(_set_bit(alloc, i))
                    grants[k] = bytearray(_set_bit(grants[k], i))
                    dirty[k] = True
                    self.grants_issued += 1
        for k in range(n):
            if dirty[k]:
                mem.fp_write(mgr, reg.granted_off(g, k), bytes(grants[k]))
        mem.fp_write(mgr, reg.alloc_off(g), bytes(alloc))


class Node:
    """One host: local locks in DRAM plus its slice of the shared lock groups."""

    def __init__(self, region, node_id, acquire_timeout_s=30.0):
        if not 0 <= node_id < region.n_nodes:
            raise ValueError("node_id %r outside 0..%d"
                             % (node_id, region.n_nodes - 1))
        self.reg = region
        self.id = node_id
        self.timeout = acquire_timeout_s
        self._locals = {}
        self._locals_mu = threading.Lock()

    def _local(self, lock_id):
        with self._locals_mu:
            lk = self._locals.get(lock_id)
            if lk is None:
                lk = threading.Lock()
                self._locals[lock_id] = lk
            return lk

    def _check_lock(self, lock_id):
        """Refuse a lock_id the region's groups cannot hold: divmod maps a too-large
        id to a group past the last, whose req/granted offsets land in the
        directory or chunk space, and a negative id writes at a negative offset -
        silent shared-memory writes on an unguarded id."""
        n_locks = self.reg.n_groups * LOCKS_PER_GROUP
        if not isinstance(lock_id, int) or not 0 <= lock_id < n_locks:
            raise ValueError("lock_id %r outside 0..%d" % (lock_id, n_locks - 1))

    def acquire(self, lock_id):
        """local_lock -> set req bit -> wait for the manager's grant bit."""
        self._check_lock(lock_id)
        reg, mem, k = self.reg, self.reg.mem, self.id
        g, bit = divmod(lock_id, LOCKS_PER_GROUP)
        self._local(lock_id).acquire()
        mem.fp_rmw(k, reg.req_off(g, k),
                   lambda b: _set_bit(b, bit))
        deadline = time.monotonic() + self.timeout
        while True:
            gline = mem.fp_read(k, reg.granted_off(g, k), CACHELINE)
            if _get_bit(gline, bit):
                return
            if time.monotonic() > deadline:
                raise TimeoutError("global lock %d not granted" % lock_id)
            time.sleep(0.0001)

    def release(self, lock_id):
        """Clear req, wait for the manager to clear grant, then drop local.

        Waiting for the grant clear is the acknowledgement that prevents a
        later re-acquire from mistaking the previous grant for a new one.
        """
        self._check_lock(lock_id)
        reg, mem, k = self.reg, self.reg.mem, self.id
        g, bit = divmod(lock_id, LOCKS_PER_GROUP)
        mem.fp_rmw(k, reg.req_off(g, k),
                   lambda b: _clr_bit(b, bit))
        deadline = time.monotonic() + self.timeout
        while True:
            gline = mem.fp_read(k, reg.granted_off(g, k), CACHELINE)
            if not _get_bit(gline, bit):
                self._local(lock_id).release()
                return
            if time.monotonic() > deadline:
                raise TimeoutError("global lock %d not released" % lock_id)
            time.sleep(0.0001)


class lock_guard:
    """CXL_lock_guard: two-tiered lock + FP pre/post flush in one scope.

    Acquires ``node``'s lock on ``lock_id`` (XW) and issues the pre-access
    flush-fence (FP); on scope exit issues the post-access flush-fence (FP)
    and releases the lock (XW) - on exception paths too, by construction.
    ``flush_off/flush_len`` optionally bound the pre/post flush to the
    protected range; without them the flush covers the lock context lines.
    """

    def __init__(self, node, lock_id, flush_off=None, flush_len=None):
        self.node = node
        self.lock_id = lock_id
        self.flush_off = flush_off
        self.flush_len = flush_len

    def __enter__(self):
        self.node.acquire(self.lock_id)
        if self.flush_off is not None:
            self.node.reg.mem.clflush(self.node.id, self.flush_off,
                                      self.flush_len)
            self.node.reg.mem.fence(self.node.id)
        return self

    def __exit__(self, *exc):
        if self.flush_off is not None:
            self.node.reg.mem.clflush(self.node.id, self.flush_off,
                                      self.flush_len)
            self.node.reg.mem.fence(self.node.id)
        self.node.release(self.lock_id)
        return False


ALLOC_LOCK_ID = 0
DIR_LOCK_ID = 1
KV_LOCK_ID = 4  # serializes kv_publish/kv_evict (one writer at a time)


class TractUnavailable(Exception):
    """The region cannot serve the operation: no manager grant (timeout),
    a corrupt or truncated object, or a full region. Callers with a file
    path fall back to it; callers that are region-only surface the error."""


def open_or_create(path, n_nodes, mib=64, chunk_size=1 << 20, n_dir=256,
                   n_groups=1):
    """Attach to an existing region file, or create it when it does not
    exist or carries no valid header. Region params must be identical on
    every host that maps the file, so peers should pass the same args."""
    try:
        return Region.open(path)
    except (OSError, TractUnavailable):
        n_chunks = max(8, (mib << 20) // chunk_size)
        return Region.create(path, n_nodes, n_groups, n_chunks, chunk_size,
                             n_dir)


_KVH_MAGIC = b"KVH1"
_KVH_FMT = "<4sQII32sQ"  # magic, size, n_chunks, mtime_s, sha256, next_off
_KVH_SIZE = struct.calcsize(_KVH_FMT)
assert _KVH_SIZE <= CACHELINE
_KV_NAME_MAX = 39  # object names live in the 40-byte directory slot


def _kv_ids_per_header(chunk_size):
    return (chunk_size - CACHELINE) // 4


def _kv_read_header(mem, k, off):
    raw = mem.fp_read(k, off, CACHELINE)
    magic, size, nch, mt, sha, nxt = struct.unpack(_KVH_FMT, raw[:_KVH_SIZE])
    if magic != _KVH_MAGIC:
        raise TractUnavailable("bad object header at off %d" % off)
    return size, nch, mt, sha.hex(), nxt


def _kv_write_headers(mem, k, reg, hdrs, ids, size, sha, mtime):
    n_per = _kv_ids_per_header(reg.chunk_size)
    for hi, hc in enumerate(hdrs):
        part = ids[hi * n_per:(hi + 1) * n_per]
        nxt = reg.chunk_off(hdrs[hi + 1]) if hi + 1 < len(hdrs) else 0
        hdr = struct.pack(_KVH_FMT, _KVH_MAGIC, size, len(ids), int(mtime),
                          bytes.fromhex(sha), nxt)
        hdr += bytes(CACHELINE - len(hdr))
        if part:
            hdr += struct.pack("<%dI" % len(part), *part)
        mem.fp_write_owned(k, reg.chunk_off(hc),
                           hdr + bytes(reg.chunk_size - len(hdr)))


def _kv_read_object_index(mem, k, reg, first_off):
    """Walk the header chain: (chunk ids, sha256, size, mtime_s)."""
    size, nch, mt, sha, off = _kv_read_header(mem, k, first_off)
    ids = []
    n_per = _kv_ids_per_header(reg.chunk_size)
    cur = first_off
    while len(ids) < nch:
        take = min(n_per, nch - len(ids))
        body = mem.fp_read(k, cur + CACHELINE, take * 4)
        ids += list(struct.unpack("<%dI" % take, body))
        if len(ids) >= nch:
            break
        if not off:
            raise TractUnavailable("header chain ended at %d of %d chunks"
                                   % (len(ids), nch))
        cur = off
        _, _, _, _, off = _kv_read_header(mem, k, cur)
        # the next header's `next` field was just read into `off`
    return ids[:nch], sha, size, mt


def _kv_free_object(reg, node, alloc, first_off):
    mem, k = reg.mem, node.id
    try:
        ids, _, _, _ = _kv_read_object_index(mem, k, reg, first_off)
        off = first_off
        while off:
            ids.append((off - reg.chunks_off) // reg.chunk_size)
            _, _, _, _, off = _kv_read_header(mem, k, off)
    except TractUnavailable:
        return  # a half-published object leaks its chunks rather than freeing live ones
    alloc._free_chunks(ids)


def _dir_find(mem, k, reg, name):
    """(slot, off, size) for name, or (slot, 0, 0) for the first free slot."""
    nb = name.encode()[:_KV_NAME_MAX]
    free = None
    for s in range(reg.n_dir):
        cur = mem.fp_read(k, reg.dir_slot_off(s), _DIR_ENTRY_SIZE)
        nm, off, ln, _ = struct.unpack(_DIR_ENTRY_FMT, cur)
        nm = nm.split(b"\x00", 1)[0]
        if nm == nb and nm != b"":
            return s, off, ln
        if nm == b"" and free is None:
            free = s
    return free, 0, 0


def kv_publish(reg, node, name, data):
    """Publish `data` under `name` into the region.

    The whole publish runs under the KV lock (XW): chunk allocation,
    FP payload writes, headers, then the directory swap under the DIR
    lock. The header lands after every payload line is flushed, so a
    reader that sees the new directory entry sees a complete object.
    Returns the sha256 of the bytes stored - the same digest a #263-style
    transport parity check carries. Re-publishing a name replaces it; the
    old object's chunks are freed (an in-flight fetch of it then fails
    its digest check and retries onto the new object)."""
    return _kv_publish_stream(reg, node, name, [data], len(data))


def kv_publish_file(reg, node, name, path):
    """Publish a slot file's bytes without loading them into memory:
    the stream is hashed and flushed one region chunk at a time."""
    def gen():
        with open(path, "rb") as f:
            while True:
                blk = f.read(reg.chunk_size)
                if not blk:
                    break
                yield blk
    return _kv_publish_stream(reg, node, name, gen(),
                              os.path.getsize(path))


def _kv_publish_stream(reg, node, name, blocks, nbytes):
    if len(name.encode()) > _KV_NAME_MAX:
        raise ValueError("kv name %r exceeds %d bytes" % (name, _KV_NAME_MAX))
    mem, k, cs = reg.mem, node.id, reg.chunk_size
    alloc = ChunkAllocator(reg, node)
    need = (nbytes + cs - 1) // cs if nbytes else 0
    n_per = _kv_ids_per_header(cs)
    n_hdr = max(1, (need + n_per - 1) // n_per)
    try:
        with lock_guard(node, KV_LOCK_ID):
            try:
                chunks = alloc._allocate_chunks(need + n_hdr)
            except MemoryError as e:
                raise TractUnavailable("region full: %s" % e)
            ids, hdrs = chunks[:need], chunks[need:]
            digest = hashlib.sha256()
            buf = bytearray()
            w = 0
            try:
                for blk in blocks:
                    if not buf and len(blk) == cs and w < need:
                        # File reads already produce region-sized blocks.
                        digest.update(blk)
                        mem.fp_write_owned(k, reg.chunk_off(ids[w]), blk)
                        w += 1
                        continue
                    buf += blk
                    while len(buf) >= cs and w < need:
                        with memoryview(buf)[:cs] as part:
                            digest.update(part)
                            mem.fp_write_owned(k, reg.chunk_off(ids[w]), part)
                        del buf[:cs]
                        w += 1
                if buf and w < need:
                    digest.update(buf)
                    mem.fp_write_owned(k, reg.chunk_off(ids[w]), buf)
                    w += 1
                if w != need:
                    raise TractUnavailable("stream wrote %d of %d chunks"
                                           % (w, need))
            except Exception:
                alloc._free_chunks(chunks)
                raise
            sha = digest.hexdigest()
            _kv_write_headers(mem, k, reg, hdrs, ids, nbytes, sha, time.time())
            with lock_guard(node, DIR_LOCK_ID):
                old = _kv_dir_swap(reg, node, name,
                                   reg.chunk_off(hdrs[0]), nbytes)
            if old:
                _kv_free_object(reg, node, alloc, old)
        return sha
    except TimeoutError as e:
        raise TractUnavailable(str(e))


def _kv_dir_swap(reg, node, name, hdr_off, nbytes):
    """Write name -> (hdr_off, nbytes) into the directory under the DIR
    lock the caller already holds. Returns the evicted header offset."""
    ent = struct.pack(_DIR_ENTRY_FMT, name.encode()[:_KV_NAME_MAX], hdr_off,
                      nbytes, 0)
    slot, old, _ = _dir_find(reg.mem, node.id, reg, name)
    if slot is None:
        raise TractUnavailable("object directory full")
    reg.mem.fp_write(node.id, reg.dir_slot_off(slot), ent)
    return old


def _kv_find(reg, node, name):
    slot, off, size = _dir_find(reg.mem, node.id, reg, name)
    if not off:
        raise KeyError(name)
    return off, size


def _kv_payload_snapshots(reg, node, ids, size):
    left = size
    for cid in ids:
        if not left:
            break
        take = min(left, reg.chunk_size)
        yield reg.mem.fp_snapshot(node.id, reg.chunk_off(cid), take)
        left -= take


def kv_fetch(reg, node, name, retries=1):
    """Fetch the object published under `name`, digest-verified.

    Readers take only the DIR lock for the lookup; the payload itself is
    immutable once its header lands, so no KV lock is held. A torn read
    (a republish freeing the old object mid-fetch) is caught by the
    sha256 and retried once onto the new object."""
    for attempt in range(retries + 1):
        try:
            with lock_guard(node, DIR_LOCK_ID):
                hdr_off, _size = _kv_find(reg, node, name)
            ids, sha, size, _mt = _kv_read_object_index(reg.mem, node.id,
                                                      reg, hdr_off)
            data = b"".join(_kv_payload_snapshots(reg, node, ids, size))
            if hashlib.sha256(data).hexdigest() == sha:
                return data
        except TimeoutError as e:
            raise TractUnavailable(str(e))
    raise TractUnavailable("digest mismatch fetching %r" % name)


def kv_fetch_file(reg, node, name, dest, retries=1):
    """Stream-fetch into a file: chunks flow to a temp next to `dest`,
    the sha256 is checked before the rename publishes the file, and a
    mismatched attempt is deleted and retried once. Returns
    (bytes, sha256) of the verified object."""
    for attempt in range(retries + 1):
        try:
            with lock_guard(node, DIR_LOCK_ID):
                hdr_off, _size = _kv_find(reg, node, name)
            ids, sha, size, _mt = _kv_read_object_index(reg.mem, node.id,
                                                      reg, hdr_off)
            digest = hashlib.sha256()
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest) or ".")
            try:
                with os.fdopen(fd, "wb") as f:
                    for blk in _kv_payload_snapshots(reg, node, ids, size):
                        f.write(blk)
                        digest.update(blk)
                if digest.hexdigest() == sha:
                    os.replace(tmp, dest)
                    return size, sha
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        except TimeoutError as e:
            raise TractUnavailable(str(e))
    raise TractUnavailable("digest mismatch fetching %r" % name)


def kv_list(reg, node):
    """Directory-backed inventory: one row per published object,
    {name, bytes, mtime_s} - the same shape kv_list_dir returns."""
    out = []
    mem, k = reg.mem, node.id
    try:
        with lock_guard(node, DIR_LOCK_ID):
            entries = []
            for s in range(reg.n_dir):
                cur = mem.fp_read(k, reg.dir_slot_off(s), _DIR_ENTRY_SIZE)
                nm, off, ln, _ = struct.unpack(_DIR_ENTRY_FMT, cur)
                nm = nm.split(b"\x00", 1)[0]
                if nm != b"" and off:
                    entries.append((nm.decode(), off, ln))
        for nm, off, ln in entries:
            try:
                size, nch, mt, _sha, _ = _kv_read_header(mem, k, off)
                out.append({"name": nm, "bytes": int(size),
                            "mtime_s": int(mt), "via": "tract"})
            except TractUnavailable:
                out.append({"name": nm, "bytes": int(ln), "mtime_s": 0,
                            "via": "tract"})
        return out
    except TimeoutError as e:
        raise TractUnavailable(str(e))


def kv_evict(reg, node, name):
    """Remove `name`: the directory entry clears first (new fetches then
    miss instead of reading a torn object), then the chunks return to
    the allocator. Returns True when an object was evicted."""
    try:
        with lock_guard(node, KV_LOCK_ID):
            with lock_guard(node, DIR_LOCK_ID):
                slot, off, _ = _dir_find(reg.mem, node.id, reg, name)
                if not off:
                    return False
                reg.mem.fp_write(node.id, reg.dir_slot_off(slot),
                                 bytes(_DIR_ENTRY_SIZE))
            _kv_free_object(reg, node, ChunkAllocator(reg, node), off)
        return True
    except TimeoutError as e:
        raise TractUnavailable(str(e))


class ChunkAllocator:
    """Tier 1 of the allocator: the shared chunk bitmap under the lock.

    KV payload chunks are carved directly from this bitmap; metadata objects
    come from a node's LocalHeap on top of owned chunks instead.
    """

    def __init__(self, region, node):
        self.reg = region
        self.node = node

    def _bitmap(self):
        return self.reg.mem.fp_read(self.node.id, self.reg.bitmap_off,
                                    self.reg.bitmap_size)

    def allocate(self):
        return self._allocate_chunks(1)[0]

    def _allocate_chunks(self, count):
        """Reserve the lowest free IDs together; exhaustion changes nothing."""
        reg = self.reg
        with lock_guard(self.node, ALLOC_LOCK_ID, reg.bitmap_off, reg.bitmap_size):
            bm = bytearray(self._bitmap())
            ids = []
            for byte in range((reg.n_chunks + 7) // 8):
                if bm[byte] == 0xff:
                    continue
                start = byte * 8
                for idx in range(start, min(start + 8, reg.n_chunks)):
                    mask = 1 << (idx - start)
                    if bm[byte] & mask:
                        continue
                    bm[byte] |= mask
                    ids.append(idx)
                    if len(ids) == count:
                        reg.mem.fp_write(self.node.id, reg.bitmap_off, bm)
                        return ids
        raise MemoryError("shared region exhausted")

    def free(self, idx):
        self._free_chunks((idx,))

    def _free_chunks(self, ids):
        reg = self.reg
        with lock_guard(self.node, ALLOC_LOCK_ID, reg.bitmap_off, reg.bitmap_size):
            bm = bytearray(self._bitmap())
            for idx in ids:
                byte, bit = divmod(idx, 8)
                mask = 1 << bit
                if not bm[byte] & mask:
                    raise ValueError("double free of chunk %d" % idx)
                bm[byte] &= ~mask
            reg.mem.fp_write(self.node.id, reg.bitmap_off, bm)


class LocalHeap:
    """Tier 2: node-local bump/free-list over chunks it already owns.

    Small metadata allocations reuse free-list slots or bump within the
    node's current chunk - no shared-bitmap access at all until a fresh
    chunk is needed, which is the paper's contention argument.
    """

    def __init__(self, region, node, allocator):
        self.reg = region
        self.node = node
        self.alloc = allocator
        self._cur = None
        self._cur_end = 0
        self._free = {}  # size -> [offsets]

    def alloc_meta(self, size):
        size = (size + CACHELINE - 1) // CACHELINE * CACHELINE
        pool = self._free.get(size)
        if pool:
            return pool.pop()
        if self._cur is not None and self._cur_end + size <= \
                self.reg.chunk_off(self._cur) + self.reg.chunk_size:
            off = self._cur_end
            self._cur_end += size
            return off
        self._cur = self.alloc.allocate()
        self._cur_end = self.reg.chunk_off(self._cur) + size
        return self.reg.chunk_off(self._cur)

    def free_meta(self, off, size):
        size = (size + CACHELINE - 1) // CACHELINE * CACHELINE
        self._free.setdefault(size, []).append(off)


class ObjectDirectory:
    """Well-known root objects by name -> stable region offset.

    Nodes share no virtual addresses: a lookup returns the object's DAX-style
    offset, and the caller resolves it against its own mapping base. Entry
    slots are cacheline-aligned (CICL): name, offset, and length move in one
    line so a registration is a single-line update.
    """

    def __init__(self, region, node):
        self.reg = region
        self.node = node

    def register(self, name, offset, length):
        ent = struct.pack(_DIR_ENTRY_FMT, name.encode()[:39], offset, length, 0)
        with lock_guard(self.node, DIR_LOCK_ID):
            for s in range(self.reg.n_dir):
                off = self.reg.dir_slot_off(s)
                cur = self.reg.mem.fp_read(self.node.id, off,
                                           _DIR_ENTRY_SIZE)
                nm = cur[:40].split(b"\x00", 1)[0]
                if nm == name.encode()[:39]:
                    self.reg.mem.fp_write(self.node.id, off, ent)
                    return off
                if nm == b"":
                    self.reg.mem.fp_write(self.node.id, off, ent)
                    return off
        raise MemoryError("object directory full")

    def lookup(self, name):
        for s in range(self.reg.n_dir):
            cur = self.reg.mem.fp_read(self.node.id,
                                       self.reg.dir_slot_off(s),
                                       _DIR_ENTRY_SIZE)
            nm, off, ln, _ = struct.unpack(_DIR_ENTRY_FMT, cur)
            if nm.split(b"\x00", 1)[0] == name.encode()[:39] and nm != b"":
                return off, ln
        return None
