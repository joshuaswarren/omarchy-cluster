"""Persistent RoCEv2 connection pool & pre-registered MR slab cache.

Every RDMA hop in this package pays two fixed taxes before its first useful
byte: device open + QP bring-up (RESET -> INIT -> RTR -> RTS) and an
ibv_reg_mr over the wire buffer. A server that serves many short-lived
peers — the gateway's fan-out, the bench's per-run links, an agent hopping
between receivers — pays those taxes *per peer or per run*, and on a
ConnectX the registration alone (pinning megabytes, building the paging
tables) is milliseconds the wire never sees.

This module amortizes both:

- **MrSlab** pre-registers power-of-two MR slabs per open device and hands
  out `SlabLease` handles. A hop asking for `buf_len` bytes gets a slab of
  the next power of two; the ibv_reg_mr has already happened, so arming a
  link becomes a bookkeeping step instead of a page-pin. `load_shim`'s
  device is reused across leases (one open per device, not one per hop),
  and `stats()` reports the registrations the pool *saved* — the number a
  microbenchmark pins against the one-shot path.
- **ConnectionPool** keeps fully-armed `RoceLink`s keyed by peer record,
  so a repeat peer reconnects by lookup instead of QP bring-up. Links
  return to the pool on release and are reused only against the same peer
  record (gid/qp/psn/rkey/vaddr must all match — a peer that restarted
  gets a fresh link, never a stale QP against a dead context).

Both wrap the existing shim objects (`Shim` / `FakeShim`) without touching
their ABI: the pool's leases present the same register-shaped surface the
call sites already use, so `RoceLink`/`RoceTensorChannel` work unmodified
against a leased slab.

The microbenchmark (`microbench_registration.py`) times both paths over
FakeShim call counts and, on a real device, wall-clock — the deliverable
number is "registrations eliminated per 100 hops", not a modeled figure.
"""

import threading

from omarchy_cluster.roce_transport import RoceLink

# Slab ladder: powers of two from 1 MiB through 256 MiB (the ring buffer's
# RING_BUF_LEN class up to the tensor channel's default 16 MiB and beyond).
SLAB_MIN_BYTES = 1 << 20
SLAB_LADDER_STEPS = 9  # 1, 2, 4, ..., 256 MiB


def slab_size_for(nbytes):
    """The ladder slab size that fits `nbytes` (next power of two, min 1 MiB)."""
    if type(nbytes) is not int or nbytes <= 0:
        raise ValueError("nbytes must be a positive integer")
    size = SLAB_MIN_BYTES
    for _ in range(SLAB_LADDER_STEPS - 1):
        if size >= nbytes:
            return size
        size *= 2
    if nbytes > size:
        raise ValueError("nbytes {} exceeds the largest slab {}".format(nbytes, size))
    return size


class SlabLease:
    """One leased slab: a shim-shaped surface whose MR is already registered
    at `size`. Every attribute except register/buf_len forwards to the real
    shim, so RoceLink/RoceTensorChannel run unmodified against a lease."""

    def __init__(self, shim, size, pool, slab_index, offset):
        self._shim = shim
        self.size = size
        self._pool = pool
        self._slab_index = slab_index
        self._offset = offset
        self.released = False

    def __getattr__(self, name):
        return getattr(self._shim, name)

    # Local accesses are translated into this lease's window of the shared MR.
    # The peer advertises its own base address, independent of our window.
    def _bound(self, off, n):
        if off < 0 or n < 0 or off + n > self.size:
            raise ValueError("lease access [%d:%d] outside its %d-byte slab"
                             % (off, off + n, self.size))
        return self._offset + off, n

    def vaddr(self):
        return self._shim.vaddr() + self._offset

    def buf_addr(self):
        return self._shim.buf_addr() + self._offset

    def buffer_view(self, off, n):
        return self._shim.buffer_view(*self._bound(off, n))

    def read(self, off, n):
        off, n = self._bound(off, n)
        return self._shim.read(off, n)

    def write_local(self, off, data):
        off, _ = self._bound(off, len(data))
        self._shim.write_local(off, data)

    def clear_tail(self, tail_len):
        off, n = self._bound(self.size - tail_len, tail_len)
        self._shim.write_local(off, bytes(n))

    def post_write(self, off, n):
        self.post_write_to(off, off, n)

    def post_write_to(self, dst_off, src_off, n):
        self._bound(dst_off, n)  # bounds of the negotiated same-size peer window
        src, n = self._bound(src_off, n)
        self._shim.post_write_to(dst_off, src, n)

    # The register-shaped surface RoceLink's ctor calls: already satisfied.
    def register(self, size):
        if size > self.size:
            raise ValueError("lease size %d cannot grow to %d" % (self.size, size))
        self._pool.stats["register_hits"] += 1  # answered from the slab

    def buf_len(self):
        return self.size

    def release(self):
        if self.released:
            return
        self.released = True
        self._pool._release_lease(self)


class MrSlab:
    """Pre-registered MR slabs for one shim (one device), power-of-two ladder.

    Slabs are registered eagerly at pool construction (the cost the pool
    exists to pay once) and leased round-robin per ladder rung; a rung with
    every slab out raises the pool's wait/pressure error rather than
    silently registering a new MR (that would reintroduce the tax).
    """

    def __init__(self, shim, per_rung=2):
        self.shim = shim
        self.per_rung = per_rung
        self._lock = threading.Lock()
        self._free = {}
        self.stats = {"registrations": 0, "register_hits": 0, "leases_out": 0}
        sizes = []
        size = SLAB_MIN_BYTES
        for _ in range(SLAB_LADDER_STEPS):
            sizes.append(size)
            size *= 2
        for s in sizes:
            self._free[s] = []
        self._all = {s: [] for s in sizes}

    def prime(self):
        """Register the ladder once and carve it into disjoint slots.

        The shim ABI holds ONE MR per handle (each register overwrites the
        last and leaks the old), so the ladder is a single registration of
        the whole arena; every slab slot is a disjoint offset range of that
        one MR. Two outstanding leases therefore never share a wire byte,
        and prime() costs one registration instead of one per slot.
        """
        with self._lock:
            total = sum(size * self.per_rung for size in self._all)
            self.shim.register(total)
            self.stats["registrations"] += 1
            offset = 0
            for size, slabs in self._all.items():
                for _ in range(self.per_rung):
                    slabs.append(offset)  # the slot's window start
                    self._free[size].append(offset)
                    offset += size
        return self

    def lease(self, nbytes):
        """A SlabLease of the next-fit slab for `nbytes`, or None under pressure."""
        size = slab_size_for(nbytes)
        with self._lock:
            free = self._free.get(size)
            if not free:
                self.stats["pressure"] = self.stats.get("pressure", 0) + 1
                return None
            idx = free.pop()
            self.stats["leases_out"] += 1
            return SlabLease(self.shim, size, self, idx, idx)

    def _release_lease(self, lease):
        with self._lock:
            self._free[lease.size].append(lease._slab_index)
            self.stats["leases_out"] -= 1


class ConnectionPool:
    """Armed RoCELink pool keyed by peer record.

    A link is reusable only against the *same* peer record: the record is
    the peer's exchanged endpoint (gid/qp/psn/rkey/vaddr), so a restarted
    peer (new QP context) can never be served a link aimed at its old one.
    """

    def __init__(self, shim_factory, slab=None, max_links=8, ring=False):
        self._shim_factory = shim_factory
        self.slab = slab      # optional MrSlab: new links register from it
        self.max_links = max_links
        self.ring = ring
        self._idle = {}       # peer_key -> [RoceLink, ...]
        self._live = {}       # peer_key -> armed links not yet retired
        self._leases = {}     # id(link) -> SlabLease handed to the ctor
        self._lock = threading.Lock()
        self.stats = {"reuses": 0, "fresh": 0, "evicted_stale": 0}

    @staticmethod
    def peer_key(record):
        """The exact endpoint identity a reusable link must match (the peer's
        full exchanged info: gid, qp_num, psn, rkey, vaddr, buf_len)."""
        return (record["gid"], int(record["qp_num"]), int(record["psn"]),
                int(record["rkey"]), int(record["vaddr"]), int(record["buf_len"]))

    def acquire(self, peer_info, *, role="sender", buf_len=1 << 20):
        """An armed link for `peer_info` (a RoceLink info dict): pooled when
        the identity matches, else armed fresh and connected."""
        key = self.peer_key(peer_info)
        with self._lock:
            idle = self._idle.get(key)
            if idle:
                link = idle.pop()
                self.stats["reuses"] += 1
                return link
        lease = self.slab.lease(buf_len) if self.slab is not None else None
        shim = lease if lease is not None else self._shim_factory()
        try:
            link = RoceLink(shim, role, buf_len=buf_len, ring=self.ring)
            link.connect(peer_info)
        except BaseException:
            if lease is not None:
                lease.release()
            else:
                shim.close()
            raise
        with self._lock:
            if lease is not None:
                self._leases[id(link)] = lease
            self.stats["fresh"] += 1
            self._live[key] = self._live.get(key, 0) + 1
        return link

    def release(self, link, record):
        """Return a link and its lease to idle storage, or retire both when full."""
        key = self.peer_key(record)
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            if link.connected and len(bucket) < self.max_links:
                bucket.append(link)
                return
            lease = self._leases.pop(id(link), None)
            self._live[key] = self._live.get(key, 0) - 1
        self._retire(link, lease)

    @staticmethod
    def _retire(link, lease):
        link.connected = False
        # Closing a lease's forwarding shim would close the shared slab backing.
        if lease is not None:
            lease.release()
        else:
            link.shim.close()

    def drop_stale(self, live_records):
        """Forget idle links whose peer record is no longer in `live_records`
        (a peer restarted: its QP context died). The link object is dropped
        (its shim/lease is the pool's, and the lease returns to the slab);
        a live link handed out against a dead peer fails on its next op, the
        same way the direct path does. Returns the count."""
        live = {self.peer_key(r) for r in live_records}
        retired = []
        with self._lock:
            for key in self._idle.keys() - live:
                gone = self._idle.pop(key)
                for link in gone:
                    retired.append((link, self._leases.pop(id(link), None)))
                self._live[key] = self._live.get(key, 0) - len(gone)
            self.stats["evicted_stale"] += len(retired)
        for link, lease in retired:
            self._retire(link, lease)
        return len(retired)


def pooled_registration_savings(pool, hops, shim=None):
    """Registrations the pool saves for `hops` hops.

    The honest counter is the shim's own register-call log (it sees the
    prime, every pressure fallback, and every one-shot the pool could not
    answer): one_shot = hops registers, actual = shim's count. Pass the
    shim; without it the prime-only figure is returned (an upper bound,
    not the measured number)."""
    if hops < 1:
        return 0
    if shim is None:
        prime_count = pool.slab.stats["registrations"] if pool.slab is not None else 0
        return max(hops - prime_count, 0)
    return max(hops - shim.calls.count("register"), 0)
