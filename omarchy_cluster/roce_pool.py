"""Persistent RoCEv2 connection pool & pre-registered MR slab cache.

Every RDMA hop in this package pays two fixed taxes before its first useful
byte: device open + QP bring-up (RESET -> INIT -> RTR -> RTS) and an
ibv_reg_mr over the wire buffer. A server that serves many short-lived
peers — the gateway's fan-out, the bench's per-run links, an agent hopping
between receivers — pays those taxes *per peer or per run*, and on a
ConnectX the registration alone (pinning megabytes, building the paging
tables) is milliseconds the wire never sees.

This module amortizes both:

- **ConnectionPool** keeps whole connected `RoceLink`s — shim, QP state and
  registration included — keyed by (peer record, role, buffer size), and
  hands each one back by lookup: a repeat peer reuses the armed link
  without another connect or register call. Every handout returns a
  `PoolLease` view carrying its own serial, so a stale release is refused
  instead of pooling a link somebody else holds, and a link armed for one
  record can never be released against another.
- **MrSlab / SlabLease** is the model-side slab: one arena registration
  carved into power-of-two slots, leased as shim-shaped surfaces. A direct
  lease carries its own QP identity (distinct qp_num/psn/RTS state) and
  resolves its WRITEs through the slab's `peer_table`; every call that
  takes offsets is translated into the lease's window, so
  RoceLink/RoceTensorChannel run unmodified against a lease. When a pool
  is given a slab, the slab answers each pooled link's registration (the
  arena model, where the pin is shared); without one the registration
  reaches the handle.

The microbenchmark (`microbench_registration.py`) counts registrations on
FakeShim call logs — the deliverable number is "registrations eliminated
per 100 hops", a call-count figure, not a wall-clock device measurement.
"""

import struct
import threading
import time

from omarchy_cluster.roce_transport import (
    DTYPE_BF16,
    RING_BUF_LEN,
    DTYPE_F16,
    DTYPE_F32,
    RoceLink,
    RoceUnavailable,
    _add_bf16_bytes_py,
    _add_f16_bytes_py,
)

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
    in the shared arena. Memory ops forward to the real shim, translated into
    this lease's window; everything that is per-queue-pair (qp_num, psn,
    connect, the RTS gate and the peer route of a WRITE) is the lease's own
    state — two leases are two QPs sharing one MR, never one QP."""

    def __init__(self, shim, size, pool, slab_index, offset,
                 qp=None, psn=None, use=None):
        self._shim = shim
        self.size = size
        self._pool = pool
        self._slab_index = slab_index
        self._offset = offset
        self.released = False
        # use: the negotiated buffer size (≤ size) this lease operates at;
        # the rest of the slab slot stays untouched for the slot's exclusivity.
        self.use = size if use is None else use
        # qp/psn None => legacy direct-lease use: identity and QP state
        # forward to the shim (pre-pool behavior, kept for existing callers).
        self._qp = qp
        self._psn = psn
        self.qp_state = None      # own RTS state when qp is set
        self._route = None        # (peer gid, peer qp) recorded at connect
        self._peer_shim = None    # resolved from the slab's peer table

    def __getattr__(self, name):
        return getattr(self._shim, name)

    # Local accesses are translated into this lease's window of the shared MR.
    # The peer advertises its own base address, independent of our window.
    def _bound(self, off, n):
        if off < 0 or n < 0 or off + n > self.size:
            raise ValueError("lease access [%d:%d] outside its %d-byte slab"
                             % (off, off + n, self.size))
        return self._offset + off, n

    def qp_num(self):
        return self._shim.qp_num() if self._qp is None else self._qp

    def psn(self):
        return self._shim.psn() if self._psn is None else self._psn

    def connect(self, peer_gid_hex, peer_qp, peer_psn, mtu_enum,
                peer_rkey, peer_vaddr, self_psn=0, sgid_index=0):
        if self._qp is None:
            return self._shim.connect(peer_gid_hex, peer_qp, peer_psn,
                                      mtu_enum, peer_rkey, peer_vaddr,
                                      self_psn, sgid_index)
        if self._pool is None:
            raise RoceUnavailable("leased QP cannot resolve a peer without "
                                  "its slab")
        self._route = (peer_gid_hex, int(peer_qp))
        self._peer_shim = self._pool.peer_table.get(self._route)
        self.qp_state = "RTS"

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
        off, n = self._bound(self.use - tail_len, tail_len)
        self._shim.write_local(off, bytes(n))

    def post_write(self, off, n):
        self.post_write_to(off, off, n)

    def post_write_to(self, dst_off, src_off, n):
        self._bound(dst_off, n)  # bounds of the negotiated same-size peer window
        src, n = self._bound(src_off, n)
        if self._qp is None:
            self._shim.post_write_to(dst_off, src, n)
            return
        if self.qp_state != "RTS":
            raise RoceUnavailable("QP %s is not RTS: WRITE refused"
                                  % self.qp_state)
        if self._peer_shim is None:
            raise RoceUnavailable("QP %d has no route to peer %s; register "
                                  "the peer in the slab's peer table"
                                  % (self._qp, self._route))
        self._peer_shim.write_local(dst_off, self._shim.read(src, n))

    # Offset-taking tensor/stage calls, translated like the memory ops above:
    # local offsets go through _bound, peer-relative destinations stay raw.
    def wait_u64(self, off, expected, timeout_us=10_000_000):
        deadline = time.monotonic() + timeout_us / 1e6
        while True:
            if struct.unpack_from("<Q", self.read(off, 8), 0)[0] == expected:
                return
            if time.monotonic() >= deadline:
                raise RoceUnavailable("wait_u64 failed: -5")
            time.sleep(0.0001)

    def send_tensor(self, tx_off, rx_off, ack_off, flag_rel, payload_bytes,
                    seq, timeout_us=10_000_000, src=None):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("send_tensor failed: -6")
        if src is not None and payload_bytes > 0:
            self.write_local(tx_off, bytes(src))
        if payload_bytes > 0:
            self.post_write_to(rx_off, tx_off, payload_bytes)
        mv = self.buffer_view(tx_off + flag_rel, 8)
        struct.pack_into("<Q", mv, 0, seq)
        self.post_write_to(rx_off + flag_rel, tx_off + flag_rel, 8)
        if ack_off is not None:
            self.wait_u64(ack_off, seq, timeout_us)

    def recv_tensor(self, rx_off, ack_off, flag_rel, payload_bytes, seq,
                    timeout_us=10_000_000):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("recv_tensor failed: -6")
        self.wait_u64(rx_off + flag_rel, seq, timeout_us)
        if ack_off is not None:
            mv = self.buffer_view(ack_off, 8)
            struct.pack_into("<Q", mv, 0, seq)
            self.post_write_to(ack_off, ack_off, 8)

    def exchange_buf(self, tx_off, rx_off, flag_rel, payload_bytes, seq,
                     timeout_us=10_000_000, src=None):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("exchange_buf failed: -6")
        if src is not None and payload_bytes > 0:
            self.write_local(tx_off, bytes(src))
        if payload_bytes > 0:
            self.post_write_to(rx_off, tx_off, payload_bytes)
        mv = self.buffer_view(tx_off + flag_rel, 8)
        struct.pack_into("<Q", mv, 0, seq)
        self.post_write_to(rx_off + flag_rel, tx_off + flag_rel, 8)
        self.wait_u64(rx_off + flag_rel, seq, timeout_us)

    def stage_alloc(self, n):
        # One staging MR per backing shim; leases of one shim share it (the
        # direct-lease model is single-writer per shim).
        return self._shim.stage_alloc(n)

    def stage_fill(self, stage_off, src_off, n):
        src, _ = self._bound(src_off, n)
        return self._shim.stage_fill(stage_off, src, n)

    def stage_write_to(self, dst_off, stage_off, n):
        return self._shim.stage_write_to(dst_off, stage_off, n)

    def stage_free(self):
        return self._shim.stage_free()

    def reduce_add_f32(self, dst_off, src_off, count):
        import array
        nb = count * 4
        a = array.array("f")
        b = array.array("f")
        a.frombytes(self.read(dst_off, nb))
        b.frombytes(self.read(src_off, nb))
        for i in range(count):
            a[i] += b[i]
        self.write_local(dst_off, a.tobytes())

    def exchange_reduce(self, tx_off, rx_off, flag_rel, buf_mv, count,
                        dtype_code, seq, timeout_us=10_000_000):
        elem = 4 if dtype_code == DTYPE_F32 else 2
        nb = count * elem
        self.exchange_buf(tx_off, rx_off, flag_rel, nb, seq, timeout_us,
                          src=buf_mv)
        rx_bytes = bytes(self.read(rx_off, nb))
        if dtype_code == DTYPE_F32:
            import array
            a = array.array("f")
            b = array.array("f")
            a.frombytes(buf_mv)
            b.frombytes(rx_bytes)
            for i in range(count):
                a[i] += b[i]
            buf_mv[:] = a.tobytes()
        elif dtype_code == DTYPE_BF16:
            buf_mv[:] = _add_bf16_bytes_py(bytes(buf_mv), rx_bytes)
        elif dtype_code == DTYPE_F16:
            buf_mv[:] = _add_f16_bytes_py(bytes(buf_mv), rx_bytes)
        else:
            raise RoceUnavailable("exchange_reduce failed: -6")

    # The register-shaped surface RoceLink's ctor calls: already satisfied.
    def register(self, size):
        if size > self.size:
            raise ValueError("lease size %d cannot grow to %d" % (self.size, size))
        self._pool.stats["register_hits"] += 1  # answered from the slab

    def buf_len(self):
        return self.use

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
        # Each lease is its own queue pair on the shared MR: distinct QP and
        # PSN per lease, and the (gid, qp) -> shim table its WRITEs resolve
        # against (the fake-shim world's stand-in for an RTR'd peer).
        self.peer_table = {}
        self._next_qp = 2
        self._next_psn = 0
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
        and prime() costs one registration instead of one per slot. At the
        defaults (9 rungs x 2 slots) the arena is 1022 MiB pinned in that
        one registration.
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
            qp, psn = self._next_qp, self._next_psn
            self._next_qp += 1
            self._next_psn += 1
            return SlabLease(self.shim, size, self, idx, idx,
                             qp=qp, psn=psn, use=nbytes)

    def _release_lease(self, lease):
        with self._lock:
            self._free[lease.size].append(lease._slab_index)
            self.stats["leases_out"] -= 1


class _SlabRegistrar:
    """A link's shim when a slab is given: the slab answers the registration
    (the arena model — the pin is shared, not per handle) and `buf_len`
    reports the negotiated size; every other call forwards to the shim."""

    def __init__(self, shim, slab):
        self._shim = shim
        self._slab = slab
        self._use = None  # the negotiated size, pinned at register

    def __getattr__(self, name):
        return getattr(self._shim, name)

    def register(self, size):
        self._slab.stats["register_hits"] += 1
        self._use = size

    def buf_len(self):
        return self._use

    def buffer_view(self, off, n):
        return None  # no zero-copy window on the link's own handle

    def close(self):
        return self._shim.close()


class PoolLease:
    """One handout of a pooled link: a view over the connected `RoceLink`
    that carries the handout's serial. The pool refuses a release whose
    serial is no longer current, so a caller releasing a handout that was
    already replaced cannot pool a link somebody else holds."""

    def __init__(self, link, pool, serial):
        self._link = link
        self._pool = pool
        self._serial = serial
        self.shim = link.shim

    def __getattr__(self, name):
        return getattr(self._link, name)

    def __setattr__(self, name, value):
        if name in ("_link", "_pool", "_serial", "shim"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._link, name, value)


class ConnectionPool:
    """Pool of connected links keyed by (peer record, role, buffer size).

    A link is reusable only against the *same* peer record: the record is
    the peer's exchanged endpoint (gid/qp/psn/rkey/vaddr/buf_len), so a
    restarted peer (new QP context) can never be served a link aimed at its
    old one. Reuse hands back the connected link untouched — no second
    connect, no second registration. Every handout returns a `PoolLease`
    whose serial the release checks: a caller releasing a handout that a
    newer acquire replaced is refused, and a link armed for one record can
    never be released against another.
    """

    def __init__(self, shim_factory, slab=None, max_links=8, ring=False):
        self._shim_factory = shim_factory
        self.slab = slab      # optional MrSlab: answers link registrations
        self.max_links = max_links
        self.ring = ring
        self._idle = {}       # (peer_key, role, buf_len) -> [RoceLink, ...]
        self._out = set()     # id(RoceLink) currently handed out
        self._serials = {}    # id(RoceLink) -> current handout serial
        self._lock = threading.Lock()
        self.stats = {"reuses": 0, "fresh": 0, "evicted_stale": 0}

    @staticmethod
    def peer_key(record):
        """The exact endpoint identity a reusable link must match (the peer's
        full exchanged info: gid, qp_num, psn, rkey, vaddr, buf_len)."""
        return (record["gid"], int(record["qp_num"]), int(record["psn"]),
                int(record["rkey"]), int(record["vaddr"]), int(record["buf_len"]))

    def acquire(self, peer_info, *, role="sender", buf_len=1 << 20):
        """A connected link for `peer_info` (a RoceLink info dict): the
        pooled link when identity, role and size all match, else armed
        fresh and connected. A link is never served across roles or sizes."""
        bl = RING_BUF_LEN if self.ring else buf_len
        key = (self.peer_key(peer_info), role, bl)
        with self._lock:
            bucket = self._idle.get(key)
            link = bucket.pop() if bucket else None
            if link is not None:
                if not bucket:
                    self._idle.pop(key, None)
                self.stats["reuses"] += 1
            else:
                shim = self._shim_factory()
                if self.slab is not None:
                    shim = _SlabRegistrar(shim, self.slab)
                try:
                    link = RoceLink(shim, role, buf_len=bl, ring=self.ring)
                    link.connect(peer_info)
                except BaseException:
                    shim.close()
                    raise
                link._pool_key = key
                self._serials[id(link)] = 0
                self.stats["fresh"] += 1
            serial = self._serials[id(link)] + 1
            self._serials[id(link)] = serial
            self._out.add(id(link))
        return PoolLease(link, self, serial)

    def release(self, link, record):
        """Return a link to idle storage, or retire it when full.

        Refuses (ValueError) a link this pool did not hand out, a record
        that does not match the record the link was acquired with, and a
        stale handout — a caller releasing a handout that has since been
        given to someone else."""
        real = link._link if isinstance(link, PoolLease) else link
        key = (self.peer_key(record), real.role, real.buf_len)
        with self._lock:
            if getattr(real, "_pool_key", None) is None:
                raise ValueError("release of a link this pool did not hand out")
            if isinstance(link, PoolLease) and link._pool is not self:
                raise ValueError("release of a link this pool did not hand out")
            if real._pool_key != key:
                raise ValueError("release record does not match the record "
                                 "the link was acquired with")
            if self._serials.get(id(real)) != getattr(link, "_serial", None):
                raise ValueError("stale release: this handout was already "
                                 "replaced by a newer acquire")
            if id(real) not in self._out:
                raise ValueError("release of a link nobody holds")
            self._out.discard(id(real))
            bucket = self._idle.setdefault(real._pool_key, [])
            if real.connected and len(bucket) < self.max_links:
                bucket.append(real)
                return
        real.connected = False  # the caller's link reflects the retirement
        real.shim.close()

    def drop_stale(self, live_records):
        """Forget idle links whose peer record is no longer in `live_records`
        (a peer restarted: its QP context died). The link is closed; a live
        link handed out against a dead peer fails on its next op, the same
        way the direct path does. Returns the count."""
        live = {self.peer_key(r) for r in live_records}
        retired = []
        with self._lock:
            for key in [k for k in self._idle if k[0] not in live]:
                retired.extend(self._idle.pop(key))
            self.stats["evicted_stale"] += len(retired)
        for link in retired:
            link.connected = False
            link.shim.close()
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
