"""TraCT-style shared KV slot window (OECP-1 §5.3 binding 2, arXiv:2612.13607).

The joint handoff today publishes slot files by temp+rename and moves them by
copy (`joint_engine.transport_kv`) — safe but it copies every byte. On a CXL
pool or TB5 RDMA window the bytes are already shared and the problem becomes
visibility: peers map the same window with no hardware cache coherence, so a
writer must make its writes visible on purpose before anyone trusts them.
OECP-1 mandates three invariants; this module implements all three over one
mmap'ed file (the fabric is transport-agnostic — the same window file maps on
every node):

1. **Pointer-free offset directory** — every cross-reference in the window is
   a base-relative ``uint64`` byte offset, never a host pointer, so peers with
   independent address spaces traverse the pool safely.
2. **Two-tiered inter-node lock** — a node-local lock guards all local work;
   the coarse fabric lease is taken ONLY for directory mutation, slot
   allocation and reclamation. The hot read path never touches the fabric
   tier, keeping cross-interconnect atomic traffic off it.
3. **Software visibility barrier** — a publisher flushes dirty payload lines
   (msync; on hardware ``clwb`` / ``dc cvac``) BEFORE the directory write,
   bumps the publish epoch only after the directory flush, and the epoch
   write is the release point. Readers acquire the epoch, invalidate stale
   lines (an ordering marker here; a real invalidate on hardware), then read.
   Every slot carries a CRC; torn bytes raise instead of serving.

Republish visibility (w71): every slot owns TWO payload buffers (A/B) and the
directory carries a current-buffer bit. A republish writes the INACTIVE
buffer, flushes it, then flips the bit under the lease — the slot's state
stays READY throughout, so concurrent readers on other mappings always read a
complete CRC-valid payload and never observe a half-written buffer or a
WRITING gap.

Crash-orphan reclamation (w71): the fabric lease is exclusive across the
whole fabric, so a publisher that holds it is the ONLY publisher alive. Any
slot found in STATE_WRITING while the lease is held belongs to a publisher
that died holding it (the OS releases the flock when the process dies), and
is reclaimed before the free-slot scan — a full window of crashed
reservations recovers on the next publish, with no epoch heuristics.

The protocol is what the tests prove (barrier ordering, epoch monotonicity,
lease exclusivity, lease-free reads, torn-write immunity, republish never
hides a value, process-level reservation exclusivity). The hardware cache
instructions are documented mapping points, not simulated.
"""
from __future__ import annotations

import collections
import errno
import fcntl
import hashlib
import mmap
import os
import struct
import threading
import time
import zlib

MAGIC = b"OCKW1\x00"  # exactly the 6 bytes the 6s header field carries
VERSION = 2
HEADER_SIZE = 64
# header layout: magic 6 | version u32 | header_size u32 | arena_offset u64 |
# arena_size u64        <- geometry, covered by header_crc
# publish_epoch u64 | dir_epoch u64  <- mutable counters, OUTSIDE the crc:
#   a publisher bumps the epoch on every publish and must not need to
#   re-stamp a static checksum for doing so (a process test caught this)
# header_crc u64 over the geometry bytes [0:30) | pad 10
_HEAD_FMT = "<6sIIQQ"        # geometry before the counters: 30 bytes
_CRC_COVER = 30              # the crc covers the geometry bytes [0:30) only
_CRC_OFFSET = 46             # the crc field itself (counters sit at 30..46)
_EPOCH_OFFSET = 30
# directory entry: name_hash u64 (sha256 prefix, fast pre-filter),
# offset_a u64, offset_b u64 (the slot's two payload buffers),
# current u64 (0 = A is live, 1 = B), length u32, payload_crc u32,
# state u32, pad 4 -> 48 bytes. The buffers carry republish visibility:
# a republish writes the inactive buffer, then flips `current`/
# length/crc in the directory — and the whole 48-byte write is guarded
# by the WINDOW-LEVEL odd/even epoch seqlock (w71 round 3, Main
# 09:03): the epoch goes odd + flush BEFORE the entry bytes move and
# even + flush AFTER, so readers that see an even epoch and a stable
# epoch across their snapshot can trust every byte of it.
_DIR_ENTRY_FMT = "<QQQQIII4x"
_DIR_ENTRY_SIZE = struct.calcsize(_DIR_ENTRY_FMT)
STATE_FREE = 0
STATE_WRITING = 1  # first-publish reservation only; never re-entered on replace
STATE_READY = 2
ARENA_ALIGN = 64
DIR_OFFSET = HEADER_SIZE
_NAMED_BUF = 2  # buffers per slot (A/B)


class WindowError(RuntimeError):
    """The window file is not a SlotWindow (magic/version refuse)."""


class SlotCorrupt(WindowError):
    """A published slot failed its CRC: torn or half-flushed bytes were seen."""


class LeaseHeld(WindowError):
    """The fabric lease is held elsewhere and the wait budget ran out."""


def _crc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _name_hash(name: str) -> int:
    """First 8 bytes of SHA-256, not CRC32: crc32('req-8289912') and
    crc32('req-20060600') collide, and a name_hash match alone let one
    publish silently overwrite the other's slot (w71)."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8],
                          "big")


class _FabricLease:
    """Tier 2: the coarse cross-node lease. flock models the exclusive
    fabric-level lock for co-located tests; on real hardware this is the
    inter-node atomic/lease primitive. The OS releases it if the holder
    dies — which is what makes crash-orphan reclamation provable."""

    def __init__(self, path: str, timeout: float):
        self._path = path
        self._timeout = timeout
        self._fd: int | None = None

    def __enter__(self):
        self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.monotonic() > deadline:
                    os.close(self._fd)
                    self._fd = None
                    raise LeaseHeld("fabric lease busy: %s" % self._path)
                time.sleep(0.005)

    def __exit__(self, *exc):
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
        return False


class SlotWindow:
    """A mapped window with TraCT's two-tier lock and visibility barrier."""

    def __init__(self, path: str, size: int = 4 << 20, n_slots: int = 64,
                 lease_timeout: float = 5.0):
        self.path = path
        self.lease_path = path + ".lease"
        self.n_slots = n_slots
        self.dir_size = n_slots * _DIR_ENTRY_SIZE
        self.arena_offset = (DIR_OFFSET + self.dir_size + ARENA_ALIGN - 1) \
            & ~(ARENA_ALIGN - 1)
        # each slot owns two payload buffers (A/B) for republish visibility
        self.arena_size = size - self.arena_offset
        self._slot_stride = self.arena_size // max(self.n_slots * _NAMED_BUF, 1)
        if self._slot_stride <= 0:
            raise ValueError("window too small for its directory")
        self.lease_timeout = lease_timeout
        # Tier 1: node-local. Guards allocation and payload writes for all
        # local threads; never leaves this host.
        self._local = threading.RLock()
        # Barrier-ordering proof (tests). Bounded: an unbounded list grew a
        # byte per read() call and never shrank (w71).
        self._journal: "collections.deque[str]" = collections.deque(maxlen=128)

        existed = os.path.exists(path)
        if existed and os.path.getsize(path) not in (0, size):
            # a foreign or wrong-sized file is never reformatted: refuse
            raise WindowError("refusing to take over %s (%d bytes)"
                              % (path, os.path.getsize(path)))
        fresh = not existed or os.path.getsize(path) == 0
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.path.getsize(path) != size:
                os.ftruncate(fd, size)
            self._map = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        if fresh:
            self._write_header(0)
            self._map[DIR_OFFSET:self.arena_offset] = bytes(
                self.arena_offset - DIR_OFFSET)
            self._flush_range(DIR_OFFSET, self.arena_offset - DIR_OFFSET)
            self._journal.append("format-flush")
        else:
            self._check_header()

    # kept as a method so tests can patch the layout in one place
    def dir_offset_clear(self) -> int:
        return DIR_OFFSET

    def _write_header(self, epoch: int) -> None:
        geom = struct.pack(_HEAD_FMT, MAGIC, VERSION, HEADER_SIZE,
                           self.arena_offset, self.arena_size)
        body = (geom
                + struct.pack("<QQ", epoch, 0)
                + struct.pack("<Q", _crc(geom)))
        self._map[0:HEADER_SIZE] = body + bytes(HEADER_SIZE - len(body))

    def _check_header(self) -> None:
        if self._map[0:6] != MAGIC:
            raise WindowError("not an omarchy-cluster slot window: bad magic")
        _magic, version, header_size, arena_offset, arena_size = \
            struct.unpack_from(_HEAD_FMT, self._map, 0)
        (crc,) = struct.unpack_from("<Q", self._map, _CRC_OFFSET)
        if version != VERSION:
            raise WindowError("unsupported window version %d" % version)
        if header_size != HEADER_SIZE:
            raise WindowError("unsupported header size %d" % header_size)
        # the crc covers the immutable geometry only: the epoch counters are
        # bumped by every publish and live outside the covered range
        if crc != _crc(self._map[0:_CRC_COVER]):
            raise WindowError("window header CRC mismatch")
        if arena_offset != self.arena_offset or arena_size != self.arena_size:
            raise WindowError("window geometry mismatch: created with a different size/layout")

    def _flush_range(self, offset: int, length: int) -> None:
        """Software visibility barrier, write side: make dirty lines visible.
        msync is the user-space stand-in for clwb / dc cvac + fabric fence."""
        page = offset // mmap.PAGESIZE * mmap.PAGESIZE
        end = min((offset + length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
                  * mmap.PAGESIZE, len(self._map))
        self._map.flush(page, end - page)
        self._journal.append("flush:%d:%d" % (offset, length))

    def barrier_reader_invalidate(self, epoch: int) -> None:
        """Software visibility barrier, read side: drop stale lines before
        trusting newly published offsets. User-space mmap on Linux needs no
        actual invalidation, so this is an ordering marker; on hardware it
        maps to a cache-line invalidate before the directory read."""
        self._journal.append("invalidate:%d" % epoch)

    def _read_entry(self, slot: int):
        return struct.unpack_from(_DIR_ENTRY_FMT, self._map,
                                  DIR_OFFSET + slot * _DIR_ENTRY_SIZE)

    def _write_entry(self, slot: int, name_hash: int, offset_a: int,
                     offset_b: int, current: int, length: int,
                     crc: int, state: int) -> None:
        struct.pack_into(_DIR_ENTRY_FMT, self._map,
                         DIR_OFFSET + slot * _DIR_ENTRY_SIZE,
                         name_hash, offset_a, offset_b, current, length,
                         crc, state)

    def _buffer_offsets(self, slot: int) -> tuple[int, int]:
        base = self.arena_offset + slot * self._slot_stride * _NAMED_BUF
        return base, base + self._slot_stride

    def _find_slot(self, name: str) -> int | None:
        """Identity is the VERBATIM-name hash: w71's crc32 collision
        (req-8289912 / req-20060600, both 0x94d0b429) made two different
        names silently overwrite one slot, so the hash is the first 8 bytes
        of SHA-256 — collision-resistant identity for the namespace."""
        h = _name_hash(name)
        for slot in range(self.n_slots):
            entry = self._read_entry(slot)
            if entry[0] == h and entry[6] in (STATE_READY, STATE_WRITING):
                return slot
        return None

    def _epoch(self) -> int:
        return struct.unpack_from("<Q", self._map, _EPOCH_OFFSET)[0]

    def _fabric_lease(self) -> _FabricLease:
        """Tier 2 handle: the coarse cross-node lease (flock stand-in for the
        fabric atomic). The acquire is journaled so the tests can prove the
        read path never takes it. Exclusive fabric-wide: holding it means no
        other publisher is alive anywhere."""
        self._journal.append("lease:acquire")
        return _FabricLease(self.lease_path, self.lease_timeout)

    # -- the protocol ------------------------------------------------------
    def publish(self, name: str, payload: bytes) -> int:
        """Publish one slot under the fabric lease. First publish reserves a
        slot, writes buffer A, and marks it READY; a republish writes the
        INACTIVE buffer, flushes it, flips the current bit, and keeps the
        slot READY throughout — concurrent readers never see a gap. Ends
        with a new publish epoch (the release point). Idempotent per name.
        """
        crc = _crc(payload)
        if len(payload) > self._slot_stride:
            raise WindowError("payload %d exceeds slot stride %d"
                              % (len(payload), self._slot_stride))
        with self._local:  # tier 1: serialize this node's own work
            # Tier 2 covers slot RESERVATION too: two nodes mapping one file
            # each have their own node-local lock, so the free-slot scan and
            # the orphan sweep are cross-node metadata mutation and MUST sit
            # under the fabric lease (w7W: tier-1-only reservation let two
            # mappers claim the same stride).
            with self._fabric_lease():
                # Crash-orphan sweep (w71): the lease is fabric-exclusive,
                # so any WRITING slot belongs to a publisher that died
                # holding it (the OS dropped its flock). Reclaim before the
                # free-slot scan — a full window of crashed reservations
                # recovers here, no epoch heuristics.
                self._reclaim_orphans_locked()
                slot = self._find_slot(name)
                first = slot is None
                cur = 0
                if first:
                    slot = next((s for s in range(self.n_slots)
                                 if self._read_entry(s)[6] == STATE_FREE), None)
                    if slot is None:
                        raise WindowError("window full: no free slot for %r" % name)
                else:
                    cur = self._read_entry(slot)[3]
                off_a, off_b = self._buffer_offsets(slot)
                inactive = off_b if cur == 0 else off_a
                h = _name_hash(name)
                # Seqlock, write side (w71 round 3): the epoch goes ODD
                # before the 48-byte entry moves and EVEN after, each step
                # flushed. Readers retry while odd or while it moves under
                # them, so a cross-process reader never trusts a torn entry.
                epoch = self._epoch()
                odd = epoch | 1
                self._map[_EPOCH_OFFSET:_EPOCH_OFFSET + 8] = struct.pack("<Q", odd)
                self._flush_range(_EPOCH_OFFSET, 8)
                self._journal.append("epoch-odd:%d" % odd)
                if first:
                    self._map[off_a:off_a + len(payload)] = payload
                    self._journal.append("payload-written:%s" % name)
                    self._flush_range(off_a, len(payload))
                    self._write_entry(slot, h, off_a, off_b, 0, len(payload),
                                      crc, STATE_READY)
                else:
                    # Republish: write the INACTIVE buffer, flush it, then
                    # the flip rides this entry write. The live buffer is
                    # never touched, so readers keep a complete payload.
                    self._map[inactive:inactive + len(payload)] = payload
                    self._journal.append("payload-written:%s" % name)
                    self._flush_range(inactive, len(payload))
                    self._write_entry(slot, h, off_a, off_b, 1 - cur,
                                      len(payload), crc, STATE_READY)
                self._flush_range(DIR_OFFSET + slot * _DIR_ENTRY_SIZE,
                                  _DIR_ENTRY_SIZE)
                # Release point: even epoch after the directory flush, so a
                # reader holding an even epoch sees every byte behind it.
                even = odd + 1
                self._map[_EPOCH_OFFSET:_EPOCH_OFFSET + 8] = struct.pack("<Q", even)
                self._flush_range(_EPOCH_OFFSET, 8)
                self._journal.append("epoch-even:%d" % even)
            return even

    def read(self, name: str) -> bytes:
        """Read one published slot. Lock-free on the hot path: no node-local
        lock, no fabric lease — the window epoch seqlock guards the read.
        - epoch odd  -> probe the fabric lease without waiting. If it is
          busy, yield briefly to the publisher; if free, repair the orphaned
          odd epoch (w71's kill-while-odd fix).
        - epoch even and moved across the snapshot -> raced a publish: retry.
        - epoch even and stable -> the snapshot is complete: an absent name
          raises KeyError AT ONCE; a CRC failure is genuine and raises
          SlotCorrupt at once."""
        deadline = time.monotonic() + 2.0
        h = _name_hash(name)
        while True:
            e1 = self._epoch()
            if e1 & 1:
                # odd: either a live publisher (hold the lease) or a dead
                # one (lease free). Probe the lease with no wait.
                busy = False
                try:
                    with _FabricLease(self.lease_path, 0):
                        now = self._epoch()
                        if now & 1:
                            # still odd while we hold the fabric lease: no
                            # publisher is alive anywhere, so the odd epoch
                            # is orphaned — repair to even (w71).
                            self._map[_EPOCH_OFFSET:_EPOCH_OFFSET + 8] = \
                                struct.pack("<Q", now + 1)
                            self._flush_range(_EPOCH_OFFSET, 8)
                            self._journal.append("odd-repair:%d" % (now + 1))
                except LeaseHeld:
                    busy = True
                if time.monotonic() > deadline:
                    raise SlotCorrupt(
                        "%s: the window stayed mid-publish for %ds" % (name, 2))
                self.barrier_reader_invalidate(self._epoch())
                if busy:
                    # Contending readers must not hammer open/flock/close
                    # while the writer needs CPU to finish its publish.
                    time.sleep(0.001)
                continue
            self.barrier_reader_invalidate(e1)
            found = None
            for slot in range(self.n_slots):
                entry = self._read_entry(slot)
                if entry[0] == h and entry[6] == STATE_READY:
                    found = entry
                    break
            e2 = self._epoch()
            if e2 != e1 or e2 & 1:
                # the entry moved under the snapshot: retry
                if time.monotonic() > deadline:
                    raise SlotCorrupt(
                        "%s: entry kept moving under the reader" % name)
                continue
            if found is None:
                raise KeyError(name)  # stable even epoch, name absent: final
            _h, off_a, off_b, cur, length, crc, _state = found
            offset = off_b if cur == 1 else off_a
            if offset < self.arena_offset \
                    or offset + length > self.arena_offset + self.arena_size:
                raise SlotCorrupt(
                    "%s: buffer offset outside the arena" % name)
            payload = self._map[offset:offset + length]
            # validate AFTER the data read (standard seqlock): a publisher
            # flipping between the snapshot and this byte read must not
            # surface as corruption — it means retry.
            e3 = self._epoch()
            if e3 != e2 or e3 & 1:
                if time.monotonic() > deadline:
                    raise SlotCorrupt(
                        "%s: entry kept moving under the reader" % name)
                continue
            if _crc(payload) != crc:
                raise SlotCorrupt("%s: payload CRC mismatch" % name)
            return bytes(payload)

    def epoch(self) -> int:
        return self._epoch()

    def reclaim(self, name: str) -> bool:
        """Free a slot: directory mutation, so the fabric lease is required."""
        with self._local:
            with self._fabric_lease():
                slot = self._find_slot(name)
                if slot is None:
                    return False
                # Torn-entry safety (w71 nit): no odd/even seqlock is
                # needed here. (a) The fabric lease we hold is exclusive —
                # no publisher can be mid-entry-write anywhere. (b) The
                # state field is written LAST and only ever goes READY ->
                # FREE, so a concurrent reader either sees the old READY
                # entry (payload CRC still valid, serves the old value) or
                # the post-write FREE (skip: KeyError) — no intermediate
                # servable state, and the epoch stays even so readers do
                # not spin.
                self._write_entry(slot, 0, 0, 0, 0, 0, 0, STATE_FREE)
                self._flush_range(DIR_OFFSET + slot * _DIR_ENTRY_SIZE,
                                  _DIR_ENTRY_SIZE)
                self._journal.append("reclaim:%s" % name)
                return True

    def _reclaim_orphans_locked(self) -> int:
        """Free every WRITING slot (first-publish reservations orphaned by a
        crashed publisher). Call under the fabric lease: holding it proves
        no other publisher is alive, so any WRITING slot is an orphan — the
        OS dropped its flock when the reserving publisher died. Returns the
        number of slots reclaimed."""
        freed = 0
        for slot in range(self.n_slots):
            # Torn-entry safety (w71 nit): same argument as reclaim() —
            # under the lease no publisher can race us, and the WRITING
            # entries we zero were never servable (readers skip WRITING),
            # so the state-LAST write cannot expose an intermediate
            # servable state; the epoch stays even throughout.
            if self._read_entry(slot)[6] == STATE_WRITING:
                self._write_entry(slot, 0, 0, 0, 0, 0, 0, STATE_FREE)
                self._flush_range(DIR_OFFSET + slot * _DIR_ENTRY_SIZE,
                                  _DIR_ENTRY_SIZE)
                self._journal.append("orphan-reclaim:%d" % slot)
                freed += 1
        return freed

    def close(self) -> None:
        self._map.close()


def kw_READY() -> int:
    return STATE_READY
