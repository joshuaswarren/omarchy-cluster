"""Log-structured KV pool and layer-pipelined prefetch buffers (arXiv:2612.22688).

Host-side bookkeeping for Coda's hierarchical KV cache: which GPU KV page lives
in which segment, and which segments hold prefetched layers. No device memory
is touched here; the planner decides, the engine moves the bytes.

Pool (paper section "Log-Structured KV Cache"):
- Sparse attention picks KV in small pages (16 KiB), while host-to-GPU DMA wants
  large contiguous copies. The pool groups pages into segments of
  `segment_tokens` tokens (256 by default, the host prefix-cache chunk size), so
  many page-sized copies coalesce into one segment-sized copy.
- Segments sit in one of: a free list, a full set, partial buckets keyed by free
  page count, or are reserved by a caller (prefetch buffers) or being recycled.
- Page allocation fills the most utilized partial segment first, so segments
  stay either dense or empty. A page table is kept per (request, layer).
- Segment allocation pops the free list. The paper triggers background
  compaction below 2% free segments (to 3%), and a stop-the-world compaction to
  1% when the free list is empty while page utilization is under 95%.
- Recycling migrates the valid pages of chosen segments into other segments,
  then frees the emptied ones. A page locked by a running attention op defers
  the page-table update and the free until the lock is released.

Prefetch (section "Layer-Pipelined KV Prefetching"): two buffers, each sized to
the largest single-layer fetch. Layer i+1 is fetched into one buffer while layer
i computes from the other; after layer i, the pages sparse attention keeps are
migrated into regular segments and the buffer is free for layer i+2. Memory is
2 x one layer, not all layers.

Not modelled: prefix-cache reference counts and hashes, the host KV pool, the
bandwidth-aware request scheduler, and the migration GPU kernel itself.
"""
import math
from collections import Counter, namedtuple

PAGE_BYTES = 16 * 1024
SEGMENT_TOKENS = 256

BG_TRIGGER = 0.02
BG_TARGET = 0.03
STW_TARGET = 0.01
UTIL_LIMIT = 0.95

_FREE, _PARTIAL, _FULL, _RESERVED, _RECYCLING = range(5)

RecycleResult = namedtuple("RecycleResult", "moves retained done")


class OutOfKVPages(RuntimeError):
    """The pool cannot supply the pages or segments asked for."""


class BufferBusy(RuntimeError):
    """A prefetch buffer still holds a layer that has not been migrated."""


class Geometry:
    """Page and segment sizes for one model.

    kv_bytes_per_token is the per-layer K+V footprint of one token. A segment
    holds `segment_tokens` tokens of one layer, so its size must be a whole
    number of pages."""

    def __init__(self, kv_bytes_per_token, page_bytes=PAGE_BYTES,
                 segment_tokens=SEGMENT_TOKENS):
        if kv_bytes_per_token <= 0 or page_bytes <= 0 or segment_tokens <= 0:
            raise ValueError("sizes must be positive")
        segment_bytes = kv_bytes_per_token * segment_tokens
        if segment_bytes % page_bytes:
            raise ValueError(
                f"segment of {segment_tokens} tokens x {kv_bytes_per_token} B "
                f"is not a whole number of {page_bytes} B pages")
        self.kv_bytes_per_token = kv_bytes_per_token
        self.page_bytes = page_bytes
        self.segment_tokens = segment_tokens
        self.segment_bytes = segment_bytes
        self.pages_per_segment = segment_bytes // page_bytes

    def segments_for_tokens(self, tokens):
        return -(-tokens // self.segment_tokens)


class LogKVPool:
    def __init__(self, num_segments, pages_per_segment, *, bg_trigger=BG_TRIGGER,
                 bg_target=BG_TARGET, stw_target=STW_TARGET, util_limit=UTIL_LIMIT):
        if num_segments <= 0 or pages_per_segment <= 0:
            raise ValueError("pool needs at least one segment and one page")
        if not 0 < stw_target <= bg_target <= 1 or not 0 < util_limit <= 1:
            raise ValueError("thresholds out of range")
        self.n = num_segments
        self.pps = pages_per_segment
        self.bg_trigger, self.bg_target = bg_trigger, bg_target
        self.stw_target, self.util_limit = stw_target, util_limit
        self._state = [_FREE] * num_segments
        self._slots = [[None] * pages_per_segment for _ in range(num_segments)]
        self._nfree = [pages_per_segment] * num_segments
        self._free = dict.fromkeys(range(num_segments))
        self._full = {}
        self._partial = [{} for _ in range(pages_per_segment)]  # index = free pages
        self._tables = {}
        self._locks = {}
        self._pending = []
        self._used = 0
        self._reserved = 0

    # -- observers ---------------------------------------------------------
    @property
    def used_pages(self):
        return self._used

    @property
    def free_segment_count(self):
        return len(self._free)

    @property
    def reserved_segment_count(self):
        return self._reserved

    def utilization(self):
        """Allocated share of the pages not reserved by a caller."""
        usable = (self.n - self._reserved) * self.pps
        return self._used / usable if usable else 1.0

    def needs_background_compaction(self):
        return len(self._free) < self.bg_trigger * self.n

    def table(self, key):
        return tuple(self._tables.get(key, ()))

    def segment_of(self, page):
        return page // self.pps

    # -- page allocation ---------------------------------------------------
    def alloc_pages(self, key, count):
        """Append `count` pages to the (request, layer) table `key`. All or nothing."""
        if count < 0:
            raise ValueError("negative page count")
        table = self._tables.setdefault(key, [])
        start = len(table)
        try:
            for _ in range(count):
                # In the table at once: a compaction inside this call may move it.
                table.append(self._grab_page(key, compact=True))
        except OutOfKVPages:
            self._drop_pages(table[start:])
            del table[start:]
            if not table:
                del self._tables[key]
            raise
        if not table:
            del self._tables[key]
        return list(table[start:])

    def free_pages(self, key, pages=None):
        """Free `pages` (default: all) of `key`'s table. A page that attention
        has locked or that is mid-recycle cannot be freed."""
        table = self._tables.get(key, [])
        victims = list(table) if pages is None else list(dict.fromkeys(pages))
        have = set(table)
        for p in victims:
            if p not in have:
                raise ValueError(f"page {p} not in table {key!r}")
            if self._locks.get(p) or self._moving(p):
                raise ValueError(f"page {p} in use")
        gone = set(victims)
        self._tables[key] = [p for p in table if p not in gone]
        if not self._tables[key]:
            del self._tables[key]
        self._drop_pages(victims)

    def _moving(self, page):
        """True while a deferred recycle holds `page` as source or destination."""
        return any(page in rec["moves"] or page in rec["dests"] for rec in self._pending)

    def _grab_page(self, key, compact):
        seg = self._most_utilized_partial()
        if seg is None:
            seg = self._take_segment(compact)
        slot = self._slots[seg].index(None)
        self._slots[seg][slot] = key
        self._nfree[seg] -= 1
        self._used += 1
        self._relist(seg)
        return seg * self.pps + slot

    def _drop_pages(self, pages):
        for p in pages:
            seg, slot = divmod(p, self.pps)
            self._slots[seg][slot] = None
            self._nfree[seg] += 1
            self._used -= 1
            self._relist(seg)

    def _most_utilized_partial(self):
        for free in range(1, self.pps):
            bucket = self._partial[free]
            if bucket:
                return next(iter(bucket))
        return None

    def _least_utilized_partials(self):
        order = []
        for free in range(self.pps - 1, 0, -1):
            order.extend(self._partial[free])
        return order

    def _relist(self, seg):
        """Put `seg` in the list its state and free count call for."""
        self._free.pop(seg, None)
        self._full.pop(seg, None)
        for bucket in self._partial:
            bucket.pop(seg, None)
        if self._state[seg] in (_RESERVED, _RECYCLING):
            return
        free = self._nfree[seg]
        if free == self.pps:
            self._state[seg] = _FREE
            self._free[seg] = None
        elif free == 0:
            self._state[seg] = _FULL
            self._full[seg] = None
        else:
            self._state[seg] = _PARTIAL
            self._partial[free][seg] = None

    # -- segment allocation ------------------------------------------------
    def _take_segment(self, compact):
        """Pop a free segment, compacting first when the free list is empty and
        page utilization leaves room to reclaim."""
        if not self._free and compact and self.utilization() < self.util_limit:
            self.compact(self.stw_target)
        if not self._free:
            raise OutOfKVPages("no free segment")
        seg = next(iter(self._free))
        del self._free[seg]
        return seg

    def alloc_segments(self, count):
        """Reserve `count` whole segments for the caller (prefetch buffers)."""
        if count < 0:
            raise ValueError("negative segment count")
        got = []
        try:
            for _ in range(count):
                seg = self._take_segment(compact=True)
                self._state[seg] = _RESERVED
                self._reserved += 1
                got.append(seg)
        except OutOfKVPages:
            self.free_segments(got)
            raise
        return got

    def free_segments(self, segments):
        for seg in segments:
            if self._state[seg] != _RESERVED:
                raise ValueError(f"segment {seg} is not reserved")
            self._state[seg] = _FREE
            self._reserved -= 1
            self._relist(seg)

    # -- recycling and compaction ------------------------------------------
    def lock_pages(self, pages):
        """Mark pages as read by a running attention op."""
        for p in pages:
            self._locks[p] = self._locks.get(p, 0) + 1

    def unlock_pages(self, pages):
        """Release attention locks. Returns the recycles this let finish."""
        pages = list(pages)
        for p, times in Counter(pages).items():
            if self._locks.get(p, 0) < times:
                raise ValueError(f"page {p} is not locked")
        for p in pages:
            if self._locks[p] == 1:
                del self._locks[p]
            else:
                self._locks[p] -= 1
        done = [r for r in self._pending if not any(m in self._locks for m in r["moves"])]
        for rec in done:
            self._pending.remove(rec)
        return [self._finish(rec) for rec in done]

    def recycle_segments(self, srcs, retain=False):
        """Migrate the valid pages of `srcs` into other segments and free them.

        With retain=True the emptied segments are handed back in `.retained`
        (reserved for the caller) instead of joining the free list. `.done` is
        False while a locked page defers the finish; `.retained` is then empty,
        and the table update, the free and the retained segments come from the
        result unlock_pages returns."""
        srcs = list(dict.fromkeys(srcs))
        for seg in srcs:
            if self._state[seg] not in (_PARTIAL, _FULL):
                raise ValueError(f"segment {seg} cannot be recycled")
        for seg in srcs:
            base = seg * self.pps
            if any(self._moving(base + i) for i in range(self.pps)):
                raise ValueError(f"segment {seg} has a recycle in flight")
        saved = [(seg, self._state[seg]) for seg in srcs]
        for seg in srcs:
            self._state[seg] = _RECYCLING
            self._relist(seg)
        moves, dests = {}, []
        try:
            for seg in srcs:
                for slot, key in enumerate(self._slots[seg]):
                    if key is not None:
                        dest = self._grab_page(key, compact=False)
                        dests.append(dest)
                        moves[seg * self.pps + slot] = dest
        except OutOfKVPages:
            self._drop_pages(dests)
            for seg, state in saved:
                self._state[seg] = state
                self._relist(seg)
            raise
        rec = {"moves": moves, "dests": frozenset(dests), "srcs": srcs, "retain": retain}
        if any(old in self._locks for old in moves):
            self._pending.append(rec)
            return RecycleResult(moves, (), False)
        return self._finish(rec)

    def _finish(self, rec):
        by_key = {}
        for old, new in rec["moves"].items():
            seg, slot = divmod(old, self.pps)
            by_key.setdefault(self._slots[seg][slot], {})[old] = new
        for key, remap in by_key.items():
            self._tables[key] = [remap.get(p, p) for p in self._tables[key]]
        self._drop_pages(rec["moves"])
        for seg in rec["srcs"]:
            if rec["retain"]:
                self._state[seg] = _RESERVED
                self._reserved += 1
            else:
                self._state[seg] = _FREE
            self._relist(seg)
        return RecycleResult(rec["moves"], rec["srcs"] if rec["retain"] else (), True)

    def compact(self, target_fraction):
        """Recycle the least utilized partial segments until the free list holds
        `target_fraction` of all segments. Returns how many segments it freed."""
        need = math.ceil(target_fraction * self.n)
        freed = 0
        for seg in self._least_utilized_partials():
            if len(self._free) >= need:
                break
            if self._state[seg] != _PARTIAL:
                continue
            try:
                if self.recycle_segments([seg]).done:
                    freed += 1
            except OutOfKVPages:
                break
            except ValueError:
                continue
        return freed

    def background_compaction(self):
        return self.compact(self.bg_target) if self.needs_background_compaction() else 0

    # -- invariants --------------------------------------------------------
    def check(self):
        """Raise AssertionError if the books disagree. For tests and debug runs."""
        seen = set()
        for seg in range(self.n):
            owners = [k for k in self._slots[seg] if k is not None]
            assert len(owners) == self.pps - self._nfree[seg], seg
            st = self._state[seg]
            if st == _FREE:
                assert not owners and seg in self._free
            elif st == _FULL:
                assert not self._nfree[seg] and seg in self._full
            elif st == _PARTIAL:
                assert seg in self._partial[self._nfree[seg]]
            elif st == _RESERVED:
                assert not owners
            listed = (seg in self._free) + (seg in self._full) + sum(
                seg in b for b in self._partial)
            assert listed == (st in (_FREE, _FULL, _PARTIAL)), seg
        # a deferred recycle holds its destination pages next to the old ones
        assert self._used == sum(len(t) for t in self._tables.values()) + sum(
            len(r["moves"]) for r in self._pending)
        for key, table in self._tables.items():
            for p in table:
                assert p not in seen
                seen.add(p)
                seg, slot = divmod(p, self.pps)
                assert self._slots[seg][slot] == key
        assert self._reserved == sum(s == _RESERVED for s in self._state)


class PrefetchBuffers:
    """Two layer buffers carved out of the pool as whole segments."""

    def __init__(self, pool):
        self._pool = pool
        self._segs = [[], []]
        self._layer = [None, None]
        self._next = 0

    @property
    def capacity_segments(self):
        """Segments one buffer holds: the largest single-layer fetch it can take."""
        return len(self._segs[0])

    @property
    def reserved_segments(self):
        return len(self._segs[0]) + len(self._segs[1])

    def resize(self, per_buffer_segments):
        """Make each buffer `per_buffer_segments` long, taking from or returning
        to the pool. Both buffers idle; all or nothing."""
        if any(layer is not None for layer in self._layer):
            raise BufferBusy("resize with a layer in flight")
        old = len(self._segs[0])
        if per_buffer_segments >= old:
            more = self._pool.alloc_segments(2 * (per_buffer_segments - old))
            half = len(more) // 2
            self._segs[0].extend(more[:half])
            self._segs[1].extend(more[half:])
        else:
            for buf in self._segs:
                self._pool.free_segments(buf[per_buffer_segments:])
                del buf[per_buffer_segments:]

    def begin_fetch(self, layer, segments):
        """Claim the next buffer for layer's fetch. Returns the buffer index and
        the segments the DMA lands in."""
        if segments <= 0:
            raise ValueError("a fetch needs at least one segment")
        b = self._next
        if self._layer[b] is not None:
            raise BufferBusy(f"buffer {b} still holds layer {self._layer[b]}")
        if segments > len(self._segs[b]):
            raise OutOfKVPages(f"layer needs {segments} segments, buffer holds {len(self._segs[b])}")
        self._layer[b] = layer
        self._next ^= 1
        return b, self._segs[b][:segments]

    def finish_layer(self, layer, keep_key, keep_pages):
        """After layer's compute: migrate the pages sparse attention keeps into
        regular segments and free the buffer for the layer two ahead."""
        if layer not in self._layer:
            raise ValueError(f"layer {layer} is not in a buffer")
        kept = self._pool.alloc_pages(keep_key, keep_pages) if keep_pages else []
        self._layer[self._layer.index(layer)] = None
        return kept

    def release(self):
        """Return both buffers to the pool. Refused while a fetch is in flight."""
        if any(layer is not None for layer in self._layer):
            raise BufferBusy("release with a layer in flight")
        for buf in self._segs:
            self._pool.free_segments(buf)
            del buf[:]
        self._next = 0


def prefetch_buffer_segments(per_layer_segments, buffers=2):
    """Segments held for layer-pipelined prefetch versus prefetching every layer
    up front: (pipelined, all_layers)."""
    return buffers * max(per_layer_segments), sum(per_layer_segments)


def pipeline_makespan(fetch_s, compute_s, migrate_s=None, buffers=2):
    """Wall time of one verify step with `buffers` prefetch buffers.

    One DMA link fetches layers in order. Layer i computes after its fetch and
    the previous layer's migration, then migrates its kept pages on the compute
    stream (migration is not pipelined, as in the paper). A buffer is free for
    the next fetch only after its layer has migrated.

    Returns (makespan, serial) where serial = no overlap at all."""
    n = len(fetch_s)
    if len(compute_s) != n or (migrate_s is not None and len(migrate_s) != n):
        raise ValueError("per-layer lists differ in length")
    migrate_s = migrate_s or [0.0] * n
    for i, times in enumerate(zip(fetch_s, compute_s, migrate_s)):
        for name, t in zip(("fetch", "compute", "migrate"), times):
            if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
                raise ValueError(
                    "layer %d %s time %r is not a finite, non-negative seconds" % (i, name, t))
    if buffers < 1:
        raise ValueError("need at least one prefetch buffer, got %r" % (buffers,))
    fetch_done, migrate_done = [0.0] * n, [0.0] * n
    link, stream = 0.0, 0.0
    started = 0

    def start_fetches(upto):
        nonlocal link, started
        while started < n and started < upto:
            i = started
            gate = migrate_done[i - buffers] if i >= buffers else 0.0
            link = max(link, gate) + fetch_s[i]
            fetch_done[i] = link
            started += 1

    start_fetches(buffers)
    for i in range(n):
        stream = max(stream, fetch_done[i]) + compute_s[i]
        stream += migrate_s[i]
        migrate_done[i] = stream
        start_fetches(i + 1 + buffers)
    return stream, sum(fetch_s) + sum(compute_s) + sum(migrate_s)
