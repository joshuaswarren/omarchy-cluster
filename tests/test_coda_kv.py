"""Coda log-structured KV pool and layer-pipelined prefetch buffers
(arXiv:2612.22688): page/segment geometry, allocation policy, recycling with
attention locks, compaction thresholds, double-buffer memory bound, and a
seeded random workload that re-checks the pool's books after every step.
Hardware-free: the pool is host bookkeeping, no device memory."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster.coda_kv import (
    BufferBusy,
    Geometry,
    LogKVPool,
    OutOfKVPages,
    PrefetchBuffers,
    pipeline_makespan,
    prefetch_buffer_segments,
)

KIB = 1024
MIB = KIB * KIB


def pool(n=8, pps=4, **kw):
    return LogKVPool(n, pps, **kw)


def segs_of(p, key):
    return {p.segment_of(x) for x in p.table(key)}


# -- geometry ---------------------------------------------------------------

def test_geometry_defaults_are_16kib_pages_and_256_token_segments():
    g = Geometry(kv_bytes_per_token=4 * KIB)  # 256 tokens -> 1 MiB per layer
    assert g.page_bytes == 16 * KIB
    assert g.segment_tokens == 256
    assert g.segment_bytes == MIB
    assert g.pages_per_segment == 64


def test_geometry_paper_segment_range_256kib_to_1mib():
    assert Geometry(1 * KIB).segment_bytes == 256 * KIB
    assert Geometry(1 * KIB).pages_per_segment == 16
    assert Geometry(4 * KIB).pages_per_segment == 64


def test_geometry_rejects_segment_that_is_not_whole_pages():
    with pytest.raises(ValueError):
        Geometry(kv_bytes_per_token=100)  # 25600 B is not a multiple of 16384
    with pytest.raises(ValueError):
        Geometry(kv_bytes_per_token=0)


def test_segments_for_tokens_rounds_up():
    g = Geometry(4 * KIB)
    assert [g.segments_for_tokens(t) for t in (0, 1, 256, 257, 512)] == [0, 1, 1, 2, 2]


# -- page allocation --------------------------------------------------------

def test_pages_fill_the_most_utilized_segment_first():
    p = pool()
    a = p.alloc_pages("a", 2)          # segment 0 now has 2 free
    b = p.alloc_pages("b", 1)          # goes to segment 0, not a fresh segment
    assert {p.segment_of(x) for x in a + b} == {0}
    c = p.alloc_pages("c", 2)          # segment 0 has one slot left, then segment 1
    assert [p.segment_of(x) for x in c] == [0, 1]
    p.free_pages("a", a[:1])
    d = p.alloc_pages("d", 1)          # segment 0 has a free slot again
    assert p.segment_of(d[0]) == 0
    p.check()


def test_alloc_pages_is_all_or_nothing():
    p = pool(n=2, pps=2, util_limit=1.0)
    p.alloc_pages("a", 3)
    before = (p.used_pages, p.free_segment_count)
    with pytest.raises(OutOfKVPages):
        p.alloc_pages("b", 2)
    assert (p.used_pages, p.free_segment_count) == before
    assert p.table("b") == ()
    p.check()


def test_free_pages_returns_segments_to_the_free_list():
    p = pool()
    p.alloc_pages("a", 4)
    assert p.free_segment_count == 7
    p.free_pages("a")
    assert p.free_segment_count == 8 and p.used_pages == 0
    assert p.table("a") == ()
    p.check()


def test_free_pages_rejects_foreign_and_locked_pages():
    p = pool()
    a = p.alloc_pages("a", 2)
    p.alloc_pages("b", 1)
    with pytest.raises(ValueError):
        p.free_pages("b", a[:1])
    p.lock_pages(a[:1])
    with pytest.raises(ValueError):
        p.free_pages("a", a[:1])
    p.unlock_pages(a[:1])
    p.free_pages("a", a[:1])
    p.check()


def test_free_pages_with_a_duplicate_id_frees_it_once():
    p = pool()
    a = p.alloc_pages("a", 3)
    p.free_pages("a", [a[0], a[0]])
    assert p.used_pages == 2
    assert p.table("a") == tuple(a[1:])
    p.check()
    p.free_pages("a", [a[1], a[2], a[1]])
    assert p.used_pages == 0 and p.free_segment_count == p.n
    p.check()


def test_tables_are_per_request_and_layer():
    p = pool()
    p.alloc_pages(("r1", 0), 2)
    p.alloc_pages(("r1", 1), 2)
    p.alloc_pages(("r2", 0), 1)
    assert len(p.table(("r1", 0))) == 2
    assert not set(p.table(("r1", 0))) & set(p.table(("r1", 1)))
    p.check()


# -- segment allocation and compaction --------------------------------------

def test_segments_reserve_and_return():
    p = pool()
    segs = p.alloc_segments(3)
    assert p.reserved_segment_count == 3 and p.free_segment_count == 5
    p.alloc_pages("a", 4)
    assert not segs_of(p, "a") & set(segs)
    p.free_segments(segs)
    assert p.reserved_segment_count == 0 and p.free_segment_count == 7
    with pytest.raises(ValueError):
        p.free_segments(segs[:1])
    p.check()


def test_alloc_segments_all_or_nothing():
    p = pool(n=4, pps=2)
    p.alloc_segments(1)
    with pytest.raises(OutOfKVPages):
        p.alloc_segments(4)
    assert p.reserved_segment_count == 1 and p.free_segment_count == 3
    p.check()


def _fragment(p):
    """Fill the pool with one-page owners, then free every odd one."""
    for i in range(p.n * p.pps):
        p.alloc_pages(("r", i), 1)
    for i in range(1, p.n * p.pps, 2):
        p.free_pages(("r", i))


def test_stop_the_world_compaction_when_free_list_is_empty():
    p = pool(n=10, pps=4)
    _fragment(p)                       # every segment half full, none free
    assert p.free_segment_count == 0 and p.utilization() == 0.5
    assert len(p.alloc_segments(1)) == 1   # compacts to find one
    owned = sum(len(p.table(("r", i))) for i in range(40))
    assert owned == 20                 # every surviving page is still reachable
    p.check()


def _four_holes(n=10, pps=4, **kw):
    """90% used, no free segment, but 4 free slots spread over 4 segments."""
    p = pool(n=n, pps=pps, **kw)
    for i in range(n * pps):
        p.alloc_pages(("r", i), 1)
    for i in range(0, 4 * pps, pps):
        p.free_pages(("r", i))
    return p


def test_compaction_runs_below_the_utilization_limit():
    p = _four_holes()                  # 36/40 = 90%, limit 95%
    assert p.free_segment_count == 0
    assert len(p.alloc_segments(1)) == 1
    p.check()


def test_no_compaction_at_or_above_the_utilization_limit():
    p = _four_holes(util_limit=0.85)   # 90% is above the 85% limit
    with pytest.raises(OutOfKVPages):
        p.alloc_segments(1)
    p.check()


def test_background_compaction_trigger_is_two_percent_free():
    p = pool(n=100, pps=2)
    assert not p.needs_background_compaction()
    p.alloc_segments(98)               # 2 free segments = exactly 2%
    assert not p.needs_background_compaction()
    p.alloc_segments(1)                # 1 free = below 2%
    assert p.needs_background_compaction()


def test_background_compaction_reclaims_to_three_percent():
    p = pool(n=100, pps=4)
    for i in range(98 * 4):
        p.alloc_pages(("r", i), 1)
    for i in range(98 * 4):
        if i % 4:
            p.free_pages(("r", i))     # one page left in each of 98 segments
    assert p.free_segment_count == 2
    p.alloc_segments(1)
    assert p.needs_background_compaction()
    freed = p.background_compaction()
    assert freed == 2 and p.free_segment_count == 3
    assert not p.needs_background_compaction()
    assert p.background_compaction() == 0
    p.check()


# -- recycling --------------------------------------------------------------

def test_recycle_moves_pages_and_updates_the_page_table():
    p = pool()
    a = p.alloc_pages("a", 4)          # segment 0 full
    b = p.alloc_pages("b", 2)          # segment 1 half
    r = p.recycle_segments([1])
    assert r.done and set(r.moves) == set(b)
    assert segs_of(p, "b") == {2}      # segment 0 is full, so a fresh one
    assert p.table("a") == tuple(a)
    assert p.used_pages == 6
    assert p.free_segment_count == 6   # segment 1 came back
    p.check()


def test_recycle_fills_an_existing_partial_segment_before_a_free_one():
    p = pool()
    p.alloc_pages("a", 4)              # segment 0
    c = p.alloc_pages("c", 4)          # segment 1
    x = p.alloc_pages("x", 4)          # segment 2
    p.free_pages("c", c[:2])           # segment 1: two pages, two free slots
    p.free_pages("x", x[:3])           # segment 2: one page
    assert p.recycle_segments([2]).done
    assert segs_of(p, "x") == {1}      # into the partial segment, not a free one
    p.check()


def test_recycle_fails_cleanly_when_there_is_no_room():
    p = pool(n=2, pps=2)
    p.alloc_pages("a", 2)              # segment 0 full
    p.alloc_pages("b", 1)              # segment 1 half
    before = (p.table("a"), p.table("b"), p.used_pages)
    with pytest.raises(OutOfKVPages):
        p.recycle_segments([0])        # two pages to move, one free slot
    assert (p.table("a"), p.table("b"), p.used_pages) == before
    p.check()


def test_recycle_rejects_free_and_reserved_segments():
    p = pool()
    seg = p.alloc_segments(1)[0]
    with pytest.raises(ValueError):
        p.recycle_segments([seg])
    with pytest.raises(ValueError):
        p.recycle_segments([5])        # a free segment


def test_recycle_with_retain_keeps_the_emptied_segment_for_the_caller():
    p = pool()
    p.alloc_pages("a", 4)
    b = p.alloc_pages("b", 2)
    src = p.segment_of(b[0])
    r = p.recycle_segments([src], retain=True)
    assert list(r.retained) == [src]
    assert p.reserved_segment_count == 1
    p.free_segments(r.retained)
    assert p.reserved_segment_count == 0
    p.check()


def test_locked_page_defers_the_table_update_and_the_free():
    p = pool()
    p.alloc_pages("a", 4)
    b = p.alloc_pages("b", 2)
    p.lock_pages([b[0]])               # attention is reading it
    r = p.recycle_segments([1])
    assert not r.done
    assert p.table("b") == tuple(b)    # still the old addresses
    assert p.free_segment_count == 5   # segment 1 not freed yet
    p.check()
    finished = p.unlock_pages([b[0]])
    assert len(finished) == 1 and finished[0].done
    assert p.table("b") != tuple(b)
    assert p.free_segment_count == 6
    p.check()


def test_locks_are_counted_and_unlock_without_lock_is_an_error():
    p = pool()
    a = p.alloc_pages("a", 2)
    p.alloc_pages("b", 1)
    p.lock_pages(a[:1])
    p.lock_pages(a[:1])
    assert not p.recycle_segments([0]).done
    assert p.unlock_pages(a[:1]) == []  # one reader left
    assert len(p.unlock_pages(a[:1])) == 1
    with pytest.raises(ValueError):
        p.unlock_pages(a[:1])
    p.check()


def test_unlock_is_all_or_nothing():
    p = pool()
    a = p.alloc_pages("a", 2)
    p.lock_pages(a[:1])
    with pytest.raises(ValueError):
        p.unlock_pages([a[0], a[1]])   # a[1] was never locked
    p.unlock_pages(a[:1])              # a[0] is still locked exactly once
    with pytest.raises(ValueError):
        p.unlock_pages([a[0], a[0]])
    p.lock_pages(a[:1])
    p.lock_pages(a[:1])
    p.unlock_pages([a[0], a[0]])       # two locks, two unlocks in one call
    p.check()


def test_deferred_retain_reports_the_segments_only_when_they_are_emptied():
    p = pool()
    p.alloc_pages("a", 4)
    b = p.alloc_pages("b", 2)
    p.lock_pages([b[0]])
    r = p.recycle_segments([1], retain=True)
    assert not r.done and r.retained == ()
    assert p.reserved_segment_count == 0
    (fin,) = p.unlock_pages([b[0]])
    assert list(fin.retained) == [1] and p.reserved_segment_count == 1
    p.check()


def test_moving_pages_cannot_be_freed_until_the_recycle_finishes():
    p = pool()
    p.alloc_pages("a", 4)
    b = p.alloc_pages("b", 2)
    p.lock_pages([b[0]])
    p.recycle_segments([1])
    with pytest.raises(ValueError):
        p.free_pages("b", [b[1]])
    p.unlock_pages([b[0]])
    p.free_pages("b")
    p.check()


def test_destination_of_a_deferred_recycle_is_not_itself_recyclable():
    p = pool(n=6)
    p.alloc_pages("a", 4)
    b = p.alloc_pages("b", 2)
    p.lock_pages([b[0]])
    assert not p.recycle_segments([1]).done
    assert segs_of(p, "b") == {1}
    with pytest.raises(ValueError):
        p.recycle_segments([2])        # holds the in-flight copies of b's pages
    with pytest.raises(ValueError):
        p.recycle_segments([1])        # source of the pending move
    p.unlock_pages([b[0]])
    assert p.recycle_segments([2]).done
    assert len(p.table("b")) == 2
    p.check()


# -- prefetch buffers: double buffer and memory bound ------------------------

def test_prefetch_buffers_hold_two_layers_not_all():
    p = pool(n=64, pps=4)
    bufs = PrefetchBuffers(p)
    bufs.resize(5)
    assert bufs.capacity_segments == 5 and bufs.reserved_segments == 10
    assert p.reserved_segment_count == 10
    b0, segs0 = bufs.begin_fetch(0, 5)
    b1, segs1 = bufs.begin_fetch(1, 3)
    assert (b0, b1) == (0, 1) and not set(segs0) & set(segs1)
    with pytest.raises(BufferBusy):
        bufs.begin_fetch(2, 1)          # layer 0 has not migrated yet
    bufs.finish_layer(0, ("r", 0), 2)
    b2, _ = bufs.begin_fetch(2, 4)
    assert b2 == 0                      # layer 2 reuses layer 0's buffer
    assert len(p.table(("r", 0))) == 2  # kept pages live in regular segments
    p.check()


def test_fetch_needs_a_positive_segment_count():
    p = pool(n=32)
    bufs = PrefetchBuffers(p)
    bufs.resize(2)
    for n in (0, -1):
        with pytest.raises(ValueError):
            bufs.begin_fetch(0, n)
    assert bufs.begin_fetch(0, 1)[0] == 0   # the refused calls claimed nothing


def test_release_is_refused_while_a_fetch_is_in_flight():
    p = pool(n=32)
    bufs = PrefetchBuffers(p)
    bufs.resize(2)
    bufs.begin_fetch(0, 2)
    with pytest.raises(BufferBusy):
        bufs.release()
    assert p.reserved_segment_count == 4
    bufs.finish_layer(0, "k", 0)
    bufs.release()
    assert p.reserved_segment_count == 0
    p.check()


def test_finish_layer_returns_the_kept_page_ids():
    p = pool(n=32)
    bufs = PrefetchBuffers(p)
    bufs.resize(2)
    bufs.begin_fetch(0, 2)
    kept = bufs.finish_layer(0, ("r", 0), 3)
    assert kept == list(p.table(("r", 0))) and len(kept) == 3
    bufs.begin_fetch(1, 1)
    assert bufs.finish_layer(1, ("r", 1), 0) == []


def test_fetch_larger_than_a_buffer_is_refused():
    p = pool(n=32)
    bufs = PrefetchBuffers(p)
    bufs.resize(2)
    with pytest.raises(OutOfKVPages):
        bufs.begin_fetch(0, 3)


def test_resize_grows_and_shrinks_the_reservation_and_refuses_while_busy():
    p = pool(n=32)
    bufs = PrefetchBuffers(p)
    bufs.resize(4)
    bufs.resize(2)
    assert p.reserved_segment_count == 4 and bufs.capacity_segments == 2
    bufs.begin_fetch(0, 1)
    with pytest.raises(BufferBusy):
        bufs.resize(6)
    bufs.finish_layer(0, "k", 0)
    bufs.resize(6)
    assert p.reserved_segment_count == 12
    bufs.release()
    assert p.reserved_segment_count == 0
    p.check()


def test_resize_is_all_or_nothing_when_the_pool_is_short():
    p = pool(n=8)
    bufs = PrefetchBuffers(p)
    bufs.resize(3)                      # 6 of 8 segments
    with pytest.raises(OutOfKVPages):
        bufs.resize(5)                  # needs 4 more, 2 free
    assert bufs.capacity_segments == 3 and p.reserved_segment_count == 6
    p.check()


def test_double_buffer_bound_for_the_papers_128k_request():
    # 128K tokens, 20% evicted per layer: 410 segments of 1 MiB per layer.
    g = Geometry(4 * KIB)
    pipelined, upfront = prefetch_buffer_segments([410] * 16)
    assert pipelined * g.segment_bytes == 820 * MIB
    assert upfront * g.segment_bytes == 6560 * MIB   # the ~6.4 GiB the paper cites
    assert upfront == 8 * pipelined


def test_pipelined_buffer_size_does_not_grow_with_layer_count():
    for layers in (8, 32, 128):
        assert prefetch_buffer_segments([100] * layers)[0] == 200
        assert prefetch_buffer_segments([100] * layers)[1] == 100 * layers


def test_a_full_verify_step_never_reserves_more_than_two_buffers():
    p = pool(n=256, pps=8)
    bufs = PrefetchBuffers(p)
    fetch = [9, 14, 6, 12, 14, 3, 8, 11]
    keep = [1, 0, 2, 0, 1, 0, 0, 3]
    bufs.resize(max(fetch))
    cap = 2 * max(fetch)
    bufs.begin_fetch(0, fetch[0])
    for i in range(len(fetch)):
        if i + 1 < len(fetch):
            bufs.begin_fetch(i + 1, fetch[i + 1])   # layer i+1 lands while i computes
        assert p.reserved_segment_count == cap
        bufs.finish_layer(i, ("r", i), keep[i])
        p.check()
    assert sum(len(p.table(("r", i))) for i in range(len(fetch))) == sum(keep)
    assert p.reserved_segment_count == cap


# -- pipeline timing ---------------------------------------------------------

def test_pipeline_hides_fetch_when_compute_dominates():
    n = 8
    span, serial = pipeline_makespan([1.0] * n, [3.0] * n)
    assert span == pytest.approx(1.0 + 3.0 * n)   # only the first fetch is exposed
    assert serial == pytest.approx(4.0 * n)


def test_pipeline_is_link_bound_when_fetch_dominates():
    n = 8
    span, _ = pipeline_makespan([4.0] * n, [1.0] * n)
    assert span == pytest.approx(4.0 * n + 1.0)   # the last compute trails the link


def test_migration_gates_the_third_fetch():
    # f0 0-1, f1 1-2, c0 1-2, m0 2-7, f2 7-8, c1 7-8, m1 8-13, c2 13-14, m2 14-19
    span, _ = pipeline_makespan([1.0] * 3, [1.0] * 3, [5.0] * 3)
    assert span == pytest.approx(19.0)


def test_one_buffer_is_serial_and_two_beat_it_without_beating_the_link():
    f, c = [2.0, 3.0, 1.0, 2.0], [1.0, 1.0, 4.0, 2.0]
    span1, serial = pipeline_makespan(f, c, buffers=1)
    assert span1 == pytest.approx(serial)
    span2, _ = pipeline_makespan(f, c, buffers=2)
    assert span2 == pytest.approx(12.0)
    assert sum(f) <= span2 < span1 and sum(c) <= span2


def test_pipeline_rejects_mismatched_lists():
    with pytest.raises(ValueError):
        pipeline_makespan([1.0], [1.0, 2.0])


def test_pipeline_rejects_non_finite_or_negative_layer_times():
    # a NaN fetch is swallowed by max(stream, fetch_done): the layer's fetch costs
    # nothing, the makespan comes out plausible while serial says NaN. A negative
    # fetch can even put the span above serial, which a pipeline cannot do.
    for f, c, m in (
        ([1.0, float("nan"), 1.0], [2.0] * 3, None),
        ([1.0, -5.0, 1.0], [2.0] * 3, None),
        ([1.0] * 3, [2.0, float("inf"), 2.0], None),
        ([1.0] * 3, [2.0] * 3, [0.0, float("nan"), 0.0]),
    ):
        with pytest.raises(ValueError):
            pipeline_makespan(f, c, m)


@pytest.mark.parametrize("buffers", [0, -2])
def test_pipeline_rejects_no_prefetch_buffer(buffers):
    # buffers=0 never starts a fetch: fetch_done stays 0 and the makespan
    # silently drops the whole link time.
    with pytest.raises(ValueError):
        pipeline_makespan([1.0], [1.0], buffers=buffers)


# -- random workload: the books always balance -------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_random_workload_keeps_every_invariant(seed):
    rng = random.Random(seed)
    p = LogKVPool(40, 4)
    locked = []
    for _ in range(800):
        op = rng.choice("aaffllurcs")
        try:
            if op == "a":
                p.alloc_pages(("r", rng.randrange(12)), rng.randint(1, 5))
            elif op == "f" and p._tables:
                key = rng.choice(sorted(p._tables))
                table = p.table(key)
                p.free_pages(key, rng.sample(table, rng.randint(1, len(table))))
            elif op == "l" and p._tables:
                key = rng.choice(sorted(p._tables))
                page = rng.choice(p.table(key))
                p.lock_pages([page])
                locked.append(page)
            elif op == "u" and locked:
                p.unlock_pages([locked.pop(rng.randrange(len(locked)))])
            elif op == "r":
                parts = p._least_utilized_partials()
                if parts:
                    p.recycle_segments([parts[0]])
            elif op == "c":
                p.compact(0.1)
            elif op == "s":
                p.free_segments(p.alloc_segments(rng.randint(1, 2)))
        except (OutOfKVPages, ValueError):
            pass
        p.check()
        assert p.used_pages <= (p.n - p.reserved_segment_count) * p.pps
    for page in locked:
        p.unlock_pages([page])
    p.check()
    for key in list(p._tables):
        p.free_pages(key)
    assert p.used_pages == 0 and p.free_segment_count == p.n
    p.check()


# -- O(1) index edge cases and large-segment parity --------------------------

def test_pps_one_has_no_partial_buckets_and_preserves_invariants():
    p = LogKVPool(6, 1)
    a = p.alloc_pages("a", 3)
    b = p.alloc_pages("b", 2)
    assert len(a) == 3 and len(b) == 2
    assert p._partial_mask == 0
    p.check()
    p.lock_pages([b[0]])
    r = p.recycle_segments([p.segment_of(b[0])], retain=True)
    assert not r.done
    p.check()
    with pytest.raises(ValueError):
        p.free_pages("b")
    fin = p.unlock_pages([b[0]])
    assert len(fin) == 1 and fin[0].done and len(fin[0].retained) == 1
    p.check()
    p.free_segments(fin[0].retained)
    p.free_pages("a")
    p.free_pages("b")
    assert p.used_pages == 0 and p.free_segment_count == 6
    p.check()


def test_alloc_zero_and_free_empty_and_missing_key_edge_cases():
    p = LogKVPool(4, 16)
    assert p.alloc_pages("ghost", 0) == []
    assert p.table("ghost") == ()
    assert "ghost" not in p._tables
    p.free_pages("ghost")
    p.free_pages("ghost", [])
    with pytest.raises(ValueError):
        p.free_pages("ghost", [0])
    pages = p.alloc_pages("k", 8)
    p.free_pages("k", [])
    assert p.table("k") == tuple(pages)
    # Explicitly freeing all pages removes the table entry cleanly.
    p.free_pages("k", list(reversed(pages)))
    assert "k" not in p._tables and p.used_pages == 0
    p.check()


def test_overlapping_deferred_recycles_keep_segment_moving_refcounts():
    # Two separate deferred recycles land their destinations into the same
    # partial segment; finishing one must keep that destination segment marked
    # in-flight until the second also completes.
    p = LogKVPool(8, 8)
    p.alloc_pages("full", 8)              # seg 0 full
    a = p.alloc_pages("a", 2)             # seg 1 (6 free)
    p.alloc_pages("pad", 6)               # seg 1 full
    b = p.alloc_pages("b", 2)             # seg 2 (6 free)
    p.alloc_pages("pad2", 6)              # seg 2 full
    p.free_pages("pad")                   # seg 1: 2 used, 6 free
    p.free_pages("pad2")                  # seg 2: 2 used, 6 free
    p.lock_pages([a[0]])
    p.lock_pages([b[0]])
    r1 = p.recycle_segments([1])          # moves a into seg 2 (now 4 used, 4 free)
    assert not r1.done
    # Seg 2 now holds destinations of r1, so recycling seg 2 must be refused.
    with pytest.raises(ValueError):
        p.recycle_segments([2])
    p.check()
    # Now free a third segment into a fourth, then unlock a[0]: seg 2 becomes recyclable again.
    fin = p.unlock_pages([a[0]])
    assert len(fin) == 1 and fin[0].done
    p.check()
    assert not p.recycle_segments([2]).done  # b[0] still locked
    p.check()
    fin2 = p.unlock_pages([b[0]])
    assert len(fin2) == 1 and fin2[0].done
    p.check()


@pytest.mark.parametrize("pps", [16, 64, 128])
def test_large_segment_workload_matches_bucket_scan_and_invariants(pps):
    rng = random.Random(18128 + pps)
    p = LogKVPool(32, pps)
    locked = []
    for step in range(300):
        op = rng.choice("aaafflurc")
        try:
            if op == "a":
                p.alloc_pages(("r", rng.randrange(16)), rng.randint(1, pps // 2))
            elif op == "f" and p._tables:
                key = rng.choice(sorted(p._tables))
                tbl = p.table(key)
                if rng.random() < 0.4:
                    p.free_pages(key)
                else:
                    p.free_pages(key, rng.sample(tbl, rng.randint(1, len(tbl))))
            elif op == "l" and p._tables:
                key = rng.choice(sorted(p._tables))
                page = rng.choice(p.table(key))
                p.lock_pages([page])
                locked.append(page)
            elif op == "u" and locked:
                p.unlock_pages([locked.pop(rng.randrange(len(locked)))])
            elif op == "r":
                parts = p._least_utilized_partials()
                if parts:
                    p.recycle_segments([parts[0]], retain=bool(step % 2))
            elif op == "c":
                p.compact(0.1)
        except (OutOfKVPages, ValueError):
            pass
        # Verify bitmask queries match direct linear scans of _partial.
        want_most = next((next(iter(p._partial[f])) for f in range(1, p.pps) if p._partial[f]), None)
        assert p._most_utilized_partial() == want_most
        want_least = [seg for f in range(p.pps - 1, 0, -1) for seg in p._partial[f]]
        assert p._least_utilized_partials() == want_least
        p.check()
    for page in locked:
        p.unlock_pages([page])
    p.check()
