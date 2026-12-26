"""Slot-migration planner unit tests: page math, the compression/prefetch
split, staged-wire geometry, and the planner's own contract — hardware-free
(numbers only; CI runs these on the CPU suite)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from omarchy_cluster.slot_migration import (
    best_cold_fraction,
    drain_window,
    plan_migration,
    plan_slots,
    slot_pages,
    split_pages,
)


def test_slot_pages_rounds_up_to_whole_pages():
    assert slot_pages(1, 128) == 1
    assert slot_pages(128, 128) == 1
    assert slot_pages(129, 128) == 2
    assert slot_pages(4096, 128) == 32
    with pytest.raises(ValueError):
        slot_pages(0, 128)
    with pytest.raises(ValueError):
        slot_pages(10, 0)


def test_split_pages_cold_tail_is_oldest_share():
    assert split_pages(32, 0.5) == (16, 16)
    assert split_pages(32, 0.0) == (0, 32)
    assert split_pages(32, 1.0) == (32, 0)
    assert split_pages(5, 0.5) == (2, 3)  # floor: the hot head keeps the odd page
    with pytest.raises(ValueError):
        split_pages(32, 1.5)
    with pytest.raises(ValueError):
        split_pages(32, -0.1)


def test_drain_window_grows_with_warm_ticks():
    assert drain_window(0.001, 16, 0) == 0
    assert drain_window(0.001, 16, 10) == 0.16
    with pytest.raises(ValueError):
        drain_window(0.0, 16, 10)  # a zero per-page time is no budget at all


def test_plan_migration_compression_shrinks_wire_bytes():
    p = plan_migration(4096, 128, 100.0, cold_fraction=0.5)
    # 32 pages: 16 cold at half rate + 16 hot at full rate, 8 B/token floor
    assert p["pages"] == 32 and p["cold_pages"] == 16 and p["hot_pages"] == 16
    assert p["wire_bytes"] == (16 * 0.5 + 16) * 128 * 8
    assert p["wire_bytes"] < 32 * 128 * 8  # strictly less than the raw slot


def test_plan_migration_prices_wire_bytes_at_bits_per_second():
    # 128 tokens x 8 B = 1024 B, which takes 1.024 ms at 8 Mb/s.
    # A single hot page additionally pays the 2 ms stage overhead.
    p = plan_migration(128, 128, 0.008, cold_fraction=0)
    assert p["wire_bytes"] == 1024
    assert p["stages"] == 1
    assert p["stall_s"] == pytest.approx(0.003024)
    assert p["uncompressed_stall_s"] == pytest.approx(0.003024)

    # With one cold and one hot page, one warm tick budgets one full page.
    # There are 0.768 ms of compression and 90% of the remaining 0.256 ms
    # can prefetch the half-size cold page.
    warm = plan_migration(256, 128, 0.008, warm_ticks=1)
    assert warm["wire_bytes"] == 1536
    assert warm["drain_s"] == pytest.approx(0.001024)
    assert warm["compress_s"] == pytest.approx(0.000768)
    assert warm["prefetch_s"] == pytest.approx(0.0002304)
    assert warm["stall_s"] == pytest.approx(0.0033056)


def test_plan_migration_prefetch_hides_cold_tail_under_drain():
    # a long drain window (many warm ticks) absorbs compression work and
    # prefetches the compressed cold tail: only the hot head stays critical
    long = plan_migration(4096, 128, 100.0, cold_fraction=0.5, warm_ticks=10_000)
    short = plan_migration(4096, 128, 100.0, cold_fraction=0.5, warm_ticks=0)
    assert long["prefetch_s"] > 0.0
    assert long["stall_s"] < short["stall_s"]
    # the hot head (16 pages) is always on the wire, so the floor holds
    assert long["stall_s"] >= 16 * 128 * 8 * 8 / (100.0 * 1e9)


def test_unhidden_compression_stays_on_the_critical_path():
    # review w9Z: a zero drain window must not make compression free — the
    # cold tail cannot ship faster than the sender produces compressed pages
    p = plan_migration(4096, 128, 100.0, cold_fraction=0.5, warm_ticks=0)
    assert p["hidden_s"] == 0.0
    assert p["stall_s"] >= p["compress_s"] - p["hidden_s"]
    long = plan_migration(4096, 128, 100.0, cold_fraction=0.5, warm_ticks=10_000)
    assert long["stall_s"] < p["stall_s"]


def test_plan_migration_speedup_over_uncompressed():
    p = plan_migration(4096, 128, 100.0, cold_fraction=0.5)
    assert p["uncompressed_stall_s"] > p["stall_s"]
    assert 1.0 < p["speedup"] < 4.0  # bounded by the two-tier scheme's ceiling


def test_plan_migration_staged_batches_match_hot_pages():
    p = plan_migration(4096, 128, 100.0, cold_fraction=0.5, batch=4)
    assert p["stages"] == 4  # 16 hot pages / batch 4
    with pytest.raises(ValueError):
        plan_migration(4096, 128, 100.0, batch=0)
    # a chunk bigger than the staging buffer must be refused, same as cp_kv
    with pytest.raises(ValueError):
        plan_migration(4096, 128, 100.0, batch=4, stage_len=64)


def test_plan_migration_refuses_bogus_links_and_tokens():
    with pytest.raises(ValueError):
        plan_migration(4096, 128, 0.0)
    with pytest.raises(ValueError):
        plan_migration(4096, 128, -5.0)
    with pytest.raises(ValueError):
        plan_migration(4096, 128, float("nan"))
    with pytest.raises(ValueError):
        plan_migration(4096, 128, True)
    with pytest.raises(ValueError):
        plan_migration(4096, 128, 100.0, warm_ticks=-1)


@pytest.mark.parametrize("fn,args,kwargs", [
    (slot_pages, (True, 128), {}),
    (slot_pages, (128, True), {}),
    (split_pages, (True,), {}),
    (drain_window, (0.001, False, 1), {}),
    (drain_window, (0.001, 1, False), {}),
    (plan_migration, (128, 128, 100.0), {"warm_ticks": False}),
])
def test_integer_counts_do_not_accept_boolean_values(fn, args, kwargs):
    with pytest.raises(ValueError, match="whole"):
        fn(*args, **kwargs)


def test_plan_slots_sums_the_wave():
    r = plan_slots([1024, 4096, 8192], 128, 100.0, cold_fraction=0.5)
    assert len(r["plans"]) == 3
    assert r["wave_stall_s"] == pytest.approx(sum(p["stall_s"] for p in r["plans"]))
    assert r["wave_speedup"] > 1.0
    empty = plan_slots([], 128, 100.0)
    assert empty["wave_stall_s"] == 0 and empty["wave_speedup"] == 1.0


def test_best_cold_fraction_lands_inside_the_sweep_and_improves():
    best = best_cold_fraction(8192, 128, 100.0, warm_ticks=2_000)
    assert 0.0 <= best <= 1.0
    at_best = plan_migration(8192, 128, 100.0, cold_fraction=best, warm_ticks=2_000)
    at_zero = plan_migration(8192, 128, 100.0, cold_fraction=0.0, warm_ticks=2_000)
    at_one = plan_migration(8192, 128, 100.0, cold_fraction=1.0, warm_ticks=2_000)
    # the sweep's winner never loses to both boundary plans
    assert at_best["stall_s"] <= min(at_zero["stall_s"], at_one["stall_s"])


def test_best_cold_fraction_prefers_more_cold_when_drain_is_long():
    long_window = best_cold_fraction(8192, 128, 100.0, warm_ticks=100_000)
    no_window = best_cold_fraction(8192, 128, 100.0, warm_ticks=0)
    # with a long drain the compressed cold tail leaves the critical path, so
    # the winner moves colder (or holds at a boundary); it must never move hotter
    assert long_window >= no_window
