"""Non-finite stage times must be refused at the schedule's intake, not
scheduled into nan makespans, nan bubbles and nan speedups: `min(stage_s) < 0`
fails open on NaN (nan < 0 is False), so a corrupted bench report once flowed
through autotune into the tuning record serve reads. Offline and deterministic;
the all-zero ring's 0/0 is refused by name too."""

import math

import pytest

from omarchy_cluster import prefill_schedule as ps


def test_a_nan_stage_time_is_refused():
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([5.0, float("nan")], 1024, 256)


def test_an_inf_stage_time_is_refused():
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([5.0, float("inf")], 1024, 256)


def test_a_nan_hop_cost_is_refused():
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([5.0, 6.0], 1024, 256, hop_s=float("nan"))


def test_negative_time_is_still_refused():
    with pytest.raises(ValueError):
        ps.simulate([5.0, -1.0], 1024, 256)


def test_finite_schedules_are_untouched():
    r = ps.simulate([5.0, 6.0], 64, 32, hop_s=0.003)
    assert math.isfinite(r["makespan_s"]) and r["makespan_s"] > 0
    assert 0.0 <= r["bubble"] <= 1.0


def test_best_chunk_refuses_an_all_zero_ring_by_name():
    # was: sequential 0.0 divided by a chunked makespan of 0.0 -> ZeroDivisionError
    with pytest.raises(ValueError, match="positive stage sum"):
        ps.best_chunk([0.0, 0.0], 1024)


def test_best_chunk_rows_carry_only_finite_speedups():
    r = ps.best_chunk([5.0, 6.1, 5.8, 6.4], 1024)
    assert all(math.isfinite(row["speedup"]) for row in r["rows"])
    assert math.isfinite(r["speedup"])
    # the documented shape: a chunked plan only ships when it clears the bar
    assert r["speedup"] >= 1.0
