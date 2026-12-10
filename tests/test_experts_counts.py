"""Per-call-normalized routing counts (a wide prefill call must not outweigh a 1-row decode call) and the
lookups counter that lets bench report the expert hit rate. The non-mlx contracts; test_experts_mlx.py covers
the streamed RoutePlan."""
import pytest

from omarchy_cluster import experts


class _FakeSource:
    def __init__(self):
        self.calls = []

    def _open(self):
        return None

    def read_bytes(self, e):
        self.calls.append(e)
        return bytes([e] * 4)

    def to_array(self, raw):
        return raw


def test_route_profile_weighs_each_routing_call_equally(tmp_path):
    """One 96-row call and ninety-six 1-row calls must count the same per call: raw bincount would let the
    prefill call bury the decode distribution the pins are meant to serve."""
    np = pytest.importorskip("numpy")  # RouteProfile.add is numpy-backed; CI has no numpy
    prof = experts.RouteProfile(str(tmp_path / "prof.json"), flush_every=100000)
    prof.add(1, np.array([[5] * 8] * 96), 64)          # one prefill call, expert 5 in every slot
    for _ in range(96):
        prof.add(1, np.array([[7] * 8]), 64)           # ninety-six decode calls, expert 7
    counts = prof.layers[1]["counts"]
    assert counts[5] == 8.0 and counts[7] == 768.0     # each call contributes top_k total
    assert counts.sum() == 776.0
    assert prof.layers[1]["tokens"] == 96 + 96         # raw row counts still recorded alongside


def test_lookups_counts_unique_requests_and_reads_count_misses():
    """The hit rate bench reports is 1 - reads/lookups: held experts count as lookups but not reads."""
    cache = experts.ExpertCache({"weight": _FakeSource()}, capacity=8)
    cache.get_many([3, 3, 4, 5])                       # 3 unique lookups, all misses
    assert cache.lookups == 3 and cache.reads == 3
    cache.get_many([3, 4])                             # hits
    assert cache.lookups == 5 and cache.reads == 3
    cache.take(9)                                      # a miss
    assert cache.lookups == 6 and cache.reads == 4
    read_s, reads, read_bytes, lookups = experts.read_totals([cache])
    assert (reads, lookups) == (4, 6)                  # 1 - 4/6 = 0.33 hit


def test_repin_keeps_file_protected_pins():
    """repin re-derives the hot set but never drops pins a route-profile file seeded."""
    cache = experts.ExpertCache({"weight": _FakeSource()}, capacity=8)
    cache.pin([100, 101], protect=True)
    cache.repin([5, 6, 7])
    assert {100, 101} <= cache.pinned <= set(cache.held)
    cache.repin([9, 8])                                # a later repin may drop 5,6,7 but not the file pins
    assert {100, 101} <= cache.pinned and len(cache.pinned) <= 6  # capacity - max(capacity // 4, 1)
