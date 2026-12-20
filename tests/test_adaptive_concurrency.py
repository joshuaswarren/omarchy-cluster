"""Workbook #144 adaptive concurrency: the ported Little's-Law controller
(climb / step search / queue trim / throughput drop) as a pure state machine
driven by a controlled clock."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import concurrency as cc
from omarchy_cluster.concurrency import AdaptiveConcurrency, Window, elasticity


def make(max_cap=16, min_cap=1, initial=2, **kw):
    limits = []
    overloads = []
    c = AdaptiveConcurrency(max_cap=max_cap, min_cap=min_cap, initial=initial,
                            dwell_seconds=kw.pop("dwell_seconds", 10.0),
                            dwell_turnovers=kw.pop("dwell_turnovers", 0.5),
                            **kw)
    c.bind(set_limit=limits.append, get_inflight=lambda: 0,
           on_overload=overloads.append)
    return c, limits, overloads


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def window(tokens, seconds, inflight, finished=1, latency=1.0):
    w = Window()
    w.add(cc.Poll(queued=0, inflight=inflight, seconds=seconds, generated=tokens,
                  finished=finished, latency=latency * finished))
    return w


def test_elasticity_is_the_log_throughput_change_over_the_log_inflight_change():
    a = window(100.0, 1.0, inflight=2)
    b = window(110.0, 1.0, inflight=4)
    assert elasticity(b, a) == math.log(1.1) / math.log(2)
    assert elasticity(a, a) == 0.0


def test_the_controller_starts_at_the_initial_cap_and_clamped_band():
    c, limits, _ = make(max_cap=8, min_cap=2, initial=4)
    assert c.limit == 4 and limits == []
    c.set_target(12)
    assert c.limit == 12  # a manual pin may leave the band
    c.set_target(None)
    assert c.limit == 8  # ...and hands back clamped into it


def test_fast_climb_grows_the_cap_while_it_binds_and_the_queue_is_empty():
    c, limits, _ = make(max_cap=64, initial=2)
    clock = Clock()
    c.clock = clock
    for _ in range(30):
        clock.now += 2.0
        c.record_completion(100, inflight=c.limit)
        c.observe(queued=0, inflight=c.limit, generated=100, finished=1, latency=1.0,
                  now=clock.now)
    assert c.limit > 2  # the cap grew
    assert limits and limits[-1] == c.limit


def test_climb_growth_tapers_to_zero_as_the_queue_approaches_the_target():
    c, _, _ = make(max_cap=256, initial=4, queue_target=0.1)
    c.queued_share = 0.0
    assert c.headroom == 1.0
    c.queued_share = 0.05
    assert c.headroom == 0.5  # half way to the 10 percent target
    c.queued_share = 0.1
    assert c.headroom == 0.0
    c.queued_share = 0.3
    assert c.headroom == 0.0


def test_fast_climb_ends_when_growth_stops_paying_and_hands_over_to_steps():
    c, _, _ = make(max_cap=64, initial=4, dwell_seconds=5.0, dwell_turnovers=0.5)
    clock = Clock()
    c.clock = clock
    # Two windows: same throughput at twice the inflight -> elasticity 0, below 0.3.
    # Drive the first climb window (reference) with 8 tokens/s, the second with the same.
    for _ in range(8):
        clock.now += 2.0
        c.record_completion(100, inflight=4)
        c.observe(queued=0, inflight=4, generated=100, finished=1, latency=0.5, now=clock.now)
    assert c.climb_reference is not None
    for _ in range(8):
        clock.now += 2.0
        c.record_completion(100, inflight=8)
        c.observe(queued=0, inflight=8, generated=100, finished=1, latency=0.5, now=clock.now)
        if not c.climbing:
            break
    assert not c.climbing
    assert c.direction == -1  # steps start downward from the midpoint


def test_windows_with_double_the_inflight_and_no_more_throughput_are_not_worth_it():
    base = window(100.0, 1.0, inflight=2)
    flat = window(100.0, 1.0, inflight=4)
    assert elasticity(flat, base) < cc.ELASTICITY
    grown = window(140.0, 1.0, inflight=4)
    assert elasticity(grown, base) >= cc.ELASTICITY


def _steady_at_steps(c, clock, inflight, tokens_per_poll, polls=40, latency=1.0):
    for _ in range(polls):
        clock.now += 2.0
        c.record_completion(tokens_per_poll, inflight=inflight)
        c.observe(queued=0, inflight=inflight, generated=tokens_per_poll, finished=1,
                  latency=latency, now=clock.now)


def test_queue_trim_lowers_the_cap_toward_the_target_without_cancelling():
    c, limits, overloads = make(max_cap=8, initial=4)
    clock = Clock()
    c.clock = clock
    c.climbing = False  # straight to the queue rule
    c.restart_steps()
    c.last_poll_time = 0.0
    # 12 polls with queued=4, inflight=4: queued share 1.0 (far above the 15% trim line)
    for _ in range(14):
        clock.now += 2.0
        c.record_completion(100, inflight=4)
        c.observe(queued=4, inflight=4, generated=100, finished=1, latency=1.0, now=clock.now)
        if c.draining:
            break
    assert c.draining
    assert c.limit < 4  # trimmed toward the target share
    assert overloads == []  # a soft trim cancels nothing


def test_a_queue_that_stays_overloaded_after_a_trim_cancels_the_excess():
    c, limits, overloads = make(max_cap=8, initial=4)
    clock = Clock()
    c.clock = clock
    c.climbing = False
    c.restart_steps()
    c.last_poll_time = 0.0
    # First: trigger a soft queue trim with queued share 0.3 (between 0.15 and 0.5)
    for _ in range(14):
        clock.now += 2.0
        c.record_completion(100, inflight=4)
        c.observe(queued=1, inflight=4, generated=100, finished=1, latency=1.0, now=clock.now)
        if c.draining:
            break
    assert c.draining and overloads == []
    assert c.queue_trimmed
    # Drain under the new cap, turn over once, and keep the queue above 50 percent
    for _ in range(140):
        clock.now += 2.0
        c.record_completion(100, inflight=c.limit)
        c.observe(queued=c.limit * 2, inflight=c.limit, generated=100, finished=1,
                  latency=1.0, now=clock.now)
        if overloads:
            break
    assert overloads and overloads[0] > 0  # excess requests were cancelled


def test_two_windows_of_dropped_throughput_trim_and_a_stretched_third_cancels():
    c, limits, overloads = make(max_cap=8, initial=4, dwell_seconds=10.0)
    clock = Clock()
    c.clock = clock
    c.climbing = False
    c.restart_steps()
    c.last_poll_time = 0.0
    c.fresh_turnover = -10.0  # steady from the start
    # Best window: 100 tokens per 2 s = 50 tok/s
    _drive = lambda tokens, latency, polls: [
        (clock.__setattr__("now", clock.now + 2.0),
         c.record_completion(tokens, inflight=4),
         c.observe(queued=0, inflight=4, generated=tokens, finished=1, latency=latency,
                   now=clock.now))
        for _ in range(polls)
    ]
    _drive(100, 1.0, 30)
    best = c.best
    assert best is not None and best.throughput > 0
    # Two consecutive windows at 25 percent below the best: trim (no cancel yet)
    _drive(50, 1.0, 40)
    assert c.ceiling is not None and c.limit <= 4
    assert overloads == []
    # A third drop with doubled engine latency cancels
    _drive(50, 4.0, 60)
    assert overloads and overloads[0] > 0


def test_record_completion_advances_turnover_by_one_over_inflight():
    c, _, _ = make(initial=4)
    c.record_completion(10, inflight=4)
    assert c.turnover == 0.25 and c.pending_turnover == 0.25
    c.record_completion(0, inflight=4)  # an error marker: turnover yes, growth no
    assert c.turnover == 0.5 and c.pending_turnover == 0.25


def test_pause_freezes_observation_and_resume_starts_a_fresh_window():
    c, _, _ = make(initial=4)
    clock = Clock()
    c.clock = clock
    c.pause()
    before = c.turnover
    clock.now += 5
    c.observe(queued=10, inflight=1, generated=1, finished=1, now=clock.now)
    assert len(c.polls) == 0 and c.turnover == before
    c.resume()
    assert c.window.start_turnover == c.turnover and not c.paused


def test_gauges_report_the_controller_state():
    c, _, _ = make(max_cap=8, initial=4)
    c.queued_share = 0.04
    c.polls.append(cc.Poll(queued=1, inflight=25, seconds=1.0, generated=10, finished=1,
                           latency=1.0))
    g = c.gauges()
    assert g["concurrency/limit"] == 4.0
    assert g["concurrency/queued_share"] == 0.04
    assert "concurrency/climbing" in g and "concurrency/step" in g


def test_the_band_never_lets_the_cap_leave_min_max():
    c, limits, _ = make(max_cap=6, min_cap=3, initial=5)
    c.set_target(1)
    assert c.limit == 1  # a manual target overrides
    c.set_target(None)
    assert c.limit == 3  # clamped back into the band
    c.apply_limit(5, reason="raise")
    c.trim(100, inflight=5, reason="test", cancel=False)
    assert c.limit == 5  # trim never raises, and clamps to max_cap
    c.trim(0, inflight=5, reason="test", cancel=False)
    assert c.limit == 3  # ...and to min_cap
    assert max(limits) <= 6 and min(limits) >= 1
