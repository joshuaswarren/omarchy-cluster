"""Adaptive concurrency controller: Little's-Law queued share on a pool-turnover clock (Workbook #144).

Port of PrimeIntellect-ai/prime-rl's orchestrator ``ConcurrencyController``
(Apache-2.0, PR #3285), trimmed to the gateway's single-queue topology. It
implements the three rules INTELLECT-4 Appendix C.2 gives for sizing the
number of requests in flight against one engine pool:

- **Climb** — while the cap binds and the queue is below the target, raise the
  cap multiplicatively per pool turnover, tapered to zero as the queued share
  approaches ``QUEUE_TARGET`` (10 %).
- **Step search** — once the load is steady, change the cap in steps of
  ``STEP_MIN``..``STEP_MAX`` (1.15x–1.5x) from a measured baseline. A step up is
  kept when throughput rises by at least ``ELASTICITY`` (30 %) of the relative
  increase in concurrency (d ln throughput / d ln inflight); a step down is
  kept when throughput falls by less than that share of the relative reduction.
  Otherwise the controller returns to the baseline and takes a smaller step.
- **Overload** — a queued share above ``QUEUE_TRIM`` (15 %) lowers the cap back
  toward its target; one that stays above ``QUEUE_CANCEL`` (50 %) cancels the
  excess in-flight work (through the ``on_overload`` hook). Two consecutive
  windows with throughput 25 % below the best value at the same load lower the
  cap proportionally, and a third cancels the excess if engine latency has also
  doubled.

The fast signal is the **queued share**: waiting requests over units in flight,
averaged over polls. By Little's law it is the share of a request's wall-clock
time spent parked in an engine queue, so it means the same in any topology.
Time is counted in **turnovers** of the pool: each completion advances the
turnover clock by ``1/inflight``, so the controller moves at the pipeline's own
pace instead of a fixed poll interval.

Omitted from the RL orchestrator original (no counterpart here): the trainer-
demand rule, the call-context load projection and the weight-update pause, all
of which are training-loop concerns the gateway does not have.

The controller is a pure state machine: the gateway pushes one observation per
completion through ``observe`` and reports completions through
``record_completion``; the cap reaches admission through the ``set_limit`` hook
bound with ``bind``.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

ELASTICITY = 0.3
"""A move is worth its units when throughput moves by at least this share of the relative change in units in
flight (d ln throughput / d ln inflight): a move up is kept at or above it, a move down below it. It prices
staleness: the cap settles where one more unit buys 30 % of its proportional share of throughput."""

GROWTH_MAX = 3.0
"""Fast climb: cap growth per pool turnover with empty queues."""

STEP_MAX = 1.5
"""Largest step. After a kept step the next one scales with how far the measured elasticity cleared
``ELASTICITY``: the full step where throughput grew in proportion (or, stepping down, held), the smallest at the
threshold. A step down is at most ``STEP_MAX ** 0.7``: one below the knee costs throughput for a whole dwell."""

STEP_MIN = 1.15
"""Smallest step: a rejected step takes the square root of the next one, down to this. Smaller steps move throughput
less than a dwell's noise."""

DWELL_SECONDS = 180.0
"""Throughput is measured over windows of at least this long..."""

DWELL_TURNOVERS = 0.5
"""...and this much pool turnover, twice as much after a step up (its units show their load in full only as their
contexts grow). A step up admits its units over this much turnover: a cohort admitted at once runs short contexts
together, then finishes together, and its waves bias the measurement."""

SETTLE_TURNOVERS = 0.1
"""Pool turnover after a lowered cap has drained before its level is measured."""

QUEUE_TARGET = 0.1
"""Queued share at which the cap stops growing: the extra units would wait in the engines."""

QUEUE_TRIM = 0.15
"""Queued share above which the cap is trimmed back to the target."""

QUEUE_CANCEL = 0.5
"""Queued share that, still standing once a trim has drained, cancels the excess."""

THROUGHPUT_DROP = 0.25
"""A window's throughput this far below the best window's, with as many units in flight, trims the cap."""

DROP_TRIM_MIN = 0.5
"""A throughput drop trims the pool in proportion to the throughput lost, keeping at least this share of it."""

LATENCY_STRETCH = 2.0
"""A throughput drop is the engines' (not a slower environment's) when it stretches their latency per call this much
over the best window's."""

BINDING_FRACTION = 0.9
"""The cap counts as binding when inflight reaches this fraction of it."""

LOAD_WINDOW_POLLS = 12
"""Polls the queued share is averaged over."""

BEST_HALF_LIFE_POLLS = 360
"""The best window's throughput decays with this half-life, so slow workload drift does not read as a drop."""


@dataclass(frozen=True)
class Poll:
    """One poll: the queued and in-flight counts at that moment, the tokens generated and wall seconds since the
    previous poll, and the finished requests' summed end-to-end latency."""

    queued: int
    inflight: int
    seconds: float = 0.0
    generated: int = 0
    finished: int = 0
    latency: float = 0.0


@dataclass
class Window:
    """Generated tokens per second, mean units in flight and mean engine latency per call over a span of polls."""

    start_turnover: float = 0.0
    tokens: float = 0.0
    seconds: float = 0.0
    unit_seconds: float = 0.0
    finished: int = 0
    latency_sum: float = 0.0
    dwell: float = DWELL_SECONDS

    def add(self, poll: Poll) -> None:
        # A poll without an interval (the first) cannot be timed
        if poll.seconds <= 0:
            return
        self.tokens += poll.generated
        self.seconds += poll.seconds
        self.unit_seconds += poll.inflight * poll.seconds
        self.finished += poll.finished
        self.latency_sum += poll.latency

    @property
    def timed(self) -> bool:
        """At least ``dwell`` seconds long (the controller's dwell), with units in flight."""
        return self.seconds >= self.dwell and self.unit_seconds > 0

    def lasted(self, turnover: float, turnovers: float) -> bool:
        """Timed, and at least ``turnovers`` of pool turnover long."""
        return self.timed and turnover - self.start_turnover >= turnovers

    @property
    def throughput(self) -> float:
        return self.tokens / self.seconds

    @property
    def inflight(self) -> float:
        return self.unit_seconds / self.seconds

    @property
    def latency(self) -> float:
        """Engine latency of one call: the mean end-to-end latency of the requests that finished."""
        return self.latency_sum / max(self.finished, 1)


@dataclass
class Level:
    """A cap being measured. A step up first admits its units gradually from ``origin``; a lowered cap first drains;
    then ``window`` measures it. A ``hold`` re-measures the reference level's cap where no step is allowed."""

    cap: int
    origin: int | None = None
    origin_turnover: float = 0.0
    settle: float | None = None
    window: Window | None = None
    hold: bool = False


def elasticity(level: Window, reference: Window) -> float:
    """Relative change in throughput per relative change in units in flight between two windows. 0.0 when the
    windows carry the same mean inflight (no relative change to divide by: no measurable elasticity)."""
    units = math.log(level.inflight / reference.inflight)
    if units == 0.0:
        return 0.0
    return math.log(max(level.throughput, 1e-9) / max(reference.throughput, 1e-9)) / units


class AdaptiveConcurrency:
    """Pure state machine sizing the number of requests in flight against a pool of engines.

    Cap in ``[min_cap, max_cap]`` (integers). ``bind`` attaches the admission hooks: ``set_limit(n)`` resizes the
    admission gate, ``get_inflight()`` reports the current count, ``on_overload(excess)`` receives the requests to
    cancel on an overload (without it a trim only blocks admission)."""

    def __init__(self, *, max_cap: int, min_cap: int = 1, initial: int | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] | None = None,
                 dwell_seconds: float = DWELL_SECONDS,
                 dwell_turnovers: float = DWELL_TURNOVERS,
                 queue_target: float = QUEUE_TARGET,
                 queue_trim: float = QUEUE_TRIM,
                 queue_cancel: float = QUEUE_CANCEL,
                 elasticity_min: float = ELASTICITY):
        if max_cap < 1 or min_cap < 1 or min_cap > max_cap:
            raise ValueError("need 1 <= min_cap <= max_cap (got %r..%r)" % (min_cap, max_cap))
        if not 0 < queue_target <= queue_trim <= queue_cancel:
            raise ValueError("need 0 < queue_target <= queue_trim <= queue_cancel (got %r, %r, %r)"
                             % (queue_target, queue_trim, queue_cancel))
        if dwell_seconds <= 0 or dwell_turnovers <= 0:
            raise ValueError("dwell_seconds and dwell_turnovers must be positive")
        self.max_cap, self.min_cap = int(max_cap), int(min_cap)
        self.initial = initial
        self.clock = clock
        self.log = log or (lambda msg: None)
        # Tuning knobs (module constants by default; tests shorten the dwell)
        self.dwell_seconds = float(dwell_seconds)
        self.dwell_turnovers = float(dwell_turnovers)
        self.queue_target = float(queue_target)
        self.queue_trim_threshold = float(queue_trim)
        self.queue_cancel_threshold = float(queue_cancel)
        self.elasticity_min = float(elasticity_min)

        self.limit = int(self.clamp(self.initial if self.initial is not None else max_cap))
        self.cap = float(self.limit)
        self.target: int | None = None  # manual pin, outside the adaptive loop
        self.growth_reason: str | None = None
        self.logged_cap = self.limit
        self.paused = False

        self.turnover = 0.0
        self.pending_turnover = 0.0
        self.fresh_turnover = 0.0
        self.last_poll_time: float | None = None
        self.polls: deque[Poll] = deque(maxlen=LOAD_WINDOW_POLLS)
        self.queued_share = 0.0
        # No queue trim before a load window was measured: at the start, and after a trim once inflight drained
        # below the new cap (and the pool turned over)
        self.draining = False
        self.trim_wait = LOAD_WINDOW_POLLS
        self.trim_turnover = -math.inf
        # The last trim was a queue trim and no window since has measured the queue below the trim threshold
        self.queue_trimmed = False
        # The last measurement showed growth still pays: the queue neither holds nor trims the cap
        self.paying = False
        self.elasticity: float | None = None
        # Fast climb: the window being measured, the reference its growth is judged against, and the previous one
        self.climbing = True
        self.climb_window: Window | None = None
        self.climb_reference: Window | None = None
        self.climb_previous: Window | None = None
        # Steps: the level being measured, the last kept level, the next step and its direction
        self.level = Level(cap=self.limit)
        self.base: Level | None = None
        self.step = STEP_MAX
        self.direction = 1
        # Throughput drop: the window being measured, the best one (its throughput decays), and whether the last
        # windows in a row dropped below it
        self.window = Window(start_turnover=self.turnover, dwell=self.dwell_seconds)
        self.best: Window | None = None
        self.drops = 0
        # The cap a throughput drop trimmed to: the drop lies above it, so steps up past it stay smallest
        self.ceiling: float | None = None

        self.set_limit: Callable[[int], None] = lambda n: None
        self.get_inflight: Callable[[], int] = lambda: 0
        self.on_overload: Callable[[int], None] | None = None

    # -- hooks -------------------------------------------------------------
    def bind(self, *, set_limit: Callable[[int], None],
             get_inflight: Callable[[], int] | None = None,
             on_overload: Callable[[int], None] | None = None) -> None:
        """Attach the admission hooks (no-ops until then). The dispatcher is constructed with this controller's
        initial cap, so no ``set_limit`` fires here."""
        self.set_limit = set_limit
        if get_inflight is not None:
            self.get_inflight = get_inflight
        self.on_overload = on_overload

    def clamp(self, n_max: float) -> float:
        return min(max(n_max, float(self.min_cap)), float(self.max_cap))

    def record_completion(self, tokens: int, inflight: int) -> None:
        """One completed request: advances the turnover clock by ``1/inflight``. ``inflight`` counts units in flight
        including the completing one; sample the admission pool before its permit is released."""
        inflight = max(1, int(inflight))
        self.turnover += 1.0 / inflight
        # Error markers consumed no engine capacity: growing on them floods the engines once the environment recovers
        if tokens > 0:
            self.pending_turnover += 1.0 / inflight

    def pause(self) -> None:
        """The engines are about to pause for a weight update: freeze growth and measurements."""
        self.paused = True
        self.pending_turnover = 0.0

    def resume(self) -> None:
        """The engines resumed: start a fresh drop window so no window straddles the pause."""
        self.paused = False
        self.window = Window(start_turnover=self.turnover, dwell=self.dwell_seconds)
        self.drops = 0

    def set_target(self, target: int | None) -> None:
        """Pin the cap at ``target``, outside the band too, or hand it back to the adaptive loop with None. A lower
        cap cancels nothing: admission waits for the pool to drain below it."""
        self.target = target
        self.cap = float(target) if target is not None else self.clamp(self.cap)
        self.apply_limit(int(self.cap), reason="manual target" if target is not None else "adaptive")
        self.restart_steps()

    # -- observation -------------------------------------------------------
    def observe(self, *, queued: int, inflight: int, generated: int = 0, finished: int = 0,
                latency: float = 0.0, now: float | None = None) -> None:
        """One poll: queued and in-flight counts (and the tokens/seconds/latency since the previous poll). Meant to be
        called once per completion (or on a timer): measures, then trims or climbs. A caller that polls only on
        completions passes a ``now`` that stands still while nothing is in flight: idle time counts as lost throughput."""
        now = self.clock() if now is None else now
        seconds = now - self.last_poll_time if self.last_poll_time is not None else 0.0
        self.last_poll_time = now
        if self.paused:
            return
        poll = Poll(queued=max(0, int(queued)), inflight=max(0, int(inflight)), seconds=seconds,
                    generated=max(0, int(generated)), finished=max(0, int(finished)),
                    latency=float(latency))
        growth, self.pending_turnover = self.pending_turnover, 0.0
        self.polls.append(poll)
        units = max(sum(p.inflight for p in self.polls), 1)
        self.queued_share = sum(p.queued for p in self.polls) / units

        if self.draining and inflight <= self.limit:
            self.draining = False
            self.trim_wait = LOAD_WINDOW_POLLS
        if not self.draining:
            self.trim_wait = max(0, self.trim_wait - 1)
        if self.best is not None:
            self.best.tokens *= 0.5 ** (1 / BEST_HALF_LIFE_POLLS)
        self.window.add(poll)

        if self.target is not None:
            return
        if inflight <= 0 or self.throughput_drop(inflight) or self.queue_trim(inflight):
            return
        if self.climbing:
            self.climb(poll, growth)
        else:
            self.measure(poll)

    # -- climb -------------------------------------------------------------
    @property
    def steady(self) -> bool:
        """The pool carries its steady load: turned over since the start or the last cancel."""
        return self.turnover - self.fresh_turnover >= 1.0

    @property
    def headroom(self) -> float:
        """Queue headroom for growth: 1 with empty queues, 0 at the target (and 1 while growth pays)."""
        return 1.0 if self.paying else max(0.0, 1.0 - self.queued_share / self.queue_target)

    def climb(self, poll: Poll, growth: float) -> None:
        """Grow by up to ``GROWTH_MAX`` per turnover while the cap binds, tapered by the queue, and judge every
        window."""
        if self.climb_window is None:
            self.climb_window = Window(start_turnover=self.turnover, dwell=self.dwell_seconds)
        window = self.climb_window
        window.add(poll)
        turned = self.turnover - window.start_turnover >= self.dwell_turnovers
        if window.timed and turned:
            self.climb_window = None
            self.log_growth()
            if self.steady:
                self.judge_climb(window)
                if not self.climbing:
                    return
        if poll.inflight < BINDING_FRACTION * self.limit or self.headroom == 0.0:
            return
        multiplier = 1.0 + (GROWTH_MAX - 1.0) * self.headroom
        cap = self.cap * multiplier ** growth
        self.cap = self.clamp(max(self.cap, cap))
        self.apply_limit(int(self.cap), reason="climb", gradual=True)

    def judge_climb(self, window: Window) -> None:
        """End the fast climb at the first window whose growth did not pay, or that did not grow the pool by a
        smallest step (the queue holds it)."""
        reference, previous = self.climb_reference, self.climb_previous
        self.climb_previous = window
        if reference is None:
            self.climb_reference = window
        elif window.inflight >= STEP_MIN * reference.inflight:
            self.climb_reference = window
            self.elasticity = elasticity(window, reference)
            if self.elasticity < self.elasticity_min:
                # The knee lies between the two windows: step down from their geometric midpoint
                midpoint = math.sqrt(window.inflight * reference.inflight)
                self.end_climb("elasticity %.2f" % self.elasticity, int(midpoint))
        elif window.inflight < STEP_MIN * previous.inflight:
            # The queue holds the pool where it is: the knee by the queue, approached from above
            self.end_climb("held by the queue", self.limit)

    def end_climb(self, reason: str, cap: int) -> None:
        """Hand over to the steps, which measure ``cap`` first and then step down. A lower cap cancels nothing."""
        cap = int(self.clamp(cap))
        self.climbing = False
        self.log("Concurrency fast climb ended at %d (%s)" % (self.limit, reason))
        self.cap = float(cap)
        self.apply_limit(cap, reason="fast climb ended")
        self.restart_steps(direction=-1)

    # -- steps -------------------------------------------------------------
    def restart_steps(self, direction: int = 1) -> None:
        """Measure the current cap afresh as the reference level, then step in ``direction``."""
        self.level = Level(cap=self.limit)
        self.base = None
        self.direction = direction

    def measure(self, poll: Poll) -> None:
        """Fold one poll into the level being measured; once its dwell is complete, keep or reject it."""
        level = self.level
        if level.origin is not None:
            progress = (self.turnover - level.origin_turnover) / self.dwell_turnovers
            if progress < 1:
                self.cap = level.origin + (level.cap - level.origin) * progress
                self.apply_limit(int(self.cap), reason="step in", gradual=True)
                return
            self.cap = float(level.cap)
            self.apply_limit(level.cap, reason="step in", gradual=True)
            self.log_growth()
            level.origin = None
        if level.window is None:
            # A lowered cap drains first
            if poll.inflight > level.cap:
                return
            if level.settle is None:
                level.settle = self.turnover
            if self.turnover - level.settle < SETTLE_TURNOVERS:
                return
            level.window = Window(start_turnover=self.turnover, dwell=self.dwell_seconds)
        level.window.add(poll)
        up = self.base is not None and level.cap > self.base.cap
        if not level.window.lasted(self.turnover, self.dwell_turnovers * (2 if up else 1)):
            return
        if self.base is None:
            self.base = level
        elif not self.judge(level, self.base):
            return
        self.next_step()

    def judge(self, level: Level, base: Level) -> bool:
        """Keep the measured level when it is worth its units, else return to the reference level."""
        if level.hold:
            # Not a step: nothing to keep or reject, only a fresh reference level
            self.base = level
            return True
        units = math.log(level.window.inflight / base.window.inflight)
        up = level.cap > base.cap
        # A step that did not move the pool (the cap does not bind) says nothing: treat it as not worth it
        if abs(units) < 0.5 * math.log(STEP_MIN) or (units > 0) != up:
            self.elasticity = None
            keep = False
        else:
            self.elasticity = elasticity(level.window, base.window)
            keep = (self.elasticity >= self.elasticity_min) == up
        # Whether the units at the level the steps settle on pay: a kept step up and a rejected step down measured
        # it; a rejected step up says only that the units above do not
        if keep or not up:
            self.paying = self.elasticity is not None and self.elasticity >= self.elasticity_min
        shown = "%.2f" % self.elasticity if self.elasticity is not None else "n/a"
        self.log("Step %d -> %d %s: elasticity %s, %.0f vs %.0f tokens/s at %.0f vs %.0f in flight" % (
            base.cap, level.cap, "kept" if keep else "rejected", shown,
            level.window.throughput, base.window.throughput,
            level.window.inflight, base.window.inflight))
        if keep:
            self.base = level
            # How far the step cleared the threshold: in proportion going up, held throughput going down
            margin = ((self.elasticity - self.elasticity_min) / (1 - self.elasticity_min) if up
                      else 1 - self.elasticity / self.elasticity_min)
            self.step = max(STEP_MIN, STEP_MAX ** min(1.0, margin))
            return True
        self.step = max(STEP_MIN, math.sqrt(self.step))
        self.cap = float(base.cap)
        self.apply_limit(base.cap, reason="step rejected")
        # Re-measure the reference level: the pool and the workload moved during the step
        self.restart_steps(direction=-self.direction)
        return False

    def next_step(self) -> None:
        """Step the cap from the reference level in the current direction, or the other way where the band blocks
        it. No step up while the cap does not bind or the queue is at the target and growth did not pay last. At the
        ceiling, step down only while growth there does not pay. Hold where no step is allowed."""
        base = self.base
        grows = base.window.inflight >= BINDING_FRACTION * base.cap and self.headroom > 0.0
        if self.direction > 0 and not grows:
            self.direction = -1
        up = self.step
        if self.ceiling is not None and base.cap * up > self.ceiling:
            up = STEP_MIN
        down = min(self.step, STEP_MAX ** 0.7)
        caps = {
            # Up by at least one unit: a small cap times the step can truncate back to itself
            1: int(self.clamp(max(base.cap * up, base.cap + 1))) if grows else base.cap,
            -1: int(self.clamp(base.cap / down)) if down >= STEP_MIN else base.cap,
        }
        for direction in (self.direction, -self.direction):
            cap = caps[direction]
            # Turned down from a step up that growth allows: only the ceiling blocked it, and a ceiling that pays stays
            if cap == base.cap or (direction < self.direction and self.paying):
                continue
            self.direction = direction
            if cap > base.cap:
                self.log("Stepping concurrency %d -> %d" % (base.cap, cap))
                self.level = Level(cap=cap, origin=base.cap, origin_turnover=self.turnover)
                return
            self.cap = float(cap)
            self.apply_limit(cap, reason="step down")
            self.level = Level(cap=cap)
            return
        self.direction = 1
        self.level = Level(cap=base.cap, hold=True)

    # -- trims ---------------------------------------------------------------
    def throughput_drop(self, inflight: int) -> bool:
        """Close the drop window every ``dwell_seconds``. Two windows in a row whose throughput fell well below the
        best window's with as many units in flight trim the cap; a third with the engines the bottleneck cancels."""
        window = self.window
        if not window.timed:
            return False
        self.window = Window(start_turnover=self.turnover, dwell=self.dwell_seconds)
        if not self.steady:
            return False
        best = self.best
        if best is None or window.throughput > best.throughput:
            self.best = window
        if (best is None
                or window.inflight < BINDING_FRACTION * best.inflight
                or window.throughput >= (1 - THROUGHPUT_DROP) * best.throughput):
            self.drops = 0
            return False
        self.drops += 1
        if self.drops < 2:
            return False
        stretched = best.latency > 0 and window.latency > LATENCY_STRETCH * best.latency
        cancel = self.drops >= 3 and (stretched or self.queued_share > self.queue_cancel_threshold)
        self.trim(
            inflight * max(DROP_TRIM_MIN, window.throughput / max(best.throughput, 1e-9)),
            inflight,
            cancel=cancel,
            reason="throughput drop (%.0f < %.0f tokens/s, latency %.1fs vs %.1fs)" % (
                window.throughput, best.throughput, window.latency, best.latency),
        )
        self.ceiling = self.cap
        if cancel:
            # A fresh pool: measure the best window again once it has turned over
            self.best = None
            self.drops = 0
            self.fresh_turnover = self.turnover
        return True

    def queue_trim(self, inflight: int) -> bool:
        """Trim the units queued beyond the target once the pool has drained from the last trim and turned over,
        unless growth was last measured to pay or the cap does not bind; cancel them when a drained trim did not
        clear the queue."""
        if self.draining or self.trim_wait > 0:
            return False
        share = self.queued_share
        if share <= self.queue_trim_threshold:
            self.queue_trimmed = False
            return False
        cancel = self.queue_trimmed and share > self.queue_cancel_threshold
        # Past a cliff units finish too slowly for a turnover to come: an overloaded queue does not wait for it
        binding = inflight >= BINDING_FRACTION * self.limit
        if not cancel and (self.paying or not binding or self.turnover - self.trim_turnover < 1.0):
            return False
        self.trim(
            inflight * (1.0 - share + self.queue_target),
            inflight,
            cancel=cancel,
            reason="%s %.2f" % ("queue overload" if cancel else "queue", share),
            brake=not cancel,
        )
        self.queue_trimmed = True
        return True

    def trim(self, target: float, inflight: int, *, reason: str, cancel: bool, brake: bool = False) -> None:
        """Lower the cap to ``target`` (clamped, never raised) and, with ``cancel``, shed the in-flight excess;
        without it, admission stays blocked until the pool drains below the new cap on its own. A ``brake`` trim
        during the fast climb leaves it climbing."""
        target = min(int(self.clamp(target)), self.limit)
        self.cap = float(target)
        self.apply_limit(target, reason=reason)
        if cancel and self.on_overload is not None and inflight > target:
            self.on_overload(inflight - target)
        self.draining = True
        self.trim_turnover = self.turnover
        self.polls.clear()
        self.paying = False
        if self.climbing and brake:
            return
        self.climbing = False
        self.step = STEP_MIN
        self.restart_steps()

    # -- internals ------------------------------------------------------------
    def apply_limit(self, n_max: int, *, reason: str | None, gradual: bool = False) -> None:
        """Set the cap, calling ``set_limit`` when it changes. Gradual changes (the climb, a step-in) are coalesced
        into one log line when they end or before the next other change."""
        if n_max == self.limit:
            return
        if not gradual:
            self.log_growth()
        self.limit = int(n_max)
        self.set_limit(self.limit)
        if gradual:
            self.growth_reason = reason
        else:
            self.log_change(reason)

    def log_growth(self) -> None:
        """Log the gradual change since the last logged cap."""
        if self.growth_reason is not None:
            reason, self.growth_reason = self.growth_reason, None
            self.log_change(reason)

    def log_change(self, reason: str | None) -> None:
        """Log one cap change since the last logged cap."""
        old, self.logged_cap = self.logged_cap, self.limit
        if reason is None or old == self.limit:
            return
        verb = "Increased" if self.limit > old else "Decreased"
        self.log("%s concurrency %d -> %d (%s) - turnover=%.1f queued=%.2f" % (
            verb, old, self.limit, reason, self.turnover, self.queued_share))

    # -- observability --------------------------------------------------------
    def gauges(self) -> dict[str, float]:
        gauges = {
            "concurrency/limit": float(self.limit),
            "concurrency/turnover": self.turnover,
            "concurrency/climbing": float(self.climbing),
            "concurrency/step": self.step ** self.direction,
            "concurrency/paying": float(self.paying),
        }
        if self.polls:
            gauges["concurrency/queued_share"] = self.queued_share
        if self.base is not None and self.base.window is not None:
            gauges["concurrency/base_throughput"] = self.base.window.throughput
            gauges["concurrency/base_inflight"] = self.base.window.inflight
        if self.best is not None:
            gauges["concurrency/best_throughput"] = self.best.throughput
            gauges["concurrency/best_latency"] = self.best.latency
        if self.elasticity is not None:
            gauges["concurrency/elasticity"] = self.elasticity
        return gauges
