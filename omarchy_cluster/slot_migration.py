"""Slot-migration compression & prefetch planning for KV handoffs during
continuous batching (cross-node slot moves under load).

When a routed slot must move off a node (preemption, rank rebalance, decode
offload), the stall the batch sees is the handoff's *critical path*: the bytes
that must be on the wire before the slot's next decode step can run, the
staged-batch wire time those bytes cost, and whatever the plan manages to
prefetch or compress away before the move starts.

Three decisions the planner makes, in the order the hardware feels them:

- **Compress before wire.** A slot's KV pages are memory-bound to write and
  bandwidth-bound to send. Planning the compression *inside the drain window*
  (the ticks the slot still serves while its replacement warms up) hides most
  of the CPU cost; the wire then carries only the compressed extent. The
  planner models the compression as a two-tier scheme the pages already
  support: exact per-page halves for the oldest half of the context (the
  "cold tail", which streams and re-expands exactly) and full-rate pages for
  the hot head that decode touches every step.
- **Prefetch into the gap.** The receiving node can start pulling the cold
  tail while the sender is still serving decode ticks — the same overlap the
  pipeline chunker exploits (`prefill_schedule.simulate`) — so the cold tail's
  wire time leaves the critical path entirely whenever the drain window is
  long enough.
- **Stage the hot head.** Whatever remains on the critical path goes out as
  `cp_kv.stage_batches` staged writes (one post, one poll per batch), which is
  the wire shape the RoCE hop already prices.

`plan_migration` returns the schedule: which pages compress, what goes
prefetch vs staged-wire, the predicted stall ticks, and the handoff's cost
decomposition — the numbers a bench (`bench.py`) can check against reality.
"""

import math

from omarchy_cluster.cp_kv import stage_batches

# A slot's pages split at this boundary: everything older is cold-tail
# (compress-exact, prefetchable), everything newer is hot-head (full rate,
# must arrive before the next decode step).
DEFAULT_COLD_SPLIT_FRACTION = 0.5

# Exact per-page compression of the cold tail. The half-page scheme the KV
# window ships (per-page exact halves) doubles density; the planner models
# the wire bytes as halved and the CPU cost as linear in the page count.
COLD_COMPRESSION_RATIO = 0.5

# Per-page compression work as a fraction of the page's wire time at the
# link's measured Gb/s — i.e. compressing a page costs this multiple of
# sending it, charged on the sender while the slot still drains.
COMPRESS_WORK_FRACTION = 1.5

# Pages the receiver prefetches during the drain window; whatever the window
# cannot absorb (drain_ticks * per-tick wire time) stays on the critical path.
PREFETCH_BUDGET_SHARE = 0.9


def slot_pages(n_tokens, page_tokens):
    """Whole pages a slot's KV occupies for `n_tokens` tokens at `page_tokens` tokens/page."""
    if not isinstance(n_tokens, int) or not isinstance(page_tokens, int) or n_tokens < 1 or page_tokens < 1:
        raise ValueError("n_tokens and page_tokens need whole token counts of at least one")
    return -(-n_tokens // page_tokens)


def split_pages(pages, cold_fraction=DEFAULT_COLD_SPLIT_FRACTION):
    """(cold, hot) page counts for a slot of `pages` pages.

    The cold tail is the *oldest* `cold_fraction` of the slot (fraction in
    [0, 1]); a fraction of 0 keeps the whole slot hot, of 1 makes it all cold.
    """
    if not isinstance(pages, int) or pages < 1:
        raise ValueError("pages needs a whole page count of at least one")
    if not isinstance(cold_fraction, (int, float)) or isinstance(cold_fraction, bool) \
            or not math.isfinite(cold_fraction) or not 0.0 <= cold_fraction <= 1.0:
        raise ValueError("cold_fraction must be a number in [0, 1], got %r" % (cold_fraction,))
    cold = int(pages * cold_fraction)
    return cold, pages - cold


def drain_window(hot_page_s, hot_pages, replacement_warm_ticks):
    """Decode ticks the sender's slot still serves while the replacement warms up.

    The window is the time the *hot head* costs the replacement to build
    (warm ticks) measured against the sender's per-tick budget for the pages
    it must still serve: a longer hot head gives the sender more ticks to
    hide compression and prefetch inside, which is exactly the trade the
    planner weighs cold-split against.
    """
    if not isinstance(hot_pages, int) or hot_pages < 0:
        raise ValueError("hot_pages needs a whole page count of zero or more")
    if not isinstance(replacement_warm_ticks, int) or replacement_warm_ticks < 0:
        raise ValueError("replacement_warm_ticks needs a whole tick count of zero or more")
    if not isinstance(hot_page_s, (int, float)) or isinstance(hot_page_s, bool) \
            or not math.isfinite(hot_page_s) or hot_page_s <= 0:
        raise ValueError("hot_page_s must be a positive finite seconds figure")
    return replacement_warm_ticks * hot_page_s * hot_pages


def plan_migration(n_tokens, page_tokens, link_gbps, cold_fraction=DEFAULT_COLD_SPLIT_FRACTION,
                   warm_ticks=0, batch=16, stage_len=None):
    """Plan one slot's migration and return its cost decomposition.

    n_tokens / page_tokens: the slot's context size and the KV window's page
      granularity (`kv_window.SlotWindow` page_tokens).
    link_gbps: the measured link bandwidth the wire prices at (Gb/s).
    cold_fraction: share of the slot (oldest first) treated as compressible
      cold tail.
    warm_ticks: decode ticks the replacement needs to warm before the slot's
      next step must run — the drain window the sender can hide work inside.
    batch / stage_len: the staged-write geometry handed to
      `cp_kv.stage_batches`.

    Returns {"pages", "cold_pages", "hot_pages", "wire_bytes", "stages",
    "stall_s", "uncompressed_stall_s", "speedup", "prefetch_s", "compress_s"}:
    the planner's prediction for the handoff's critical path (`stall_s`)
    against the same slot moved with no compression and no prefetch
    (`uncompressed_stall_s`).
    """
    if not isinstance(link_gbps, (int, float)) or isinstance(link_gbps, bool) \
            or not math.isfinite(link_gbps) or link_gbps <= 0:
        raise ValueError("link_gbps must be a positive finite Gb/s figure")
    if not isinstance(warm_ticks, int) or warm_ticks < 0:
        raise ValueError("warm_ticks needs a whole tick count of zero or more")

    pages = slot_pages(n_tokens, page_tokens)
    cold, hot = split_pages(pages, cold_fraction)

    # Wire bytes: the cold tail ships compressed (exact halves), the hot head
    # ships full rate. The per-page byte figure folds page_tokens and the
    # link into one wire-time constant the plan charges everything against.
    page_wire_s = (page_tokens * 8.0) / (link_gbps * 1e9)  # 8 B/token/page-side floor for the model
    cold_wire_s = cold * page_wire_s * COLD_COMPRESSION_RATIO
    hot_wire_s = hot * page_wire_s

    # Compression work charged on the sender while the slot still drains.
    compress_s = cold * page_wire_s * COLD_COMPRESSION_RATIO * COMPRESS_WORK_FRACTION
    drain_s = drain_window(page_wire_s, hot, warm_ticks)

    # Whatever compression work the drain window absorbs never reaches the
    # critical path; the window's remaining budget prefetches the compressed
    # cold tail, which then also leaves the critical path.
    hidden_s = min(compress_s, drain_s)
    prefetch_s = min(cold_wire_s, max(drain_s - hidden_s, 0.0) * PREFETCH_BUDGET_SHARE)

    # Critical path: the hidden work and the prefetched cold tail are off it;
    # the hot head always rides the wire (staged batches carry it).
    staged_chunks = [(i * page_tokens, page_tokens) for i in range(hot)]
    batches = stage_batches(staged_chunks, batch=batch, stage_len=stage_len) if hot else []
    hot_on_wire_s = hot_wire_s + 0.002 * len(batches)  # one post+poll per staged batch

    # The unhidden compression remainder paces the cold tail even under a
    # fully-streamed overlap: compressed pages cannot ship faster than the
    # sender produces them. Without this floor a zero drain window made all
    # compression work free (review w9Z).
    cold_left_s = max(cold_wire_s - prefetch_s, compress_s - hidden_s, 0.0)
    stall_s = cold_left_s + hot_on_wire_s

    # Same slot, no compression, no prefetch: every page rides the wire.
    uncompressed_stall_s = pages * page_wire_s + 0.002 * max(
        (len(stage_batches([(i * page_tokens, page_tokens) for i in range(pages)],
                           batch=batch, stage_len=stage_len))), 1)
    speedup = uncompressed_stall_s / stall_s if stall_s else 1.0

    return {"pages": pages, "cold_pages": cold, "hot_pages": hot,
            "wire_bytes": (cold * COLD_COMPRESSION_RATIO + hot) * page_tokens * 8,
            "stages": len(batches), "stall_s": stall_s,
            "uncompressed_stall_s": uncompressed_stall_s, "speedup": speedup,
            "prefetch_s": prefetch_s, "compress_s": compress_s,
            "drain_s": drain_s, "hidden_s": hidden_s}


def plan_slots(slots, page_tokens, link_gbps, cold_fraction=DEFAULT_COLD_SPLIT_FRACTION,
               warm_ticks=0, batch=16, stage_len=None):
    """Plan every slot of a migration wave and sum the wave's stall.

    slots: iterable of per-slot token counts (each slot's context size).
    Returns {"plans": [plan per slot], "wave_stall_s", "wave_speedup"} where
    the wave figures sum the per-slot critical paths (a migration wave moves
    slots back-to-back over the same link).
    """
    plans = [plan_migration(n, page_tokens, link_gbps, cold_fraction=cold_fraction,
                            warm_ticks=warm_ticks, batch=batch, stage_len=stage_len)
             for n in slots]
    wave = sum(p["stall_s"] for p in plans)
    unc = sum(p["uncompressed_stall_s"] for p in plans)
    return {"plans": plans, "wave_stall_s": wave,
            "wave_speedup": unc / wave if wave else 1.0}


def best_cold_fraction(n_tokens, page_tokens, link_gbps, warm_ticks=0, batch=16, stage_len=None):
    """The cold fraction that minimizes the slot's stall, over the planner's sweep set.

    Sweeps the same candidate ladder `prefill_schedule.candidate_chunks` uses
    (powers of two, then the boundary values 0 and 1): a fraction too small
    leaves wire bytes on the critical path, too large spends the drain window
    on compression work that cannot hide. Returns the winning fraction.
    """
    candidates = [0.0, 1.0]
    c = 0.125
    while c < 1.0:
        candidates.append(c)
        c *= 2.0
    candidates.sort()
    best = min(candidates, key=lambda f: plan_migration(
        n_tokens, page_tokens, link_gbps, cold_fraction=f,
        warm_ticks=warm_ticks, batch=batch, stage_len=stage_len)["stall_s"])
    return best
