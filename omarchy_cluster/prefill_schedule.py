"""Chunked prefill schedule for a pipeline of stages: split the prompt into chunks and overlap them, so stage s
works on chunk c while stage s+1 works on chunk c-1.

`bench.combine` models today's prefill as one request crossing every stage in turn: each stage idles while the
others work, a bubble of (stages - 1) / stages for equal stages. Cutting the prompt into K chunks fills the
pipeline: with N equal stages the makespan falls from N stage-times to (N + K - 1) / K of them.

The model is an event schedule, pure and deterministic (no model, no GPU, no network). Chunk c starts on stage s
once stage s has finished chunk c-1 and chunk c's activations have crossed the hop from stage s-1. A send does not
block its sender. A chunk of t tokens costs `chunk_overhead_s` (kernel launches, expert reads that do not shrink
with the chunk) plus the stage's whole-prompt time scaled by t / prompt, so tiny chunks lose and the sweep has an
interior optimum. A hop costs `hop_s + tokens * hop_token_s`. `closing_hop_s` is the ring's last hop, the final
stage's output reaching rank 0 for sampling.

Opt-in on the ring: MLX_OMARCHY_PREFILL_CHUNK=<N|on|off> on every rank (serve's --rank-env carries it) makes
rank._stream hand mlx-lm that prefill_step_size, so a prompt crosses the ring N tokens at a time. Off by default:
a chunk changes the order of the prefill's accumulations, and on a part whose fence cap is already high a small
chunk costs more in per-chunk syncs than the overlap returns, so pick N from `bench --combine ... --chunk N`
on the fleet's measured stage reports. `bench.combine(..., chunk=N)` calls `pipeline_estimate`.

The per-chunk overhead is the one number the stage reports cannot give, so `autotune` fits it from measured walls
of the ring at known chunk sizes (`bench --combine ... --observe CHUNK=SECONDS`) and picks the chunk from that.

Run `python -m omarchy_cluster.prefill_schedule` for the benchmark table."""

import json
import math
import os
import statistics

CHUNK_ENV = "MLX_OMARCHY_PREFILL_CHUNK"
DEFAULT_CHUNK = 32
MIN_SPEEDUP = 1.05  # chunk only for at least this gain over the one-pass prefill; below it the numerics are not worth it


def prefill_chunk(env=None):
    """The prefill chunk the ring is asked for, from the env every rank shares via --rank-env: None (mlx-lm's own
    step) when unset, empty, 0 or off; DEFAULT_CHUNK for on; else a positive integer. Refuses a value one rank could
    read differently from another rather than splitting the ring's collectives."""
    val = (env if env is not None else os.environ).get(CHUNK_ENV, "").strip().lower()
    if val in ("", "0", "off"):
        return None
    if val == "on":
        return DEFAULT_CHUNK
    if val.isascii() and val.isdigit():
        return int(val)
    raise ValueError("%s=%r is not on, off or a positive token count (set it identically on every rank)"
                     % (CHUNK_ENV, val))


def _check_chunk(prompt, chunk):
    if not isinstance(prompt, int) or not isinstance(chunk, int) or prompt < 1 or chunk < 1:
        raise ValueError("prompt and chunk need a whole token count of at least one, got prompt=%r chunk=%r"
                         % (prompt, chunk))


def chunk_sizes(prompt, chunk=DEFAULT_CHUNK):
    """The token count of each chunk of a `prompt`-token prompt: full chunks, then a short last one."""
    _check_chunk(prompt, chunk)
    return [min(chunk, prompt - o) for o in range(0, prompt, chunk)]


def _check_times(stage_s, *costs):
    # `nan < 0` fails open on NaN: a NaN or inf stage time (or a bool or
    # non-number) from a corrupted bench report used to schedule anyway and
    # came out as a nan makespan, a nan bubble, and nan speedups. A time is a
    # finite non-negative number or there is no schedule.
    times = list(stage_s or ()) + list(costs)
    if not stage_s or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                          or not math.isfinite(v) or v < 0 for v in times):
        raise ValueError("need at least one stage and a finite, non-negative time")


def _makespan(stage_s, prompt, chunk, hop_s, hop_token_s, chunk_overhead_s, closing_hop_s):
    """The schedule recurrence without chunk lists, trace events or bubble statistics."""
    _check_times(stage_s, hop_s, hop_token_s, chunk_overhead_s, closing_hop_s)
    _check_chunk(prompt, chunk)
    full, tail = divmod(prompt, chunk)
    free = [0.0] * len(stage_s)
    for count, tokens in ((full, chunk), (bool(tail), tail)):
        if not count:
            continue
        shares = tuple(enumerate(total * tokens / prompt for total in stage_s))
        token_hop = tokens * hop_token_s
        for _ in range(count):
            ready = 0.0
            for stage, share in shares:
                previous = free[stage]
                start = previous if previous >= ready else ready  # noqa: FURB136 - avoid a call per stage
                # Same operation order as simulate, including both additions:
                # an algebraic closed form would round differently.
                end = start + chunk_overhead_s + share
                free[stage] = end
                ready = end + hop_s + token_hop
    return free[-1] + closing_hop_s


def simulate(stage_s, prompt, chunk=DEFAULT_CHUNK, hop_s=0.0, hop_token_s=0.0, chunk_overhead_s=0.0,
             closing_hop_s=0.0):
    """Schedule `prompt` tokens in chunks of `chunk` across stages that each take `stage_s[i]` seconds for the
    whole prompt. Returns the makespan to the first token, the idle share of stage-time (`bubble`), the chunk
    count and every (stage, chunk) event with its start and end."""
    _check_times(stage_s, hop_s, hop_token_s, chunk_overhead_s, closing_hop_s)
    sizes = chunk_sizes(prompt, chunk)
    free = [0.0] * len(stage_s)  # when each stage finishes its last chunk
    events = []
    for c, tokens in enumerate(sizes):
        ready = 0.0  # chunk c's activations at the current stage
        for s, total in enumerate(stage_s):
            start = max(free[s], ready)
            end = start + chunk_overhead_s + total * tokens / prompt
            free[s] = end
            events.append({"stage": s, "chunk": c, "tokens": tokens, "start_s": start, "end_s": end})
            ready = end + hop_s + tokens * hop_token_s
    makespan = free[-1] + closing_hop_s
    busy = sum(e["end_s"] - e["start_s"] for e in events)
    return {"makespan_s": makespan, "chunks": len(sizes), "events": events,
            "bubble": 1.0 - busy / (len(stage_s) * makespan) if makespan else 0.0}


def compare(stage_s, prompt, chunk=DEFAULT_CHUNK, **costs):
    """Today's one-pass prefill against the chunked schedule, on the same stage times and costs."""
    sequential = simulate(stage_s, prompt, prompt, **costs)
    chunked = simulate(stage_s, prompt, chunk, **costs)
    # all-zero stage times are finite and non-negative, so simulate schedules
    # them happily and both makespans come out 0.0 - the speedup line would
    # be 0/0, a raw ZeroDivisionError instead of a word about what is wrong
    # with the numbers
    if not sequential["makespan_s"] or not chunked["makespan_s"]:
        raise ValueError("the stage times add up to a zero makespan: nothing "
                         "to compare (a ring that takes no time prefills nothing)")
    return {"sequential": sequential, "chunked": chunked,
            "speedup": sequential["makespan_s"] / chunked["makespan_s"]}


# Synthetic but fixed: four stages of a 1024-token prompt, a little imbalance, small hops, 50 ms of per-chunk overhead.
BENCH_STAGES = (5.2, 6.1, 5.8, 6.4)
BENCH_PROMPT = 1024
BENCH_CHUNKS = (1024, 512, 256, 128, 64, 32, 16, 8)
BENCH_COSTS = {"hop_s": 0.003, "hop_token_s": 0.0002, "chunk_overhead_s": 0.05, "closing_hop_s": 0.003}


def benchmark(stage_s=BENCH_STAGES, prompt=BENCH_PROMPT, chunks=BENCH_CHUNKS, costs=BENCH_COSTS):
    """Sweep chunk sizes on fixed synthetic stage times: makespan, bubble and speedup over the one-pass prefill."""
    base = simulate(stage_s, prompt, prompt, **costs)["makespan_s"]
    rows = []
    for chunk in chunks:
        r = simulate(stage_s, prompt, chunk, **costs)
        rows.append({"chunk": chunk, "chunks": r["chunks"], "makespan_s": r["makespan_s"], "bubble": r["bubble"],
                     "speedup": base / r["makespan_s"]})
    return {"prompt": prompt, "stage_s": list(stage_s), "costs": dict(costs), "rows": rows,
            "best_chunk": min(rows, key=lambda r: r["makespan_s"])["chunk"]}


def candidate_chunks(prompt):
    """The chunk sizes the autotune weighs: powers of two from 8 up to just under the prompt, then the whole prompt
    (the one-pass prefill, so 'do not chunk' is always an option)."""
    if prompt < 1:
        raise ValueError("prompt needs at least one token, got %r" % (prompt,))
    sizes = []
    c = 8
    while c < prompt:
        sizes.append(c)
        c *= 2
    return sizes + [prompt]


def parse_observation(text):
    """`CHUNK=SECONDS` -> (tokens, seconds): one measured prefill wall of the ring at a known chunk size."""
    chunk, sep, seconds = text.partition("=")
    try:
        if not sep:
            raise ValueError
        obs = (int(chunk), float(seconds))
    except ValueError:
        raise ValueError("observation %r is not CHUNK=SECONDS (a token count, then the measured prefill wall)"
                         % text) from None
    if obs[0] < 1 or not math.isfinite(obs[1]) or obs[1] <= 0:
        raise ValueError("observation %r needs a positive chunk and a positive finite wall" % text)
    return obs


def fit_chunk_overhead(stage_s, prompt, observations, hop_s=0.0, hop_token_s=0.0, closing_hop_s=0.0):
    """What every forward pays whatever its size, from measured walls. `observations` are (chunk, wall_s) pairs: the
    ring's measured prefill at that chunk size, on the stages `stage_s` (a bench report's prefill_s each). A stage
    report is one forward, so it already holds that fixed cost once: a chunk of t tokens costs
    `o + (stage - o) * t / prompt`, which is what this inverts (simulate adds the overhead on top of the full
    proportional share, so it would count it twice here). The makespan grows with o, so each wall is inverted by
    bisection; with several observations the median wins and `spread_s` is how far apart the fits were (a large
    spread means the model is missing a cost). A wall outside what the model can express clamps (to 0, or to the
    smallest stage's whole time) and sets `clamped`. A one-pass wall (chunk >= prompt) is refused: it is the sum of
    the stage reports whatever o is, so it cannot tell the fixed cost from the rest. A hop left out of the costs is
    booked as overhead, so give the hops you know."""
    if not stage_s or min(stage_s) < 0 or not all(map(math.isfinite, stage_s)) \
            or prompt < 1 or not observations:
        raise ValueError("need finite non-negative stages, a positive prompt and at least one observation")
    fits, clamped = [], False
    for chunk, wall in observations:
        if chunk < 1 or not math.isfinite(wall) or wall <= 0:
            raise ValueError("observation (%r, %r) needs a positive chunk and a positive finite wall" % (chunk, wall))
        if chunk >= prompt:
            raise ValueError("a one-pass wall (chunk %d >= prompt %d) cannot identify the per-chunk cost; "
                             "observe a chunked run" % (chunk, prompt))

        def makespan(o, chunk=chunk):
            return _makespan([s - o for s in stage_s], prompt, chunk, hop_s, hop_token_s, o, closing_hop_s)

        lo, hi = 0.0, min(stage_s)  # o cannot exceed the smallest stage's whole time
        below = wall <= makespan(lo)
        if below or wall >= makespan(hi):
            fits.append(lo if below else hi)
            clamped = True
            continue
        for _ in range(64):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if makespan(mid) < wall else (lo, mid)
        fits.append((lo + hi) / 2.0)
    return {"chunk_overhead_s": statistics.median(fits), "spread_s": max(fits) - min(fits), "clamped": clamped,
            "n": len(fits)}


def best_chunk(stage_s, prompt, chunks=None, min_speedup=MIN_SPEEDUP, **costs):
    """The chunk size with the shortest modelled prefill among `chunks` (default candidate_chunks), ties to the
    larger chunk (fewer syncs). Unless it beats the one-pass prefill by `min_speedup` the answer is the one-pass
    prefill itself (chunk == prompt, chunked False): a small gain is not worth changing the accumulation order."""
    sizes = sorted(set(chunks if chunks is not None else candidate_chunks(prompt)))
    if not sizes or sizes[0] < 1 or min_speedup < 1.0:
        raise ValueError("need at least one positive chunk size and a min_speedup of at least 1")
    sequential = simulate(stage_s, prompt, prompt, **costs)["makespan_s"]
    if sequential <= 0:
        # a ring that takes no time at all has no speedup to score: the
        # division below would raise ZeroDivisionError (0/0) instead
        raise ValueError("the one-pass prefill needs a positive stage sum, got %r" % (sequential,))
    rows = []
    for chunk in sizes:
        r = simulate(stage_s, prompt, chunk, **costs)
        rows.append({"chunk": chunk, "chunks": r["chunks"], "makespan_s": r["makespan_s"], "bubble": r["bubble"],
                     "speedup": sequential / r["makespan_s"]})
    shortest = min(r["makespan_s"] for r in rows)
    best = max((r for r in rows if r["makespan_s"] <= shortest * (1.0 + 1e-9)), key=lambda r: r["chunk"])
    if best["speedup"] < min_speedup or best["chunk"] >= prompt:
        best = {"chunk": prompt, "chunks": 1, "makespan_s": sequential,
                "bubble": simulate(stage_s, prompt, prompt, **costs)["bubble"], "speedup": 1.0}
    return {"chunk": best["chunk"], "chunked": best["chunk"] < prompt, "makespan_s": best["makespan_s"],
            "sequential_s": sequential, "speedup": best["speedup"], "bubble": best["bubble"], "rows": rows}


def autotune(stage_s, prompt, observations, chunks=None, min_speedup=MIN_SPEEDUP, hop_s=0.0, hop_token_s=0.0,
             closing_hop_s=0.0):
    """Fit the per-forward overhead from the measured walls, then pick the chunk size for it. The stage times the
    pick runs on have that overhead taken out (they hold it once), so its one-pass prefill is the stage sum."""
    fit = fit_chunk_overhead(stage_s, prompt, observations, hop_s, hop_token_s, closing_hop_s)
    o = fit["chunk_overhead_s"]
    best = best_chunk([s - o for s in stage_s], prompt, chunks, min_speedup, hop_s=hop_s, hop_token_s=hop_token_s,
                      chunk_overhead_s=o, closing_hop_s=closing_hop_s)
    return {"fit": fit, "best": best}


def pipeline_autotune(stages, observations, hop_ms=0.0):
    """`autotune` on bench stage reports of one split (any order), the way pipeline_estimate reads them."""
    ordered = sorted(stages, key=lambda s: s["rank"], reverse=True)
    return autotune([s["prefill_s"] for s in ordered], ordered[0]["prompt"], observations, hop_s=hop_ms / 1000.0,
                    closing_hop_s=hop_ms / 1000.0)


def pipeline_estimate(stages, chunk, hop_ms=0.0, chunk_overhead_ms=0.0):
    """What chunked prefill would do to measured stages: `stages` are bench stage reports of one split (any order),
    each the time of one forward of `prompt` tokens. The ring runs the highest rank first. A chunk's activations
    cross each boundary once (hop_ms) and the last stage's output returns to rank 0 once; the hop is a latency, so
    the estimate is a lower bound for the same reason bench.combine's prefill hop is."""
    ordered = sorted(stages, key=lambda s: s["rank"], reverse=True)
    r = compare([s["prefill_s"] for s in ordered], ordered[0]["prompt"], chunk, hop_s=hop_ms / 1000.0,
                chunk_overhead_s=chunk_overhead_ms / 1000.0, closing_hop_s=hop_ms / 1000.0)
    return {"chunk": chunk, "chunks": r["chunked"]["chunks"], "prefill_s": r["chunked"]["makespan_s"],
            "bubble": r["chunked"]["bubble"], "sequential_prefill_s": r["sequential"]["makespan_s"],
            "speedup": r["speedup"]}


def tuning_record(tuned, split, prompt):
    """What one tuning run leaves for serve: the split and prompt the walls came from and the chunk the fit favours
    (None when chunking does not pay, so serve starts the ring unchunked). `tuned` is an autotune result."""
    best = tuned["best"]
    return {"split": [int(n) for n in split], "prompt": int(prompt), "chunk": best["chunk"] if best["chunked"] else None,
            "speedup": best["speedup"]}


def save_tuning(path, record):
    """Write the record whole or not at all (a temp file renamed over `path`), so a serve never reads half of one."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def tuned_chunk_env(path, split):
    """The MLX_OMARCHY_PREFILL_CHUNK value a saved tuning asks for on a ring of `split` (rank order): "off" or the
    chunk. Refuses a record of another split - the chunk was fitted to that ring's stage times - and one it cannot
    read; the launcher resolves it once so every rank starts with the same value."""
    with open(path) as f:
        text = f.read()
    try:
        rec = json.loads(text)
        have = rec["split"]
        chunk = rec["chunk"]
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"{path} is not a tuning record (bench --combine --observe --save-chunk writes one)") from None
    if not (chunk is None or (type(chunk) is int and chunk >= 1)):
        raise ValueError(f"{path} is not a tuning record: chunk {chunk!r} is not a token count or null")
    if have != [int(n) for n in split]:
        raise ValueError(f"{path} was measured on split {have}, not {[int(n) for n in split]}: "
                         "run bench --observe again for this split")
    return "off" if chunk is None else str(chunk)


def main():
    b = benchmark()
    print("prompt %d tokens, stages %s s, costs %s" % (b["prompt"], b["stage_s"], b["costs"]))
    print("%6s %6s %10s %8s %8s" % ("chunk", "count", "makespan_s", "bubble", "speedup"))
    for r in b["rows"]:
        print("%6d %6d %10.3f %7.1f%% %7.2fx" % (r["chunk"], r["chunks"], r["makespan_s"], 100 * r["bubble"],
                                                  r["speedup"]))
    print("best chunk: %d" % b["best_chunk"])


if __name__ == "__main__":
    main()
