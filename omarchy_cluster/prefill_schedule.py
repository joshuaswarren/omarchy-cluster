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

It does not change what a rank runs: wiring the schedule into rank.py is a separate change. Run
`python -m omarchy_cluster.prefill_schedule` for the benchmark table."""

DEFAULT_CHUNK = 32


def chunk_sizes(prompt, chunk=DEFAULT_CHUNK):
    """The token count of each chunk of a `prompt`-token prompt: full chunks, then a short last one."""
    if prompt < 1 or chunk < 1:
        raise ValueError("prompt and chunk need at least one token, got prompt=%r chunk=%r" % (prompt, chunk))
    return [min(chunk, prompt - o) for o in range(0, prompt, chunk)]


def simulate(stage_s, prompt, chunk=DEFAULT_CHUNK, hop_s=0.0, hop_token_s=0.0, chunk_overhead_s=0.0,
             closing_hop_s=0.0):
    """Schedule `prompt` tokens in chunks of `chunk` across stages that each take `stage_s[i]` seconds for the
    whole prompt. Returns the makespan to the first token, the idle share of stage-time (`bubble`), the chunk
    count and every (stage, chunk) event with its start and end."""
    if not stage_s or min(stage_s) < 0 or min(hop_s, hop_token_s, chunk_overhead_s, closing_hop_s) < 0:
        raise ValueError("need at least one stage and no negative time")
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
