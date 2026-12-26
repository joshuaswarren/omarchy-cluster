"""Matched event-clock simulation: python -m omarchy_cluster.bench_continuous.

Both arms run ContinuousBatch over the same arrivals, FIFO slots and batched
compute cost functions. Only the scheduling policy changes. These are
synthetic costs, not measured GPU latency or end-to-end token throughput.
"""
import argparse
import json
import queue
from collections import deque
from types import SimpleNamespace

from .continuous_batch import ContinuousBatch, DeadlinePolicy, p99


class FixedPolicy(DeadlinePolicy):
    """Conventional one fixed prefill chunk (or join) per decode step."""

    def observe(self, phase, elapsed, rows=1):
        self.previous = phase

    def pick(self, now, last_decode, remaining, decoding):
        if remaining is None or (last_decode is not None and self.previous != "decode"):
            return "decode", 0
        return ("prefill", min(remaining, self.max_chunk)) if remaining else ("join", 0)


def mixed_workload():
    sizes = ((129, 48), (481, 12), (1025, 30), (33, 64), (257, 20), (65, 48))
    return [(burst * 0.19 + i * 0.009, *size)
            for burst in range(4) for i, size in enumerate(sizes)]


def simulate(workload, *, slots=4, target=0.060, fixed=False):
    now = 0.0
    timestamps = [[] for _ in workload]
    results = [queue.SimpleQueue() for _ in workload]
    chunks, widths = [], []
    pending = deque((at, (i, out, False, i, results[i], False, None, range(prompt)))
                    for i, (at, prompt, out) in enumerate(workload))

    class Decode:
        def __init__(self, entry):
            self.work = [entry]

        def __len__(self):
            return len(self.work)

        def extend(self, other):
            nonlocal now
            now += 0.0015 * len(self.work)  # joining now pads and merges live cache rows
            self.work += other.work

        def next(self):
            nonlocal now
            widths.append(len(self.work))
            now += 0.009 + 0.0025 * len(self.work)
            replies, keep = [], []
            for uid, left, job in self.work:
                timestamps[job].append(now)
                reason = "length" if left == 1 else None
                replies.append(SimpleNamespace(uid=uid, token=1, finish_reason=reason))
                if reason is None:
                    keep.append((uid, left - 1, job))
            self.work = keep
            return replies

    class Prompt:
        def __init__(self, uid, limit, job):
            self.entry = (uid, limit, job)

        def prompt(self, batches):
            nonlocal now
            n = len(batches[0])
            chunks.append(n)
            now += 0.0018 + 0.00048 * n

        def generate(self, last):
            nonlocal now
            now += 0.005
            return Decode(self.entry)

    class Detokenizer:
        last_segment = ""

        def reset(self):
            pass

        def add_token(self, token):
            pass

        def finalize(self):
            pass

    worker = ContinuousBatch(slots, target, Prompt, Detokenizer, lambda _: None,
                             lambda: 0, clock=lambda: now)
    if fixed:
        worker.policy = FixedPolicy(target)

    def take():
        if pending and pending[0][0] <= now:
            return pending.popleft()[1]
        return None

    while pending:
        now = max(now, pending[0][0])
        worker.serve(take(), take, lambda job: job)
    for result, (_, _, expected) in zip(results, workload):
        out = result.get_nowait()
        if out.get("completion_tokens") != expected:
            raise RuntimeError(f"simulation failed to finish a request: {out}")
    gaps = [b - a for series in timestamps for a, b in zip(series, series[1:])]
    ttft = [series[0] - at for series, (at, _, _) in zip(timestamps, workload)]
    emitted = sum(map(len, timestamps))
    return {
        "tokens": emitted, "seconds": now, "tokens_per_s": emitted / now,
        # A qualifying token has a predecessor and arrives within its ITL budget.
        "itl_qualified_tokens_per_s": sum(g <= target for g in gaps) / now,
        "itl_p99_ms": p99(gaps) * 1000, "ttft_p99_ms": p99(ttft) * 1000,
        "itl_misses": sum(g > target for g in gaps), "itl_samples": len(gaps),
        "prefill_chunks": len(chunks), "peak_decode_batch": max(widths),
        "mean_decode_batch": sum(widths) / len(widths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=4, choices=range(2, 9))
    args = parser.parse_args()
    jobs, target = mixed_workload(), 0.060
    print(json.dumps({"workload": "synthetic bursty mixed prompt/decode", "requests": len(jobs),
                      "slots": args.slots, "target_ms": target * 1000,
                      "fixed": simulate(jobs, slots=args.slots, target=target, fixed=True),
                      "deadline": simulate(jobs, slots=args.slots, target=target)}, indent=2))


if __name__ == "__main__":
    main()
