#!/usr/bin/env python3
"""Matched ABBA of stage-report prefill autotuning, not model execution latency."""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import prefill_schedule


def _baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "prefill_schedule_baseline.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:omarchy_cluster/prefill_schedule.py"],
                                             cwd=ROOT, timeout=10))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._prefill_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure(baseline, prompt, args):
    overhead, hop_ms = 0.041, 0.35
    compute = [(0.73 + 0.11 * (i % 5) + i / 117) * prompt / 2048 for i in range(args.stages)]
    reports = [{"rank": args.stages - 1 - i, "prompt": prompt, "prefill_s": seconds + overhead}
               for i, seconds in enumerate(compute)]
    observations = [(chunk, baseline.simulate(
        compute, prompt, chunk, chunk_overhead_s=overhead, hop_s=hop_ms / 1000, closing_hop_s=hop_ms / 1000,
    )["makespan_s"]) for chunk in (32, 128, 512) if chunk < prompt]

    def run(module):
        start = time.perf_counter_ns()
        answer = module.pipeline_autotune(reports, observations, hop_ms=hop_ms)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return elapsed, json.dumps(answer, sort_keys=True)

    _, expected = run(baseline)
    if run(prefill_schedule)[1] != expected:
        raise RuntimeError("autotune output differs before timing")
    old, new, paired = [], [], []
    for _ in range(args.rounds):
        block = []
        for module in (baseline, prefill_schedule, prefill_schedule, baseline):
            elapsed, actual = run(module)
            if actual != expected:
                raise RuntimeError("timed autotune output differs")
            block.append(elapsed)
        a, b, c, d = block
        old.extend((a, d))
        new.extend((b, c))
        paired.append((a + d) / (b + c))
    print(f"{prompt:>7} tokens, {args.stages} stages, {len(observations)} observations: "
          f"{statistics.median(old):.2f} -> {statistics.median(new):.2f} ms; "
          f"{statistics.median(paired):.2f}x matched median ({args.rounds} ABBA blocks); exact tuning report",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the trace-based fitter")
    ap.add_argument("--prompt", type=int, nargs="+", default=[2048, 32768, 65537])
    ap.add_argument("--stages", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    if min(args.prompt) <= 32 or min(args.stages, args.rounds) < 1:
        ap.error("prompt must exceed 32, and stages and rounds must be positive")
    with tempfile.TemporaryDirectory(prefix="prefill-fit-bench-") as tmp:
        baseline = _baseline(args.baseline, Path(tmp))
        for prompt in args.prompt:
            _measure(baseline, prompt, args)


if __name__ == "__main__":
    main()
