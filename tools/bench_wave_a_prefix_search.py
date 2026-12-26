#!/usr/bin/env python3
"""Matched ABBA of Wave A checkpoint-boundary discovery on tokenized prompts."""
import argparse
import json
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from bench_wave_a_fast_join import ROOT, _load_baseline
from omarchy_cluster import micro_prefill


def populate(module):
    cache = module.SlotCheckpointCache()
    owner = object()
    system = list(range(1_000, 1_512))
    for size in (272, 280, 288, 296):
        checkpoint = module.SlotCheckpoint(owner, tuple(system[:size]), ())
        cache.put(checkpoint)
    for divergence in (383, 290, 375, 380, 382, 358):
        cache.remember(owner, system[:divergence] + list(range(2_000, 2_200)))
    return cache, owner


def run(modules, blocks, iterations):
    arms = [populate(mod) for mod in modules]
    system = list(range(1_000, 1_512))

    def tokenize(tokens):
        return tuple(int(str(token)) for token in tokens)

    workloads = {
        "shared_system": ([tokenize(system[:i] + [3_000 + j] * 32)
                           for j, i in enumerate((389, 384, 381, 376))], 296),
        "unrelated": ([tokenize([4_000 + j] + system[1:450]) for j in range(4)], 0),
    }
    expected = {"shared_system": [383, 383, 381, 376], "unrelated": [None] * 4}
    results = {}
    for workload, (prompts, offset) in workloads.items():
        def cell(arm):
            cache, owner = arms[arm]
            search = cache.shared_split
            answers = []
            cpu = time.thread_time_ns()
            start = time.perf_counter_ns()
            for _ in range(iterations):
                answers.append([search(owner, p, offset) for p in prompts])
            wall = time.perf_counter_ns() - start
            cpu = time.thread_time_ns() - cpu
            assert all(answer == expected[workload] for answer in answers)
            n = iterations * len(prompts)
            return {"arm": "AB"[arm], "wall_us": wall / n / 1e3, "thread_cpu_us": cpu / n / 1e3}

        cell(0)
        cell(1)
        samples = [[cell(arm) for arm in ((0, 1, 1, 0) if i % 2 == 0 else (1, 0, 0, 1))]
                   for i in range(blocks)]
        results[workload] = {
            "splits": expected[workload], "blocks": samples,
            "medians": {arm: {name: statistics.median(s[name] for b in samples for s in b
                                                      if s["arm"] == arm)
                              for name in ("wall_us", "thread_cpu_us")} for arm in "AB"},
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted baseline commit")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="wave-a-prefix-") as directory:
        baseline = _load_baseline(args.baseline, Path(directory))
        print(json.dumps({
            "baseline": args.baseline, "candidate": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": platform.python_version(), "lookups_per_cell": args.iterations * 4,
            "workloads": run((baseline, micro_prefill), args.blocks, args.iterations),
        }, indent=2))


if __name__ == "__main__":
    main()
