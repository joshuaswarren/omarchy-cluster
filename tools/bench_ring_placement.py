#!/usr/bin/env python3
"""Time complete pipeline placement on saved-shape link fixtures; no devices or network needed.

python3 tools/bench_ring_placement.py --baseline <trusted-commit> --rounds 15
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import planner


def load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "planner_baseline.py"
    path.write_bytes(subprocess.check_output(
        ["git", "show", f"{commit}:omarchy_cluster/planner.py"], cwd=ROOT, timeout=10,
    ))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._ring_placement_baseline", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return commit, baseline


def fixture(size, fabric):
    rng = random.Random(388 + size)
    names = [f"rank{i}" for i in range(size)]
    ring = names.copy()
    rng.shuffle(ring)
    fast = {frozenset((a, b)) for a, b in zip(ring, ring[1:] + ring[:1])}
    nodes = {
        n: {"unified_memory": True, "memory_total_bytes": (16 + 4 * i) * 2**30,
            "memory_free_bytes": (10 + i) * 2**30, "model_volume_free_bytes": 200 * 2**30}
        for i, n in enumerate(names)
    }
    pairs = []
    for i, (a, b) in enumerate(itertools.combinations(names, 2)):
        if fabric == "uniform":
            bandwidth = 90.0
        elif frozenset((a, b)) in fast:
            bandwidth = rng.choice((78.0, 84.0, 91.0))
        else:
            bandwidth = rng.choice((9.3, 22.5, 38.2, 47.5))
        if fabric == "slow-tail" and names[-1] in (a, b):
            bandwidth = 9.3
        pin = {"a_iface": "if0", "a_ip": f"169.254.{i}.1", "b_iface": "if0", "b_ip": f"169.254.{i}.2",
               "media": "wired", "thunderbolt": False, "rdma_capable": True,
               "gbps_a2b": bandwidth + 1.8, "gbps_b2a": bandwidth,
               "latency_us": 12.0, "path_mtu": 4096}
        pairs.append({"a": a, "b": b, "pinned": pin})
    model = {"ref": "fixture/35b-q4", "layers": 48, "kv_layers": 48, "kv_heads": 8,
             "head_dim": 128, "hidden": 4096, "weights_bytes": 20 * 2**30}
    return nodes, {"pairs": pairs}, model


def measure(baseline, size, fabric, rounds):
    nodes, links, model = fixture(size, fabric)
    arms = (baseline.plan_placement, planner.plan_placement)

    def run(arm):
        start = time.perf_counter_ns()
        plan = arms[arm](nodes, links, model, ctx_tokens=8192, max_stages=size)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if plan["mode"] != "pipeline" or len(plan["stages"]) != size:
            raise RuntimeError(f"fixture did not place a {size}-stage pipeline: {plan!r}")
        return elapsed, json.dumps(plan, separators=(",", ":")).encode()

    _, expected = run(0)
    _, candidate = run(1)
    if candidate != expected:
        raise RuntimeError("warmup plans differ")
    old, new, ratios = [], [], []
    for _ in range(rounds):
        phase = []
        for arm in (0, 1, 1, 0):
            elapsed, plan = run(arm)
            if plan != expected:
                raise RuntimeError("a timed plan changed the serialized output")
            phase.append(elapsed)
        a, b, c, d = phase
        old.extend((a, d))
        new.extend((b, c))
        ratios.append((a + d) / (b + c))
    print(f"{size} stages, {fabric}: {statistics.median(old):.3f} -> {statistics.median(new):.3f} ms; "
          f"{statistics.median(ratios):.2f}x paired median ({rounds} ABBA blocks); "
          f"identical plan sha256={hashlib.sha256(expected).hexdigest()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the exhaustive planner")
    ap.add_argument("--rounds", type=int, default=15)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        commit, baseline = load_baseline(args.baseline, Path(directory))
        print(f"Baseline {commit}; Python {sys.version.split()[0]}")
        for size, fabric in ((3, "mixed"), (5, "mixed"), (7, "mixed"), (9, "mixed"),
                             (9, "uniform"), (9, "slow-tail")):
            measure(baseline, size, fabric, args.rounds)


if __name__ == "__main__":
    main()
