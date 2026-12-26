#!/usr/bin/env python3
"""Matched ABBA for first-use ExpertSource reads across streamed layers.

Run with python3 tools/bench_expert_shard_open.py --baseline <trusted-commit>.
The shard page cache is warm; the cold arm is cold only at the Python shard index.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import experts


def load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "experts_baseline.py"
    path.write_bytes(subprocess.check_output(
        ["git", "show", f"{commit}:omarchy_cluster/experts.py"], cwd=ROOT, timeout=10,
    ))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._expert_shard_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return commit, module


def fixture(directory, layers, files, tensors):
    requests, expected = [], []
    n_experts = 32
    for shard_id in range(files):
        path = directory / f"{layers}-{shard_id}.safetensors"
        header, writes = {}, []
        offset = 0
        for layer in range(shard_id, layers, files):
            for part in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
                name = f"model.layers.{layer}.feed_forward.{part}"
                scale = part.endswith("_scale")
                stride = 1024 if scale else 32768
                expert = (13 * layer + 7) % n_experts
                end = offset + stride * n_experts
                header[name] = {"dtype": "F16" if scale else "U8",
                                "shape": [n_experts, stride // 2 if scale else stride],
                                "data_offsets": [offset, end]}
                payload = struct.pack("<I", len(requests) + 1) * (stride // 4)
                writes.append((offset + stride * expert, payload))
                requests.append((path, name, expert))
                expected.append(payload)
                offset = end
        for i in range(tensors - len(header)):
            header[f"model.blocks.{i}.attention.weight"] = {"dtype": "U8", "shape": [16],
                                                              "data_offsets": [offset, offset + 16]}
            offset += 16
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        with path.open("wb") as f:
            f.write(struct.pack("<Q", len(data)))
            f.write(data)
            base = f.tell()
            f.truncate(base + offset)
            for start, payload in writes:
                f.seek(base + start)
                f.write(payload)
    return requests, tuple(expected)


def measure(directory, baseline, layers, files, tensors, rounds):
    requests, expected = fixture(directory, layers, files, tensors)

    def run(source):
        indexed = [(source(path, name), e) for path, name, e in requests]

        def read():
            start = time.perf_counter_ns()
            result = tuple(src.read_bytes(e) for src, e in indexed)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if result != expected:
                raise RuntimeError("expert byte parity failed")
            return elapsed

        try:
            return read(), read()
        finally:
            # Give the next ABBA arm the same process-cold index state, without dropping OS page cache.
            if hasattr(source, "_shards"):
                for fd, _ in source._shards.values():
                    os.close(fd)
                source._shards.clear()
            else:
                for fd in source._fds.values():
                    os.close(fd)
                source._fds.clear()

    arms = (baseline.ExpertSource, experts.ExpertSource)
    for arm in arms:
        run(arm)
    old, new, ratios = [[], []], [[], []], [[], []]
    for _ in range(rounds):
        a, b, c, d = (run(arms[i]) for i in (0, 1, 1, 0))
        for mode in range(2):
            old[mode].extend((a[mode], d[mode]))
            new[mode].extend((b[mode], c[mode]))
            ratios[mode].append((a[mode] + d[mode]) / (b[mode] + c[mode]))
    for mode, label in enumerate(("first-use", "warm")):
        print(f"{layers} layers, {files} shards, {tensors} tensors/shard, {label}: "
              f"{statistics.median(old[mode]):.3f} -> {statistics.median(new[mode]):.3f} ms; "
              f"{statistics.median(ratios[mode]):.2f}x paired median ({rounds} ABBA blocks); "
              f"all {len(requests)} slice payloads identical", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the prior ExpertSource")
    ap.add_argument("--rounds", type=int, default=15)
    args = ap.parse_args()
    os.environ.pop("OMARCHY_EXPERT_HTTP_URL", None)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        commit, baseline = load_baseline(args.baseline, directory)
        print(f"Baseline {commit}; Python {sys.version.split()[0]}", flush=True)
        for layers, files, tensors in ((16, 4, 256), (63, 8, 512)):
            measure(directory, baseline, layers, files, tensors, args.rounds)


if __name__ == "__main__":
    main()
