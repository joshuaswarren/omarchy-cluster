#!/usr/bin/env python3
"""Matched ABBA of a warm hybrid slot fork and its first MLX-LM KV append.

python3 tools/bench_slot_fork_append.py --baseline <trusted-commit> --prefix 383 511 512
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import slot_state


def _baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "slot_state_baseline.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:omarchy_cluster/slot_state.py"], cwd=ROOT, timeout=10))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._slot_fork_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _digest(states, mx):
    import numpy as np

    digest = hashlib.sha256()

    def push(s):
        if isinstance(s, (list, tuple)):
            for child in s:
                push(child)
        elif s is not None:
            digest.update(np.asarray(mx.view(s, mx.uint8)).tobytes())

    push(states)
    return digest.digest()


def measure(prefix, args, baseline, mx, cache_mod):
    mx.random.seed(93)
    dtype = getattr(mx, args.dtype)
    keys = mx.random.normal((1, args.heads, prefix, args.width)).astype(dtype)
    vals = mx.random.normal(keys.shape).astype(dtype)
    new_k = mx.random.normal((1, args.heads, 1, args.width)).astype(dtype)
    new_v = mx.random.normal(new_k.shape).astype(dtype)

    def kv(i):
        c = cache_mod.KVCache()
        c.update_and_fetch(keys + i, vals - i)
        return c

    source = [cache_mod.CacheList(kv(i), kv(i + args.pairs)) for i in range(args.pairs)]
    for i in range(args.recurrent):
        c = cache_mod.ArraysCache(2)
        c[0] = mx.full((1, 3, 2048), i, dtype=dtype)
        c[1] = mx.full((1, 16, 128, 128), i, dtype=mx.float32)
        source.append(c)
    mx.eval([c.state for c in source], new_k, new_v)
    prompt = tuple(range(prefix + 1))
    identity = object()
    snapshots = [baseline.SlotCheckpoint.capture(identity, prompt[:-1], source, copy.copy),
                 slot_state.SlotCheckpoint.capture(identity, prompt[:-1], source, copy.copy,
                                                  clone_cache=slot_state.make_mlx_cache_cloner())]
    if any(snap is None for snap in snapshots):
        raise RuntimeError("could not capture a real hybrid cache snapshot")

    def run(arm):
        start = time.perf_counter_ns()
        cache = snapshots[arm].fork(identity, prompt, copy.copy)
        if cache is None:
            raise RuntimeError("warm fork missed")
        for layer in cache[:args.pairs]:
            for kv_cache in layer.caches:
                kv_cache.update_and_fetch(new_k, new_v)
        state = [c.state for c in cache]
        mx.eval(state)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if any(c.offset != prefix + 1 for layer in cache[:args.pairs] for c in layer.caches):
            raise RuntimeError("append advanced the wrong cache boundary")
        return elapsed, cache[0][0].keys.shape[-2], _digest(state, mx)

    _, old_cap, expected = run(0)
    _, new_cap, bits = run(1)
    if bits != expected:
        raise RuntimeError("fork/append changed KV or recurrent bits")
    old, new, ratios = [], [], []
    for _ in range(args.rounds):
        phase = []
        for arm in (0, 1, 1, 0):
            elapsed, _, bits = run(arm)
            if bits != expected:
                raise RuntimeError("timed hybrid slot changed output bits")
            phase.append(elapsed)
        a, b, c, d = phase
        old.extend((a, d))
        new.extend((b, c))
        ratios.append((a + d) / (b + c))
    print(f"prefix {prefix}: {statistics.median(old):.3f} -> {statistics.median(new):.3f} ms; "
          f"{statistics.median(ratios):.2f}x matched median ({args.rounds} ABBA blocks); "
          f"post-append capacity {old_cap} -> {new_cap}; exact KV/GDN bits", flush=True)


def main():
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the prior slot checkpoint")
    ap.add_argument("--prefix", type=int, nargs="+", default=[383, 511, 512])
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--recurrent", type=int, default=16)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    args = ap.parse_args()
    if min(*args.prefix, args.pairs, args.heads, args.width, args.rounds) < 1 or args.recurrent < 0:
        ap.error("positive sizes/rounds and a nonnegative recurrent layer count are required")
    mx.set_default_device(mx.cpu)
    with tempfile.TemporaryDirectory(prefix="wave-a-slot-fork-") as tmp:
        baseline = _baseline(args.baseline, Path(tmp))
        for prefix in args.prefix:
            measure(prefix, args, baseline, mx, cache_mod)


if __name__ == "__main__":
    main()
