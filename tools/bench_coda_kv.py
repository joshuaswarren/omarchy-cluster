#!/usr/bin/env python3
"""Matched ABBA on LogKVPool (CoDA-KV hierarchical KV cache bookkeeping).

Loads the baseline `omarchy_cluster/coda_kv.py` from git (`--baseline`),
runs interleaved ABBA blocks against the working-tree module across realistic
page-per-segment geometries, and checks exact trace and pool-state parity
outside the timer on every run.

Usage:
  PYTHONHASHSEED=0 python3 tools/bench_coda_kv.py --rounds 8 --negative-control
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = "a1e0b0a14ee7cf5685f8643282f55bebc39b96e8"


def _load_baseline(ref: str, directory: Path):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "coda_kv_baseline.py"
    path.write_bytes(subprocess.check_output(
        ["git", "show", f"{commit}:omarchy_cluster/coda_kv.py"], cwd=ROOT, timeout=10,
    ))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._coda_kv_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return commit, module


def _build_trace(n_segs: int, pps: int, steps: int, seed: int):
    """Pre-generate a deterministic sequence of pool operations.

    Generating the RNG decisions up front ensures the timed loop measures only
    LogKVPool / PrefetchBuffers work and zero random-number generation overhead.
    """
    rng = random.Random(seed)
    init_counts = [rng.randint(max(2, pps // 2), pps * 2) for _ in range(max(8, (n_segs * 3) // 8))]
    ops = []
    for step in range(steps):
        r = rng.random()
        if r < 0.38:
            ops.append(("alloc", rng.random() < 0.7, rng.randrange(1 << 30),
                        rng.randint(1, max(2, pps // 4)), rng.randint(max(2, pps // 4), pps)))
        elif r < 0.65:
            ops.append(("free", rng.randrange(1 << 30), rng.random() < 0.35, rng.random()))
        elif r < 0.80:
            ops.append(("lock", rng.randrange(1 << 30), max(1, pps // 8)))
        elif r < 0.92:
            ops.append(("compact", step % 20 == 0))
        else:
            ops.append(("unlock",))
    return init_counts, ops


def _run_trace(mod, n_segs: int, pps: int, init_counts, ops):
    pool = mod.LogKVPool(n_segs, pps)
    bufs = mod.PrefetchBuffers(pool)
    bufs.resize(2)
    live_keys = []
    locked = []
    events = []
    next_req = 0

    for k in init_counts:
        key = ("req", next_req)
        next_req += 1
        try:
            got = pool.alloc_pages(key, k)
            live_keys.append(key)
            events.append(("a", got))
        except mod.OutOfKVPages:
            break

    for idx, op in enumerate(ops):
        kind = op[0]
        if kind == "alloc":
            _, reuse, pick, small_k, new_k = op
            if live_keys and reuse:
                key = live_keys[pick % len(live_keys)]
                count = small_k
                is_new = False
            else:
                key = ("req", next_req)
                next_req += 1
                count = new_k
                is_new = True
            try:
                got = pool.alloc_pages(key, count)
                if is_new:
                    live_keys.append(key)
                events.append(("a", got))
            except mod.OutOfKVPages:
                events.append(("oom",))
        elif kind == "free" and live_keys:
            _, pick, free_all, frac = op
            pos = pick % len(live_keys)
            key = live_keys[pos]
            tbl = pool.table(key)
            if not tbl:
                live_keys.pop(pos)
                continue
            if free_all:
                try:
                    pool.free_pages(key)
                    live_keys.pop(pos)
                    events.append(("fa", key[1]))
                except ValueError:
                    events.append(("fb",))
            else:
                k = max(1, int(len(tbl) * (0.1 + 0.4 * frac)))
                step = max(1, len(tbl) // k)
                victims = list(tbl[::step][:k])
                try:
                    pool.free_pages(key, victims)
                    if not pool.table(key):
                        live_keys.pop(pos)
                    events.append(("fp", len(victims)))
                except ValueError:
                    events.append(("fb",))
        elif kind == "lock" and live_keys:
            _, pick, max_lock = op
            key = live_keys[pick % len(live_keys)]
            tbl = pool.table(key)
            if tbl:
                k = min(len(tbl), max_lock)
                step = max(1, len(tbl) // k)
                pages = list(tbl[::step][:k])
                pool.lock_pages(pages)
                locked.append(pages)
                if len(locked) > 4:
                    done = pool.unlock_pages(locked.pop(0))
                    if done:
                        events.append(("u", [(sorted(r.moves.items()), r.retained, r.done) for r in done]))
        elif kind == "compact":
            _, periodic = op
            if pool.needs_background_compaction():
                events.append(("bg", pool.background_compaction()))
            elif periodic:
                events.append(("cp", pool.compact(0.05)))
        elif kind == "unlock" and locked:
            done = pool.unlock_pages(locked.pop(0))
            if done:
                events.append(("u", [(sorted(r.moves.items()), r.retained, r.done) for r in done]))
        if idx % 200 == 199:
            bufs.begin_fetch(idx, 2)
            kept = bufs.finish_layer(idx, ("pf", idx), 0)
            events.append(("pf", kept))

    while locked:
        done = pool.unlock_pages(locked.pop())
        if done:
            events.append(("u", [(sorted(r.moves.items()), r.retained, r.done) for r in done]))
    bufs.release()
    return pool, events


def _state_digest(pool, events) -> str:
    h = hashlib.sha256()
    snapshot = {
        "used": pool.used_pages,
        "reserved": pool.reserved_segment_count,
        "free": list(pool._free),
        "full": list(pool._full),
        "partial": [list(b) for b in pool._partial],
        "state": pool._state,
        "nfree": pool._nfree,
        "tables": [(k, list(v)) for k, v in sorted(pool._tables.items())],
        "events": events,
    }
    h.update(json.dumps(snapshot, separators=(",", ":")).encode())
    return h.hexdigest()


def _check_control(label: str, expected: str, pool, events) -> None:
    if _state_digest(pool, events) != expected:
        raise ValueError(f"{label}: intact state rejected")
    mutated = list(events)
    for i, ev in enumerate(mutated):
        if ev[0] == "a" and ev[1]:
            bad_pages = list(ev[1])
            bad_pages[0] += 1
            mutated[i] = ("a", bad_pages)
            break
    if _state_digest(pool, mutated) == expected:
        raise SystemExit(f"parity control ({label}) failed to reject a mutated allocation")
    print(f"parity control ({label}): intact trace accepted; mutated page id rejected")


def _run_abba(label: str, base_mod, cand_mod, n_segs: int, pps: int, steps: int,
              seed: int, rounds: int, negative_control: bool) -> dict:
    init_counts, ops = _build_trace(n_segs, pps, steps, seed)
    arms = (base_mod, cand_mod)

    pool_a, ev_a = _run_trace(base_mod, n_segs, pps, init_counts, ops)
    pool_a.check()
    expected = _state_digest(pool_a, ev_a)
    if negative_control:
        _check_control(label, expected, pool_a, ev_a)

    pool_b, ev_b = _run_trace(cand_mod, n_segs, pps, init_counts, ops)
    pool_b.check()
    if _state_digest(pool_b, ev_b) != expected:
        raise ValueError(f"{label}: candidate trace/state diverged from baseline")

    wall, cpu = [[], []], [[], []]
    for _ in range(rounds):
        for arm in (0, 1, 1, 0):
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            pool, ev = _run_trace(arms[arm], n_segs, pps, init_counts, ops)
            cpu[arm].append(time.process_time() - start_cpu)
            wall[arm].append(time.perf_counter() - start_wall)
            if _state_digest(pool, ev) != expected:
                raise ValueError(f"{label}: timed run arm {arm} diverged from baseline")
            del pool, ev

    cpu_ratios = [statistics.mean(cpu[0][i:i + 2]) / statistics.mean(cpu[1][i:i + 2]) for i in range(0, len(cpu[0]), 2)]
    wall_ratios = [
        statistics.mean(wall[0][i:i + 2]) / statistics.mean(wall[1][i:i + 2]) for i in range(0, len(wall[0]), 2)
    ]
    return {
        "label": label,
        "n_segs": n_segs,
        "pps": pps,
        "steps": steps,
        "rounds": rounds,
        "digest": expected[:16],
        "cpu_a_ms": statistics.median(cpu[0]) * 1e3,
        "cpu_b_ms": statistics.median(cpu[1]) * 1e3,
        "cpu_paired_median": statistics.median(cpu_ratios),
        "cpu_ratios": cpu_ratios,
        "wall_a_ms": statistics.median(wall[0]) * 1e3,
        "wall_b_ms": statistics.median(wall[1]) * 1e3,
        "wall_paired_median": statistics.median(wall_ratios),
        "wall_ratios": wall_ratios,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    if not args.no_pin and hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if cpus:
            os.sched_setaffinity(0, {cpus[0]})

    sys.path.insert(0, str(ROOT))
    from omarchy_cluster import coda_kv as candidate

    cases = [
        ("64 pages/seg (1 MiB, 128 segs)", 128, 64, 1500, 18128),
        ("128 pages/seg (2 MiB, 128 segs)", 128, 128, 1200, 18129),
        ("256 pages/seg (4 MiB, 64 segs)", 64, 256, 800, 18130),
    ]
    with TemporaryDirectory() as tmp_str:
        commit, baseline = _load_baseline(args.baseline, Path(tmp_str))
        results = [
            _run_abba(label, baseline, candidate, n_segs, pps, steps, seed, args.rounds, args.negative_control)
            for label, n_segs, pps, steps, seed in cases
        ]

    if args.json:
        print(json.dumps({"baseline": commit, "results": results}, indent=2))
        return

    print(f"Baseline: {commit}")
    for row in results:
        print(f"\n[{row['label']}] {row['steps']} ops, {row['rounds']} ABBA blocks; "
              f"exact trace+state digest {row['digest']}")
        print(f"  CPU:  A {row['cpu_a_ms']:.3f} ms, B {row['cpu_b_ms']:.3f} ms; "
              f"paired median {row['cpu_paired_median']:.2f}x "
              f"({', '.join(f'{r:.2f}x' for r in row['cpu_ratios'])})")
        print(f"  wall: A {row['wall_a_ms']:.3f} ms, B {row['wall_b_ms']:.3f} ms; "
              f"paired median {row['wall_paired_median']:.2f}x "
              f"({', '.join(f'{r:.2f}x' for r in row['wall_ratios'])})")


if __name__ == "__main__":
    main()
