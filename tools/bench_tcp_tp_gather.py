#!/usr/bin/env python3
"""Matched ABBA for the actual two-rank packed gather over loopback TCP.

python3 tools/bench_tcp_tp_gather.py --baseline <trusted-commit> --kib 16 128 256 1024
"""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing as mp
import random
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import roce_bench, roce_distributed


def _baseline_path(ref, directory):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "roce_bench_baseline.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{sha}:omarchy_cluster/roce_bench.py"], cwd=ROOT, timeout=10))
    return path


def _load_baseline(path):
    spec = importlib.util.spec_from_file_location("omarchy_cluster._tcp_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure_rank(rank, sock, path, args):
    sock.settimeout(None)
    baseline = _load_baseline(path)
    arms = [roce_distributed.TensorDistributedGroup(
        mod.TcpTensorChannel(sock, ack=False), rank, transport_name="tcp", native=False,
    ) for mod in (baseline, roce_bench)]
    report = {}
    for kib in args.kib:
        size = kib << 10
        rng = random.Random(100 + kib)
        expected = bytearray(rng.randbytes(2 * size))
        mine = memoryview(expected)[rank * size:(rank + 1) * size]
        gathered = bytearray(2 * size)
        dst = memoryview(gathered)
        sequence = 0
        phases = []
        for _ in range(args.rounds):
            for arm in (0, 1, 1, 0):
                samples = []
                for i in range(args.iters + args.warmup):
                    sequence += 1
                    struct.pack_into("<Q", expected, 0, 2 * sequence)
                    struct.pack_into("<Q", expected, size, 2 * sequence + 1)
                    start = time.perf_counter_ns()
                    arms[arm]._gather_raw_into(mine, dst)
                    elapsed = time.perf_counter_ns() - start
                    if gathered != expected:
                        raise RuntimeError(f"rank {rank} {kib} KiB sample {sequence}: packed gather differs")
                    if i >= args.warmup:
                        samples.append(elapsed / 1000)
                phases.append(samples)
        report[kib] = phases
    return report


def _worker(rank, listener, address, baseline_path, args, report):
    try:
        if rank == 0:
            with listener:
                listener.settimeout(10)  # spawn transfers the fd, not Python's timeout setting
                sock, _ = listener.accept()
        else:
            sock = socket.create_connection(address, timeout=10)
        with sock:
            report.send(_measure_rank(rank, sock, baseline_path, args))
    finally:
        report.close()


def _measure(path, args):
    ctx = mp.get_context("spawn")
    children = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        addr = listener.getsockname()
        try:
            for rank in (0, 1):
                recv, send = ctx.Pipe(duplex=False)
                child = ctx.Process(target=_worker, args=(rank, listener if rank == 0 else None, addr, path, args, send))
                child.start()
                send.close()
                children.append((child, recv))
            results = []
            for _, recv in children:
                if not recv.poll(60):
                    raise TimeoutError("rank benchmark did not finish")
                results.append(recv.recv())
        finally:
            for child, recv in children:
                recv.close()
                child.join(2)
                if child.is_alive():
                    child.terminate()
                    child.join(5)
                if child.is_alive():
                    child.kill()
                    child.join(5)
                child.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted ref with the old TCP exchange")
    parser.add_argument("--kib", type=int, nargs="+", default=[16, 128, 256, 1024])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=8)
    args = parser.parse_args()
    if min(*args.kib, args.rounds, args.iters) < 1 or args.warmup < 0:
        parser.error("sizes, rounds and iterations must be positive")
    with tempfile.TemporaryDirectory(prefix="tcp-tp-gather-") as work:
        rank_a, rank_b = _measure(_baseline_path(args.baseline, Path(work)), args)
    for kib in args.kib:
        phases = [list(map(max, a, b)) for a, b in zip(rank_a[kib], rank_b[kib])]
        old, new, paired = [], [], []
        for start in range(0, len(phases), 4):
            a, b, c, d = phases[start:start + 4]
            old.extend(a + d)
            new.extend(b + c)
            paired.append(100 * (1 - statistics.median(b + c) / statistics.median(a + d)))
        print(f"{kib:>4} KiB/rank: {statistics.median(old):.2f} -> {statistics.median(new):.2f} us; "
              f"{statistics.median(paired):.1f}% matched median latency reduction "
              f"({args.rounds} ABBA blocks); exact rank-major bytes", flush=True)


if __name__ == "__main__":
    main()
