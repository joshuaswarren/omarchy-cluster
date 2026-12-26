#!/usr/bin/env python3
"""Bit-exact ABBA of the two-rank FP32 or BF16 collective over real loopback TCP.

Run from the candidate checkout. Both arms use the checkout's distributed
wrapper; --baseline supplies the reference TCP channel module via git show.
Each stream keeps one pair of sockets for both arms and runs in separate rank
processes. The benchmark explicitly disables the native reduction shim.
"""
import argparse
import array
import cProfile
import importlib.metadata
import importlib.util
import multiprocessing as mp
import random
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import roce_bench, roce_transport
from omarchy_cluster.roce_distributed import TensorDistributedGroup


class BFloat16(array.array):
    dtype = "bfloat16"


def tcp_pair():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client = socket.create_connection(listener.getsockname())
        server, _ = listener.accept()
    return client, server


def rank_run(rank, sock, unused, baseline, cfg, barrier, report, stream):
    unused.close()
    groups = {}
    for arm, mod in (("A", baseline), ("B", roce_bench)):
        channel = mod.TcpTensorChannel(sock, ack=False)
        groups[arm] = TensorDistributedGroup(channel, rank, "tcp", native=False)
    profiler = cProfile.Profile() if cfg.profile and rank == stream == 0 else None
    try:
        for kib in cfg.kib:
            rng = random.Random(kib)
            if cfg.dtype == "bf16":
                a, b = (BFloat16("H", (roce_transport._f32_to_bf16_py(rng.uniform(-64, 64))
                                       for _ in range(kib * 512))) for _ in range(2))
                expected = roce_transport._add_bf16_bytes_py(a.tobytes(), b.tobytes())
            else:
                a, b = (array.array("f", (rng.uniform(-64, 64) for _ in range(kib * 256)))
                        for _ in range(2))
                expected = array.array("f", (x + y for x, y in zip(a, b))).tobytes()
            src = (a, b)[rank]
            for block in range(cfg.blocks):
                for arm in "ABBA":
                    group = groups[arm]
                    barrier.wait(timeout=60)
                    for _ in range(5):
                        assert group.all_sum(src) == expected
                    barrier.wait(timeout=60)
                    if profiler is not None and arm == "A":
                        profiler.enable()
                    samples = []
                    for _ in range(cfg.iters):
                        t0 = time.perf_counter_ns()
                        out = group.all_sum(src)
                        samples.append((time.perf_counter_ns() - t0) / 1e3)
                        if out != expected:
                            raise AssertionError(f"{cfg.dtype} parity failed: {arm}, {kib} KiB, rank {rank}")
                    if profiler is not None:
                        profiler.disable()
                    report.send((kib, block, arm, samples))
    finally:
        if profiler is not None:
            profiler.dump_stats(cfg.profile)
        sock.close()
        report.close()


def pct(samples, p):
    s = sorted(samples)
    return s[round(p * (len(s) - 1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--kib", type=int, nargs="+", default=[16, 256, 1024])
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--profile", help="write baseline rank 0 cProfile stats")
    cfg = ap.parse_args()
    print(f"Python {sys.version.split()[0]}, NumPy {importlib.metadata.version('numpy')}", flush=True)
    spec = importlib.util.spec_from_loader("omarchy_cluster._baseline_roce_bench", loader=None)
    baseline = importlib.util.module_from_spec(spec)
    src = subprocess.check_output(["git", "show", f"{cfg.baseline}:omarchy_cluster/roce_bench.py"],
                                  cwd=ROOT)
    exec(compile(src, "baseline/roce_bench.py", "exec"), baseline.__dict__)  # noqa: S102
    # Exercise the shipping no-shim fallback even when the runner has libibverbs.
    roce_transport.load_shim_lib = lambda: None
    ctx = mp.get_context("fork")  # same reference module, independent rank processes
    barrier = ctx.Barrier(2 * cfg.streams)
    children = []
    try:
        for stream in range(cfg.streams):
            sockets = tcp_pair()
            for r in (0, 1):
                recv, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=rank_run, args=(r, sockets[r], sockets[1 - r],
                                   baseline, cfg, barrier, send, stream))
                proc.start()
                send.close()
                children.append((proc, recv))
            for sock in sockets:
                sock.close()
        for kib in cfg.kib:
            joined = {"A": [], "B": []}
            wins = []
            print(f"{kib} KiB, {cfg.streams} stream(s): ABBA block medians in us", flush=True)
            for block in range(cfg.blocks):
                each = {"A": [], "B": []}
                medians = []
                for arm in "ABBA":
                    tails = []
                    for i in range(0, len(children), 2):
                        rank_samples = []
                        for _, recv in children[i:i + 2]:
                            if not recv.poll(60):
                                raise TimeoutError("waiting for a rank's timing block")
                            size, blk, side, samples = recv.recv()
                            assert (kib, block, arm) == (size, blk, side)
                            rank_samples.append(samples)
                        tails.extend(map(max, zip(*rank_samples)))
                    medians.append(round(statistics.median(tails), 2))
                    each[arm].extend(tails)
                    joined[arm].extend(tails)
                a, b = (statistics.median(each[arm]) for arm in "AB")
                wins.append((1 - b / a) * 100)
                print(f"  {block + 1}: {medians} ({wins[-1]:.1f}% reduction)", flush=True)
            for arm, ns in joined.items():
                print(f"  {arm}: n={len(ns)} p50={statistics.median(ns):.2f} "
                      f"p95={pct(ns, .95):.2f} p99={pct(ns, .99):.2f} us", flush=True)
            print(f"  matched latency reduction {min(wins):.1f}% to {max(wins):.1f}%", flush=True)
        for proc, _ in children:
            proc.join(timeout=5)
            if proc.exitcode != 0:
                raise SystemExit(f"rank {proc.pid} exit code {proc.exitcode}")
    finally:
        for proc, recv in children:
            recv.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()


if __name__ == "__main__":
    main()
