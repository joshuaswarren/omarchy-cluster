#!/usr/bin/env python3
"""Bit-exact ABBA of the two-rank bf16/f16 collectives over real loopback TCP.

Run from the candidate checkout. Arm A forces ``roce_transport._numpy`` off,
reproducing the pre-NumPy scalar fallback exactly (those code paths are
unchanged); arm B runs the vectorized path. Ranks exchange over one pair of
sockets in separate processes, barrier-synced per block like the fp32 bench.
The benchmark explicitly disables the native reduction shim.
"""
import argparse
import importlib.metadata
import multiprocessing as mp
import random
import socket
import statistics
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import roce_bench, roce_transport

import numpy as np


def tcp_pair():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client = socket.create_connection(listener.getsockname())
        server, _ = listener.accept()
    return client, server


def make_input(dtype, nelems, seed):
    rng = random.Random(seed)
    vals = [rng.uniform(-64, 64) for _ in range(nelems)]
    if dtype == "f16":
        return np.array(vals, dtype="<f2").tobytes()
    f32 = np.array(vals, dtype="<f4").view(np.uint32)
    return ((f32 + np.uint32(0x7FFF) + ((f32 >> 16) & np.uint32(1))) >> 16
            ).astype("<u2").tobytes()


def expected_sum(dtype, a, b):
    saved = roce_transport._np_cache[:]
    try:
        roce_transport._np_cache[:] = [None]
        fn = (roce_transport._add_bf16_bytes_py if dtype == "bf16"
              else roce_transport._add_f16_bytes_py)
        return fn(a, b)
    finally:
        roce_transport._np_cache[:] = saved


def rank_run(rank, sock, unused, cfg, barrier, report, stream):
    unused.close()
    channel = roce_bench.TcpTensorChannel(sock, ack=False)
    np = sys.modules["numpy"]
    try:
        for kib in cfg.kib:
            nelems = kib * 512  # 2-byte elements
            a, b = (make_input(cfg.dtype, nelems, (kib, kib + 1)[r])
                    for r in (0, 1))
            src = (a, b)[rank]
            expected = expected_sum(cfg.dtype, a, b)
            reduce_fn = getattr(channel, "ring_allreduce_" + cfg.dtype)
            for block in range(cfg.blocks):
                for arm in "ABBA":
                    # Arm A: scalar loops (pre-PR behavior). Arm B: NumPy.
                    if arm == "A":
                        saved = roce_transport._np_cache[:]
                        roce_transport._np_cache[:] = [None]
                    else:
                        roce_transport._np_cache[:] = [np]
                    barrier.wait(timeout=60)
                    for _ in range(5):
                        buf = bytearray(src)
                        reduce_fn(buf, rank=rank)
                        assert bytes(buf) == expected, (arm, kib, rank)
                    barrier.wait(timeout=60)
                    samples = []
                    for _ in range(cfg.iters):
                        buf = bytearray(src)
                        t0 = time.perf_counter_ns()
                        reduce_fn(buf, rank=rank)
                        samples.append((time.perf_counter_ns() - t0) / 1e3)
                        if bytes(buf) != expected:
                            raise AssertionError(
                                f"{cfg.dtype} parity failed: {arm}, {kib} KiB, "
                                f"rank {rank}")
                    report.send((kib, block, arm, samples))
                    if arm == "A":
                        roce_transport._np_cache[:] = saved
    finally:
        roce_transport._np_cache[:] = [np]
        sock.close()
        report.close()


def pct(samples, p):
    s = sorted(samples)
    return s[round(p * (len(s) - 1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dtype", choices=["bf16", "f16"], required=True)
    ap.add_argument("--kib", type=int, nargs="+", default=[16, 256, 1024])
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--streams", type=int, default=1)
    cfg = ap.parse_args()
    print(f"Python {sys.version.split()[0]}, "
          f"NumPy {importlib.metadata.version('numpy')}, dtype {cfg.dtype}",
          flush=True)
    # Exercise the shipping no-shim fallback even when the runner has libibverbs.
    roce_transport.load_shim_lib = lambda: None
    ctx = mp.get_context("fork")  # independent rank processes
    barrier = ctx.Barrier(2 * cfg.streams)
    children = []
    try:
        for stream in range(cfg.streams):
            sockets = tcp_pair()
            for r in (0, 1):
                recv, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=rank_run, args=(r, sockets[r],
                                   sockets[1 - r], cfg, barrier, send, stream))
                proc.start()
                send.close()
                children.append((proc, recv))
            for sock in sockets:
                sock.close()
        for kib in cfg.kib:
            joined = {"A": [], "B": []}
            wins = []
            print(f"{kib} KiB, {cfg.streams} stream(s): ABBA block medians in us",
                  flush=True)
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
                print(f"  {block + 1}: {medians} ({wins[-1]:.1f}% reduction)",
                      flush=True)
            for arm, ns in joined.items():
                print(f"  {arm}: n={len(ns)} p50={statistics.median(ns):.2f} "
                      f"p95={pct(ns, .95):.2f} p99={pct(ns, .99):.2f} us",
                      flush=True)
            print(f"  matched latency reduction {min(wins):.1f}% "
                  f"to {max(wins):.1f}%", flush=True)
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
