#!/usr/bin/env python3
"""A/B the production pipeline gather's host transport path over real TCP.

Run this same script with PYTHONPATH pointed at each checkout, on the same
host, e.g. PYTHONPATH=/path/to/base python tools/bench_pipeline_gather.py.
This times the shared packed-byte path before MLX materializes the result;
it does not measure end-to-end inference or a physical RoCE link.
"""
import argparse
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def measure(world, nbytes, warmup, iterations):
    from omarchy_cluster.roce_bench import TcpTensorChannel
    from omarchy_cluster.roce_distributed import PipelineGroup, TensorDistributedGroup

    sockets = []
    hops = [{} for _ in range(world)]
    groups = []
    try:
        for rank in range(world - 1):
            with socket.create_server(("127.0.0.1", 0)) as listener:
                listener.settimeout(10)
                left = socket.create_connection(listener.getsockname(), timeout=10)
                sockets.append(left)
                right, _ = listener.accept()
                sockets.append(right)
                right.settimeout(10)
            hops[rank][rank + 1] = TensorDistributedGroup(
                TcpTensorChannel(left, ack=False), rank=0, transport_name="tcp", native=False)
            hops[rank + 1][rank] = TensorDistributedGroup(
                TcpTensorChannel(right, ack=False), rank=1, transport_name="tcp", native=False)
        groups = [PipelineGroup(rank, world, hops[rank]) for rank in range(world)]
        pattern = bytes(range(256))
        inputs = [memoryview(((pattern[rank:] + pattern[:rank]) * ((nbytes + 255) // 256))[:nbytes])
                  for rank in range(world)]
        expected = b"".join(inputs)
        start = threading.Barrier(world, timeout=15)

        def worker(rank):
            gather = groups[rank]._gather_bytes
            src = inputs[rank]
            if gather(src) != expected:
                raise AssertionError(f"rank {rank} warmup result differs")
            for _ in range(warmup - 1):
                gather(src)
            start.wait()
            t0 = time.perf_counter_ns()
            for _ in range(iterations):
                gathered = gather(src)
            t1 = time.perf_counter_ns()
            if gathered != expected:
                raise AssertionError(f"rank {rank} timed result differs")
            return t0, t1

        with ThreadPoolExecutor(max_workers=world) as pool:
            timings = list(pool.map(worker, range(world)))
        return (max(t1 for _, t1 in timings) - min(t0 for t0, _ in timings)) / iterations / 1e3
    finally:
        for group in groups:
            group.close()
        for sock in sockets:
            sock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=4)
    # 4096-wide fp32 decode, 256-token Q6 and 128-token bf16 prefills.
    parser.add_argument("--bytes", type=int, nargs="+", default=[16384, 212992, 1048576])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    if not 2 <= args.ranks <= 256 or min(*args.bytes, args.warmup, args.iterations) < 1:
        parser.error("need 2–256 ranks and positive byte counts, warmup and iterations")
    print(json.dumps({"ranks": args.ranks, "transport": "tcp-loopback", "app_ack": False,
                      "warmup": args.warmup, "iterations": args.iterations,
                      "microseconds_per_gather": {
                          n: measure(args.ranks, n, args.warmup, args.iterations) for n in args.bytes
                      }}, indent=2))


if __name__ == "__main__":
    main()
