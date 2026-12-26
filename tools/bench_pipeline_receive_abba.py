#!/usr/bin/env python3
"""Matched ABBA of real two-rank MLX-LM generation over loopback TCP.

Requires mlx-lm (plus mlx[cpu] on Linux). Run from the candidate checkout:
  python tools/bench_pipeline_receive_abba.py /path/to/baseline --cpus 20 45

Uses a seeded, untrained Llama (no checkpoint download) with real KV caches,
chunked prefill and greedy decode. Each arm starts fresh rank processes. The
receipt includes every sample and checks all tokens, logprobs and wire counts.
A separate warmed activation round trip isolates the production wire path.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import socket
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path


def activation_control(mx, group, rank, barrier, warmup, samples):
    """Ping-pong one decode-sized MLX activation; validate every receive."""
    source = (mx.arange(4096, dtype=mx.float32) + rank).reshape(1, 1, 4096)
    peer = (mx.arange(4096, dtype=mx.float32) + (1 - rank)).reshape(source.shape)
    mx.eval(source, peer)
    expected = bytes(memoryview(peer).cast("B"))
    records = []
    for i in range(warmup + samples):
        barrier.wait()
        c0, t0 = time.process_time_ns(), time.perf_counter_ns()
        received = []
        for _ in range(64):
            if rank == 0:
                group.send(source, 1)
                received.append(group.recv_like(source, 1))
            else:
                received.append(group.recv_like(source, 0))
                group.send(source, 0)
            mx.eval(received[-1])
        elapsed = [time.perf_counter_ns() - t0, time.process_time_ns() - c0]
        if any(memoryview(x).cast("B") != expected for x in received):
            raise RuntimeError(f"rank {rank}: activation bits changed on the wire")
        if i >= warmup:
            records.append(elapsed)
    return records


def rank_main(rank, port, barrier, queue, cpu, warmup, samples):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.models.llama import Model, ModelArgs

    from omarchy_cluster import roce_distributed
    from omarchy_cluster.roce_distributed import (
        connect_distributed_group,
        enable_pipeline_layers,
        install_mx_distributed,
    )

    mx.set_default_device(mx.cpu)
    mx.random.seed(18128)
    model = enable_pipeline_layers(Model(ModelArgs(
        model_type="llama", hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=64,
    )))
    mx.eval(model.parameters())
    prompt = mx.arange(33)
    mx.eval(prompt)
    with closing(connect_distributed_group(
        rank=rank, host="127.0.0.1", port=port, transport="tcp", parallel="pipeline",
        connect_wait_s=20, pipelined=True, wire_bf16=False, bcast=True,
    )) as group:
        if not group.peer_bcast or group.transport_name != "tcp":
            raise RuntimeError("expected production TCP with activation broadcast")
        patch = install_mx_distributed(group, mx_mod=mx)
        try:
            model.model.pipeline(group)
            records = []
            signatures = []
            for i in range(warmup + samples):
                barrier.wait()
                previous = group.stats.snapshot()
                c0, t0 = time.process_time_ns(), time.perf_counter_ns()
                with_steps = generate_step(prompt, model, max_tokens=33, prefill_step_size=8)
                outputs = [next(with_steps)]
                ttft = time.perf_counter_ns() - t0
                outputs.extend(with_steps)
                total, cpu_total = time.perf_counter_ns() - t0, time.process_time_ns() - c0
                if len(outputs) != 33:
                    raise RuntimeError(f"expected 33 tokens, got {len(outputs)}")
                delta = group.stats.delta(previous)
                delta.pop("comm_ms")
                digest = hashlib.sha256()
                for token, scores in outputs:
                    digest.update(int(token).to_bytes(4, "little"))
                    digest.update(memoryview(scores).cast("B"))
                signatures.append((digest.hexdigest(), delta))
                if i >= warmup:
                    records.append([ttft, total - ttft, total, cpu_total])
            if any(sig != signatures[0] for sig in signatures):
                raise RuntimeError(f"rank {rank}: generation or wire traffic changed across repeats")
            digest, delta = signatures[0]
            control = activation_control(mx, group, rank, barrier, warmup, samples)
            queue.put((rank, {"ns": records, "sha256": digest, "wire": delta,
                              "activation_64_roundtrips_ns": control,
                              "module": str(Path(roce_distributed.__file__).resolve())}))
        finally:
            patch.restore()


def run_cell(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=60)
    queue = ctx.Queue()
    ranks = [ctx.Process(target=rank_main, args=(r, port, barrier, queue, cpu,
                                                args.warmup, args.samples))
             for r, cpu in enumerate(args.cpus or [None, None])]
    for worker in ranks:
        worker.start()
    try:
        results = dict(queue.get(timeout=90) for _ in ranks)
        for worker in ranks:
            worker.join(10)
            if worker.exitcode != 0:
                raise RuntimeError(f"rank did not exit cleanly: {worker.exitcode}")
    finally:
        for worker in ranks:
            if worker.is_alive():
                worker.terminate()
                worker.join()
    if results[0]["sha256"] != results[1]["sha256"]:
        raise RuntimeError("ranks disagree on model outputs")
    print(json.dumps([results[0], results[1]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("--cpus", nargs=2, type=int, metavar=("CPU0", "CPU1"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--cell", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.blocks) < 1:
        parser.error("counts must be positive")
    if args.cpus and (not hasattr(os, "sched_getaffinity")
                      or len(set(args.cpus)) != 2
                      or not set(args.cpus) <= os.sched_getaffinity(0)):
        parser.error("--cpus requires two distinct CPUs in the Linux affinity mask")
    if args.cell:
        run_cell(args)
        return
    script = Path(__file__).resolve()
    if not args.baseline or not (args.baseline / "omarchy_cluster" / "roce_distributed.py").is_file():
        parser.error("provide a baseline checkout")
    roots = {"A": args.baseline.resolve(), "B": script.parents[1]}
    cmd = [sys.executable, str(script), "--cell", "--warmup", str(args.warmup),
           "--samples", str(args.samples)]
    if args.cpus:
        cmd += ["--cpus", *map(str, args.cpus)]
    cells = []
    expected = None
    for block in range(args.blocks):
        for arm in "ABBA" if block % 2 == 0 else "BAAB":
            env = dict(os.environ, PYTHONPATH=str(roots[arm]), OMARCHY_ROCE_NATIVE="0",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            ranks = json.loads(subprocess.check_output(cmd, cwd=roots[arm], env=env, timeout=200))
            for rank in ranks:
                if Path(rank["module"]).parents[1] != roots[arm]:
                    raise RuntimeError(f"arm {arm} imported {rank['module']}, not {roots[arm]}")
            observed = [(r["sha256"], r["wire"]) for r in ranks]
            if expected is None:
                expected = observed
            elif observed != expected:
                raise RuntimeError("ABBA arms disagree on model outputs or wire traffic")
            cells.append({"block": block, "arm": arm, "ranks": ranks})
    def report(rank, field, keys):
        return {
            key: {
                arm: statistics.median(
                    statistics.median(row[i] for row in cell["ranks"][rank][field])
                    for cell in cells if cell["arm"] == arm
                ) / 1e6
                for arm in roots
            }
            for i, key in enumerate(keys)
        }

    summary = [{
        "generation": report(rank, "ns", ("ttft_ms", "decode_32_ms", "total_ms", "cpu_total_ms")),
        "activation_64_roundtrips": report(rank, "activation_64_roundtrips_ns", ("wall_ms", "cpu_ms")),
    } for rank in range(2)]
    print(json.dumps({"cpus": args.cpus, "warmup": args.warmup, "samples": args.samples,
                      "median_of_cell_medians_by_rank": summary, "cells": cells}, indent=2))


if __name__ == "__main__":
    main()
