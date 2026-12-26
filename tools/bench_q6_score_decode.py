#!/usr/bin/env python3
"""Matched ABBA for live Q6 score panels over two-process loopback TCP with MLX CPU.

python3 tools/bench_q6_score_decode.py --baseline <trusted-commit> --tokens 128 512
"""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing as mp
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import q6_score, roce_bench, roce_distributed


def _stage_baseline(ref, directory):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    for name in ("wire", "q6_score"):
        (directory / f"{name}.py").write_bytes(subprocess.check_output(
            ["git", "show", f"{sha}:omarchy_cluster/{name}.py"], cwd=ROOT, timeout=10,
        ))


def _load_baseline(directory):
    modules = []
    for name in ("wire", "q6_score"):
        spec = importlib.util.spec_from_file_location(f"omarchy_cluster._baseline_{name}", directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    baseline_wire, baseline_score = modules
    baseline_score.wire = baseline_wire
    return baseline_score


def _rank_samples(rank, sock, directory, args):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    mx.random.seed(64 + rank)
    sock.settimeout(None)
    baseline = _load_baseline(directory)
    group = roce_distributed.TensorDistributedGroup(roce_bench.TcpTensorChannel(sock, ack=False),
                                                    rank, transport_name="tcp", native=False)
    weight = mx.random.normal((args.hidden, args.project)) if rank == 0 and args.project else None
    if weight is not None:
        mx.eval(weight)

    def consume(h, _start):
        return h if weight is None else h @ weight

    sink = consume if rank == 0 else None
    report = {}
    for tokens in args.tokens:
        x = mx.random.normal((1, tokens, args.hidden)).astype(getattr(mx, args.dtype))
        if weight is not None:
            weight = weight.astype(x.dtype)
        mx.eval(x)

        def run(module, x=x):
            start = time.perf_counter_ns()
            parts = module.gather_project(x, mx, group._gather_raw_into, sink, rows=args.panel_rows)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            return elapsed, tuple(bytes(memoryview(mx.view(part, mx.uint8))) for part in parts)

        _, expected = run(baseline)
        if rank == 0 and len(expected) != (tokens + args.panel_rows - 1) // args.panel_rows:
            raise RuntimeError("reference did not produce the expected Q6 score panels")
        if run(q6_score)[1] != expected:
            raise RuntimeError("warmup changed score-input bits")
        phases = []
        for _ in range(args.rounds):
            for mod in (baseline, q6_score, q6_score, baseline):
                samples = []
                for _ in range(args.iters):
                    millis, actual = run(mod)
                    if actual != expected:
                        raise RuntimeError(f"rank {rank}, {tokens} tokens: Q6 score panel bits differ")
                    samples.append(millis)
                phases.append(samples)
        report[tokens] = phases
    return report


def _worker(rank, listener, address, directory, args, output):
    try:
        if rank == 0:
            with listener:
                listener.settimeout(15)
                sock, _ = listener.accept()
        else:
            sock = socket.create_connection(address, timeout=15)
        with sock:
            output.send(_rank_samples(rank, sock, directory, args))
    finally:
        output.close()


def _run(directory, args):
    ctx = mp.get_context("spawn")
    children = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        address = listener.getsockname()
        try:
            for rank in (0, 1):
                recv, send = ctx.Pipe(duplex=False)
                worker = ctx.Process(target=_worker, args=(rank, listener if rank == 0 else None,
                                                           address, directory, args, send))
                worker.start()
                send.close()
                children.append((worker, recv))
            results = []
            for _, recv in children:
                if not recv.poll(90):
                    raise TimeoutError("Q6 rank did not finish")
                results.append(recv.recv())
        finally:
            for worker, recv in children:
                recv.close()
                worker.join(2)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
                worker.close()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the prior Q6 score path")
    ap.add_argument("--tokens", nargs="+", type=int, default=[128, 512])
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    ap.add_argument("--panel-rows", type=int, default=q6_score.PANEL_ROWS)
    ap.add_argument("--project", type=int, default=0, help="optional output width for a rowwise matmul")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    if min(*args.tokens, args.panel_rows, args.rounds, args.iters) < 1 or args.project < 0 or args.hidden < 2:
        ap.error("need positive dimensions/rounds and hidden >= 2")
    with tempfile.TemporaryDirectory(prefix="q6-score-decode-") as tmp:
        directory = Path(tmp)
        _stage_baseline(args.baseline, directory)
        r0, r1 = _run(directory, args)
    for tokens in args.tokens:
        phases = [list(map(max, a, b)) for a, b in zip(r0[tokens], r1[tokens])]
        old, new, paired = [], [], []
        for start in range(0, len(phases), 4):
            a, b, c, d = phases[start:start + 4]
            old.extend(a + d)
            new.extend(b + c)
            paired.append(100 * (1 - statistics.median(b + c) / statistics.median(a + d)))
        print(f"{tokens}x{args.hidden} {args.dtype}, projection={args.project}: "
              f"{statistics.median(old):.3f} -> {statistics.median(new):.3f} ms; "
              f"{statistics.median(paired):.1f}% matched reduction ({args.rounds} ABBA blocks); exact output bits",
              flush=True)


if __name__ == "__main__":
    main()
