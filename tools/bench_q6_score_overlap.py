#!/usr/bin/env python3
"""Compare full Q6 gather, serial panels, and overlapped panels plus score GEMM.

On two fleet hosts, run rank 0 with --host <bind-IP> and rank 1 with
--host <rank-0-IP>, both with --transport roce --device gpu and the same
shape options. Use distinct processes on one host for the TCP/CPU control.
Times are for the collective + score head, not full-model inference.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omarchy_cluster import q6_score, roce_distributed, wire  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", required=True, type=int, choices=(0, 1))
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=19495)
    parser.add_argument("--transport", choices=("tcp", "roce"), default="tcp")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.tokens <= q6_score.PANEL_ROWS or min(args.hidden, args.vocab) < 2 or args.rounds < 1:
        parser.error("need multiple panels, hidden/vocab >= 2 and at least one round")

    import mlx.core as mx
    import numpy as np

    mx.set_default_device(getattr(mx, args.device))
    mx.random.seed(100 + args.rank)
    x = mx.random.normal((1, args.tokens, args.hidden))
    if args.rank == 0:
        weight = mx.random.normal((args.hidden, args.vocab)) / args.hidden ** 0.5
        targets = mx.arange(args.tokens - 1) % args.vocab
        mx.eval(x, weight, targets)

        def consume(h, start):
            stop = min(start + h.shape[1], args.tokens - 1)
            if stop == start:
                return None
            h = h[:, :stop - start]
            logits = (h * mx.rsqrt(mx.mean(mx.square(h), axis=-1, keepdims=True) + 1e-6) @ weight)[0]
            return mx.logsumexp(logits, axis=-1) - mx.take_along_axis(
                logits, targets[start:stop, None], axis=-1)[:, 0]
    else:
        mx.eval(x)
        consume = None

    os.environ[q6_score.OVERLAP_ENV] = "1"
    os.environ[wire.WIRE_ENV] = "q6"
    group = roce_distributed.connect_distributed_group(
        rank=args.rank, host=args.host, port=args.port, transport=args.transport,
        parallel="pipeline", bcast=False, connect_wait_s=25)
    try:
        if not group.q6_score_overlap:
            raise RuntimeError("peer did not negotiate Q6 panel exchange")

        def run(mode):
            rows = args.tokens if mode == "full_q6" else q6_score.PANEL_ROWS
            parts = q6_score.gather_project(
                x, mx, group._gather_raw_into, consume, rows=rows, overlap=mode == "overlap")
            if not parts:
                return None
            result = mx.concatenate(parts)
            mx.eval(result)
            return result

        modes = ("full_q6", "serial_panels", "overlap")
        reference = run(modes[0])
        for mode in modes[1:]:
            actual = run(mode)
            if args.rank == 0:
                np.testing.assert_allclose(np.asarray(actual), np.asarray(reference), rtol=2e-4, atol=2e-4)
        samples = {mode: [] for mode in modes}
        for i in range(args.rounds):
            for mode in modes[i % 3:] + modes[:i % 3]:
                start = time.perf_counter()
                run(mode)
                samples[mode].append(1000 * (time.perf_counter() - start))
        if args.rank == 0:
            med = {mode: statistics.median(samples[mode]) for mode in modes}
            print(json.dumps({"transport": group.transport_name, "device": args.device,
                              "tokens": args.tokens, "hidden": args.hidden, "vocab": args.vocab,
                              "panel_rows": q6_score.PANEL_ROWS, "rounds": args.rounds,
                              "ms_median": med, "samples_ms": samples,
                              "full_q6_over_overlap": med["full_q6"] / med["overlap"],
                              "serial_over_overlap": med["serial_panels"] / med["overlap"]}, indent=2))
    finally:
        group.close()


if __name__ == "__main__":
    main()
