#!/usr/bin/env python3
"""Matched ABBA of four-wire FakeShim receive (set TMPDIR for the sink filesystem)."""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def cell(samples):
    from omarchy_cluster.roce_ring import WireGroup
    from omarchy_cluster.roce_transport import RING_PAYLOAD
    from tools.bench_roce_zerocopy import _pair_wires

    tx, rx = _pair_wires(4, True)
    WireGroup(tx)
    receiver = WireGroup(rx)
    chunks = [bytes([i]) * RING_PAYLOAD for i in range(11)] + [b"tail"]
    expected = b"".join(chunks)
    credits = []
    original = rx[-1].shim.post_write_to

    def ack(*args):
        original(*args)
        credits.append(time.perf_counter_ns())

    rx[-1].shim.post_write_to = ack

    def post(wires):
        for k in wires:
            for i in range(k, len(chunks), len(tx)):
                tx[k]._post_chunk(chunks[i], i, len(chunks), local_idx=i // len(tx))

    def post_late(wires):
        time.sleep(0.012)
        post(wires)

    def run(late, path, executor):
        receiver.arm()
        credits.clear()
        post(range(late, len(tx)))
        pending = executor.submit(post_late, range(late)) if late else None
        cpu = time.thread_time_ns()
        start = time.perf_counter_ns()
        received = receiver.recv_file(str(path), deadline_s=2.0)
        end = time.perf_counter_ns()
        cpu = time.thread_time_ns() - cpu
        if pending:
            pending.result()
        assert received == len(expected) and path.read_bytes() == expected
        assert [wire._ack_count() for wire in tx] == [3] * 4 and len(credits) == 2
        return {
            "first_ready_credit_ms": (credits[0] - start) / 1e6,
            "receive_ms": (end - start) / 1e6,
            "receiver_cpu_ms": cpu / 1e6,
        }

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as executor:
        executor.submit(lambda: None).result()
        path = Path(tmp) / "slot.bin"
        results = {}
        for late in (0, 1, 3):
            run(late, path, executor)
            results[str(late)] = [run(late, path, executor) for _ in range(samples)]
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", type=Path, help="baseline checkout")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--cell", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell:
        print(json.dumps(cell(args.samples)))
        return
    script = Path(__file__).resolve()
    trees = {"A": args.base.resolve(), "B": script.parents[1]}
    blocks = []
    for i in range(args.blocks):
        order = "ABBA" if i % 2 == 0 else "BAAB"
        blocks.append([
            {"arm": arm, "samples": json.loads(subprocess.check_output(
                [sys.executable, str(script), "--cell", "--samples", str(args.samples)],
                cwd=trees[arm], env={**os.environ, "PYTHONPATH": str(trees[arm])}, text=True))}
            for arm in order
        ])
    medians = {
        late: {arm: {key: statistics.median([
            statistics.median([row[key] for row in c["samples"][late]])
            for block in blocks for c in block if c["arm"] == arm
        ]) for key in blocks[0][0]["samples"][late][0]} for arm in trees}
        for late in blocks[0][0]["samples"]
    }
    print(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                      "commits": {arm: subprocess.check_output(
                          ["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
                          for arm, tree in trees.items()},
                      "medians": medians, "blocks": blocks}, indent=2))


if __name__ == "__main__":
    main()
