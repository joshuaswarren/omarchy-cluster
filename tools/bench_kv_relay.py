#!/usr/bin/env python3
"""Matched ABBA on two real agent HTTPS endpoints on loopback; no model or RDMA.

Run from a checkout with the candidate installed in the working tree:
    python tools/bench_kv_relay.py --baseline <base-commit> --mib 16 64 128 --rounds 5
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import importlib.util
import multiprocessing as mp
import random
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import agent, joint_engine, tls

TOKEN = "local-kv-relay-benchmark"
NAME = "slot.bin"


def _serve(directory, ready):
    agent.KV_DIR = str(directory)
    agent.cluster_token.read = lambda: TOKEN
    with ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler) as server:
        cert_dir = str(directory / "tls")
        server.socket = tls.server_context(cert_dir).wrap_socket(server.socket, server_side=True)
        pin = tls.fingerprint(str(directory / "tls" / tls.CERT_NAME))
        ready.send((server.server_port, pin))
        ready.close()
        server.serve_forever()


@contextmanager
def _endpoint(directory):
    ctx = mp.get_context("spawn")
    incoming, outgoing = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_serve, args=(directory, outgoing), daemon=True)
    process.start()
    outgoing.close()
    try:
        if not incoming.poll(10):
            raise TimeoutError("HTTPS agent did not start")
        yield incoming.recv()
    finally:
        incoming.close()
        if process.is_alive():
            process.terminate()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join(10)
        process.close()


def _baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{commit}:omarchy_cluster/joint_engine.py"], cwd=ROOT, timeout=10,
    )
    path = directory / "joint_engine_baseline.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("omarchy_cluster._relay_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure(src_path, dst_path, size, digest, module, ports):
    src, dst = [module.AgentKv("127.0.0.1", port) for port in ports]
    result = module.transport_kv(NAME, src, dst, timeout=20)
    if (result["bytes"], result["sha256"], result["sha_verified"]) != (size, digest, True):
        raise RuntimeError(f"unexpected handoff result: {result!r}")
    # Exact file parity outside the timed handoff, not just matching size or metadata.
    filecmp.clear_cache()
    if not filecmp.cmp(src_path, dst_path, shallow=False):
        raise RuntimeError("slot bytes differ")
    return result["seconds"] * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted git ref for the old joint_engine.py")
    parser.add_argument("--mib", type=int, nargs="+", default=[16, 64, 128])
    parser.add_argument("--rounds", type=int, default=5, help="matched ABBA blocks per size")
    args = parser.parse_args()
    if args.rounds < 1 or min(args.mib) < 1:
        parser.error("sizes and rounds must be positive")
    block = random.Random(2026).randbytes(1 << 20)
    with tempfile.TemporaryDirectory(prefix="kv-relay-bench-") as tmp, ExitStack() as stack:
        baseline = _baseline(args.baseline, Path(tmp))
        src_dir, dst_dir = Path(tmp) / "src", Path(tmp) / "dst"
        src_dir.mkdir()
        dst_dir.mkdir()
        endpoints = [stack.enter_context(_endpoint(path)) for path in (src_dir, dst_dir)]
        pins = dict(endpoints)
        stack.enter_context(patch.object(joint_engine.client.pins, "lookup", side_effect=lambda _, port: pins[port]))
        stack.enter_context(patch.object(joint_engine.client.cluster_token, "read", return_value=TOKEN))
        src_path, dst_path = src_dir / NAME, dst_dir / NAME
        for mib in args.mib:
            digest = hashlib.sha256()
            with src_path.open("wb") as f:
                for _ in range(mib):
                    f.write(block)
                    digest.update(block)
            run = partial(_measure, src_path, dst_path, mib << 20, digest.hexdigest(), ports=pins)
            run(baseline)
            run(joint_engine)
            old, new, savings = [], [], []
            for _ in range(args.rounds):
                a1, b1, b2, a2 = (run(mod) for mod in (baseline, joint_engine, joint_engine, baseline))
                old.extend((a1, a2))
                new.extend((b1, b2))
                savings.append(100 * (1 - (b1 + b2) / (a1 + a2)))
            print(f"{mib:>4} MiB: staged {statistics.median(old):.2f} ms; streamed {statistics.median(new):.2f} ms; "
                  f"matched median reduction {statistics.median(savings):.1f}% ({args.rounds} ABBA blocks); exact bytes",
                  flush=True)


if __name__ == "__main__":
    main()
