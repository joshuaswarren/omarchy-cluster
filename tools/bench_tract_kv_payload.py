#!/usr/bin/env python3
"""ABBA of real file-backed TraCT KV handoffs via separate region mappings.

python3 tools/bench_tract_kv_payload.py --baseline <trusted-commit> --mib 1 8 32
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import importlib.util
import random
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import tract

SLOT = "slot.bin"


def _load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True, timeout=10,
    ).strip()
    path = directory / "tract_baseline.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:omarchy_cluster/tract.py"], cwd=ROOT, timeout=10))
    spec = importlib.util.spec_from_file_location("omarchy_cluster._tract_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _region(module, path, size, chunk):
    with ExitStack() as stack:
        def keep(region):
            stack.callback(region._file.close)
            stack.callback(region.mem._dev.close)
            return region

        manager_region = keep(module.Region.create(str(path), n_nodes=3, n_dir=16,
                                                   n_chunks=2 * ((size + chunk - 1) // chunk) + 8,
                                                   chunk_size=chunk))
        writer_region = keep(module.Region.open(str(path)))
        reader_region = keep(module.Region.open(str(path)))
        manager = module.LockManager(manager_region, poll_s=0.0001)
        manager.start()
        try:
            yield writer_region, module.Node(writer_region, 1), reader_region, module.Node(reader_region, 2)
        finally:
            manager.stop()
            manager.join(5)


def _measure(module, peers, src, dest, size, digest):
    writer_region, writer, reader_region, reader = peers
    start = time.perf_counter()
    sent = module.kv_publish_file(writer_region, writer, SLOT, str(src))
    stored, received = module.kv_fetch_file(reader_region, reader, SLOT, str(dest))
    elapsed = time.perf_counter() - start
    filecmp.clear_cache()
    if (sent, stored, received) != (digest, size, digest) or not filecmp.cmp(src, dest, shallow=False):
        raise RuntimeError("KV payload mismatch")
    return elapsed * 1000


def _run_size(directory, baseline, mib, args):
    size, chunk = mib << 20, args.chunk_kib << 10
    rng = random.Random(11 + mib)
    seed = rng.randbytes(1 << 20)
    paths = [directory / f"input-{version}.bin" for version in range(2)]
    digests = []
    for version, path in enumerate(paths):
        digest = hashlib.sha256()
        with path.open("wb") as stream:
            for i in range(mib):
                block = bytes([version]) + seed[1:] if i == 0 else seed
                stream.write(block)
                digest.update(block)
        digests.append(digest.hexdigest())

    with ExitStack() as stack:
        engines = [baseline, tract]
        regions = [stack.enter_context(_region(mod, directory / f"arm-{i}-{mib}.region", size, chunk))
                   for i, mod in enumerate(engines)]
        dest = directory / "restored.bin"

        def run(arm, version):
            return _measure(engines[arm], regions[arm], paths[version], dest, size, digests[version])

        run(0, 1)
        run(1, 1)
        old, new, savings = [], [], []
        for _ in range(args.rounds):
            a, b, c, d = (run(arm, version) for arm, version in ((0, 0), (1, 0), (1, 1), (0, 1)))
            old.extend((a, d))
            new.extend((b, c))
            savings.append(100 * (1 - (b + c) / (a + d)))
        print(f"{mib:>3} MiB: {statistics.median(old):.2f} -> {statistics.median(new):.2f} ms; "
              f"{statistics.median(savings):.1f}% matched median reduction ({args.rounds} ABBA blocks); exact bytes",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="trusted ref containing the original TraCT path")
    parser.add_argument("--mib", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--chunk-kib", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(*args.mib, args.chunk_kib, args.rounds) < 1:
        parser.error("sizes and rounds must be positive")
    with tempfile.TemporaryDirectory(prefix="tract-kv-handoff-") as temp:
        directory = Path(temp)
        baseline = _load_baseline(args.baseline, directory)
        for mib in args.mib:
            _run_size(directory, baseline, mib, args)


if __name__ == "__main__":
    main()
