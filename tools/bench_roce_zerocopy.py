#!/usr/bin/env python3
"""Matched ABBA microbenchmark: zero-copy MR-view framing vs copy-based framing
on RoceLink (windowed) and 2-wire WireGroup KV-slot file transfers.

Both arms drive the identical FakeShim wire over identical temp files in
alternating ABBA rounds, measuring wall latency, throughput (GiB/s), and
tracemalloc heap allocation bytes.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import roce_ring, roce_transport
from omarchy_cluster.roce_transport import RoceLink


class _LegacyCopyShim:
    """Adapter hiding buffer_view so RoceLink takes the pre-optimization
    f.read + frame_chunk + write_local / shim.read + unframe_chunk copy path."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name == "buffer_view":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _pair_wires(wires, zero_copy):
    links_a, links_b = [], []
    for k in range(wires):
        a = roce_transport.FakeShim(qp=10 + 2 * k)
        b = roce_transport.FakeShim(qp=11 + 2 * k)
        a.open()
        b.open()
        a.peer = b
        b.peer = a
        sa = a if zero_copy else _LegacyCopyShim(a)
        sb = b if zero_copy else _LegacyCopyShim(b)
        la = RoceLink(sa, "sender", ring=True)
        lb = RoceLink(sb, "receiver", ring=True)
        la.connect(lb.info)
        lb.connect(la.info)
        links_a.append(la)
        links_b.append(lb)
    return links_a, links_b


def _run_once(src, dst, wires, zero_copy):
    la, lb = _pair_wires(wires, zero_copy)
    if wires == 1:
        tx, rx = la[0], lb[0]
        rx.recv_arm()
        send_fn = lambda: tx.send_file(src, rx.info, 60.0)
        recv_fn = lambda: rx.recv_file(dst, 60.0)
    else:
        ga, gb = roce_ring.WireGroup(la), roce_ring.WireGroup(lb)
        gb.arm()
        send_fn = lambda: ga.send_file(src, 60.0)
        recv_fn = lambda: gb.recv_file(dst, 60.0)

    errs = []

    def worker():
        try:
            send_fn()
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    tracemalloc.start()
    t0 = time.perf_counter()
    th = threading.Thread(target=worker)
    th.start()
    written = recv_fn()
    th.join(60.0)
    dt = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if errs:
        raise errs[0]
    return dt, peak, written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size-mb", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--wires", type=int, default=2)
    args = ap.parse_args(argv)

    nbytes = args.size_mb << 20
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "slot.bin")
        dst = os.path.join(td, "out.bin")
        with open(src, "wb") as f:
            f.write(os.urandom(nbytes))

        # Warm up
        _run_once(src, dst, args.wires, False)
        _run_once(src, dst, args.wires, True)

        legacy_ms, zc_ms = [], []
        legacy_peak, zc_peak = [], []
        for r in range(args.rounds):
            order = (False, True) if r % 2 == 0 else (True, False)
            for zc in order:
                dt, peak, written = _run_once(src, dst, args.wires, zc)
                assert written == nbytes
                if zc:
                    zc_ms.append(dt * 1e3)
                    zc_peak.append(peak)
                else:
                    legacy_ms.append(dt * 1e3)
                    legacy_peak.append(peak)

        med_leg = statistics.median(legacy_ms)
        med_zc = statistics.median(zc_ms)
        leg_gibs = (nbytes / (1 << 30)) / (med_leg / 1e3)
        zc_gibs = (nbytes / (1 << 30)) / (med_zc / 1e3)
        print(
            f"wires={args.wires} size={args.size_mb}MiB rounds={args.rounds}\n"
            f"  legacy copy-path: median={med_leg:.2f} ms ({leg_gibs:.2f} GiB/s) "
            f"peak_alloc={statistics.median(legacy_peak) / (1 << 20):.2f} MiB\n"
            f"  zero-copy MR:     median={med_zc:.2f} ms ({zc_gibs:.2f} GiB/s) "
            f"peak_alloc={statistics.median(zc_peak) / (1 << 20):.2f} MiB\n"
            f"  speedup={med_leg / med_zc:.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
