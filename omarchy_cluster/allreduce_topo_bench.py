"""Matched latency A/B: ring vs tree allreduce across sizes, on the same
injected-cost fabric the planner prices.

Every rank runs on a thread over InprocFabric endpoints whose per-hop
cost is the model the planner uses — latency_s fixed plus n*8/wire_bps —
so the measured wall directly tests the selector: report prints the
model's estimate next to the measured wall for both shapes at each size,
the model's crossover_bytes, and where the measured walls actually
cross. run_arm takes any {peer: channel} fabric, so the same numbers run
against real pairwise links.

    python -m omarchy_cluster.allreduce_topo_bench --ranks 4 \
        --alpha-us 45 --gbps 20 --sizes 4096,65536,262144,1048576
"""

import argparse
import threading
import time
from array import array

from .allreduce_topo import (InprocFabric, crossover_bytes,
                             explicit_metrics, plan_allreduce,
                             ring_allreduce, ring_order, spanning_tree,
                             tree_allreduce)


def full_mesh_metrics(ranks, alpha_us, gbps):
    """A uniform measured edge set — every pair live at the same cost."""
    out = {}
    for i, a in enumerate(ranks):
        for b in ranks[i + 1:]:
            out[(a, b)] = (alpha_us, gbps)
    return explicit_metrics(out)


def run_shape(kind, plan, ranks, fabric, elems):
    """One allreduce over the fabric's endpoints; every rank's buffer
    starts as its own contribution and must end equal to the sum."""
    ends = {r: fabric.endpoint(r) for r in ranks}
    bufs = {}
    for r in ranks:
        buf = array("f", [(r + 1) * 0.25] * elems)
        bufs[r] = buf
    total = sum(r + 1 for r in ranks) * 0.25
    errs = []

    def worker(r):
        try:
            if kind == "ring":
                ring_allreduce(ends[r], r, plan["order"], bufs[r])
            else:
                tree_allreduce(ends[r], r, plan["tree"], bufs[r])
        except Exception as e:  # noqa: BLE001 - surfaced to the caller
            errs.append((r, e))

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(r,), daemon=True)
               for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120.0)
    wall = time.monotonic() - t0
    if errs:
        raise errs[0][1]
    ok = all(abs(v - total) < 1e-3
             for r in ranks for v in bufs[r][: min(8, elems)])
    return {"wall_s": wall, "posts": fabric.posts, "sums_ok": ok}


def run_size(elems, ranks, metrics, alpha_us, wire_bps):
    """Both shapes at one size on separate identical fabrics; returns the
    report row."""
    nbytes = elems * 4
    plan = plan_allreduce(nbytes, ranks, metrics)
    if plan is None:
        return None
    order = ring_order(ranks, metrics)
    tree = spanning_tree(ranks, metrics)
    rows = {}
    for kind in ("ring", "tree"):
        sub = {"kind": kind, "order": order, "tree": tree}
        if sub["order"] is None and kind == "ring":
            rows[kind] = {"wall_s": None, "posts": None, "sums_ok": None}
            continue
        if sub["tree"] is None and kind == "tree":
            rows[kind] = {"wall_s": None, "posts": None, "sums_ok": None}
            continue
        fabric = InprocFabric(latency_s=alpha_us / 1e6, wire_bps=wire_bps)
        rows[kind] = run_shape(kind, sub, ranks, fabric, elems)
    return {"elems": elems, "nbytes": nbytes, "picked": plan["kind"],
            "est_us": plan["est_us"],
            "ring_us": plan["alts"]["ring_us"],
            "tree_us": plan["alts"]["tree_us"],
            "measured": rows}


def format_report(rows, xover):
    out = ["   bytes  picked   est_ring_us   est_tree_us   wall_ring_ms   "
           "wall_tree_ms  posts_r  posts_t  ok"]
    for r in rows:
        if r is None:
            continue
        m = r["measured"]
        wr = m["ring"]["wall_s"]
        wt = m["tree"]["wall_s"]
        pr = m["ring"]["posts"]
        pt = m["tree"]["posts"]
        ok = m["ring"]["sums_ok"] and m["tree"]["sums_ok"]
        out.append("%8d  %5s %13.1f %13.1f %13.2f %13.2f %8s %8s %4s" % (
            r["nbytes"], r["picked"],
            r["ring_us"] if r["ring_us"] is not None else float("nan"),
            r["tree_us"] if r["tree_us"] is not None else float("nan"),
            wr * 1e3 if wr is not None else float("nan"),
            wt * 1e3 if wt is not None else float("nan"),
            pr, pt, ok))
    out.append("model crossover: %d bytes" % (xover,))
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="ring vs tree allreduce latency A/B on an "
                    "injected-cost fabric")
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--alpha-us", type=float, default=45.0,
                   help="fixed per-hop cost each fabric send sleeps")
    p.add_argument("--gbps", type=float, default=20.0,
                   help="wire rate each fabric send sleeps against")
    p.add_argument("--sizes", type=str,
                   default="4096,16384,65536,262144,1048576",
                   help="comma-separated element counts (f32)")
    args = p.parse_args(argv)
    ranks = list(range(args.ranks))
    metrics = full_mesh_metrics(ranks, args.alpha_us, args.gbps)
    wire_bps = args.gbps * 1e9
    rows = [run_size(int(s), ranks, metrics, args.alpha_us, wire_bps)
            for s in args.sizes.split(",")]
    print(format_report(rows, crossover_bytes(ranks, metrics)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
