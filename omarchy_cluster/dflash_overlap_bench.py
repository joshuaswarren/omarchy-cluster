"""Before/after microbenchmark for pipelined edge-draft / hub-verify.

``edge_generate`` used to run its draft blocks strictly serially: draft n
tokens, POST them to the hub verifier, block on the reply, repeat. The
edge sits idle for the whole verify round trip and the hub sits idle for
the whole draft — each block costs ``draft_ms + verify_rtt_ms`` of wall
time. With ``overlap`` (default on) the verify POST runs on a worker
thread while the edge optimistically drafts the next block on the
all-accepted context, so a full-accept block costs
``max(draft_ms, verify_rtt_ms)`` — the smaller side hides completely.

This bench measures the same request through a real loopback HTTP hub in
both modes. ``--draft-ms`` and ``--verify-ms`` inject fixed sleeps into
the draft and verify functions so the round-trip arithmetic is visible;
``--reject-at N`` makes the verifier partially reject block N so the
discard-and-resume path shows up in the numbers and counters.

    python3 -m omarchy_cluster.dflash_overlap_bench \
        --draft-ms 20 --verify-ms 60 --blocks 16
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import ThreadingHTTPServer

from . import dflash_edge_hub as deh


def _serve_hub(cfg):
    deh.HubHandler.cfg = cfg
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), deh.HubHandler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def run(draft_ms, verify_ms, blocks, block_size, reject_at=None):
    """One (serial, overlap) pair over a live loopback hub; returns both results."""
    reject_at = reject_at if reject_at is not None else -1
    calls = {"n": 0}

    def verify_fn(cfg, body):
        calls["n"] += 1
        if verify_ms:
            time.sleep(verify_ms / 1e3)
        draft = list(body.get("draft_tokens") or [])
        if body.get("block_index") == reject_at and len(draft) > 1:
            keep = len(draft) // 2
            return {"accepted": keep, "verified_tokens": draft[:keep]}
        return {"accepted": len(draft), "verified_tokens": draft}

    def draft_fn(cfg, prefix_ids, n_draft):
        if draft_ms:
            time.sleep(draft_ms / 1e3)
        start = prefix_ids[-1] if prefix_ids else 0
        return {
            "draft_tokens": [start + i + 1 for i in range(n_draft)],
            "tap_blob": b"\x00" * (n_draft * cfg["tap_bytes_per_token"]),
        }

    hub, port = _serve_hub(deh.hub_cfg(verify_fn=verify_fn))
    try:
        url = f"http://127.0.0.1:{port}"
        max_tokens = blocks * (block_size - 1)
        req = {"prompt": "bench", "max_tokens": max_tokens,
               "block_size": block_size}
        results = {}
        for mode in ("serial", "overlap"):
            cfg = deh.edge_cfg(hub_verify_url=url, block_size=block_size,
                               draft_fn=draft_fn,
                               overlap=(mode == "overlap"))
            results[mode] = deh.edge_generate(cfg, req)
        return results, calls["n"]
    finally:
        hub.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy_cluster.dflash_overlap_bench")
    ap.add_argument("--draft-ms", type=float, default=20.0,
                    help="per-block draft compute to simulate")
    ap.add_argument("--verify-ms", type=float, default=60.0,
                    help="per-block hub round-trip to simulate")
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--reject-at", type=int, default=-1,
                    help="block_index that gets a partial reject")
    args = ap.parse_args(argv)

    res, verify_calls = run(args.draft_ms, args.verify_ms, args.blocks,
                            args.block_size, reject_at=args.reject_at)
    serial, overlap = res["serial"], res["overlap"]
    same = (serial.get("text") == overlap.get("text")
            and serial.get("completion_tokens")
            == overlap.get("completion_tokens"))
    print(f"blocks={args.blocks} block_size={args.block_size} "
          f"draft={args.draft_ms}ms verify={args.verify_ms}ms "
          f"reject_at={args.reject_at}")
    for mode, r in (("serial", serial), ("overlap", overlap)):
        t = r["telemetry"]
        print(f"{mode:>7}  {t['total_s'] * 1e3:8.1f} ms  "
              f"draft={t['phases'].get('draft_ms', 0):7.1f} ms  "
              f"verify={t['phases'].get('verify_ms', 0):8.1f} ms  "
              f"tok/s={r['tokps']:7.1f}  "
              f"prefetch={t['prefetch_hits']}h/{t['prefetch_misses']}m")
    ratio = serial["telemetry"]["total_s"] / max(overlap["telemetry"]["total_s"], 1e-9)
    print(f"speedup {ratio:5.2f}x  parity={'IDENTICAL' if same else 'MISMATCH'}"
          f"  verify_posts={verify_calls}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
