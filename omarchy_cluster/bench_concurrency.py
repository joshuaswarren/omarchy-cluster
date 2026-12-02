"""Issue #62 offline sub-step: the multi-node concurrency receipt harness.

Runs N batches of K simultaneous OpenAI-compatible chat requests against
a gateway URL and emits the receipt the issue's Done-when names:
every request HTTP 200 with a non-empty completion, aggregate tokens/s,
p50/p95 latency, error count, and a sequential baseline for contrast.

The harness takes only a URL — offline it runs against a stub engine
behind the real gateway handler (tests/test_bench_concurrency.py), and
on hardware the same command produces the multi-node receipt.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

REQ_TIMEOUT = 600


def _post_chat(gateway, prompt, max_tokens):
    """One chat request. Returns (status, latency_s, completion_tokens, text_len, error)."""
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(gateway.rstrip("/") + "/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return (e.code, time.perf_counter() - t0, 0, 0, str(e))
    except Exception as e:  # noqa: BLE001 - a hung/refused engine is a receipt error, not a crash
        return (0, time.perf_counter() - t0, 0, 0, str(e))
    lat = time.perf_counter() - t0
    try:
        text = res["choices"][0]["message"]["content"]
        tokens = res["usage"]["completion_tokens"]
    except (KeyError, IndexError, TypeError):
        return (200, lat, 0, 0, "malformed reply: %r" % (res,))
    return (200, lat, tokens, len(text), None)


def run_batches(gateway, batches, width, prompt, max_tokens, sequential=0):
    """Run `batches` rounds of `width` simultaneous requests, plus an optional
    sequential warmup baseline. Returns the issue-#62 receipt dict."""
    baseline = []
    for _ in range(sequential):
        baseline.append(_post_chat(gateway, prompt, max_tokens))

    rows = []
    wall0 = time.perf_counter()
    for _ in range(batches):
        results = [None] * width

        def fire(i):
            results[i] = _post_chat(gateway, prompt, max_tokens)

        threads = [threading.Thread(target=fire, args=(i,), daemon=True)
                   for i in range(width)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rows.extend(results)
    wall = time.perf_counter() - wall0

    lats = sorted(r[1] for r in rows)
    tokens = sum(r[2] for r in rows)
    errors = [r for r in rows if r[0] != 200 or r[4] or r[3] == 0]
    ok = [r for r in rows if r[0] == 200 and not r[4] and r[3] > 0]
    base_lats = sorted(r[1] for r in baseline) if baseline else []

    def pct(xs, q):
        return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else None

    return {
        "gateway": gateway,
        "batches": batches,
        "width": width,
        "requests": len(rows),
        "ok": len(ok),
        "errors": len(errors),
        "error_kinds": sorted({str(r[4] or r[0]) for r in errors}),
        "aggregate_tokens": tokens,
        "aggregate_tokens_per_s": round(tokens / wall, 2) if wall > 0 else 0,
        "wall_s": round(wall, 3),
        "p50_s": round(pct(lats, 0.50) or 0, 3),
        "p95_s": round(pct(lats, 0.95) or 0, 3),
        "baseline_sequential": {
            "requests": len(baseline),
            "p50_s": round(pct(base_lats, 0.50) or 0, 3),
            "p95_s": round(pct(base_lats, 0.95) or 0, 3),
            "tokens": sum(r[2] for r in baseline),
        },
        "verdict": ("pass" if len(ok) == len(rows) and wall < 600 * batches
                    else "fail"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy-cluster bench-concurrency")
    ap.add_argument("--gateway", required=True, help="gateway base URL, e.g. http://127.0.0.1:8090")
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--prompt", default="Say hello in one sentence.")
    ap.add_argument("--sequential", type=int, default=4,
                    help="sequential baseline requests before the burst (default 4)")
    ap.add_argument("--out", help="write the receipt JSON here instead of stdout")
    args = ap.parse_args(argv)
    if args.batches < 1 or args.width < 1:
        ap.error("--batches and --width must be at least 1")
    receipt = run_batches(args.gateway, args.batches, args.width,
                          args.prompt, args.max_tokens, args.sequential)
    out = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(out)
    else:
        sys.stdout.write(out)
    return 0 if receipt["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
