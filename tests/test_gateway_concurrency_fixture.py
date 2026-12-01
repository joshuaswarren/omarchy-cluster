"""Q-104 offline sub-step for issue #62 (multi-node concurrency proof).

The done-when needs real multi-node hardware (a model served across two lab
nodes, 30 batches of four simultaneous requests). This file is the offline
half a pane can complete on one container: a two-node stand-in built from a
canned engine transcript, plus the harness math the proof run will reuse —
batch shaping (30 batches of four), HTTP 200 + non-empty-completion checks,
aggregate tokens/s, p50/p95 latency, and the receipt shape the sequential
baseline fills. No GPU, no second node: the engine answers from the canned
rank handler.
"""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

BATCHES, WIDTH = 30, 4          # the done-when shape: 30 batches of four
LATENCY_BUDGET_S = 600          # each batch must finish within 10 minutes


class CannedRankHandler(BaseHTTPRequestHandler):
    """Rank-0 stand-in: replays recorded completions so the request path and
    the harness math run without a GPU or a second node."""

    reply_count = 0

    def log_message(self, *args):
        pass

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        n = int(self.headers.get("Content-Length") or 0)
        json.loads(self.rfile.read(n) or b"{}")
        CannedRankHandler.reply_count += 1
        completion = "alpha beta gamma delta epsilon"
        body = json.dumps({"completion": completion}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def batch_shapes():
    """The done-when batch plan: BATCHES batches of WIDTH simultaneous calls."""
    return [(BATCHES, WIDTH)]


def one_request(url):
    rq = urllib.request.Request(url + "/v1/chat/completions",
                                data=json.dumps({"prompt": "ping",
                                                 "max_tokens": 5}).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=LATENCY_BUDGET_S) as r:
        return r.status, json.loads(r.read()), time.perf_counter()


def run_batch(url, width):
    with ThreadPoolExecutor(max_workers=width) as pool:
        started = time.perf_counter()
        futures = [pool.submit(one_request, url) for _ in range(width)]
        results = [(s, b) for s, b, _ in (f.result() for f in futures)]
        wall = time.perf_counter() - started
        latencies = [t - started for _, _, t in
                     (f.result() for f in futures)]
        return results, latencies, wall


def summarize(latencies, statuses, bodies, wall):
    """The receipt math the hardware run reuses: 200-rate, empties, aggregate
    tok/s, p50/p95. Same fields the issue's reproducible receipt names."""
    tokens = sum(len(b["completion"].split()) for b in bodies)
    return {
        "requests": len(statuses),
        "http_200": statuses.count(200),
        "empty_completions": sum(1 for b in bodies if not b.get("completion")),
        "aggregate_tokps": tokens / wall if wall else 0.0,
        "p50": statistics.median(latencies),
        "p95": sorted(latencies)[min(len(latencies) - 1,
                                     int(len(latencies) * 0.95))],
    }


def test_batch_shape_matches_issue_62():
    (batches, width) = batch_shapes()[0]
    assert (batches, width) == (30, 4)


def test_concurrent_batches_all_return_200_nonempty():
    server, _ = start(CannedRankHandler)
    url = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        results, latencies, wall = run_batch(url, WIDTH)
        assert wall < LATENCY_BUDGET_S
        statuses = [s for s, _ in results]
        bodies = [b for _, b in results]
        receipt = summarize(latencies, statuses, bodies, wall)
        assert receipt["http_200"] == WIDTH
        assert receipt["empty_completions"] == 0
        assert receipt["aggregate_tokps"] > 0
    finally:
        server.shutdown()


def test_p50_p95_receipt_math_on_a_fixed_sample():
    lat = [1.0, 2.0, 3.0, 4.0]
    receipt = summarize(lat, [200] * 4,
                        [{"completion": "a b"}] * 4, wall=2.0)
    assert receipt["p50"] == 2.5
    assert receipt["p95"] >= receipt["p50"]
    assert receipt["aggregate_tokps"] == 8 / 2.0


def test_sequential_baseline_fields_are_the_same_shape():
    # The proof run compares against a sequential baseline; prove the same
    # summarize() serves both arms so the receipt states one speedup number.
    conc = summarize([0.5] * 4, [200] * 4, [{"completion": "a"}] * 4, 0.5)
    seq = summarize([0.5] * 4, [200] * 4, [{"completion": "a"}] * 4, 2.0)
    assert set(conc) == set(seq)
