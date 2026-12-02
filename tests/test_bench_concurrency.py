"""Issue #62 offline sub-step: the concurrency receipt harness runs the
issue's 30x4 shape (scaled down here) against the real gateway handler
fronting a stub engine — no multi-node hardware needed. The same
`bench_concurrency` module takes a gateway URL, so the two-node run
reuses it unchanged."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import bench_concurrency
from omarchy_cluster.gateway import Gateway, Slots


@pytest.fixture
def stack(monkeypatch):
    """Gateway handler bound on loopback, fronting a stub engine."""
    engines = []

    class Engine(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _json(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json(200, {"engine": "stub", "model": "stub-model"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            msgs = req.get("messages") or [{}]
            if req.get("prompt") == "engine-500" or msgs[0].get("content") == "engine-500":
                return self._json(500, {"error": "engine down"})
            self._json(200, {"text": "stub reply",
                             "prompt_tokens": 3,
                             "completion_tokens": req.get("max_tokens", 8),
                             "prefill_ms": 1.0, "decode_ms": 2.0,
                             "tokps": 40.0, "finish_reason": "stop"})

    engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=engine.serve_forever, daemon=True).start()

    Gateway.engine = "http://127.0.0.1:%d" % engine.server_address[1]
    Gateway.slots = Slots(4)
    Gateway._running = 0
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=gateway.serve_forever, daemon=True).start()

    url = "http://127.0.0.1:%d" % gateway.server_address[1]
    # token-free path: gateway auth is satisfied by loopback peer check
    yield url
    gateway.shutdown(); gateway.server_close()
    engine.shutdown(); engine.server_close()


def test_batch_receipt_counts_ok_errors_and_latencies(stack):
    receipt = bench_concurrency.run_batches(stack, batches=3, width=4,
                                            prompt="hi", max_tokens=8,
                                            sequential=2)
    assert receipt["requests"] == 12
    assert receipt["ok"] == 12
    assert receipt["errors"] == 0
    assert receipt["aggregate_tokens"] == 12 * 8
    assert receipt["aggregate_tokens_per_s"] > 0
    assert receipt["p50_s"] > 0 and receipt["p95_s"] >= receipt["p50_s"]
    assert receipt["baseline_sequential"]["requests"] == 2
    assert receipt["baseline_sequential"]["tokens"] == 16
    assert receipt["verdict"] == "pass"


def test_engine_failures_land_in_error_kinds_and_fail_the_verdict(stack):
    receipt = bench_concurrency.run_batches(stack, batches=2, width=2,
                                            prompt="engine-500",
                                            max_tokens=8, sequential=0)
    assert receipt["ok"] == 0
    assert receipt["errors"] == 4
    assert receipt["error_kinds"]
    assert receipt["verdict"] == "fail"


def test_cli_writes_the_receipt_file(stack, tmp_path):
    out = tmp_path / "receipt.json"
    rc = bench_concurrency.main(["--gateway", stack, "--batches", "1",
                                 "--width", "2", "--sequential", "0",
                                 "--out", str(out)])
    assert rc == 0
    receipt = json.loads(out.read_text())
    assert receipt["batches"] == 1 and receipt["width"] == 2
    assert receipt["verdict"] == "pass"
