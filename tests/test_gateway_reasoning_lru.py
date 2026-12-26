"""Gateway wiring for ReasoningLRU on /v1/chat/completions."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, ClassVar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import reasoning_lru
from omarchy_cluster.gateway import Gateway
from omarchy_cluster.reasoning_lru import ReasoningLRU


class CaptureEngine(BaseHTTPRequestHandler):
    last_body: ClassVar[dict[str, Any] | None] = None

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            return
        if self.path == "/status":
            body = json.dumps({"model": "omarchy-cluster"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        CaptureEngine.last_body = json.loads(self.rfile.read(n))
        body = json.dumps({"text": "ok", "prompt_tokens": 1, "completion_tokens": 1,
                           "prefill_ms": 1, "decode_ms": 1, "tokps": 1, "finish_reason": "stop"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _servers():
    engine = ThreadingHTTPServer(("127.0.0.1", 0), CaptureEngine)
    engine.daemon_threads = True
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    gw = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    gw.daemon_threads = True
    Gateway.engine = f"http://127.0.0.1:{engine.server_address[1]}"
    cache = ReasoningLRU(16)
    Gateway.reasoning_cache = cache
    cache.put("aid-1", "preserved-thought")
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{gw.server_address[1]}"


def test_gateway_hydrates_before_generate_without_copying(monkeypatch):
    def unexpected_copy(_):
        raise AssertionError("gateway should reuse the message tree it just decoded")

    monkeypatch.setattr(reasoning_lru, "copy", SimpleNamespace(deepcopy=unexpected_copy))
    url = _servers()
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "id": "aid-1", "content": "prior", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"hello\"}"}},
        ]},
        {"role": "tool", "tool_call_id": "call-1", "content": "{\"answer\":\"world\"}"},
    ]
    payload = json.dumps({"model": "omarchy-cluster", "max_tokens": 8, "messages": messages}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200
    assert CaptureEngine.last_body is not None
    messages[1]["reasoning_content"] = "preserved-thought"
    assert CaptureEngine.last_body["messages"] == messages


def test_gateway_metrics_endpoint():
    url = _servers()
    req = urllib.request.Request(url + "/metrics")
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200
        assert "omarchy_reasoning_lru_cache_hits_total" in r.read().decode()
