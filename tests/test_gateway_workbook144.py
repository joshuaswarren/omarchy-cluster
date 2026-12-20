"""Workbook #144 in the gateway: out-of-process prompt-prefix hashing lands in the
response timings (and /metrics), and the opt-in Little's-Law adaptive controller
drives the same Slots gate the floor gate used to resize."""
import json
import os
import sys
import threading
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import gateway as gw
from omarchy_cluster import prefix_hash as ph
from omarchy_cluster.concurrency import AdaptiveConcurrency
from omarchy_cluster.gateway import Gateway, Slots


@pytest.fixture
def http_server():
    started = []

    def start(handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.daemon_threads = True
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        started.append((server, t))
        return server

    yield start
    for server, t in started:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def engine_ok(seen=None, completion_tokens=8, prompt_tokens=16):
    class Engine(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if seen is not None:
                seen.append(req)
            body = json.dumps({"text": "ok", "prompt_tokens": prompt_tokens,
                               "completion_tokens": completion_tokens,
                               "prefill_ms": 1.0, "decode_ms": 1.0,
                               "tokps": 10.0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Engine


def base_url(server):
    return "http://127.0.0.1:%d" % server.server_port


def post(url, body):
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


@pytest.fixture
def clean_gateway(monkeypatch):
    """Isolate the gateway's class-level state between tests."""
    monkeypatch.setattr(Gateway, "_measured", deque(maxlen=8), raising=False)
    monkeypatch.setattr(Gateway, "_running", 0, raising=False)
    monkeypatch.setattr(Gateway, "_off_count", 0, raising=False)
    monkeypatch.setattr(Gateway, "prefix", None, raising=False)
    monkeypatch.setattr(Gateway, "adaptive", None, raising=False)
    monkeypatch.setattr(Gateway, "max_concurrent", 4, raising=False)
    monkeypatch.setattr(Gateway, "slots", Slots(4), raising=False)
    monkeypatch.setattr(Gateway, "queue_wait_s", 10.0, raising=False)
    monkeypatch.setattr(Gateway, "floor_tokps", 0.0, raising=False)
    return Gateway


def test_prompt_prefix_digest_reaches_the_response_timings(clean_gateway, monkeypatch, http_server):
    seen = []
    engine = http_server(engine_ok(seen))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    monkeypatch.setattr(Gateway, "prefix", ph.PrefixTracker(hasher=ph.InlinePrefixHasher()))
    gateway = http_server(Gateway)
    prompt = "the quick brown fox " * 40
    out = post(base_url(gateway), {"prompt": prompt})
    timing = out["timings"]
    assert timing["prompt_prefix_sha256"] == ph.prefix_digest(prompt.encode()).digest16
    assert timing["prompt_blocks"] == ph.prefix_digest(prompt.encode()).blocks
    assert timing["prompt_reuse_blocks"] == 0
    assert seen[0]["prompt"] == prompt  # the engine still gets the prompt unchanged
    # A second identical request reuses the cached prefix blocks.
    out2 = post(base_url(gateway), {"prompt": prompt})
    assert out2["timings"]["prompt_reuse_blocks"] == out2["timings"]["prompt_blocks"]


def test_chat_requests_hash_the_message_prefix_not_just_a_prompt(clean_gateway, monkeypatch, http_server):
    engine = http_server(engine_ok(None))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    monkeypatch.setattr(Gateway, "prefix", ph.PrefixTracker(hasher=ph.InlinePrefixHasher()))
    gateway = http_server(Gateway)
    out = post(base_url(gateway), {"messages": [{"role": "user", "content": "hello"}]})
    text = gw._prompt_text({"messages": [{"role": "user", "content": "hello"}]})
    assert out["timings"]["prompt_prefix_sha256"] == ph.prefix_digest(text.encode()).digest16


def test_no_prefix_timing_entries_when_the_hasher_is_disabled(clean_gateway, monkeypatch, http_server):
    engine = http_server(engine_ok(None))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    # prefix stays None: the response timings carry no prefix keys
    gateway = http_server(Gateway)
    out = post(base_url(gateway), {"prompt": "hello"})
    assert "prompt_prefix_sha256" not in out["timings"]


def test_prompt_text_is_append_only_so_a_growing_chat_shares_its_prefix():
    a = gw._prompt_text({"messages": [{"role": "system", "content": "S"},
                                      {"role": "user", "content": "one"}]})
    b = gw._prompt_text({"messages": [{"role": "system", "content": "S"},
                                      {"role": "user", "content": "one"},
                                      {"role": "assistant", "content": "two"},
                                      {"role": "user", "content": "three"}]})
    assert b.startswith(a)
    assert gw._prompt_text({"prompt": "raw"}) == "raw"
    assert gw._prompt_text({"messages": [{"role": "user", "content": [{"type": "text"}]}]})
    assert gw._prompt_text({}) == ""


def test_metrics_expose_the_adaptive_gauges_and_prefix_counters(clean_gateway, monkeypatch, http_server):
    engine = http_server(engine_ok(seen=None))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    monkeypatch.setattr(Gateway, "prefix", ph.PrefixTracker(hasher=ph.InlinePrefixHasher()))
    adaptive = AdaptiveConcurrency(max_cap=4, min_cap=1, initial=4)
    adaptive.bind(set_limit=Gateway.slots.resize, get_inflight=lambda: Gateway.slots.held)
    monkeypatch.setattr(Gateway, "adaptive", adaptive)
    gateway = http_server(Gateway)
    post(base_url(gateway), {"prompt": "a prompt"})
    with urllib.request.urlopen(base_url(gateway) + "/metrics", timeout=5) as resp:
        body = resp.read().decode()

    assert "omarchy_gateway_concurrency_limit 4.0" in body
    assert "omarchy_gateway_concurrency_climbing" in body
    assert "omarchy_gateway_prompt_prefix_requests 1" in body
    assert "omarchy_gateway_prompt_hash_fallbacks_total 0" in body
    assert 'omarchy_gateway_prompt_hash_mode{mode="inline"} 1' in body


def test_adaptive_controller_receives_observations_from_completions(clean_gateway, monkeypatch, http_server):
    """With an adaptive controller attached, each completion feeds one observation
    (queued = parked waiters, inflight = units in flight including this one, generated =
    completion tokens): the Little's-Law queued share reads the same Slots gate."""
    observations = []

    class Recorder(AdaptiveConcurrency):
        def observe(self, **kw):
            observations.append(kw)
            super().observe(**kw)

    slots = Slots(4)
    monkeypatch.setattr(Gateway, "slots", slots)
    adaptive = Recorder(max_cap=8, min_cap=1, initial=4)
    adaptive.bind(set_limit=slots.resize, get_inflight=lambda: slots.held)
    monkeypatch.setattr(Gateway, "adaptive", adaptive)
    engine = http_server(engine_ok(None, completion_tokens=8))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    gateway = http_server(Gateway)
    post(base_url(gateway), {"prompt": "hello"})
    assert len(observations) == 1
    obs = observations[0]
    assert obs["inflight"] == 1  # the completing request counts as a unit in flight
    assert obs["queued"] == 0
    assert obs["generated"] == 8  # the engine's completion_tokens


def test_the_adaptive_controller_resizes_the_gate_through_its_set_limit_hook(clean_gateway, monkeypatch, http_server):
    """The gateway wires adaptive.set_limit to slots.resize; a controller trim therefore
    binds the next admissions."""
    slots = Slots(4)
    monkeypatch.setattr(Gateway, "slots", slots)
    adaptive = AdaptiveConcurrency(max_cap=4, min_cap=1, initial=4)
    adaptive.bind(set_limit=slots.resize, get_inflight=lambda: slots.held)
    monkeypatch.setattr(Gateway, "adaptive", adaptive)
    engine = http_server(engine_ok(None, completion_tokens=8))
    monkeypatch.setattr(Gateway, "engine", base_url(engine))
    gateway = http_server(Gateway)
    post(base_url(gateway), {"prompt": "one"})
    assert adaptive.turnover > 0  # the completion fed the controller's turnover clock
    adaptive.apply_limit(1, reason="test")
    assert slots.limit == 1  # set_limit reached the gate the request path acquires
    assert adaptive.limit == 1
    assert adaptive.gauges()["concurrency/limit"] == 1.0


def test_no_adaptive_or_prefix_metrics_when_both_are_off():
    assert gw.adaptive_metrics(None, None) == ""
    assert gw._prom_name("concurrency/queued_share") == "omarchy_gateway_concurrency_queued_share"


def test_serve_parses_the_two_workbook_144_flags(monkeypatch):
    """The standalone gateway CLI accepts --adaptive-concurrency and --no-prompt-prefix-hash
    and turns them into the OMARCHY_* switches serve() reads."""
    captured = {}

    def fake_serve(**kw):
        captured.update(kw)
        captured["env"] = (os.environ.get("OMARCHY_ADAPTIVE_CONCURRENCY"),
                           os.environ.get("OMARCHY_PROMPT_PREFIX_HASH"))

    monkeypatch.setattr(gw, "serve", fake_serve)
    monkeypatch.delenv("OMARCHY_ADAPTIVE_CONCURRENCY", raising=False)
    monkeypatch.delenv("OMARCHY_PROMPT_PREFIX_HASH", raising=False)
    gw.main(["--adaptive-concurrency", "--no-prompt-prefix-hash"])
    assert captured["env"] == ("1", "0")
    assert captured["port"] == gw.GATEWAY_PORT
