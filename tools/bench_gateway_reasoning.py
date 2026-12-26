#!/usr/bin/env python3
"""Matched ABBA on real gateway chat requests and a fixed loopback engine.

python3 tools/bench_gateway_reasoning.py --baseline <trusted-commit> --rounds 20
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import gateway, reasoning_lru


def load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()

    def load(name):
        path = directory / f"{name}.py"
        path.write_bytes(subprocess.check_output(
            ["git", "show", f"{commit}:omarchy_cluster/{name}.py"], cwd=ROOT, timeout=10,
        ))
        spec = importlib.util.spec_from_file_location(f"omarchy_cluster._baseline_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    old_cache = load("reasoning_lru")
    sys.modules[reasoning_lru.__name__] = old_cache
    try:
        return commit, load("gateway")
    finally:
        sys.modules[reasoning_lru.__name__] = reasoning_lru


class Engine(BaseHTTPRequestHandler):
    reply = b'{"text":"ok","prompt_tokens":1,"completion_tokens":1,"prefill_ms":0,"decode_ms":0,"tokps":0}'

    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        self.server.engine_payload = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.reply)))
        self.end_headers()
        self.wfile.write(self.reply)


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def fixture(turns):
    messages, saved = [], {}
    for i in range(turns):
        mid, call = f"assistant-{i}", f"call-{i}"
        saved[mid] = f"Reasoning for turn {i}: compare the tool result before answering."
        asst = {"role": "assistant", "id": mid, "content": "I'll check.", "tool_calls": [{
            "id": call, "type": "function", "function": {"name": "lookup", "arguments": json.dumps({"id": i})},
        }]}
        if i % 3:
            asst["reasoning_content"] = saved[mid]
        messages.extend([
            {"role": "user", "content": [{"type": "text", "text": f"Find details for item {i}."}]},
            asst,
            {"role": "tool", "tool_call_id": call, "content": json.dumps({"rows": list(range(16)), "id": i})},
        ])
    return json.dumps({"model": "omarchy-cluster", "messages": messages}).encode(), messages, saved


def measure(baseline, turns, rounds):
    body, expected_history, saved = fixture(turns)
    for msg in expected_history:
        if msg["role"] == "assistant":
            msg["reasoning_content"] = saved[msg["id"]]
    old, new, ratios = [], [], []
    logs = io.StringIO()
    with serve(Engine) as (engine, target):
        a, b = baseline.Gateway, gateway.Gateway
        for module, handler in ((baseline, a), (gateway, b)):
            handler.engine = target
            handler.reasoning_cache = module.ReasoningLRU(max_entries=turns)
            for mid, text in saved.items():
                handler.reasoning_cache.put(mid, text)
        with serve(a) as (_, first), serve(b) as (_, second):
            urls = (first, second)

            def run(arm):
                req = urllib.request.Request(urls[arm] + "/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                start = time.perf_counter_ns()
                with urllib.request.urlopen(req, timeout=10) as response:
                    reply = response.read()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                parsed = json.loads(reply)
                del parsed["id"], parsed["created"]  # both are wall-clock timestamps
                return elapsed, engine.engine_payload, parsed

            with redirect_stdout(logs):
                _, wire, reply = run(0)
                if json.loads(wire)["messages"] != expected_history:
                    raise RuntimeError("baseline did not restore the expected reasoning")
                for arm in (0, 1):
                    for _ in range(3):
                        if run(arm)[1:] != (wire, reply):
                            raise RuntimeError("warmup output differs")
                # The first baseline check above also changed its telemetry counters.
                if run(1)[1:] != (wire, reply):
                    raise RuntimeError("warmup output differs")
                for _ in range(rounds):
                    phase = []
                    for arm in (0, 1, 1, 0):
                        elapsed, payload, actual = run(arm)
                        if (payload, actual) != (wire, reply):
                            raise RuntimeError("timed gateway output differs")
                        phase.append(elapsed)
                    t0, t1, t2, t3 = phase
                    old.extend((t0, t3))
                    new.extend((t1, t2))
                    ratios.append((t0 + t3) / (t1 + t2))
        if a.reasoning_cache.telemetry_snapshot() != b.reasoning_cache.telemetry_snapshot():
            raise RuntimeError("gateway cache telemetry differs")
    print(f"{turns} turns, {len(body):,} request bytes: {statistics.median(old):.3f} -> "
          f"{statistics.median(new):.3f} ms; {statistics.median(ratios):.2f}x paired median "
          f"({rounds} ABBA blocks); exact engine body and cache telemetry", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted ref containing the original gateway")
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()
    os.environ["OMARCHY_REASONING_LRU"] = "1"
    with tempfile.TemporaryDirectory() as directory:
        commit, baseline = load_baseline(args.baseline, Path(directory))
        print(f"Baseline {commit}; Python {sys.version.split()[0]}", flush=True)
        for turns in (24, 128, 512):
            measure(baseline, turns, args.rounds)


if __name__ == "__main__":
    main()
