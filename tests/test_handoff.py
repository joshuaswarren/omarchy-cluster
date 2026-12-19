"""Offline contracts for the JSON decision service, local scorers and gateway."""
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omarchy_cluster.gateway import Gateway, Slots
from omarchy_cluster.handoff import HandoffError, HandoffRouter, Node

BODY = {"model": "handoff", "messages": [{"role": "user", "content": "build it"}], "max_tokens": 43}


def chat(text, **extras):
    return {"choices": [{"message": {"content": text, "reasoning_content": "never relay"}, **extras}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def pipeline(score, calls, *, worker=None, plan=None, threshold=0.8):
    def planner(body):
        calls.append(body)
        if body["messages"] == BODY["messages"]:
            return chat("direct answer")
        return chat("the plan") if plan is None else plan

    def run(body):
        calls.append(body)
        if worker is not None:
            return worker(body)
        return chat("implemented")

    def classify(body):
        calls.append(body)
        return score(body) if callable(score) else score

    return HandoffRouter(Node("heavy", planner, usd_per_million=10),
                         {"fast": Node("coder", run, "routine edits", 2), "medium": Node("mid", run)},
                         Node("ane", classify), threshold=threshold)


def test_exact_threshold_and_measured_costs():
    calls = []
    router = pipeline({"answers": {"route": {"choice": "fast", "confidence": 0.8}},
                       "usage": {"input_tokens": 9, "cost_usd": 0.002}}, calls)
    out = router.complete(BODY)
    assert [c["model"] for c in calls] == ["heavy", "ane", "coder"]
    assert calls[1]["state"] == {"messages": BODY["messages"], "plan": "the plan"}
    question = calls[1]["questions"]["route"]
    assert question["type"] == "choice" and question["criteria"]["fast"] == "routine edits"
    assert set(question["criteria"]) == {"planner", "medium", "fast"}
    assert calls[2]["messages"][:-1] == BODY["messages"] + [{"role": "assistant", "content": "the plan"}]
    assert calls[2]["max_tokens"] == 43 and calls[2]["stream"] is False
    assert "never relay" not in json.dumps([out, calls])
    assert out["choices"][0]["message"]["content"] == "implemented"
    meta = out["handoff"]
    assert (meta["target"], meta["confidence"], meta["reason"]) == ("fast", 0.8, "delegated")
    assert meta["cost_usd"] == pytest.approx(0.00212)
    assert [e["tokens"] for e in meta["stages"]] == [10, 9, 10]
    assert [e["stage"] for e in meta["stages"]] == ["plan", "decision", "worker"]
    assert all(0 <= e["latency_ms"] <= meta["latency_ms"] for e in meta["stages"])
    assert "build it" not in json.dumps(meta)


def test_worker_usage_reaches_client_validated_or_empty():
    calls = []
    weird = chat("implemented")
    weird["usage"] = "weird"
    router = pipeline({"answers": {"route": {"choice": "fast", "confidence": 0.9}}}, calls, worker=lambda body: weird)
    out = router.complete(BODY)
    assert out["usage"] == {}
    from omarchy_cluster.handoff import stream_frames
    assert '"usage": {}' in "".join(stream_frames(out))

    calls = []
    router = pipeline({"answers": {"route": {"choice": "fast", "confidence": 0.9}}}, calls)
    out = router.complete(BODY)
    assert out["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    calls = []
    odd = chat("implemented")
    odd["usage"] = {"input_tokens": 9, "output_tokens": -4, "cost_usd": 1.5, "extra": "drop"}
    router = pipeline({"answers": {"route": {"choice": "fast", "confidence": 0.9}}}, calls, worker=lambda body: odd)
    out = router.complete(BODY)
    assert out["usage"] == {"prompt_tokens": 9, "total_tokens": 9}

def test_local_classifier_can_select_another_tier_and_cannot_rewrite_chat():
    calls = []

    def ane(body):
        body["state"]["messages"].clear()
        return {"choice": "medium", "confidence": 1}

    out = pipeline(ane, calls).complete(BODY)
    assert calls[-1]["model"] == "mid" and calls[-1]["messages"][0] == BODY["messages"][0]
    assert out["handoff"]["cost_usd"] is None


@pytest.mark.parametrize("bad", [None, False, True, "0.99", -0.1, 1.1, float("nan"), float("inf"), 10 ** 400])
def test_bad_confidence_fails_closed(bad):
    calls = []
    out = pipeline({"choice": "fast", "confidence": bad}, calls).complete(BODY)
    assert out["handoff"]["reason"] == "invalid_decision"
    assert [c["model"] for c in calls] == ["heavy", "ane", "heavy"]
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("threshold", [None, True, -1, 1.01, float("nan"), float("inf")])
def test_bad_policy_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        pipeline({}, [], threshold=threshold)


@pytest.mark.parametrize("score,reason", [
    ({"choice": "fast", "confidence": 0.799}, "low_confidence"),
    ({"choice": "planner", "confidence": 1}, "keep_planner"),
    ({"choice": "http://unconfigured", "confidence": 1}, "unknown_worker"),
    ({"choice": [], "confidence": 1}, "invalid_decision"),
    ({}, "invalid_decision"), ([], "scorer_failed"),
])
def test_no_worker_for_uncertain_or_untrusted_decision(score, reason):
    calls = []
    out = pipeline(score, calls).complete(BODY)
    assert out["handoff"]["reason"] == reason
    assert calls[-1]["messages"] == BODY["messages"]
    assert [c["model"] for c in calls] == ["heavy", "ane", "heavy"]


def unavailable(body):
    raise TimeoutError("sensitive error")


def test_worker_timeout_never_tries_another_worker():
    calls = []
    out = pipeline({"choice": "fast", "confidence": 1}, calls, worker=unavailable).complete(BODY)
    assert [c["model"] for c in calls] == ["heavy", "ane", "coder", "heavy"]
    assert calls[-1]["messages"] == BODY["messages"]
    assert out["handoff"]["reason"] == "worker_failed"
    assert out["handoff"]["stages"][2]["failed"]
    assert "sensitive" not in json.dumps(out)


def test_classifier_timeout_and_planner_unavailable():
    calls = []
    assert pipeline(unavailable, calls).complete(BODY)["handoff"]["reason"] == "scorer_failed"
    with pytest.raises(HandoffError, match="planner failed"):
        HandoffRouter(Node("bad", unavailable), {"fast": Node("fast", chat)}, None).complete(BODY)


@pytest.mark.parametrize("draft", [{}, chat(" "), chat("partial", finish_reason="length")])
def test_unusable_plan_never_reaches_scorer(draft):
    calls = []
    out = pipeline({}, calls, plan=draft).complete(BODY)
    assert [c["model"] for c in calls] == ["heavy", "heavy"]
    assert out["handoff"]["reason"] == "plan_failed"


@pytest.mark.parametrize("change", [{"tools": []}, {"messages": []}, {"max_tokens": True}, {"session": "old"}])
def test_reject_incompatible_requests_before_dispatch(change):
    calls = []
    with pytest.raises(ValueError):
        pipeline({}, calls).complete({**BODY, **change})
    assert not calls


@pytest.fixture
def serve():
    servers = []

    def start(handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(1)


def endpoint(calls, result):
    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, req, self.headers.get("Authorization")))
            if result == "redirect":
                self.send_response(307)
                self.send_header("Location", "/another-host")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    return Stub


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("redirect", [False, True])
def test_darkhorse_gateway_three_http_nodes(serve, stream, redirect):
    calls = []
    path = "/v1/chat/completions"
    decision = {"answers": {"route": {"choice": "fast", "confidence": 0.96}}}
    config = {
        "planner": {"model": "large", "url": serve(endpoint(calls, chat("planned"))) + path},
        "scorer": {"model": "decision", "url": serve(endpoint(calls, "redirect" if redirect else decision))
                   + "/v1/systemone"},
        "workers": {"fast": {"model": "small", "url": serve(endpoint(calls, chat("done"))) + path}},
    }

    class Routed(Gateway):
        handoff = HandoffRouter.from_config(config)
        slots = Slots(1)
        handoff_slots = Slots(1)
        queue_wait_s = 0.1

    # A full local engine gate must not block remote handoffs (or deadlock a local planner).
    assert Routed.slots.acquire(timeout=0.1)
    url = serve(Routed)
    with urllib.request.urlopen(url + "/v1/models", timeout=3) as resp:
        assert [m["id"] for m in json.load(resp)["data"]] == ["omarchy-cluster", "handoff"]
    request = urllib.request.Request(url + path, json.dumps({**BODY, "stream": stream}).encode(),
                                     {"Authorization": "Bearer caller"})
    with urllib.request.urlopen(request, timeout=3) as resp:
        if stream:
            frames = [line[6:] for line in resp.read().decode().splitlines() if line]
            assert frames[-1] == "[DONE]" and len(frames) == 3
            text = json.loads(frames[0])["choices"][0]["delta"]["content"]
            meta = json.loads(frames[1])["handoff"]
        else:
            data = json.load(resp)
            text = data["choices"][0]["message"]["content"]
            meta = data["handoff"]
    assert (text, meta["target"]) == (("planned", "planner") if redirect else ("done", "fast"))
    assert [p for p, _, _ in calls] == [path, "/v1/systemone", path]
    assert all(auth is None for _, _, auth in calls)
    assert Routed.handoff_slots.acquire(timeout=0.1)
    Routed.handoff_slots.release()
    Routed.slots.release()


def test_handoff_still_requires_gateway_authorization(serve):
    calls = []

    class Remote(Gateway):
        handoff = pipeline({}, calls)

        def _peer_is_local(self):
            return False

    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(serve(Remote) + "/v1/chat/completions", json.dumps(BODY).encode(), timeout=3)
    assert exc.value.code == 401
    assert not calls
