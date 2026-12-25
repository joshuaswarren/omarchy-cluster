"""A reply that max_tokens cut off says so. The rank-0 engine answers behind the real gateway, over HTTP;
only the model is a stand-in, one that writes three words and then ends."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from omarchy_cluster import client, rank
from omarchy_cluster.gateway import Gateway
from omarchy_cluster.handoff import HandoffRouter, Node, http_node

WORDS = ["one ", "two ", "three"]
CUT, WHOLE = 2, 64  # max_tokens below and above what the model has to say


def model_stream(model, tokenizer, prompt, max_tokens, marks=None, **kw):
    """The responses of mlx-lm's stream_generate: `finish_reason` is None until the last one, which has
    "length" when max_tokens ended the reply and "stop" when the model did."""
    words = WORDS[:max_tokens]
    for n, word in enumerate(words, 1):
        ended = "length" if max_tokens <= len(WORDS) else "stop"
        yield SimpleNamespace(text=word, prompt_tokens=2, prompt_tps=1.0, generation_tokens=n,
                              generation_tps=1.0, peak_memory=0.0,
                              finish_reason=ended if n == len(words) else None)


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt):
        return [1, 2]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(rank.Engine, "_boot", lambda self: (self.ready.set(), self._serve_jobs()))
    monkeypatch.setattr(rank, "_stream", model_stream)
    engine = rank.Engine("model", 2)
    engine.tok, engine.model = Tokenizer(), object()
    return engine


@pytest.fixture
def gateway(engine, monkeypatch):
    class Handler(rank.EngineHandler):
        pass

    Handler.engine = engine
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), handler) for handler in (Handler, Gateway)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    urls = ["http://127.0.0.1:%d" % server.server_port for server in servers]
    monkeypatch.setattr(Gateway, "engine", urls[0])
    yield urls[1]
    for server in servers:
        server.shutdown()
        server.server_close()


def ask(gateway, max_tokens, path="/v1/chat/completions", **fields):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens, "temperature": 0, **fields}
    request = urllib.request.Request(gateway + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as r:
        if not fields.get("stream"):
            return json.load(r)
        lines = [raw.decode().strip() for raw in r if raw.strip()]
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line[6:]) for line in lines[:-1]]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_a_reply_says_whether_max_tokens_cut_it_off(gateway, path):
    reasons = {limit: ask(gateway, limit, path)["choices"][0]["finish_reason"] for limit in (CUT, WHOLE)}
    assert reasons == {CUT: "length", WHOLE: "stop"}


def test_a_stream_ends_with_its_finish_reason(gateway):
    ends = {}
    for limit in (CUT, WHOLE):
        *deltas, final = ask(gateway, limit, stream=True)
        assert [e["choices"][0]["delta"]["content"] for e in deltas] == WORDS[:limit]
        assert final["usage"]["completion_tokens"] == len(deltas)
        ends[limit] = final.get("choices")
    assert ends == {limit: [{"index": 0, "delta": {}, "finish_reason": reason}]
                    for limit, reason in ((CUT, "length"), (WHOLE, "stop"))}


def test_the_stream_client_reads_the_new_final_event(gateway):
    final = {}
    pieces = list(client.chat_stream(gateway, [{"role": "user", "content": "hi"}], max_tokens=CUT,
                                     on_finish=final.update))
    assert pieces == WORDS[:CUT]
    assert final["choices"][0]["finish_reason"] == "length"


def test_a_handoff_does_not_build_on_a_plan_that_was_cut_off(gateway):
    """The router keeps a plan with finish_reason "length" on the planner. A plan from this gateway never
    had it, so half a plan went to the worker."""
    built = []

    def worker(body):
        built.append(body)
        return {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}

    def route(limit):
        router = HandoffRouter(
            http_node(url=gateway + "/v1/chat/completions", model="omarchy-cluster", timeout_s=10),
            {"coder": Node("coder", worker)},
            Node("scorer", lambda body: {"choice": "coder", "confidence": 0.99}), plan_tokens=limit)
        return router.complete({"messages": [{"role": "user", "content": "hi"}]})["handoff"]["reason"]

    assert route(WHOLE) == "delegated" and len(built) == 1
    assert route(CUT) == "plan_failed" and len(built) == 1


@pytest.mark.parametrize("limit, reason", [(len(WORDS), "length"), (WHOLE, "stop")])
def test_a_response_without_a_reason_is_judged_by_its_length(engine, monkeypatch, limit, reason):
    def silent(*args, **kw):
        for response in model_stream(*args, **kw):
            del response.finish_reason
            yield response

    monkeypatch.setattr(rank, "_stream", silent)
    assert engine.generate([{"role": "user", "content": "hi"}], max_tokens=limit)["finish_reason"] == reason
