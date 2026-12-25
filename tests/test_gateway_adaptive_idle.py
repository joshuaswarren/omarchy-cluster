"""The adaptive controller's clock stands still while the gateway has no request, so a pause is not a throughput drop."""

import io
import json

import pytest

from omarchy_cluster import gateway
from omarchy_cluster.concurrency import AdaptiveConcurrency
from omarchy_cluster.gateway import Gateway, Slots


REPLY = json.dumps({"text": "ok", "prompt_tokens": 7, "completion_tokens": 100,
                    "prefill_ms": 1.0, "decode_ms": 2.0, "tokps": 100.0}).encode()


class Server:
    """The gateway's POST handler with the adaptive controller, over an engine that runs on the test's clock."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.now = 1000.0
        self.slots = Slots(4)
        self.adaptive = AdaptiveConcurrency(max_cap=4, initial=4)
        self.adaptive.bind(set_limit=self.slots.resize, get_inflight=lambda: self.slots.held)
        monkeypatch.setattr(Gateway, "_running", 0)
        monkeypatch.setattr(gateway.time, "perf_counter", lambda: self.now)

    def ask(self, seconds, halfway=None):
        """One completion of 100 tokens that keeps the engine busy for `seconds`."""
        class Handler(Gateway):
            engine = "http://test.invalid"
            prefix = reasoning_cache = handoff = None

        Handler.slots, Handler.adaptive = self.slots, self.adaptive
        body = b'{"prompt":"test"}'
        handler = object.__new__(Handler)
        handler.path = "/v1/completions"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler._authorized = lambda: True
        replies = []
        handler._json = lambda status, reply: replies.append(status)

        def urlopen(request, timeout):
            self.now += seconds / 2
            if halfway is not None:
                halfway()
            self.now += seconds / 2
            return io.BytesIO(REPLY)

        self.monkeypatch.setattr(gateway.urllib.request, "urlopen", urlopen)
        handler.do_POST()
        assert replies == [200]


@pytest.fixture
def server(monkeypatch):
    return Server(monkeypatch)


def test_pauses_between_requests_do_not_lower_the_limit(server):
    for _ in range(200):  # one client, 100 tokens/s: the best window
        server.ask(1.0)
    for _ in range(2):
        server.now += 600.0  # nobody asks for ten minutes
        server.ask(1.0)  # and the engine is as fast as before
    assert server.slots.limit == 4


def test_an_engine_that_slows_down_still_lowers_the_limit(server):
    for _ in range(200):
        server.ask(1.0)
    for _ in range(40):  # 10 tokens/s, without a pause
        server.ask(10.0)
    assert server.slots.limit == 1


def test_time_with_overlapping_requests_counts_once(server):
    seen, observe = [], server.adaptive.observe

    def spy(**sample):
        seen.append(sample["now"])
        observe(**sample)

    server.adaptive.observe = spy
    server.ask(10.0, halfway=lambda: server.ask(2.0))  # 5 s alone, 2 s beside the short one, 5 s alone
    server.now += 90.0
    server.ask(3.0)
    assert [b - a for a, b in zip(seen, seen[1:])] == [5.0, 3.0]
