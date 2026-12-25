"""Non-streaming completions must update the gate before releasing capacity."""

import io
import json

import pytest

from omarchy_cluster import gateway
from omarchy_cluster.concurrency import AdaptiveConcurrency
from omarchy_cluster.gateway import Gateway, Slots


REPLY = {"text": "ok", "prompt_tokens": 7, "completion_tokens": 4,
         "prefill_ms": 1.0, "decode_ms": 2.0, "tokps": 10.0}


@pytest.fixture
def post(monkeypatch):
    """Call the HTTP handler with in-memory input and a fake upstream response."""
    monkeypatch.setattr(Gateway, "_running", 0)

    def run(slots, *, adaptive=None, reply=REPLY, error=None):
        class Handler(Gateway):
            engine = "http://test.invalid"
            prefix = reasoning_cache = handoff = None

        Handler.slots = slots
        Handler.adaptive = adaptive
        payload = b'{"prompt":"test"}'
        handler = object.__new__(Handler)
        handler.path = "/v1/completions"
        handler.headers = {"Content-Length": str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        handler._authorized = lambda: True
        replies = []
        handler._json = lambda status, body: replies.append((status, body))

        def urlopen(request, timeout):
            assert request.full_url == f"{Handler.engine}/generate"
            if error is not None:
                raise error
            return io.BytesIO(json.dumps(reply).encode())

        monkeypatch.setattr(gateway.urllib.request, "urlopen", urlopen)
        handler.do_POST()
        assert Gateway._running == 0
        assert len(replies) == 1
        return replies[0]

    return run


def test_completion_downshift_binds_before_the_released_permit_can_be_reused(post):
    class ContendedSlots(Slots):
        def release(self):
            super().release()
            # Run the contender at the instant release exposes the permit.
            # This schedules the bad interleaving without threads or sleeps.
            self.contender_admitted = self.acquire(timeout=0)

    class Downshift(AdaptiveConcurrency):
        def observe(self, **sample):
            self.sample = sample
            self.apply_limit(1, reason="test downshift")

    slots = ContendedSlots(2)
    assert slots.acquire(timeout=0)  # an unrelated generation remains in flight
    adaptive = Downshift(max_cap=2)
    adaptive.bind(set_limit=slots.resize, get_inflight=lambda: slots.held)

    status, response = post(slots, adaptive=adaptive)
    assert status == 200
    assert response["usage"]["completion_tokens"] == 4
    assert adaptive.sample["inflight"] == 2  # the finishing generation plus the existing one
    assert adaptive.turnover == pytest.approx(0.5)
    assert slots.limit == 1
    assert not slots.contender_admitted
    assert slots.held == 1

    Slots.release(slots)  # the other original request finishes, making room under the new cap
    assert slots.acquire(timeout=0)
    Slots.release(slots)


@pytest.mark.parametrize(("reply", "error", "status"), [
    ({"client_error": True, "error": "invalid request"}, None, 400),
    ({"error": "generation failed"}, None, 502),
    (None, OSError("upstream offline"), 502),
])
def test_unsuccessful_generations_release_without_recording_turnover(post, reply, error, status):
    slots = Slots(1)
    adaptive = AdaptiveConcurrency(max_cap=1)
    assert post(slots, adaptive=adaptive, reply=reply, error=error)[0] == status
    assert adaptive.turnover == 0
    assert slots.held == 0
    assert slots.acquire(timeout=0)
    slots.release()


def test_slot_released_even_if_completion_accounting_raises(post):
    class BrokenObserver(AdaptiveConcurrency):
        def observe(self, **sample):
            raise RuntimeError("test observer failure")

    slots = Slots(1)
    with pytest.raises(RuntimeError, match="test observer failure"):
        post(slots, adaptive=BrokenObserver(max_cap=1))
    assert Gateway._running == 0
    assert slots.held == 0
