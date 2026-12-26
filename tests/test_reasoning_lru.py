"""Tests for omarchy_cluster.reasoning_lru (Blackfrost ReasoningLRU)."""
import copy
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.reasoning_lru import (
    ReasoningLRU,
    prepare_chat_request,
    record_chat_completion,
)


@pytest.fixture
def cache():
    return ReasoningLRU(max_entries=3)


def test_put_get_verbatim(cache):
    cache.put("msg-1", "chain-of-thought\nline2")
    assert cache.get("msg-1") == "chain-of-thought\nline2"


def test_lru_evicts_oldest(cache):
    cache.put("a", "ra")
    cache.put("b", "rb")
    cache.put("c", "rc")
    cache.put("d", "rd")
    assert cache.get("a") is None
    assert cache.get("b") == "rb"


@pytest.mark.parametrize("hydrate", [False, True], ids=["get", "hydrate"])
def test_refresh_cannot_race_with_eviction(hydrate):
    cache = ReasoningLRU(max_entries=1)
    cache.put("old", "saved text")
    lock = cache._lock
    reader_at_touch = threading.Event()
    writer_at_lock = threading.Event()
    resume_reader = threading.Event()
    writer_id = None

    class ObservedLock:
        def __enter__(self):
            if threading.get_ident() == writer_id:
                writer_at_lock.set()
            assert lock.acquire(timeout=10)

        def __exit__(self, *_):
            lock.release()

    class PausingOrder(OrderedDict):
        def move_to_end(self, key, last=True):
            if key == "old":
                reader_at_touch.set()
                assert resume_reader.wait(timeout=10)
            super().move_to_end(key, last=last)

    cache._lock = ObservedLock()
    cache._data = PausingOrder(cache._data)
    messages = [{"role": "assistant", "id": "old", "content": "ok"}]

    def write():
        nonlocal writer_id
        writer_id = threading.get_ident()
        cache.put("replacement", "new text")

    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = (pool.submit(cache.hydrate_messages, messages) if hydrate
                  else pool.submit(cache.get, "old"))
        try:
            assert reader_at_touch.wait(timeout=10)
            writer = pool.submit(write)
            assert writer_at_lock.wait(timeout=10)
            # The writer has reached lock acquisition but must not have evicted
            # the entry being refreshed. Before the fix it acquired after eviction.
            assert "old" in cache._data
        finally:
            resume_reader.set()
        assert reader.result(timeout=10) == (1 if hydrate else "saved text")
        writer.result(timeout=10)

    if hydrate:
        assert messages[0]["reasoning_content"] == "saved text"
    assert cache.get("old") is None
    assert cache.get("replacement") == "new text"
    snap = cache.telemetry_snapshot()
    assert snap["entries"] == snap["eviction_count"] == 1
    assert snap["cache_hits"] == int(hydrate)
    assert snap["cache_misses"] == 0


def test_hydrate_fills_missing_reasoning(cache):
    cache.put("asst-9", "verbatim-reasoning")
    msgs = [{"role": "assistant", "id": "asst-9", "content": "ok"}]
    n = cache.hydrate_messages(msgs)
    assert n == 1
    assert msgs[0]["reasoning_content"] == "verbatim-reasoning"


def test_hydrate_does_not_override_nonempty(cache):
    cache.put("asst-9", "cached")
    msgs = [{"role": "assistant", "id": "asst-9", "content": "ok", "reasoning_content": "live"}]
    assert cache.hydrate_messages(msgs) == 0
    assert msgs[0]["reasoning_content"] == "live"


def test_prepare_roundtrip_four_keys():
    cache = ReasoningLRU(max_entries=8)
    reasoning = {f"k{i}": f"reason-{i}-verbatim" for i in range(4)}
    for mid, rc in reasoning.items():
        cache.put(mid, rc)
    msgs = [
        {"role": "user", "content": "q"},
        *[{ "role": "assistant", "id": mid, "content": "a"} for mid in reasoning],
    ]
    prepared, stats = cache.prepare_messages(msgs)
    assert stats["hydrated"] == 4
    for mid, rc in reasoning.items():
        row = next(m for m in prepared if m.get("id") == mid)
        assert row["reasoning_content"] == rc


def test_prepare_chat_request_is_deep_copy(cache):
    body = {"messages": [{"role": "assistant", "id": "x", "content": "hi", "reasoning_content": "r"}]}
    out, stats = prepare_chat_request(body, cache, enabled=True)
    assert stats["ingested"] == 1
    assert out is not body
    assert out["messages"] is not body["messages"]


def test_owned_chat_request_matches_copying_path():
    body = {"messages": [
        {"role": "assistant", "id": "old", "content": "restore"},
        {"role": "assistant", "id": "new", "content": "keep", "reasoning_content": "live"},
        {"role": "assistant", "id": "miss", "content": "no cached reasoning"},
    ], "metadata": {"nested": ["untouched"]}}
    a, b = ReasoningLRU(), ReasoningLRU()
    for cache in (a, b):
        cache.put("old", "saved reasoning")
    expected, expected_stats = prepare_chat_request(body, a, enabled=True)
    assert "reasoning_content" not in body["messages"][0]
    messages, first = body["messages"], body["messages"][0]
    actual, stats = prepare_chat_request(body, b, enabled=True, in_place=True)
    assert actual is body and actual["messages"] is messages and messages[0] is first
    assert actual == expected
    assert stats == expected_stats == {"ingested": 1, "hydrated": 1, "skipped": False}
    assert a.telemetry_snapshot() == b.telemetry_snapshot()


def test_prepare_chat_request_disabled(cache):
    body = {"messages": [{"role": "assistant", "id": "x", "content": "hi"}]}
    cache.put("x", "stored")
    out, stats = prepare_chat_request(body, cache, enabled=False)
    assert stats["skipped"] is True
    assert "reasoning_content" not in out["messages"][0]


def test_record_chat_completion_choices(cache):
    body = {"choices": [{"message": {"id": "m1", "reasoning_content": "think"}}]}
    assert record_chat_completion(body, cache) == 1
    assert cache.get("m1") == "think"
