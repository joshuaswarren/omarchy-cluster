"""Tests for omarchy_cluster.reasoning_lru (Blackfrost ReasoningLRU)."""
import copy
import os
import sys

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
