"""ReasoningLRU live telemetry counters and Prometheus exposition."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.reasoning_lru import ReasoningLRU, prometheus_metrics, prepare_chat_request


@pytest.fixture
def cache():
    return ReasoningLRU(max_entries=2)


def test_hydrate_hit_restores_tokens_and_prefix_cache(cache):
    cache.put("a", "one two three")
    msgs = [{"role": "assistant", "id": "a", "content": "ok"}]
    assert cache.hydrate_messages(msgs) == 1
    snap = cache.telemetry_snapshot()
    assert snap["cache_hits"] == 1
    assert snap["cache_misses"] == 0
    assert snap["prefix_cache_hits"] == 1
    assert snap["restored_reasoning_tokens"] == 3
    assert snap["zero_reasoning_decay_count"] == 0


def test_hydrate_miss_counts_zero_reasoning_decay(cache):
    msgs = [{"role": "assistant", "id": "missing", "content": "ok"}]
    assert cache.hydrate_messages(msgs) == 0
    snap = cache.telemetry_snapshot()
    assert snap["cache_hits"] == 0
    assert snap["cache_misses"] == 1
    assert snap["zero_reasoning_decay_count"] == 1


def test_lru_eviction_increments_counter(cache):
    cache.put("a", "ra")
    cache.put("b", "rb")
    cache.put("c", "rc")
    assert cache.telemetry_snapshot()["eviction_count"] == 1


def test_hit_rate_in_snapshot(cache):
    cache.put("hit", "reasoning")
    cache.hydrate_messages([{"role": "assistant", "id": "hit", "content": "x"}])
    cache.hydrate_messages([{"role": "assistant", "id": "nope", "content": "y"}])
    snap = cache.telemetry_snapshot()
    assert snap["cache_hits"] == 1
    assert snap["cache_misses"] == 1
    assert snap["hit_rate"] == 0.5


def test_prometheus_metrics_exposes_counters(cache):
    cache.put("m", "alpha beta")
    prepare_chat_request(
        {"messages": [{"role": "assistant", "id": "m", "content": "c"}]},
        cache,
        enabled=True,
    )
    body = prometheus_metrics(cache)
    assert "omarchy_reasoning_lru_cache_hits_total" in body
    assert "omarchy_reasoning_lru_cache_misses_total" in body
    assert "omarchy_reasoning_lru_hit_rate" in body
    assert "omarchy_reasoning_lru_restored_reasoning_tokens_total" in body
    assert "omarchy_reasoning_lru_prefix_cache_hits_total" in body
    assert "omarchy_reasoning_lru_zero_reasoning_decay_total" in body
    assert "omarchy_reasoning_lru_evictions_total" in body
