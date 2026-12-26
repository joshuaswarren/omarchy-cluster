"""Blackfrost ReasoningLRU — id-keyed verbatim reasoning cache (Workbook Entry #74).

Thinking models expose assistant ``reasoning_content`` beside ``content``. Clients
and harnesses often resend history without reasoning to save bytes; backends then
see a different chat prefix (prefix invalidation) or empty reasoning on prior
turns (zero-reasoning decay). This module keys verbatim reasoning text by
OpenAI-style message ``id`` and restores it on outbound requests before templating.

No network I/O and no weight downloads — an in-process LRU only.
"""
from __future__ import annotations

import copy
import os
import threading
from collections import OrderedDict
from typing import Any

REASONING_KEY = "reasoning_content"


def _enabled() -> bool:
    raw = os.environ.get("OMARCHY_REASONING_LRU", "1")
    return raw not in ("0", "false", "False", "no", "off")


def _token_estimate(text: str) -> int:
    return len(text.split())


def _max_entries() -> int:
    raw = os.environ.get("OMARCHY_REASONING_LRU_SIZE", "256")
    try:
        n = int(raw)
        return max(1, n)
    except ValueError:
        return 256


class ReasoningLRU:
    """LRU map message_id -> verbatim reasoning_content string."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0
        self._restored_reasoning_tokens = 0
        self._prefix_cache_hits = 0
        self._zero_reasoning_decay = 0
        self._evictions = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _get_locked(self, message_id: str) -> str | None:
        """Read and refresh recency with self._lock held."""
        value = self._data.get(message_id)
        if value is not None:
            self._data.move_to_end(message_id)
        return value

    def get(self, message_id: str) -> str | None:
        if not message_id:
            return None
        with self._lock:
            return self._get_locked(message_id)

    def put(self, message_id: str, reasoning: str) -> None:
        if not message_id or not isinstance(reasoning, str):
            return
        with self._lock:
            self._data[message_id] = reasoning
            self._data.move_to_end(message_id)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self._evictions += 1

    def ingest_messages(self, messages: list[dict[str, Any]]) -> int:
        stored = 0
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            mid = msg.get("id")
            if not isinstance(mid, str) or not mid:
                continue
            rc = msg.get(REASONING_KEY)
            if isinstance(rc, str) and rc:
                self.put(mid, rc)
                stored += 1
        return stored

    def hydrate_messages(self, messages: list[dict[str, Any]], *, only_if_missing: bool = True) -> int:
        filled = 0
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            mid = msg.get("id")
            if not isinstance(mid, str) or not mid:
                continue
            cur = msg.get(REASONING_KEY)
            missing = not isinstance(cur, str) or not cur
            with self._lock:
                cached = self._get_locked(mid)
                if cached is None:
                    self._cache_misses += 1
                    if missing:
                        self._zero_reasoning_decay += 1
                    continue
                self._cache_hits += 1
            if only_if_missing and not missing:
                continue
            if cur != cached:
                msg[REASONING_KEY] = cached
                tokens = _token_estimate(cached)
                with self._lock:
                    self._prefix_cache_hits += 1
                    self._restored_reasoning_tokens += tokens
                filled += 1
        return filled

    def telemetry_snapshot(self) -> dict[str, int | float]:
        with self._lock:
            hits, misses = self._cache_hits, self._cache_misses
            lookups = hits + misses
            return {
                "cache_hits": hits,
                "cache_misses": misses,
                "hit_rate": (hits / lookups) if lookups else 0.0,
                "restored_reasoning_tokens": self._restored_reasoning_tokens,
                "prefix_cache_hits": self._prefix_cache_hits,
                "zero_reasoning_decay_count": self._zero_reasoning_decay,
                "eviction_count": self._evictions,
                "entries": len(self._data),
            }

    def _prepare_owned_messages(self, messages: list[dict[str, Any]]) -> dict[str, int]:
        ingested = self.ingest_messages(messages)
        filled = self.hydrate_messages(messages)
        return {"ingested": ingested, "hydrated": filled}

    def prepare_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        msgs = copy.deepcopy(messages)
        return msgs, self._prepare_owned_messages(msgs)


def prepare_chat_request(
    body: dict[str, Any],
    cache: ReasoningLRU | None,
    *,
    enabled: bool | None = None,
    in_place: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Restore cached reasoning. Only opt into mutation for a request-owned message tree."""
    stats = {"ingested": 0, "hydrated": 0, "skipped": True}
    if enabled is None:
        enabled = _enabled()
    if not enabled or cache is None:
        return body, stats
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return body, stats
    if in_place:
        out, inner = body, cache._prepare_owned_messages(msgs)
    else:
        out = copy.deepcopy(body)
        out["messages"], inner = cache.prepare_messages(msgs)
    return out, {**inner, "skipped": False}


def record_chat_completion(
    body: dict[str, Any],
    cache: ReasoningLRU | None,
    *,
    assistant_id: str | None = None,
    reasoning_content: str | None = None,
) -> int:
    if cache is None:
        return 0
    if assistant_id and isinstance(reasoning_content, str) and reasoning_content:
        cache.put(assistant_id, reasoning_content)
        return 1
    choices = body.get("choices")
    if not isinstance(choices, list):
        return 0
    n = 0
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        mid = msg.get("id")
        rc = msg.get(REASONING_KEY)
        if isinstance(mid, str) and mid and isinstance(rc, str) and rc:
            cache.put(mid, rc)
            n += 1
    return n


_default_cache: ReasoningLRU | None = None


def default_cache() -> ReasoningLRU:
    global _default_cache
    if _default_cache is None:
        _default_cache = ReasoningLRU(_max_entries())
    return _default_cache


def prometheus_metrics(cache: ReasoningLRU | None) -> str:
    snap = cache.telemetry_snapshot() if cache is not None else {
        "cache_hits": 0,
        "cache_misses": 0,
        "hit_rate": 0.0,
        "restored_reasoning_tokens": 0,
        "prefix_cache_hits": 0,
        "zero_reasoning_decay_count": 0,
        "eviction_count": 0,
        "entries": 0,
    }
    lines = [
        "# HELP omarchy_reasoning_lru_cache_hits_total Reasoning LRU hydrate lookups that found an entry.",
        "# TYPE omarchy_reasoning_lru_cache_hits_total counter",
        f"omarchy_reasoning_lru_cache_hits_total {snap['cache_hits']}",
        "# HELP omarchy_reasoning_lru_cache_misses_total Reasoning LRU hydrate lookups with no entry.",
        "# TYPE omarchy_reasoning_lru_cache_misses_total counter",
        f"omarchy_reasoning_lru_cache_misses_total {snap['cache_misses']}",
        "# HELP omarchy_reasoning_lru_hit_rate Ratio of hydrate cache hits to lookups.",
        "# TYPE omarchy_reasoning_lru_hit_rate gauge",
        f"omarchy_reasoning_lru_hit_rate {snap['hit_rate']}",
        "# HELP omarchy_reasoning_lru_restored_reasoning_tokens_total Whitespace token estimate restored from LRU.",
        "# TYPE omarchy_reasoning_lru_restored_reasoning_tokens_total counter",
        f"omarchy_reasoning_lru_restored_reasoning_tokens_total {snap['restored_reasoning_tokens']}",
        "# HELP omarchy_reasoning_lru_prefix_cache_hits_total Assistant turns re-hydrated before engine templating.",
        "# TYPE omarchy_reasoning_lru_prefix_cache_hits_total counter",
        f"omarchy_reasoning_lru_prefix_cache_hits_total {snap['prefix_cache_hits']}",
        "# HELP omarchy_reasoning_lru_zero_reasoning_decay_total Missing reasoning with no LRU entry on hydrate.",
        "# TYPE omarchy_reasoning_lru_zero_reasoning_decay_total counter",
        f"omarchy_reasoning_lru_zero_reasoning_decay_total {snap['zero_reasoning_decay_count']}",
        "# HELP omarchy_reasoning_lru_evictions_total LRU evictions by entry count.",
        "# TYPE omarchy_reasoning_lru_evictions_total counter",
        f"omarchy_reasoning_lru_evictions_total {snap['eviction_count']}",
        "# HELP omarchy_reasoning_lru_entries Current LRU size.",
        "# TYPE omarchy_reasoning_lru_entries gauge",
        f"omarchy_reasoning_lru_entries {snap['entries']}",
    ]
    return "\n".join(lines) + "\n"


def structured_log(event: str, cache: ReasoningLRU | None, *, request_stats: dict[str, Any] | None = None) -> str:
    import json

    payload: dict[str, Any] = {
        "event": event,
        "component": "reasoning_lru",
        **(cache.telemetry_snapshot() if cache is not None else {}),
    }
    if request_stats:
        payload["request"] = request_stats
    return json.dumps(payload, separators=(",", ":"))
