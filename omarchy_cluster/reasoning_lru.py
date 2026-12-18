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
from collections import OrderedDict
from typing import Any

REASONING_KEY = "reasoning_content"


def _enabled() -> bool:
    raw = os.environ.get("OMARCHY_REASONING_LRU", "1")
    return raw not in ("0", "false", "False", "no", "off")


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

    def __len__(self) -> int:
        return len(self._data)

    def get(self, message_id: str) -> str | None:
        if not message_id:
            return None
        if message_id not in self._data:
            return None
        self._data.move_to_end(message_id)
        return self._data[message_id]

    def put(self, message_id: str, reasoning: str) -> None:
        if not message_id or not isinstance(reasoning, str):
            return
        self._data[message_id] = reasoning
        self._data.move_to_end(message_id)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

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
            cached = self.get(mid)
            if cached is None:
                continue
            cur = msg.get(REASONING_KEY)
            if only_if_missing and isinstance(cur, str) and cur:
                continue
            if cur != cached:
                msg[REASONING_KEY] = cached
                filled += 1
        return filled

    def prepare_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        msgs = copy.deepcopy(messages)
        ingested = self.ingest_messages(msgs)
        filled = self.hydrate_messages(msgs)
        return msgs, {"ingested": ingested, "hydrated": filled}


def prepare_chat_request(
    body: dict[str, Any],
    cache: ReasoningLRU | None,
    *,
    enabled: bool | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    stats = {"ingested": 0, "hydrated": 0, "skipped": True}
    if enabled is None:
        enabled = _enabled()
    if not enabled or cache is None:
        return body, stats
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return body, stats
    out = copy.deepcopy(body)
    prepared, inner = cache.prepare_messages(msgs)
    out["messages"] = prepared
    return out, {"ingested": inner["ingested"], "hydrated": inner["hydrated"], "skipped": False}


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
