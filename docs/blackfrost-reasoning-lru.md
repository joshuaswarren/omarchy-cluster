# Blackfrost ReasoningLRU (Workbook Entry #74)

Verbatim ``reasoning_content`` for assistant turns is keyed by message ``id`` in an
in-process LRU. The gateway hydrates stripped histories before ``/generate`` so
chat templates and prefix caches see the same reasoning text as the original turn
(avoiding prefix invalidation and zero-reasoning decay on replay).

## Enable

Default **on** at the gateway (:8020). Disable with ``OMARCHY_REASONING_LRU=0``.
Capacity: ``OMARCHY_REASONING_LRU_SIZE`` (default 256 ids).

## Client contract

1. Assign stable ``id`` on assistant messages in ``messages[]``.
2. First turn: include ``reasoning_content`` on the assistant row (stored in LRU).
3. Later turns: omit ``reasoning_content`` on prior assistant rows with the same
   ``id``; the gateway restores the cached verbatim string before the engine runs.
4. Optional on the request body: ``assistant_message_id`` +
   ``assistant_reasoning_content`` to seed the cache for the completion about to be
   generated; the JSON response may echo ``id`` / ``reasoning_content`` on the
   assistant message when those fields are present.

## Module

``omarchy_cluster/reasoning_lru.py`` — ``ReasoningLRU``, ``prepare_chat_request``,
``record_chat_completion``. Usable without the gateway for harness middleware.

## Telemetry

Gateway ``GET /metrics`` (and ``/v1/metrics``) exports Prometheus counters and a
hit-rate gauge: cache hits/misses, restored reasoning tokens (whitespace token
estimate), prefix-cache hydrations, zero-reasoning decay lookups, and LRU evictions.
Each chat request that runs ReasoningLRU logs one JSON line with cumulative snapshot
plus per-request ``ingested`` / ``hydrated`` counts.

## Tests

``tests/test_reasoning_lru.py``, ``tests/test_gateway_reasoning_lru.py``,
``tests/test_reasoning_lru_telemetry.py``.
