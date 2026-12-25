# Host-path step-loop strip and adaptive concurrency (Workbook #144)

Port of three mechanisms from Prime Intellect's INTELLECT-4 technical report
(Appendix C.2 and C.4, 2026-12-18; `prime-rl` `ConcurrencyController`, PR #3285,
Apache-2.0) into the cluster gateway. Nothing here is measured on cluster
hardware yet; the unit tests prove the contracts below.

## 1. Out-of-process prompt-prefix hashing (`omarchy_cluster/prefix_hash.py`)

INTELLECT-4 §C.4: vLLM hashes prompts and tracks cache blocks on the CPU inside
the engine step loop - about 19,000 chained SHA-256 hashes for a 75k-token
prompt - and the engines on a node run in lockstep, so a delay in one stalls
all of them. Moving block hashing to a separate process cut per-request
overhead from 51 ms to 0.36 ms. Two companion changes: chunked prefix lookups
and run-length null blocks.

- `chain_digests(data, elem_size, block)` - chained SHA-256 over blocks of
  prompt bytes (or packed uint32 token IDs). Each digest is
  `sha256(prev || len(chunk) || chunk)`, `prev` seeded from a constant, so equal
  prefixes hash equal and a short block cannot alias a long one.
- `PrefixHasher` - a persistent `python -m omarchy_cluster.prefix_hash worker`
  subprocess talking over a shared-memory slab (1 MiB prompt area + 32,768
  32-byte digests) with a one-byte doorbell on a pipe. `submit()` returns a
  `concurrent.futures.Future`; a worker thread owns the slab, so the request
  path never hashes inline. A dead worker is restarted once and the pending
  request falls back to inline hashing; prompts beyond the slab hash inline.
- `chunked_prefix_lookup(blocks, contains, chunk=16)` - longest present prefix
  by binary-searching chunk boundaries, then scanning only the first missing
  chunk.
- `rle_null_blocks` / `expand_null_blocks` - run-length encode runs of the null
  block id in block-ID lists.
- `PrefixTracker` - `submit(text)` + non-blocking `collect(future)`, returning
  `prompt_prefix_sha256` (first 16 hex of the last chain digest),
  `prompt_blocks`, `prompt_reuse_blocks` (how many leading blocks this gateway
  has hashed before), and `prompt_hash_ms` (the worker's compute time).

Gateway wiring (`gateway.py`): `serve()` builds a `PrefixTracker` unless
`OMARCHY_PROMPT_PREFIX_HASH=0` (or `--no-prompt-prefix-hash`). Each
`/v1/chat/completions` and `/v1/completions` request submits the prompt text
before slot admission and attaches the fields under `timings` when the digest
is ready (a pending digest is omitted, never waited on). Chat requests hash the
role/content text of every message in order, so a growing conversation shares
the prefix it shares with the engine. `GET /metrics` exports
`omarchy_gateway_prompt_prefix_{requests,blocks,reused_blocks,seen_blocks}`,
`omarchy_gateway_prompt_hash_fallbacks_total` and
`omarchy_gateway_prompt_hash_mode{mode=...}`.

## 2. Adaptive concurrency (`omarchy_cluster/concurrency.py`)

INTELLECT-4 §C.2: the queued share is waiting requests over requests in flight;
by Little's law it is the fraction of a request's wall-clock time spent waiting
in an engine queue. The controller sizes the cap from it on a pool-turnover
clock (every completion advances the clock by `1/inflight`):

- **Climb** - while the cap binds, grow by up to 3x per turnover, tapered to
  zero as the queued share approaches 10 % (`QUEUE_TARGET`).
- **Step search** - once the load is steady, step the cap by 1.15x-1.5x from a
  measured baseline. Keep a step up when throughput rises by at least 30 % of
  the relative increase in concurrency (d ln throughput / d ln inflight); keep
  a step down when throughput falls by less than that share of the relative
  reduction. Otherwise return to the baseline with a smaller step.
- **Overload** - a queued share above 15 % (`QUEUE_TRIM`) lowers the cap toward
  the target without cancelling; one that stays above 50 % (`QUEUE_CANCEL`)
  cancels the excess through `on_overload`. Two consecutive windows with
  throughput 25 % below the best value at the same load lower the cap
  proportionally; a third cancels the excess when latency has also doubled.

Gateway wiring: off by default. `OMARCHY_ADAPTIVE_CONCURRENCY=1` (or
`--adaptive-concurrency`) attaches an `AdaptiveConcurrency` whose `set_limit` is
`Slots.resize` and whose observations come from completions: `queued` is the
waiters parked at the `Slots` gate, `inflight` the units in flight including the
completing one, `generated` the engine's `completion_tokens`. The controller's
clock runs only while a request is admitted, so a pause between requests does not
count as lost throughput. When attached it
replaces the fixed `--concurrency-floor-tokps` gate over the same `Slots` pool.
`GET /metrics` exports `omarchy_gateway_concurrency_*` gauges (limit, turnover,
climbing, step, queued_share, elasticity, base/best throughput).

Omitted from the RL orchestrator original: the trainer-demand rule, the
call-context load projection and the weight-update pause (training-loop concerns
the gateway does not have).
