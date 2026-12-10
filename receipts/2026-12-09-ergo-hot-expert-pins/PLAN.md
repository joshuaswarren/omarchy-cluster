# PLAN — Ergo expert-streaming speedup on DGX Spark (w98)

Hardware: DGX Spark GB10, 121 GiB, T5 SSD /mnt/offload. Model: Amazon-FMR-Ergo-Hybrid
(64 layers, 63 MoE streamed, 17 experts resident/layer at --free-gb 48).
Harness: `omarchy_cluster.cli bench --model ... --split 64 --rank 0 --prompt 96
--decode 24 --free-gb 48 --cold --picks picks.json` — real-routing replay of the
w94 trace (1×96-tok prefill + 24 decode calls/layer), cold page cache each arm.
Checksum must be identical across arms (lossless parity).

## Runs
| arm | config | decode_tok_s | decode_read_s/tok | hit | reads | checksum |
|-----|--------|-------------|-------------------|-----|-------|----------|
| A | LRU only (DYNPIN=0) | 0.0919 | 7.63 | 0.352 | 24498 | -138376.118 |
| B' | pin-file, ALL-call counts | 0.0748 | 9.72 | 0.384 | 24312 | -138376.118 |
| B | pin-file, per-call counts | 0.1376 | 4.77 | 0.497 | 19828 | -138376.118 |
| C | dynpin only | 0.0934 | 7.26 | 0.353 | 24470 | -138376.118 |
| A2 | LRU control repeat | 0.0918 | 7.58 | 0.352 | 24498 | -138376.118 |

## Findings
- RouteProfile raw counts are prefill-dominated: all-call top-13 covers 42.5% of
  decode picks; per-call-normalized top-13 covers 66.3%. Fixed: RouteProfile.add
  and dynpin _note now weight each routing call equally (1/n_uniq per expert).
- B' regressed vs baseline — wrong experts pinned (prefill-hot, decode-cold)
  plus only 4 LRU slots left. Do not ship raw-count profiles.

## Postscript — rebase onto #247
Main merged PR #247 (`repin()` + OMARCHY_EXPERT_AUTOPIN_EVERY, a periodic
re-derive of the pinned set from live routing counts) while this lane's PR was
open. This branch was reset onto it; the dynpin implementation was dropped —
#247's repin converges in one interval vs the promote schedule's hundreds of
records. What remains of this lane: the --picks replay harness, the hit-rate
counter, and the per-call normalization — applied now to #247's RoutePlan
counts too, which had the same raw-bincount prefill domination. Arm B was
re-run at the rebased head (results/armB-rebase.log).

## Rebased-head re-run
arm B at the rebased head (636f668, atop #247): 0.1375 tok/s, read 4.79
s/tok, hit 0.497, checksum identical — the chunked pin reads changed nothing
measurable (was 0.1376). results/armB-rebase.log.
