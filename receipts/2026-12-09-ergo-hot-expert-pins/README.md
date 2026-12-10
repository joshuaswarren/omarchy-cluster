# Ergo hot-expert residency — DGX Spark before/after

Machine: DGX Spark (GB10, 121 GiB RAM, T5 SSD at the offload mount). Model:
Amazon-FMR-Ergo-Hybrid, 64 layers of which 63 stream routed experts, 17
resident per layer at the 48 GiB bench budget. Branch: w98/ergo-expert-pins.

## Harness

    omarchy_cluster.cli bench --model <hybrid> --split 64 --rank 0 \
        --prompt 96 --decode 24 --free-gb 48 --cold --picks picks.json

`--picks` replays a recorded routing trace (w94: 1 prefill call of 96 tokens +
24 decode calls per layer, results/picks.json) through every streamed layer, so
each arm sees identical real routing skew; the gate's real scores still weight
the output. Page cache dropped before each arm (--cold). The checksum is the
parity receipt: every arm must produce the same one.

## Results (median decode step)

| arm | config | decode tok/s | decode read s/tok | hit rate | reads | checksum |
|-----|--------|--------------|-------------------|----------|-------|----------|
| A   | LRU only (OMARCHY_EXPERT_DYNPIN=0)      | 0.0919 | 7.63 | 0.352 | 24498 | -138376.118 |
| B'  | pin-file, raw (all-call) counts        | 0.0748 | 9.72 | 0.384 | 24312 | -138376.118 |
| B   | pin-file, per-call normalized counts   | 0.1376 | 4.77 | 0.497 | 19828 | -138376.118 |
| C   | dynpin only, no file                   | 0.0934 | 7.26 | 0.353 | 24470 | -138376.118 |
| A2  | LRU control repeat                     | 0.0918 | 7.58 | 0.352 | 24498 | -138376.118 |

B' is a documented regression arm: a profile whose counts are NOT per-call
normalized ranks prefill-hot experts (a 96-token call outvotes each 1-token
call 96:1) — coverage of decode picks 42.5% vs 66.3% for the normalized top-13,
and the extra pinning shrinks the LRU share to 4 slots. That is why
RouteProfile.add and the dynamic counts now weight every routing call equally.

Arm C converges late in a 25-call trace (geometric promote at 64/128/256…
records; the tail calls reach ~0.74 hit in a direct ExpertCache replay of the
trace). Dynpin itself was superseded upstream before merge: PR #247 landed
`repin()` + OMARCHY_EXPERT_AUTOPIN_EVERY, a periodic full re-derive of the hot
set, which converges inside one repin interval. What survives of this lane's
analysis landed on top of it as the per-call normalization: #247's raw
bincount counts would have let one 96-row prefill call outweigh every decode
call 96:1 (the exact arm-B' failure), so `RoutePlan.record` and
`RouteProfile.add` now weight every call equally.

Ceiling at this budget: decode_read_s_per_token is the stall; at ~15 MB per
expert-part read and the measured ~0.5-0.6 GB/s device rate, each 1% of extra
miss rate is ~1.4s/token over 126 projection-reads per token.

Logs: results/. expert_hit_rate = 1 - reads/lookups over the whole run.
