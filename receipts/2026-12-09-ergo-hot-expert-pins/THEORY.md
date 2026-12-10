# THEORY — Ergo expert-streaming speedup on DGX Spark (w98)

## Symptom (w94 baseline, omarchy-cluster#244)
Ergo-Hybrid 64 layers, 30/256 experts resident per layer: 0.2247 tok/s decode,
4.13–4.55 s/token of it waiting on expert reads (~90% I/O stall), 80 GB read per
24-token run under *random* routing.

## Ceiling model (decode, c1)
Per token the switch reads `top_k × (1 − hit) × expert_bytes` per projection per
layer. With ~14.7 MB/expert-part-set, 63 layers × 2 projections × ~5.4 misses
× 14.7 MB ≈ 12 GB/token at ~0.5–1 GB/s effective on the T5 → multi-second tokens.
The floor is not bandwidth but *miss count*. Hit rate is the only lever that
moves an order of magnitude here:

- hit 0% (uniform worst) → 8 reads/token/layer-proj
- hit ~34% (LRU-17 under real routing) → ~5.3
- hit ~80% (pinned top ~13–22 by frequency) → ~1.6 → decode ≈ 4.5s → ~1.5s

## Measured routing facts (w94 trace: 63 layers × 24 decode steps, /tmp/w94-trace)
- L→L+1 same-token pick overlap: 3.6% → cross-layer speculative prefetch wastes
  ~96% of the scarce read bandwidth. Dead end; documented, not implemented.
- Same-layer t→t+1 overlap: 33.6% (t→t+2: 31.8%) → LRU has some temporal reuse.
- Hot-set coverage: top-8 → 51.5%, top-16 → 72%, top-24 → 83%, top-28 → 87%,
  top-32 → 90%, top-48 → 97%.

## Design (chosen over alternatives)
- **Dynamic promotion (dynpin)**: ExpertCache counts picks per expert and, every
  128 picks, refreshes `pinned` = seed ∪ freq-top up to the existing pin share
  (capacity − max(cap/4,1)). No profile artifact needed; serve ranks get it by
  default (OMARCHY_EXPERT_DYNPIN=0 disables). Pure cache-policy: lossless.
- **Trace replay** (`bench --picks FILE`): substitutes recorded expert ids for
  the gate's so A/B arms see identical *real* routing skew (the gate's real
  scores still weight the combination). Checksums are comparable across arms.
- **File pinning** (already on main via OMARCHY_EXPERT_PIN + RouteProfile):
  measured as a second arm to isolate dynpin's contribution.

## Not done (ruled out by data)
- Cross-layer speculative prefetch: 3.6% pick overlap.
- I/O batching: already merged (iobatch io_uring, DEPTH 64, O_DIRECT).
- Cold-expert async prefetch within a layer: already merged (submit() overlap +
  fc1→fc2 cross-projection prefetch + PrefetchedShared).

## Parity contract
All arms replay identical picks over identical hidden states (same seed) → the
checksum must match bit-for-bit. Any divergence = math changed = reject.
