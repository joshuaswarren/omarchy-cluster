# Ergo end-to-end decode baseline (2026-12-09)

The first end-to-end decode measurement of Amazon-FMR Ergo on real weights. Prior receipts measured
streaming mechanics on a 12-layer stage from a USB SSD over CPU MLX (`2026-12-02-ergo-stream`) and
expert-read throughput (`2026-12-07-uring-expert-reads`); neither ran the whole model.

## Setup

- Host: lab Spark, DGX-Spark-class node (GB10, unified memory, 121 GiB total, ~87 GiB free at run
  time), kernel `7.0.0-1019-nvidia`, idle (load ~0.1).
- Model: `Amazon-FMR-Ergo-Hybrid` (ErgoForCausalLM, `model_flavor 55b`, 64 layers: 63 MoE + 1 dense,
  256 experts/layer, top-8, hidden 8192, mixed affine quant incl. 3-bit and unquantized overrides,
  `config.json` sha256 prefix `12f0db7b5712251a`), on a btrfs `compress=zstd:1` NVMe volume.
- Code: `omarchy_cluster` `1a57f59` (w7T worktree: rank MTP + bench), omarchy-mlx
  `serve/mlx_omarchy_ergo` adapter, MLX `0.32.5` (mlx-cuda13 wheel).
- Command (per arm, matched):

  ```
  OMARCHY_MLX_SERVE=<omarchy-mlx>/serve MLX_OMARCHY_PIPELINE_PRUNE=1 \
    python -m omarchy_cluster.cli bench --model <hybrid> --split <S> --rank <R> \
      --free-gb <GB> --prompt 16 --decode 8 --seed 7
  ```

## Numbers

| Arm | layers | resident/layer | decode tok/s | s/token | read s/token | bytes read/token |
|---|---:|---:|---:|---:|---:|---:|
| e2e stream, `[64]` rank 0, 80 GiB budget | 63 MoE + 1 dense | 30 / 256 | **0.225** | 4.450 | 4.132 (93%) | 10.0 GB |
| e2e stream, `[64]` rank 0, repeat | 63 MoE + 1 dense | 30 / 256 | 0.214 | 4.680 | 4.236 | 10.0 GB |
| e2e stream, `[64]` rank 0, **io_uring** | 63 MoE + 1 dense | 30 / 256 | 0.220 | 4.555 | 4.090 | 10.0 GB |
| low layers `[12,52]` rank 0, 40 GiB | 12 (0-11, mixed quant) | 80 / 256 | 0.624 | 1.602 | 1.554 (97%) | 3.55 GB |
| reference: stage, 159 resident | 12 (52-63) | 159 / 256 | 0.815 | 1.227 | 1.171 | 2.64 GB |
| reference: stage, all resident | 12 (52-63) | 256 / 256 | 34.3 | 0.029 | 0 | 0 |

Raw logs: `ergo-bench-e2e-64.log`, `ergo-bench-lo12.log` (bench output JSON is the last line);
reference rows from `tmp-ergo` Dec-04 arms `ergo-bench-src.log`, `ergo-bench-hyb4.log`.

The e2e arm is `mode=model`: the stage loads the dense parts of all 64 layers plus the embedding and
head (single rank owns both under `PIPELINE_PRUNE`) and streams routed experts from its own model
volume with the shipping `experts.py` overlap-prefetch path — the same code a `serve` stream plan
would run.

## Reading

- `decode_read_s_per_token` ~ `decode_s_per_token` at every resident fraction tested: the run is
  expert-read bound, and the bound scales as expected — 30 resident -> ~10.9 experts read/layer-token,
  80 -> ~13.8 (28.4 GB / 8 tokens over fewer layers is prefetched lookahead, counted), 159 -> ~12.3
  (the earlier arm read top-k misses plus a deeper lookahead window; treat 7-11 misses/layer-token as
  the routing-level figure).
- Compute per layer on GB10 is ~2.4 ms (the all-resident arm). A 64-layer serial pipeline therefore
  has a **compute ceiling of ~6.4 tok/s on this host even at infinite memory**.
- **io_uring does not move this host's e2e number.** The repeat arm (pread pool, 0.214) and the
  io_uring arm (0.220) bracket the first run (0.225): ±5% noise, identical 5476 reads / 80.2 GB —
  the read count is deterministic for a fixed seed and resident set. On the M1 Macs io_uring gained
  17-18% because four pread threads could not reach the drive's ceiling; this host's storage
  (btrfs `compress=zstd:1` over its NVMe) already saturates under the pool at ~2.2 GB/s effective,
  so the drive, not the reader, is the bound. `liburing2` was installed for arm B only; arms 1-2
  prove the pool is not the constraint.
- Ring transport is not in play here (single rank); the Dec-02 receipt measured 1.48 ms per 16 KB
  hop on the pinned route — noise against a 50 ms/token budget.

## Bottleneck and the >=20 tok/s path

Per-token serial cost = per-layer compute + expert reads (prefetch overlaps them; reads dominate
below ~95% residency). For 20 tok/s the budget is 50 ms/token:

1. **Streamed reads must reach ~0.** At the best measured reader (M1 Max registered io_uring,
   9.4 GB/s) even 1 GB/token of misses costs ~106 ms — over the whole budget. Placement and expert
   caching buy read volume down, not out; full residency of the 458 GiB Hybrid needs more unified
   memory than the current fleet has free. A smaller resident footprint (denser quant variant) or
   a much higher hit-rate expert cache is required.
2. **Per-layer compute must reach ~0.75 ms** (63 MoE layers + dense/head + ring inside 50 ms).
   GB10 measures 2.43 ms/layer; an M1 Ultra class host at its ~800 GB/s bandwidth should land near
   ~1 ms/layer — still over budget. A faster fused MoE kernel path is needed regardless of
   placement.
3. **Speculative decode is the only remaining multiplier.** The Hybrid checkpoint ships no MTP/draft
   head (`model-*.safetensors` top-level tensors: `model.layers`, `embed_tokens`, `norm`,
   `lm_head`); `rank.py`'s `_resolve_mtp_draft` needs `model.mtp_draft`. Options: n-gram /
   prompt-lookup speculation (no weights needed), or a trained draft head.

## Not measured here

- Ergo per-layer time on Metal (no weights on the lab Macs' disks; Studio's volumes are ~full).
- A multi-host `serve` stream plan end to end (this receipt is a single rank; the ring adds hops,
  not a different bottleneck).
- Quality: checksums are recorded for cross-arm identity (`-44925` e2e); no text-quality check was
  run.
