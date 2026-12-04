# NFS chunked-eval receipt (PR #202 review ask)

Question: does `rank._pipeline_load` with per-chunk `mx.eval` (this PR) load a
stage-sized checkpoint over NFS end to end, and what do the per-chunk command
buffers cost?

## Setup

- Node: an M1 Ultra Mac Studio, macOS, Metal.
- Checkpoint: 16.1 GB sharded (model-0000{1,2,3}-of-00003.safetensors + index,
  arch `qwen3_5`), read through a read-only NFS mount.
- mlx-lm 0.32.2, single-rank distributed group (world size 1).
- `run_receipt.py` wraps `mx.eval` to time every chunk, then calls the real
  `rank._pipeline_load`, which takes this PR's chunked path (non-layer parameters
  first, then one eval per layer).

## Result (`receipt.log`, the committed run)

| Metric | Value |
|---|---|
| Chunked evals | 66 |
| Largest chunk | 2.00 s (embedding + head) |
| Chunks over 1 s | 1 |
| Whole load (wall) | 22.7 s |
| Bytes loaded | 15.1 GB |
| Effective read rate | ~755 MB/s |

Every layer-sized chunk lands at 0.26-0.28 s. The log's `model_path` is
redacted to `/Volumes/<nfs-share>/…`; two earlier unlogged invocations of the
same script on the same path showed the same shape (66 chunks, largest
1.94-1.96 s, 19.9-22.9 s wall, 790-872 MB/s).

## Interpretation

The failure this PR fixes was one `mx.eval` over a whole 606 GiB pipeline stage:
a single Metal command buffer reading every shard over NFS, killed by
`kIOGPUCommandBufferCallbackErrorTimeout`. The chunked path bounds every buffer
to one layer's shards; this receipt shows the fixed path completing over NFS with
per-layer buffers at ~0.27 s each.

The timeout itself is not reproducible at this scale by design — a 15 GiB
checkpoint cannot outlive the command timeout from one layer-sized buffer. The
receipt pins that the fixed path loads a sharded checkpoint over NFS end to end
and records the timings.
