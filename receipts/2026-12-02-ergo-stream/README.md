# Amazon Ergo with streamed experts: first receipts (2026-12-02)

Model: `Amazon-FMR/Ergo` (MXFP4 routed experts, 64 layers, 256 experts top-8; 625,993,710,592 bytes per its index).
Code: `omarchy_cluster/experts.py`, the hook in `rank.py`, and the stream plan in `planner.py` (PRs #177, #178), with the Ergo
class from omarchy-mlx #1549. These runs used MLX on the CPU. No GPU and no Neural Engine ran anything.

## Results

| What | Where | Result | File |
|---|---|---|---|
| **The full model, all 64 layers, every routed expert streamed**: 5 pipeline stages run one after another as separate processes (15 GiB budget each), hidden state handed on by file, prompt "The capital of France is" | DGX Spark, CPU MLX, checkpoint on a USB SSD | next token " Paris" (top 5: Paris, a, the, in, not); peak RSS per stage 12.7-13.9 GB against a 626 GB checkpoint; 21-35 distinct experts read per MoE layer for the 6-token prompt | `results/full-model-staged-forward.txt` |
| Tiny Ergo, every MoE layer streamed, 2 experts read at a time | CPU, mlx 0.32.5 | logits bitwise equal to the resident load; 5.0e-6 from the transformers reference | `results/tiny-ergo-e2e.txt` |
| Real expert 5 of layer 1 `up_proj`, MXFP4 through `ExpertSource` vs the bf16 release | CPU | correlation 0.9930, relative L2 0.1177 | `results/mxfp4-vs-bf16-expert5.txt` |
| Rank 0 of a 2-rank split holding real layers 56-63, 12 GiB budget | DGX Spark, CPU MLX, checkpoint on a USB SSD | 8 layers streaming, 5 experts held per layer, peak RSS 10.5-10.8 GB (resident: about 78 GB) | `results/real-layers-56-63-*.txt` |
| The same, sequential reads vs 4 parallel readers, page cache dropped before each arm | same machine, same inputs | identical checksums on all 4 steps; expert-read time over 4 steps 20.41 s vs 16.56 s; fc1 reads 256 vs 230 | same |
| 8 random experts of a layer, page cache dropped | Spark USB SSD | 482 MB/s, 0.59 s per MoE layer | `results/expert-read-bench-spark.txt` |
| Random 17.8 MB preads, 1/4/8 threads | Spark USB SSD; 13-inch NVMe | 477 / 561 / 552 MB/s; 1988 / 2672 / 2683 MB/s | `results/pread-threads.txt` |
| Two-rank MLX ring, one 32 KB activation each way | Spark (stock mlx 0.32.5) to 13-inch (mlx-omarchy 0.32.4.dev), LAN | median round trip 1.482 ms over 200, payload intact | `results/ring-spark-13inch.txt` |

The real-layer runs feed random hidden states, so the routing is not real routing and almost every pick misses the
cache. The step time includes CPU compute on a shared machine and is not a decode speed.

## Commands

- `scripts/e2e_ergo_stream.py`: run from a directory holding the omarchy-mlx checkout as `mlxwt/` and this repo as `wt/`.
- `scripts/mxfp4_vs_bf16_fetch.py`, then `scripts/mxfp4_vs_bf16_compare.py`: build sparse local copies that hold only
  that expert's bytes, fetched by HTTP range. Delete them after the run.
- `scripts/full_forward.sh`: the five stages of `scripts/ergo_full_forward.py` (counts 14,15,15,15,5, rank 4 first).
- `scripts/ab_run.sh`: one arm of the real-layer A/B. It drops the page cache of the rank's shard files
  (`scripts/drop_cache.py`), then runs `scripts/ergo_real_stream.py MODEL_DIR 8 12`.
- `python3 scripts/expert_read_bench.py MODEL_DIR 1 10 20 30 40 50 60`
- `python3 scripts/pread_threads_bench.py FILE 32`
- `MLX_RANK=r python scripts/ring_test.py scripts/ring-hosts.json 200` on each host. Fill in the placeholders in
  `ring-hosts.json` first.

## Not measured here

- A run on the lab Macs.
- A GPU run.
- Real-routing hit rates.
- End-to-end decode tok/s.
