# C-a cross-machine serve A/B: five-node medians (2026-12-19)

Card C-a on five serve nodes: one spec (`docs/serve-ab-ca.md`), one runner
(`omarchy_cluster/serve_ab.py`), one pinned GGUF
(`lmstudio-community/Qwen3-4B-Instruct-2507-GGUF` at revision
`4edb920b6f14e3b9284d4502a6485103d72cde05`, file
`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, sha256 `8cdb57cb…82641fc`). Three rounds
of three fixed prompts, 128 greedy tokens per run, TTFT and decode medians per
prompt. R103 (Cluster) adds the 13-inch M1 (G13G, jwm1) as the fifth arm; the
M6-mini arm from the R44 extension remains unmeasured.

| Arm | Host machine | GPU | Backend | Decode tok/s (p1/p2/p3) | TTFT ms (p1/p2/p3) | run digest | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rtx5060ti-cuda | 16-inch M1 Max MacBook Pro | RTX 5060 Ti | CUDA | 110.71 / 110.72 / 110.51 | 12.4 / 12.9 / 27.8 | `e2e785b607fbaec3` | 2026-12-01 |
| spark-cuda | DGX Spark (GB10) | GB10 CUDA | CUDA | 70.29 / 69.76 / 67.57 | 21.1 / 19.6 / 29.3 | `d1fba08d5425949c` | 2026-11-23 |
| m2max-apple-vulkan | 14-inch M2 Max MacBook Pro | Apple M2 Max GPU | Vulkan | 42.75 / 42.60 / 42.62 | 323 / 316 / 431 | `66ce5ed30680e97e` | 2026-11-22 |
| b60-vulkan | 16-inch M1 Max MacBook Pro | Intel Arc Pro B60 | Vulkan | 16.74 / 16.61 / 16.58 | 174 / 180 / 487 | `9892fa5ad6d01e4d` | 2026-12-01 |
| g13g-apple-vulkan | 13-inch M1 MacBook Pro (jwm1) | Apple M1 (G13G) GPU | Vulkan | 15.21 / 15.24 / 15.13 | 544 / 548 / 1122 | `66ce5ed30680e97e` | 2026-12-07 |

## Provenance

- **16-inch CUDA and B60:** `receipts/2026-12-01-ca-serve-ab-r44/` (re-measured under the unified runner).
- **M2 Max and Spark:** `receipts/2026-11-22-ca-serve-ab/` (original four-arm run; same pinned GGUF and prompts).
- **G13G:** `receipts/2026-12-04-ca-serve-ab-g13g/` (fifth node; llama-server 0.7.0-dev build 230 at `335916a`, `--dev Vulkan0`).

The G13G and M2 Max arms share the same `run_digest` (`66ce5ed30680e97e`): greedy
outputs match byte-for-byte on the token-id digests while host timing differs.

Per-arm receipts with full runs, settings, binary shas and device listings are
the JSON files beside this README.
