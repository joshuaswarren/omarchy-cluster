# C-a cross-machine serve A/B: the R44 extension (2026-12-01)

Card C-a asks for one serving workload measured with one method on four
devices, published as a unified medians receipt. This directory carries the
R44 extension (Main, 2026-11-30 19:20 CST): the spec gains the M6 mini as a
fifth arm on a fourth machine, and the 16-inch's two arms are re-measured
fresh under that spec.

One spec (`docs/serve-ab-ca.md`), one runner (`omarchy_cluster/serve_ab.py`),
one pinned GGUF (`lmstudio-community/Qwen3-4B-Instruct-2507-GGUF` at revision
`4edb920b6f14e3b9284d4502a6485103d72cde05`, file
`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, sha256 `8cdb57cb…82641fc`), three rounds
of three fixed prompts, 128 generated tokens per run, greedy, context 4096,
8 threads, one llama-server per arm, TTFT and decode medians per prompt, and a
token-id digest per run.

| Arm | Host machine | GPU | Backend | Decode tok/s (p1/p2/p3) | TTFT ms (p1/p2/p3) | run digest | llama-server | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r44-rtx5060ti-cuda | 16-inch M1 Max MacBook Pro | RTX 5060 Ti | CUDA | 110.71 / 110.72 / 110.51 | 12.4 / 12.9 / 27.8 | `e2e785b607fbaec3` | 0.8.0-dev 29c720ea | 2026-12-01 |
| r44-b60-vulkan | 16-inch M1 Max MacBook Pro | Intel Arc Pro B60 | Vulkan | 16.74 / 16.61 / 16.58 | 173.7 / 179.8 / 487.3 | `9892fa5ad6d01e4d` | 1.1.0-dev 115deee | 2026-12-01 |
| m2max-apple-vulkan | 14-inch M2 Max MacBook Pro | Apple M2 Max GPU | Vulkan | 42.75 / 42.60 / 42.62 | 323.3 / 315.7 / 431.4 | `66ce5ed30680e97e` | 0.9.0-dev cb44fdb | 2026-11-22 |
| spark-cuda | DGX Spark (GB10) | GB10 CUDA | CUDA | 70.29 / 69.76 / 67.57 | 21.1 / 19.6 / 29.3 | `d1fba08d5425949c` | 0.7.0-dev c7fc509 | 2026-11-23 |
| g13g-apple-vulkan | 13-inch M1 (G13G) | Apple M1 GPU | Vulkan | 15.21 / 15.24 / 15.13 | 544 / 548 / 1122 | `66ce5ed30680e97e` | 0.7.0-dev 335916a | 2026-12-07 |

## The five measured nodes

Four machines carried the first four arms (16-inch M1 Max with two cards, 14-inch
M2 Max, DGX Spark). The fifth node is the 13-inch M1 (G13G); see
`receipts/2026-12-04-ca-serve-ab-g13g/` and the unified table in
`receipts/2026-12-19-ca-serve-ab-5node/README.md`. The M6-mini arm stays
unmeasured.

## What the extension measured so far

The B60 arm's llama.cpp build moved from the 0.9.0-dev (8e28dfa8) build the
2026-11-22 arm used to the host's 1.1.0-dev (115deee) build. The decode
medians double (8.25 to 16.7 tok/s) while the token-id digest is unchanged
(`9892fa5ad6d01e4d`): the same text comes out faster. The 2026-11-22 B60
receipt stays on file beside this one.

The RTX 5060 Ti arm re-ran on the same 0.8.0-dev (29c720ea) build the
2026-11-22 arm used, and the decode medians rise from 98.0 to 110.7 tok/s
(+13.0 percent) with the token-id digest unchanged (`e2e785b607fbaec3`): the
same binary on the same card produced the same text faster. This receipt does
not establish the cause - the host's clock and thermal state and the model's
page-cache residency are the candidates - so both numbers stand on file and the
2026-11-22 receipt keeps the older one.

## Host notes

- Both fresh 16-inch arms ran under the idle-guard's GPU lock on boot
  `219cc7dc`, one after another, never concurrently.
- The runner's bytes on the host: `omarchy_cluster/serve_ab.py` sha256
  `af8c9d2f872ef1fdf98b0684eb5cb19a2ca3cda170564e7091d50ee5597d531f`, the same
  as the branch head. The pinned GGUF on the host is 2,497,280,448 bytes with
  the pinned sha256.
- Fifth node (G13G) receipt is committed separately; this R44 directory still
  holds only the two fresh 16-inch arms.

Per-arm receipts with the full runs, settings, binary shas and device listings
are the JSON files beside this README. The earlier arms' receipts stay in
`receipts/2026-11-22-ca-serve-ab/`.
