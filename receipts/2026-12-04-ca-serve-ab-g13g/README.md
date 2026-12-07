# C-a serve A/B: the 13-inch M1 joins as the fifth node

The same pinned GGUF and the same three prompts ran on a 13-inch M1 MacBook
Pro (G13G) on 2026-12-07. The other four arms stay in
`receipts/2026-12-01-ca-serve-ab-r44` and `receipts/2026-11-22-ca-serve-ab`.

Model file: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, sha256 `8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc`, 2,497,280,448 bytes.

Engine: llama-server `0.7.0-dev` (build 230, commit `335916a`), Vulkan0, `Apple M1 (G13G B1)`. Three prompts, 128 tokens, three rounds, greedy.

| Prompt | Decode tok/s | TTFT ms |
|---|---:|---:|
| p1-short | 15.21 | 544.29 |
| p2-switch | 15.24 | 547.89 |
| p3-long | 15.13 | 1122.39 |

The five measured nodes, decode tok/s:

| Node | Device | p1-short | p2-switch | p3-long |
|---|---|---:|---:|---:|
| 16-inch M1 Max, RTX 5060 Ti | CUDA | 110.71 | 110.72 | 110.51 |
| DGX Spark, GB10 | CUDA | 70.29 | 69.76 | 67.57 |
| 14-inch M2 Max | Apple GPU, Vulkan | 42.75 | 42.60 | 42.62 |
| 16-inch M1 Max, Arc Pro B60 | Vulkan | 16.74 | 16.61 | 16.58 |
| 13-inch M1, G13G | Apple GPU, Vulkan | 15.21 | 15.24 | 15.13 |

Correction 2026-12-07: the original text quoted 14.83/14.88/14.75 from a
2026-12-04 run whose receipt JSON was not kept, so those figures had no
machine-readable backing. This directory's `g13g-apple-vulkan.json` is a
re-measured run at the same pin (same GGUF sha, same llama-server build 230
`335916a`, `--dev Vulkan0`, schema `omarchy-cluster-serve-ab-v1`: per-run
tokens, TTFT and digests, llama-server sha256 and `--list-devices` output,
host model and chip, GGUF hash). Its numbers replace the unrecorded ones.

Greedy decoding on the same build and model reproduces the outputs: the
first p1-short round digests to `2f71b45b215e793f` here, the same value the
original text quoted at full length. Run digest: `66ce5ed30680e97e`.
