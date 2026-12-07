# C-a serve A/B: the 13-inch M1 joins as the fifth node

The same pinned GGUF and the same three prompts ran on a 13-inch M1 MacBook Pro (G13G) on 2026-12-04. The other four arms stay in `receipts/2026-12-01-ca-serve-ab-r44` and `receipts/2026-11-22-ca-serve-ab`.

Model file: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, sha256 `8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc`, 2,497,280,448 bytes.

Engine: llama-server `0.7.0-dev` (build 230, commit `335916a`), Vulkan0, `Apple M1 (G13G B1)`. Three prompts, 128 tokens, three rounds, greedy.

| Prompt | Decode tok/s | TTFT ms |
|---|---:|---:|
| p1-short | 14.83 | 546.22 |
| p2-switch | 14.88 | 551.66 |
| p3-long | 14.75 | 1127.53 |

The five measured nodes, decode tok/s:

| Node | Device | p1-short | p2-switch | p3-long |
|---|---|---:|---:|---:|
| 16-inch M1 Max, RTX 5060 Ti | CUDA | 110.71 | 110.72 | 110.51 |
| DGX Spark, GB10 | CUDA | 70.29 | 69.76 | 67.57 |
| 14-inch M2 Max | Apple GPU, Vulkan | 42.75 | 42.60 | 42.62 |
| 16-inch M1 Max, Arc Pro B60 | Vulkan | 16.74 | 16.61 | 16.58 |
| 13-inch M1, G13G | Apple GPU, Vulkan | 14.83 | 14.88 | 14.75 |

The first p1-short round on the 13-inch M1 digested to `2f71b45b215e793fb42aeb9e1bcf17c96b027b4a622159d6f00a1d14f46a2b46`. The three rounds of each prompt matched inside that arm.
