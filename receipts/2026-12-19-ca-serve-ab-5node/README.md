# C-a cross-machine serve A/B: five-node medians (R103 follow-through)

Unified medians receipt for card C-a (`docs/serve-ab-ca.md`). Five measured
serve nodes; the 13-inch M1 (G13G, jwm1) is the fifth node (R103 cluster row,
Main 2026-12-19). The M6-mini arm in the R44 extension stays unmeasured.

Per-arm JSON (schema `omarchy-cluster-serve-ab-v1`, same pinned GGUF sha256
`8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc`):

| Node | Receipt JSON |
| --- | --- |
| 16-inch M1 Max, RTX 5060 Ti | `../2026-12-01-ca-serve-ab-r44/r44-rtx5060ti-cuda.json` |
| 16-inch M1 Max, Arc Pro B60 | `../2026-12-01-ca-serve-ab-r44/r44-b60-vulkan.json` |
| 14-inch M2 Max | `../2026-11-22-ca-serve-ab/m2max-apple-vulkan.json` |
| DGX Spark, GB10 | `../2026-11-22-ca-serve-ab/spark-cuda.json` |
| 13-inch M1, G13G | `../2026-12-04-ca-serve-ab-g13g/g13g-apple-vulkan.json` |

Decode tok/s and TTFT ms medians (three prompts, 128 tokens, greedy, three
rounds):

| Node | Device | p1-short tok/s | p2-switch tok/s | p3-long tok/s | p1 TTFT ms | p2 TTFT ms | p3 TTFT ms | run digest (16) |
| --- | --- | ---:| ---:| ---:| ---:| ---:| ---:| --- |
| RTX 5060 Ti | CUDA | 110.71 | 110.72 | 110.51 | 12.4 | 12.9 | 27.8 | `e2e785b607fbaec3` |
| GB10 Spark | CUDA | 70.29 | 69.76 | 67.57 | 21.1 | 19.6 | 29.3 | `d1fba08d5425949c` |
| M2 Max | Vulkan | 42.75 | 42.60 | 42.62 | 323.3 | 315.7 | 431.4 | `66ce5ed30680e97e` |
| Arc Pro B60 | Vulkan | 16.74 | 16.61 | 16.58 | 173.7 | 179.8 | 487.3 | `9892fa5ad6d01e4d` |
| G13G M1 | Vulkan | 15.21 | 15.24 | 15.13 | 544.3 | 547.9 | 1122.4 | `66ce5ed30680e97e` |

G13G measured 2026-12-07 on jwm1 (`g13g-apple-vulkan.json`); see
`../2026-12-04-ca-serve-ab-g13g/README.md` for engine pin and correction note.
CL07 consumes this directory as the five-node medians anchor.
