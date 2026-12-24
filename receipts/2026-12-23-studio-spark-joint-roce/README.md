# 2026-12-23: two-node Qwen3-4B inference, DGX Spark prefill to Mac Studio decode, KV over RoCEv2

The joint engine with the prompt KV crossing the 100GbE cable over RoCEv2 (MelonDMA 0.607 on the Studio), and the
same requests with the KV on the agents' HTTP path. 22:34 to 22:41 CST (04:34 to 04:41Z on the 24th).
The link itself is measured in `receipts/2026-12-23-studio-spark-roce-ab/`.

## Result

Each measured request: the same prompt (76 tokens at the prefill server), 512 generated tokens, `temperature` 0. The KV that crosses is 11,651,204
bytes. Every reply in every run has the same text (SHA-256 `06474ba3bf9f...`).

| Run | KV transport | KV transfer, ms | Decode, tokens/s | Wall, s | Studio load |
| --- | --- | ---: | ---: | ---: | ---: |
| j2 | RoCEv2, 1 wire set by hand | 19.5, 19.0, 19.0 | 86.6, 69.2, 82.3 | 7.30, 8.45, 7.46 | 66 |
| j4 | RoCEv2, 1 wire set by hand | 16.9, 20.3, 19.7 | 91.8, 95.5, 100.8 | 6.89, 6.70, 6.46 | 51 |
| j6 | RoCEv2, default wires, fixed code | 22.5, 22.9, 19.5 | 103.3, 102.6, 103.4 | 7.15, 6.25, 6.24 | 14 |
| j3 | agent HTTP over the LAN | 1018.0, 1025.3, 1016.1 | 101.7, 80.5, 92.3 | 7.32, 8.67, 7.88 | 48 |
| j5 | agent HTTP over the LAN | 1024.1, 1022.2, 1015.8 | 102.1, 102.4, 102.0 | 7.35, 7.30, 7.35 | 40 |
| j1 | asked for RoCEv2, got HTTP (the fault below) | 1006.7, 1010.5, 1012.1 | 101.7, 102.2, 67.0 | 8.07, 7.35, 9.98 | 83 |

Studio load is the one-minute figure when the run ended.

## What the numbers say

- **The KV hop is about 50 times quicker over RoCEv2**: 17 to 23 ms against 1016 to 1025 ms. The HTTP path is
  held to the Spark's 100 Mb/s LAN port (the engine reports 92 Mb/s), which is the only TCP route between the two
  machines while MelonDMA holds the card.
- **A request is about a second shorter, and decode noise hides part of that.** Median wall time over six requests
  each: 7.10 s with RoCEv2 (j2, j4) and 7.35 s with HTTP (j3, j5). Decode is 5 to 7.4 s of every request and moved
  with the Studio's load, which other work held between 40 and 83 in those runs. At load 14 (j6) the three RoCEv2
  requests took 7.15, 6.25 and 6.24 s.
- **Decode speed does not depend on the transport.** It was 103 tokens/s on RoCEv2 at low load and 102 on HTTP.
- Prefill on the Spark's CPU took 1.2 and 1.4 s the two times it evaluated all 76 prompt tokens (the first measured
  request of j1 and of j6). Every other request repeated a prompt the Spark's slot already held, evaluated one
  token and took 0.25 to 0.56 s. The KV was saved and sent again each time.

## Two faults that kept the RoCE route unused

Run j1 asked for RoCEv2 and the reply says `"transport": "lan"`. Nothing was logged.

1. **The hop gave up on RoCE when its second wire could not start.** A hop opens two wires by default. Under
   MelonDMA the second context has no RoCEv2 GID entry (`no RoCEv2 GID entry for 169.254.162.115`), and
   `_open_hop_entries` let that failure out, so the hop fell back to HTTP with one good wire in hand. It now keeps
   the wires that opened. Runs j2 and j4 worked around it with `OMARCHY_ROCE_WIRES=1`; run j6 is the fixed code with
   no override.
2. **The fallback was silent.** The joint engine now prints the reason to its log when a RoCE hop falls back.

A third one is not fixed here: `serve --engine joint` passes the RoCE route to the engine only when the address in
`--prefill-kv` is one of the route's two RoCE addresses. With MelonDMA holding the card the Mac has no TCP on the
cable, so the agent has to be reached on its LAN address and the route is never passed. These runs started
`omarchy_cluster.joint_engine` by hand with `--rdma-route`, giving it the route pinned in the Studio's `links.json`
(`results/inf-studio.sh`). The gateway was not in the path; requests went to the engine's `/generate`.

## Setup

| | DGX Spark class peer (prefill) | Mac Studio (decode) |
| --- | --- | --- |
| llama.cpp | `build-rpc-cuda`, reports `c7fc509`, `-ngl 0` (CPU) | `build-c7fc509`, reports `7e4c0a9`, Metal |
| Flags | `-c 4096 --no-kv-unified -np 1` | `-c 4096 --no-kv-unified -np 1` |
| omarchy-cluster | agent on :8041, this branch | `joint_engine` on :8045, this branch |
| Model | Qwen3-4B-Instruct-2507-Q4_K_M.gguf, SHA-256 `8cdb57cb...41fc` on both | same |

The Spark already had a file of that name with a different hash (`3605803b...`); the Studio's file was copied over
before the runs. The decode ran under `studio-gpu-lease.sh`.

## Not checked

- GPU prefill on the Spark (its GPU was at 96% from other work).
- Requests through the gateway, and through `serve --engine joint`.
- Prompts longer than 76 tokens, where the KV and the HTTP cost grow.
- More than one wire on the Studio. Why a second MelonDMA context has no GID entry was not looked into.

## Files

`results/<run>/m1..m3.json` are the engine's replies with their telemetry, `warm.json` the first request of each
run, `walls.txt` the wall times, `joint-engine.log` and `decode-llama.log` the Studio's logs, `env.txt` its state.
`results/inf-studio.sh` and `results/inf-spark-up.sh` are the launchers as last run (j6).
