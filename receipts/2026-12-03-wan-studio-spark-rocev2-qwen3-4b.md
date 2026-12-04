# 2026-12-03 — wAN: Studio<->Spark Qwen3-4B disaggregated inference over 100GbE RoCEv2 (persistent QP/MR hop)

## Result

Three measured runs, 512 completion tokens each, end-to-end (prefill on Spark CPU -> slot save -> persistent RoCEv2 KV transfer -> restore on Mac Studio -> Metal decode):

| run | completion tokens | wall s | tok/s |
|-----|-------------------|--------|-------|
| 1   | 512               | 6.18   | 82.9  |
| 2   | 512               | 5.95   | 86.0  |
| 3   | 512               | 5.85   | 87.5  |

Median ~86 tok/s. Every answer correct (Paris check + a 512-token history summary, bit-identical across runs).

## Versions / SHAs

- omarchy-cluster: merged main `269806adf4` (PR #200 auto-optimizer + PR #201 persistent RoCE hop `7ad4e02`), running on both the Spark controller and the Studio gateway.
- llama.cpp (both ends must match for the slot save/restore): `c7fc509`, version string 0.7.0-dev. The Spark: `/home/joshuawarren/llama.cpp/build/bin/llama-server`. The Studio: `/Users/joshuawarren/llama.cpp/build-c7fc509/bin/llama-server` (built under the studio lease; the old 0.1.0-dev fork at `7e4c0a9` produces an incompatible slot format - "Unable to restore slot" is the symptom).
- MelonDMA dext: 0.554 with w7K's RX steering (`cbb5308` build, activated at Studio boot 4), Spark pin `b8:59:9f:01:22:15`, flow label 0.
- Model: Qwen3-4B-Instruct-2507-Q4_K_M.gguf, snapshot `4edb920b6f14e3b9284d4502a6485103d72cde05`, identical on both hosts.

## Exact commands

Spark prefill (CPU, -ngl 0; a GPU-prefill variant is the natural follow-up):

```
/home/joshuawarren/llama.cpp/build/bin/llama-server -m "$GG" -ngl 0 --host 0.0.0.0 --port 8052 \
  -c 4096 --no-kv-unified --slot-save-path /home/joshuawarren/.local/state/omarchy-cluster/kv
```

Studio joint serve (the script `/tmp/wan-joint-serve.sh`; the environment exports
`MELONDMA_LOCAL_IP=169.254.162.115`, `MELONDMA_LOCAL_MAC=b8:59:9f:01:22:15`,
`MELONDMA_REMOTE_MAC=48:21:0b:a5:7f:31`, `DYLD_LIBRARY_PATH` at the dext build,
`OMARCHY_ROCE_SHIM=$HOME/roce-bench/omarchy_cluster/libroce_shim.so`):

```
$HOME/scratch/dhp7/pyent315/Python-roce -m omarchy_cluster.cli serve --engine joint \
  <gguf> --prefill-url http://192.168.10.105:8052 --prefill-kv 192.168.10.105:8041 \
  --llama-server /tmp/wan-llama-decode.sh --kv-dir $HOME/roce-kv-decode \
  --llama-arg=--slot-save-path=$HOME/roce-kv-decode --ctx 4096 --port 8044 --engine-port 8045
```

`/tmp/wan-llama-decode.sh` (the decode wrapper; the serve's `--llama-arg` cannot carry
the space-form flags this build needs, and `-np 1` is required so the 4096-token slot fits):

```
#!/bin/bash
exec /Users/joshuawarren/llama.cpp/build-c7fc509/bin/llama-server "$@" \
  --slot-save-path /Users/joshuawarren/roce-kv-decode --no-kv-unified -np 1 -c 4096
```

The measured run (per token accounting: the decode's usage counts only its own
prefill - the prompt KV arrives via the slot):

```
curl -s http://127.0.0.1:8044/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-4B-Instruct-2507-Q4_K_M.gguf","messages":[{"role":"user","content":"Summarize the causes of the French Revolution..."}],"max_tokens":512}'
```

Raw outputs: `/tmp/wan-joint-m{1,2,3}.json` on the Studio (this session's /tmp; the
three runs above are the durable record).

## KV hop latency

The persistent-hop microbenchmarks (same session, 100 iters per size, sha256-verified,
PR #201 body): medians 2.44 / 3.12 / 3.47 / 3.58 / 3.60 ms for 4/8/16/32/64 KiB
(vs 35.5-39.4 ms fresh-lifecycle), min 1.8-3.0 ms. The 2.95 MB joint slot rides that
same persistent QP: the whole KV handoff fits in the observed 5.9-6.2 s wall alongside
a ~2 s CPU prefill and a ~3.4 s Metal decode, i.e. the KV transfer contributes well
under a second at this size.

## Gotchas (each cost real time)

1. Both llama builds must be the same commit: the slot save/restore format is
   version-pinned ("Unable to restore slot: No available space in KV cache or invalid
   slot save file").
2. `--no-kv-unified` on BOTH servers: the modern build defaults unified and the
   unified cache cannot save slots.
3. `-np 1` (or keep other clients off the slot): with the default 4 slots the
   per-slot ctx is ctx/4 and the restore fails for a larger saved context.
4. The serve's `--llama-arg` cannot pass space-form flags through its argparse; use a
   wrapper script as `--llama-server` (done: `/tmp/wan-llama-decode.sh`).
5. Post-reboot the Studio's CX5 re-enumerates (en24-class) and the link-local address
   changes: point the control plane at the LAN IP (192.168.10.105:8041), the RDMA path
   itself rides the dext's MAC/GID raw path and is unaffected.
6. The flow label on the Spark shim must stay 0; the Studio's launchd agent must run
   the merged TLS-capable tree (a stale plain-HTTP agent breaks discovery with
   `SSL: WRONG_VERSION_NUMBER`).

## Not checked

- GPU prefill on the Spark (-ngl 99) - the natural follow-up.
- Concurrency beyond one in-flight joint request; the module lock serializes them.
- The M5/M2/16-inch legs of the Ergo fleet (this receipt covers the two-host joint).
