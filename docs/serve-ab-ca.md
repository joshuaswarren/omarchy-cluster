# C-a cross-machine serve A/B: one spec, five arms on five machines

Card C-a asks for the same serving workload measured on five serve nodes with
one method, three rounds each, published as a unified medians receipt
(`receipts/2026-12-19-ca-serve-ab-5node/README.md`). The sibling arms were
never measured under a common spec first, so the queue re-ran the 16-inch arms
under one runner. CL07 consumes the receipts.

The 13-inch M1 (G13G, jwm1) is the fifth node (R103 cluster follow-through,
Main 2026-12-19). It uses the same pinned GGUF bytes and prompts as the other
four nodes. The M6-mini arm named in the R44 extension remains unmeasured.

## What every arm runs

- Engine: llama.cpp `llama-server`, driven through the timing path of
  `omarchy_cluster.llamacpp_engine` (`generate`, greedy sampling, `cache_prompt`
  false, llama-server's own timings with the n-1 decode correction).
- Model: one GGUF file, identical bytes on every host -
  `lmstudio-community/Qwen3-4B-Instruct-2507-GGUF` at revision
  `4edb920b6f14e3b9284d4502a6485103d72cde05`, file
  `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, sha256
  `8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc`
  (2,497,280,448 bytes). The runner verifies the hash before anything runs and
  downloads the pinned revision itself when the file is absent.
- Workload: three fixed prompts (`p1-short`, `p2-switch`, `p3-long` - the
  prompt strings are constants in the runner), 128 generated tokens each,
  greedy (temperature 0, top_p 1.0, top_k 0, min_p 0), 3 rounds per arm, one
  llama-server per arm, context 4096, 8 threads.
- Per run the receipt records prompt tokens, TTFT (llama-server `prompt_ms`;
  the first token leaves prompt evaluation on a single stream), decode time and
  rate (the n-1 corrected `predicted_per_second`), completion tokens, finish
  reason, and a token-id digest: the generated text is tokenized by the same
  server (`POST /tokenize`) and the ids hash to sha256. The per-arm `run_digest`
  hashes the per-run digests in run order, so any nondeterminism shows as a
  mismatched digest.
- Per arm the receipt records the llama-server binary sha256 and version, its
  `--list-devices` output, the GGUF hash, the host model and chip from the
  device tree, and uname.

## The arms

| Arm | Host machine | GPU | Backend family |
| --- | --- | --- | --- |
| rtx5060ti | 16-inch M1 Max MacBook Pro | RTX 5060 Ti | CUDA |
| b60 | 16-inch M1 Max MacBook Pro | Arc B60 (Pro B60) | Vulkan |
| m2max-apple | 14-inch M2 Max MacBook Pro | Apple M2 Max GPU | Vulkan |
| spark-cuda | DGX Spark (GB10) | GB10 CUDA | CUDA |
| g13g-apple-vulkan | 13-inch M1 MacBook Pro (jwm1) | Apple M1 (G13G) GPU | Vulkan |

Each host provisions its own llama.cpp build with the backend above; a build
whose `--list-devices` lists no GPU device is refused by the runner with exit 3
before anything is measured, so a half provisioned host cannot produce a quiet
zero. B60 numbers stay out of upstream llama.cpp channels; they feed the
internal card only.

## Running one arm

```sh
python -m omarchy_cluster.serve_ab --label <arm> --device <cuda|vulkan> \
    --llama-server <path to the host's GPU llama-server> --dev <Vulkan0\|CUDA0> \
    --out <receipt.json> [--port 8129] [--gguf ~/scratch/serve-ab/<file>] \
    [--ubatch 64]
```

The runner starts its own llama-server on 127.0.0.1:PORT with `-ngl 99`, waits
for `/health`, runs the rounds, terminates the server, and writes the receipt
JSON plus one `Card row:` summary line. On a host that exposes more than one
GPU device, pass `--dev <name>`: without the pin llama-server may spread layers
across every visible device, which is a split serve rather than one arm. The
runner refuses a `--dev` name its llama-server does not list. On jwm1 under the
idle-guard, Vulkan rows need `--ubatch 64` (or `-ub 64` in the ticket text) so
the guard admits the job. The first C-a B60 attempt ran without the pin on a
three-device host and is superseded; its receipt stays on file as the audit
record. The five receipts feed the unified medians receipt under
`receipts/2026-12-19-ca-serve-ab-5node/`.

## Shared host notes

Two arms share the 16-inch M1 Max host; run them one after another, never
concurrently, so each medians set measures an idle card. The GGUF download is
shared: the first arm fetches it, the second verifies the same sha256 and
skips the download.

The G13G arm runs on the 13-inch lab Mac under the idle-guard GPU ticket like
every other GPU row: provision llama-server with Vulkan, pin `--dev Vulkan0`,
verify the GGUF sha256, then `python -m omarchy_cluster.serve_ab`. Receipt:
`receipts/2026-12-04-ca-serve-ab-g13g/g13g-apple-vulkan.json` (rolled into the
five-node medians receipt).