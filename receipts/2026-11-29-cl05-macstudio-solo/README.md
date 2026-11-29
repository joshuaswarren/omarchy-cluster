# CL05 — Milestone 1 macOS solo baseline (CL02) — Mac Studio M1 Ultra fallback

CL05 run on **2026-11-29**. jwm2 stayed on Omarchy Linux all day (no macOS
window opened), so the run used the row's named fallback host: the **Mac
Studio (Apple M1 Ultra, macOS 26.6.2)**, per the CL05 sheet ("note the chip
in run.json host").

## Pins (matching CL04)

- Harness: omarchy-cluster `6d2636c93d` (PR 136 `baseline_solo`)
- EXO: `a60b95698ca8` (`v0.3.70`), solo node, namespace `omarchy-m1-exo`, API 52415
- Models (PINNED_MODELS HF revisions, seed 42, temperature 0):
  - `Llama-3.1-8B-Q4` `241a666dad6cb93c8ff213d39a7f34a36bf26db4`, 8192-token prompt, 32 new
  - `Qwen3-1.7B-Q4` `3b1b1768f8f8cf8351c712464f906e86c2b8269e`, runner-default 54-token prompt, 64 new

## Results (cl02-baseline/1, `run.json` committed beside this note)

| model | token_digest | ttft_s | decode_tok_s | ram_peak_mb | errors |
|---|---|---|---|---|---|
| Llama-3.1-8B-Q4 | `3cd8e00e67750471` | 31.74 | 25.617 | 6661.7 | none |
| Qwen3-1.7B-Q4 | `e8718be6181b0027` | 4.13 | 124.996 | 1255.1 | none |

Prompt sha256_16: Llama `2537e823c425e19d` (byte-identical to the CL04 pair
dry-run receipt), Qwen `d0e45a6a397b3c8f`.

## Digest parity vs CL04

The token-id digest uses w86's scheme: the runner hashes ordered integer
token IDs, re-tokenizing the generated text with the model's HF tokenizer at
the pinned revision (`--token-id-cmd`, the exact command recorded in each
`exo-pair-details.json`). CL04's Spark (DGX OS) receipt was not yet published
when this ran; the digests above are committed so the parity check is a
mechanical string compare when CL04 lands.

## Notes / limitations

- `power_source: "none"` in both receipts: passwordless sudo IS available on
  the Studio, but the runner's powermetrics probe produced no samples during
  the request windows, so `energy_j`/`power_avg_w` are null. Energy columns
  are therefore NOT comparable to a powermetrics-sourced CL04.
- Studio-side staging: `~/src/exo-cl05` (pinned clone; needed `uv sync
  --extra mlx` — the bare `uv sync` lacks MLX and the first attempt 503'd
  with `ModuleNotFoundError: mlx`) and `~/src/omarchy-cluster-cl05` at the
  harness pin. The exo dashboard had to be built (`npm run build`) before
  the API would start.
- The 8192-token Llama prefill dominates TTFT on the solo node (31.7 s);
  decode is the comparable number.
- Raw artifacts on the Studio: `~/scratch/cl05/20261129T200153Z-macstudio-m1ultra/`.

— wAC, 2026-11-29
