# C-b: outside results posted against omarchy-mlx and the cluster kit (2026-12-28)

Sweep of issues, discussions and forks on `joshuaswarren/omarchy-mlx` and
`joshuaswarren/omarchy-cluster` for numbers posted by outside authors.
Discussions are disabled on both repos. omarchy-cluster has zero
outside-authored issues and zero outside comments on the help-wanted rows
(#41, #42, #43, #124). 28 omarchy-mlx forks scanned: the only fork ahead of
main is `aurora-silicon/omarchy-mlx` (+1, own org); `earlvanze/omarchy-cluster`
is +2 (discover fixes, no numbers). No posted numbers live in forks — they all
live in issues.

## omarchy-mlx — issues with posted numbers

- **#1944 — Base M5 (J704/T8142/G17G C0, 24 GB)**, rjianwei. First M5 receipt:
  6/6 collect_deep ops PASS; FP16 2048² matmul 4.66 ms/iter (**3.69 TFLOPS**);
  **Qwen3-4B-4bit 52.5 tok/s decode** + ANE state. Borealis system driver,
  v0.7.56 wheel.
  https://github.com/joshuaswarren/omarchy-mlx/issues/1944
  receipt: https://mlx-omarchy-community-data.joshua-s-warren.workers.dev/v1/results/a69b290c3709cc1f128fd77b40ac87053509b75e3f392faccfe4f5505899a051

- **#1385 — M3 Air (J613/T8122/G15G, 10-core, 24 GB)**, francojc. First base-M3
  run of a released wheel (v0.7.55): 6/6 correctness; **Qwen3-4B 7.9 tok/s**,
  **Qwen3.8-2B 16.5 tok/s** decode — at a 618 MHz p-state cap (2 of 8).
  https://github.com/joshuaswarren/omarchy-mlx/issues/1385
  receipt: https://mlx-omarchy-community-data.joshua-s-warren.workers.dev/v1/results/09e6fabceb7df4fa2bc4afac37d23a8c95d639120f3415e85eb88fcc02908905

- **#173 — M3 Air (T8122/G15G, 16 GB)**, satchlj. gemma-4-E2B on a main
  `a0a879b` source build: **51.6–52.7 prompt tok/s, 2.5–2.9 generation tok/s**
  (pp512/tg128, 3 trials). v0.7.32 stalls on E2B decode step 1 (timeline hang).
  https://github.com/joshuaswarren/omarchy-mlx/issues/173
  receipt: https://mlx-omarchy-community-data.joshua-s-warren.workers.dev/v1/results/cad6ca64f5eed07e75a67f551b52bc1d9ae004e27cca94f7de1cb0aa62b30852

- **#157 — Base M2 (J413/T8112, G14G 8-core, 24 GB, NixOS/Asahi)**, invaliddayta.
  Private-ICD run: runtime suite **57/57** + copy-offset **28/28** doctests;
  **29/29** small GPU checks against NumPy references.
  https://github.com/joshuaswarren/omarchy-mlx/issues/157

- **#1381 — M4 Max (G16C)**, hci-kitten. Slow-op report with timings:
  `random.categorical` [1,151936] **~68.5 ms** (argmax+gumbel ~0.7 ms);
  `cumsum` over 151936 **~63 ms** (89 ms reverse) making top-p ~75 ms/token;
  bf16 matmul M=8 **~2.9 ms**, M=24 **~4.9 ms**, M=32 **~1.5 ms**; conv and
  conv_transpose slow; TTS-style workload real-time factor 0.22→0.45 after
  Python workarounds. v0.7.55 wheel, Borealis 26.3.0-devel.
  https://github.com/joshuaswarren/omarchy-mlx/issues/1381

- **#323 — M4 (G16G, J773g Mac mini, 16 GB)**, techmore. Part-1 tracking issue
  for first M4 GPU support; per-PR A/B receipts against main `a69d9e6` under
  `receipts/2026-11-01-m4-g16g-part1/` (linked from #322).
  https://github.com/joshuaswarren/omarchy-mlx/issues/323

- **#295 — M1 Pro (T6000/G13S)**, techmore. qmm small-M floor measured by
  dispatch trace: T=2–7 leaves the vector kernel for the coopmat prefill tile;
  proposed `MLX_OMARCHY_QMV_SMALL_T` Batch4-GEMV route with receipt
  `receipts/2026-10-28-qmm-small-t-g13s` (probe timings inside).
  https://github.com/joshuaswarren/omarchy-mlx/issues/295

- **#240 — 13-inch M2, 8 GB (J493/T8112)**, kstrat2001. Serve admission bug
  with numbers: FITS verdict at ctx 4096, first prefill chunk needs a single
  **512 MiB** allocation against a **1.00 GiB** unmeasured workspace margin →
  VK_ERROR_OUT_OF_DEVICE_MEMORY.
  https://github.com/joshuaswarren/omarchy-mlx/issues/240

- **#1798 — Qwen4RouterScoresF32 guard bug**, mijuny. Missing
  b_transposed/layout/batch guards make the #1740 fast path read [K,N] memory
  as [N,K]; corrupts M=1 decode routing on Qwen4-35B-A3B (bf16 gate weight
  promotes to a non-transposed f32 operand). Analysis with the exact layout
  conditions.
  https://github.com/joshuaswarren/omarchy-mlx/issues/1798

- **#1976 — M1 Pro 32 GB**, IlyaasK. Packaged `omarchy-mlx-vulkan 0.7.40-4`
  private ICD (`honeykrisp_icd`, mesa-git 439dc03) returns zero devices on
  linux-aurora 7.3.0; system Borealis ICD works. Environment data point, no
  perf numbers.
  https://github.com/joshuaswarren/omarchy-mlx/issues/1976

## #537 — qualification-kit tracking issue, outside lab rows

- **RyanTheTide** — v0.7.47 qualification-r3 receipts for M3 Air J615, M4 Air
  J713, M4 Pro J616s (unmodified kit); r4 receipts for the same three machines
  (J616s full-kit run status `new_suite`, J615 `incomplete`, J713 first full-kit
  run).
- **AxxzyWasTaken** — M4 Max (T6041/J616c, 32-core) qualification-r7 row on an
  isolated venv, `7.3.0-j616c-v2perf2` kernel with aura#481 113.2 W handoff.
- **kaczordodgers** — M4 Air (J713) collector receipt on Omarchy linux-aurora
  7.3.0 + Borealis 27.0.0-devel, v0.7.56 wheel.

https://github.com/joshuaswarren/omarchy-mlx/issues/537

## Outside-authored issues without numbers (kept for completeness)

- #2349 (ram2600): install.sh broken — `releases/latest` resolves to the
  `w7x-g15s-kit` scratch build with no SHA256SUMS (404 for everyone).
- #156 (invaliddayta): `MLX_BUILD_CPU=OFF` link failure (FloorDivide stub).
- #1023 (nervouna): seven fast primitives raise bare `NYI` on CPU stream.
- #311 (EttienneM), #281 (ram2600): install.sh aarch64/bash defects.
- #104 (tagevm): omarchy-mac-ml / omarchy-mlx-vulkan packages unavailable.
- #19 (georgeamccarthy): desktop stutters under GPU load — qualitative, Discord
  follow-up thread, no posted numbers.

## Cluster kit (omarchy-cluster)

- Zero outside-authored issues; the help-wanted rows that ask for outside
  numbers (#41 RTX 3090 CUDA rank, #42 second M2 Max 96 GB, #43 CUDA-or-Vulkan
  same-card pair, #124 Mac+DGX Spark one-request test) have no outside
  comments. The two forks carry no posted numbers.
