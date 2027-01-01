# Milestone 1 vendor-OS baseline matrix — CPU dry-run receipt (CL02)

`dry-run/` holds the output of the CPU self-test at this commit:

    python -m omarchy_cluster.baseline_matrix --dry-run --repeats 2 \
        --out-dir receipts/milestone1-baseline-matrix/dry-run

`--dry-run` runs the whole pinned matrix (Llama-3.1-8B-Q4 and Qwen3-1.7B-Q4,
one cold run plus `--repeats` warm runs each) against the loopback EXO mock —
no EXO server, model download, GPU or power probe. Every `run.json` validates
as `cl02-baseline/1` and carries the eight metrics the milestone captures:
token digest, TTFT, decode tok/s, total s, RAM/VRAM peaks, LAN Mbps,
energy/power (null under `--power-source none`), and the error list.

The harness reports a run as failed when cold and warm token digests differ:
the drift surfaces in `matrix.json` `errors` and the command exits nonzero.
The live path is the same runner; on a vendor-OS host run without `--dry-run`:

    python -m omarchy_cluster.baseline_matrix --power-source nvidia-smi \
        --iface eth0 --expected-digest Llama-3.1-8B-Q4=3cd8e00e67750471 \
        --expected-digest Qwen3-1.7B-Q4=6aef0ba54d8a5bc8 \
        --out-dir ~/cl02-out

The digests above are the CL04 Spark row's parity targets; see
`receipts/milestone1-status-2026-11-26.md`.
