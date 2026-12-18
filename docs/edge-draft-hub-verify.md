# Edge-draft / hub-verify (DFlash2 workbook #76)

Compact **3-layer DFlash2** drafters (Inkling FP8 card ~474 MiB) can run on a
small edge host while a **128 GB hub** verifies drafts. The edge keeps the FP8
weights resident; each speculative position ships **bf16 tap activations** for
configurable verifier layers (~23 KiB/token at the default five taps and
H=2304). **Conv kernel projections** and the **candidate selector** stay in
BF16/FP32 even when the drafter backbone is FP8.

## Roles

| Role | Command | Contract |
|------|---------|----------|
| Hub verifier | `omarchy-cluster hub-verify --port 8032` | `POST /verify`, `GET /status` |
| Edge drafter + gateway | `omarchy-cluster serve --engine edge-draft --hub-verify-url http://HUB:8032 MODEL_LABEL` | OpenAI gateway on `:8020`, engine `POST /generate` |

Production deployments plug in MLX/vLLM backends via `omarchy_cluster.dflash_edge_hub` injectable `draft_fn` / `verify_fn` or `--verifier-url` on the hub.

## Tap wire format

Binary blob (`DFT1` header) documented in `omarchy_cluster/dflash_spec.py`:
per draft position, for each tap layer, `uint16 layer_id` + `hidden_dim` bf16
lanes. Defaults match Red Hat Inkling DFlash2: tap layers `0,41,42,47,48`.

## Telemetry

Edge `POST /generate` responses include `telemetry.tap_bytes_sent`,
`draft_blocks`, `accepted_tokens`, `rejected_tokens`, and per-phase
`draft_ms` / `verify_ms` for LAN/TB5 budgeting.
