# Hub first-run walkthrough (Q-104 offline sub-step for issue #63)

The issue's done-when needs a clean-install hardware smoke test. This
walkthrough is the offline-provable half: the exact first-run sequence, each
step annotated with the gateway API call it makes, so a reviewer can verify
the flow without a clean install and the hardware run can follow it as the
script. Base URL throughout: `http://<hub>:8020` (the gateway port).

## 1. Launch the app

Desktop launcher `Cluster.desktop` (or `omarchy-cluster app`). No terminal
involved. On first launch the app reads the hub address from
`~/.config/omarchy-cluster/hub.json`; if the file is missing the app shows the
address field pre-filled with `http://127.0.0.1:8020`.

- No API call yet; the app is local until the first refresh.

## 2. Browse available models

The catalog page opens on launch and issues one call:

- `GET /v1/models` — the gateway merges the bundled catalog with models
  actively served on the cluster. Rows show: repo name, size, served/not.

Offline expectation: with the hub unreachable the app keeps the bundled
catalog browsable (the rows gray out the pull buttons).

## 3. Pull one

Click a row's **Pull**. The app issues:

- `POST /v1/models/pull` with body `{"repo": "mlx-community/<name>"}`.

The gateway returns `200 {"repo", "path", "bytes", "weights"}` on success and
`400` (bad repo) / `500` (pull error) / `502` (download failure) otherwise.
The app shows progress from the streamed `bytes` field; a failed pull discards
partial bytes and re-enables the button (the failure-path contract tests cover
this in `tests/harbor/test_catalog_app_contract.py`).

## 4. Select it

Click the pulled row's **Select**. The app issues:

- `POST /v1/chat/completions` probe with `"model": "<repo>"` and
  `"max_tokens": 1`. The gateway refuses a mismatch (`400`, "gateway has X
  loaded") or accepts when the repo matches the loaded model. The row flips
  to **served**.

## 5. Chat

Type in the chat pane; each turn issues:

- `POST /v1/chat/completions` with `{"messages": [...], "max_tokens": N,
  "stream": true}`. Replies arrive as OpenAI-style SSE delta chunks with a
  final usage chunk and `[DONE]`.

Offline expectation: with the gateway down the turn fails with a visible
"gateway unavailable" banner and the composer keeps the draft (contract test
row 6).

## Where the hardware smoke test plugs in

On a clean install, run this walkthrough top to bottom; the smoke receipt
records: app version, hub address, the pull's `bytes`/`weights`, the select
probe's reply, one chat turn's tokens/s, and screenshots of steps 2-5. Every
step above is clickable without a terminal — if any step needs curl or a
terminal, that is a bug against this walkthrough.
