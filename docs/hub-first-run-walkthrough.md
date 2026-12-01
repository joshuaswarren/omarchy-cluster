# Hub first-run walkthrough (Q-104 offline sub-step for issue #63)

The issue's done-when needs a clean-install hardware smoke test. This
walkthrough is the offline-provable half: the exact first-run sequence of the
shipped GTK app (`omarchy_cluster/app.py`), each step annotated with the
gateway call it actually makes, so a reviewer can verify the flow without a
clean install and the hardware run can follow it as the script. Base URL
throughout: `http://<hub>:8020` (the gateway port; the app's default is
`DEFAULT_GATEWAY = http://127.0.0.1:8020`).

## 1. Launch the app

Desktop launcher `Cluster.desktop` (or `omarchy-cluster app`). No terminal
involved. The gateway address lives in a `Gtk.Entry` prefilled with
`DEFAULT_GATEWAY` (`app.py` line 174) — there is no hub.json config file;
the entry is editable and every call reads it at turn time
(`self.core.gateway = self.gateway.get_text()`).

- No API call until the first refresh.

## 2. Browse available models

The catalog refresh issues two calls:

- `GET /models` — the gateway's cached catalog rows (repo names).
- `GET /v1/models` — the models actively served on the cluster.

Both render: the served models fill the `Gtk.DropDown` selector, the cached
catalog names go to the "Cached models" label (`fetch_catalog`,
`app.py:50`). With the hub unreachable, `_request` raises
"cannot reach the gateway at ..." and the status label shows it — the app
stays open, nothing crashes.

## 3. Pull one

Type a Hugging Face repo into the repo entry ("org/model") and click
**Download**. The app issues:

- `POST /models/pull` with body `{"repo": "org/name"}` (`app.py:57`; the
  gateway accepts `/models/pull` and `/v1/models/pull`, `gateway.py:211`).

The gateway returns `200 {"repo", "path", "bytes", "weights"}` on success
and `400` (bad repo) / `500` (pull error) / `502` (download failure)
otherwise (`gateway.py:213-224`). The status label shows the outcome; a
failed pull leaves the button enabled for a retry. Partial-download
discard behaviour is defined by the gateway's `models.pull` — it is not
covered by a dedicated contract test in this tree yet.

## 4. Select it

Selection is client-side: the served models are already in the `Gtk.DropDown`
after step 2's refresh (`app.py:184`); clicking a row selects it for the
next turn. There is no probe request — `begin_turn` validates the chosen
model only when a turn is actually sent, and the gateway refuses a mismatch
with `400 "gateway has X loaded; refusing request for Y"` (`gateway.py:254`).

## 5. Chat

Type into the prompt entry and send; the app issues:

- `POST /v1/chat/completions` with a NON-streaming body
  `{"model": ..., "messages": [...], "max_tokens": N}` and reads
  `choices[0].message.content` (`chat_turn`, `app.py:60`). The gateway's
  SSE streaming contract exists (`gateway.py:276-313`) but the app does not
  send `stream:true` today.

With the gateway down, `_request` raises "cannot reach the gateway at ...",
`begin_turn` catches it and the status label shows the error with the draft
preserved.

## Where the hardware smoke test plugs in

On a clean install, run this walkthrough top to bottom; the smoke receipt
records: app version, the gateway address used, the pull's `bytes`/`weights`,
the chat turn's reply text, and screenshots of steps 2-5. Every step above is
clickable without a terminal — if any step needs curl or a terminal, that is
a bug against this walkthrough.
