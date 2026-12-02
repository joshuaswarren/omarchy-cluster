# Harbor gaps: offline-provable sub-steps

Issues #62, #63 and #64 each end on multi-node hardware, but each has a
piece a lane can finish offline and carry to the lab unchanged. Named
per issue; the artifact for #62 ships with this doc.

## #62: concurrent inference across multiple nodes

**Sub-step shipped here:** `omarchy_cluster/bench_concurrency.py`, the
batch harness the issue's receipt describes: N batches of K
simultaneous `/v1/chat/completions` against a gateway URL, reporting
every-200/non-empty verdict, aggregate tokens/s, p50/p95, error kinds,
and a sequential baseline. `tests/test_bench_concurrency.py` drives it
against a stub engine behind the real gateway handler, so the on-node
run is one command with real numbers. Each batch must finish within
600 s, and the receipt records `batch_wall_s` for each batch. A gateway
on another node accepts only callers that send the cluster token: the
harness sends `~/.config/omarchy-cluster/token` as a Bearer header, or
the value of `--token`:

```
python3 -m omarchy_cluster.bench_concurrency --gateway http://<node>:8090 \
    --batches 30 --width 4 --sequential 4 --out receipt-62.json
```

Remaining on-node work: run the command across two lab nodes serving
one model and attach the receipt.

## #63: native model catalog and chat app

Most of the offline surface is already covered:
`tests/test_app.py` asserts catalog fetch, pull, download failure
(`test_native_app_reports_model_download_failure`), unreachable gateway
(`test_native_app_reports_unreachable_gateway`), and the
redirect-does-not-forward-token contract; `tests/test_models.py` covers
pull validation, restart after a cut download, and 502 surfacing.

**Sub-step a pane can complete:** a clean-install smoke checklist:
stage `omarchy-cluster` plus the `com.omarchy.Cluster.desktop` entry
into a fresh user account (or temp `XDG_DATA_HOME`, which
`test_launcher_installs_into_xdg_visible_user_directory` already
proves), launch the app, and tick each box: model list renders, pull
completes, picker selects the pulled repo, one chat turn returns. The
script is `tests/manual/` material plus a receipt row; no multi-node
hardware needed, only a supported single node with the GTK runtime.

## #64: secure Thunderbolt 5 auto-join

The trust invariants are already offline-tested:
`tests/test_advertise_no_token.py` proves advertisement argv carries no
token material, and `tests/test_discover_trust.py` proves an unjoined
advertiser gets no token, a rogue name-copy gets nothing, and redirects
never carry it.

**Sub-step a pane can complete:** the auto-join state-machine fixture:
a `FakeAdvertiser` + `remember_joined`/`forget_joined` harness that
exercises the future `auto_join` module's transitions
(discover → verify → member; disconnect → re-verify → member) against
the existing trust rules, asserting at every transition that no
unauthenticated channel carries the token. Write it as
`tests/test_auto_join_flow.py` against a stub transport; the state
machine lands in `omarchy_cluster/auto_join.py` and the test pins its
contract before hardware ever sees a Thunderbolt link.
