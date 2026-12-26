"""Edge-draft / hub-verify loopback tests (workbook #76)."""
import json
import os
import sys
import threading
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import dflash_edge_hub as deh
from omarchy_cluster import dflash_spec as spec


class _Srv:
    def __init__(self, role, port_holder, cfg):
        self.role = role
        self.port_holder = port_holder
        self.cfg = cfg
        self.thread = None

    def start(self):
        host, port = "127.0.0.1", 0
        if self.role == "hub":
            from http.server import ThreadingHTTPServer

            deh.HubHandler.cfg = self.cfg
            self.httpd = ThreadingHTTPServer((host, port), deh.HubHandler)
        else:
            from http.server import ThreadingHTTPServer

            deh.EdgeHandler.cfg = self.cfg
            self.httpd = ThreadingHTTPServer((host, port), deh.EdgeHandler)
        self.port_holder["port"] = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()


@pytest.fixture()
def edge_hub_pair():
    hub_port = {}
    hub = _Srv("hub", hub_port, deh.hub_cfg())
    hub.start()
    hub_url = f"http://127.0.0.1:{hub_port['port']}"
    edge_port = {}
    edge = _Srv(
        "edge",
        edge_port,
        deh.edge_cfg(hub_verify_url=hub_url, block_size=4),
    )
    edge.start()
    edge_url = f"http://127.0.0.1:{edge_port['port']}"
    yield hub_url, edge_url, edge.cfg
    edge.stop()
    hub.stop()


def test_tap_bytes_per_token_default():
    assert spec.TAP_BYTES_PER_TOKEN == 5 * 2304 * 2
    assert 22 * 1024 < spec.TAP_BYTES_PER_TOKEN < 24 * 1024


def test_pack_unpack_roundtrip():
    layers = (0, 41)
    hidden = 8
    taps = [[[(i + j) & 0xFFFF for j in range(hidden)] for i in layers] for _ in range(3)]
    blob = spec.pack_tap_blob(taps, layers, hidden)
    got_layers, got_h, got = spec.unpack_tap_blob(blob)
    assert got_layers == layers and got_h == hidden and got == taps


def test_selective_quant_guard():
    bad = spec.validate_selective_quant(["layers.0.conv.kernel_projection.weight"])
    assert bad
    assert spec.validate_selective_quant(["layers.0.mlp.gate"]) == []
    assert spec.validate_selective_quant(["layers.0.candidate_selector_head"]) == []


def test_wire_blob_size_matches_pack():
    layers = (0, 41)
    hidden = 8
    taps = [[[(i + j) & 0xFFFF for j in range(hidden)] for i in layers] for _ in range(3)]
    blob = spec.pack_tap_blob(taps, layers, hidden)
    assert len(blob) == spec.wire_tap_blob_bytes(3, layers, hidden)
    assert len(blob) > spec.expected_tap_bytes(3, layers, hidden)


def test_unpack_short_blob_raises_value_error():
    with pytest.raises(ValueError, match="too short"):
        spec.unpack_tap_blob(b"DFT1" + b"\x00" * 8)


def test_hub_verify_accepts_tap_blob(edge_hub_pair):
    _hub_url, _edge_url, edge_cfg = edge_hub_pair
    draft = deh.simulate_draft(edge_cfg, [100], 3)
    body = {"draft_tokens": draft["draft_tokens"], "tap_blob_b64": __import__("base64").b64encode(draft["tap_blob"]).decode()}
    res = deh.hub_verify(deh.hub_cfg(tap_layers=edge_cfg["tap_layers"], hidden_dim=edge_cfg["hidden_dim"]), body)
    assert res["accepted"] >= 1


def test_edge_generate_loopback(edge_hub_pair):
    hub_url, _edge_url, edge_cfg = edge_hub_pair
    cfg = dict(edge_cfg)
    cfg["hub_verify_url"] = hub_url
    res = deh.edge_generate(cfg, {"prompt": "hello", "max_tokens": 6, "block_size": 4})
    assert res["completion_tokens"] == 6
    assert res["telemetry"]["tap_bytes_sent"] > 0
    assert res["telemetry"]["draft_blocks"] >= 2
    assert res["telemetry"]["errors"] == []


def test_edge_generate_rejects_bad_max_tokens(edge_hub_pair):
    _hub_url, _edge_url, edge_cfg = edge_hub_pair
    res = deh.edge_generate(edge_cfg, {"prompt": "hello", "max_tokens": "nope"})
    assert res.get("error")
    assert res["telemetry"]["errors"]


def test_hub_verify_rejects_truncated_tap_blob(edge_hub_pair):
    _hub_url, _edge_url, edge_cfg = edge_hub_pair
    draft = deh.simulate_draft(edge_cfg, [42], 3)
    need = spec.wire_tap_blob_bytes(
        len(draft["draft_tokens"]),
        edge_cfg["tap_layers"],
        edge_cfg["hidden_dim"],
    )
    blob = draft["tap_blob"][: need - 1]
    body = {
        "draft_tokens": draft["draft_tokens"],
        "tap_blob_b64": __import__("base64").b64encode(blob).decode(),
    }
    with pytest.raises(deh.EdgeHubError, match="shorter"):
        deh.hub_verify(
            deh.hub_cfg(tap_layers=edge_cfg["tap_layers"], hidden_dim=edge_cfg["hidden_dim"]),
            body,
        )


def test_generate_http_502_when_hub_unreachable():
    port_holder = {}
    edge = _Srv(
        "edge",
        port_holder,
        deh.edge_cfg(hub_verify_url="http://127.0.0.1:1", block_size=4),
    )
    edge.start()
    try:
        import urllib.error
        import urllib.request

        url = f"http://127.0.0.1:{port_holder['port']}/generate"
        req = urllib.request.Request(
            url,
            data=json.dumps({"prompt": "x", "max_tokens": 4}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 502
        payload = json.loads(exc.value.read())
        assert payload.get("error")
    finally:
        edge.stop()


def test_generate_http_400_on_bad_max_tokens(edge_hub_pair):
    _hub_url, edge_url, _edge_cfg = edge_hub_pair
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        f"{edge_url}/generate",
        data=json.dumps({"prompt": "hello", "max_tokens": "nope"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400


def test_prefix_seed_stable_from_sha256():
    import hashlib

    p = "hello"
    digest = hashlib.sha256(p.encode()).digest()
    seed = int.from_bytes(digest[:2], "big") & 0xFFFF
    cfg = deh.edge_cfg(hub_verify_url="http://127.0.0.1:1", block_size=4)
    d1 = deh.simulate_draft(cfg, [seed], 3)
    d2 = deh.simulate_draft(cfg, [seed], 3)
    assert d1["draft_tokens"] == d2["draft_tokens"]


def test_hub_verify_rejects_bad_block_index(edge_hub_pair):
    hub_url, _edge_url, _cfg = edge_hub_pair
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        hub_url + "/verify",
        data=json.dumps({"draft_tokens": [1], "block_index": "x"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400


def test_edge_generate_rejects_negative_accepted(edge_hub_pair):
    hub_url, _, edge_cfg = edge_hub_pair
    cfg = dict(edge_cfg)
    cfg["hub_verify_url"] = hub_url
    with patch.object(deh, "_post", return_value={"accepted": -1, "verified_tokens": []}):
        res = deh.edge_generate(cfg, {"prompt": "x", "max_tokens": 4, "block_size": 4})
    assert res.get("error")
    assert res["telemetry"]["draft_blocks"] == 1


def test_edge_generate_rejects_verified_len_mismatch(edge_hub_pair):
    hub_url, _, edge_cfg = edge_hub_pair
    cfg = dict(edge_cfg)
    cfg["hub_verify_url"] = hub_url
    with patch.object(
        deh,
        "_post",
        return_value={"accepted": 2, "verified_tokens": [1]},
    ):
        res = deh.edge_generate(cfg, {"prompt": "x", "max_tokens": 4, "block_size": 4})
    assert res.get("error")
    assert "verified_tokens len" in res["error"]


def test_http_limited_max_block_size_default():
    cap = spec.http_limited_max_block_size(spec.DEFAULT_TAP_LAYERS, spec.DEFAULT_HIDDEN_DIM)
    assert cap >= 2
    assert cap < spec.MAX_BLOCK_SIZE
    assert spec.estimate_verify_json_bytes(cap - 1) <= spec.MAX_HTTP_BODY_BYTES
    assert spec.estimate_verify_json_bytes(cap) > spec.MAX_HTTP_BODY_BYTES


def test_edge_generate_rejects_block_size_over_http_cap(edge_hub_pair):
    _hub_url, _edge_url, edge_cfg = edge_hub_pair
    cap = spec.http_limited_max_block_size(edge_cfg["tap_layers"], edge_cfg["hidden_dim"])
    res = deh.edge_generate(
        edge_cfg,
        {"prompt": "x", "max_tokens": 4, "block_size": cap + 1},
    )
    assert res.get("error")
    assert "block_size" in res["error"]


def test_edge_generate_rejects_oversized_block_size(edge_hub_pair):
    _hub_url, _edge_url, edge_cfg = edge_hub_pair
    res = deh.edge_generate(edge_cfg, {"prompt": "x", "max_tokens": 4, "block_size": 1500})
    assert res.get("error")
    assert "block_size" in res["error"]


def test_hub_verifier_downstream_omits_cluster_bearer(monkeypatch, tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    monkeypatch.setenv("HOME", str(tmp_path))
    token_path = tmp_path / ".config" / "omarchy-cluster" / "token"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("cluster-secret\n")
    seen: list[str | None] = []

    class StubVerifier(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.headers.get("Authorization"))
            body = b'{"accepted":1,"verified_tokens":[1]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StubVerifier)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = deh.hub_cfg(verifier_url=f"http://127.0.0.1:{port}")
        deh.hub_verify(cfg, {"draft_tokens": [1]})
    finally:
        srv.shutdown()
    assert seen == [None]


def test_remote_verify_requires_bearer(edge_hub_pair, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    hub_url, _edge_url, _cfg = edge_hub_pair
    token_path = tmp_path / ".config" / "omarchy-cluster" / "token"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("edge-hub-secret\n")
    monkeypatch.setattr(deh.HubHandler, "_peer_is_local", lambda self: False)
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        hub_url + "/verify",
        data=json.dumps({"draft_tokens": [1]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 401


def test_remote_generate_requires_bearer(edge_hub_pair, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    _hub_url, edge_url, _cfg = edge_hub_pair
    token_path = tmp_path / ".config" / "omarchy-cluster" / "token"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("edge-hub-secret\n")
    monkeypatch.setattr(deh.EdgeHandler, "_peer_is_local", lambda self: False)
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        f"{edge_url}/generate",
        data=json.dumps({"prompt": "x", "max_tokens": 2}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 401


def test_edge_health_and_status(edge_hub_pair):
    hub_url, edge_url, _cfg = edge_hub_pair
    import urllib.request

    for url, path in ((hub_url, "/status"), (edge_url, "/status")):
        with urllib.request.urlopen(url + path) as r:
            st = json.loads(r.read())
        assert "tap_layers" in st
        assert st["tap_layers"] == list(spec.DEFAULT_TAP_LAYERS)


@pytest.mark.parametrize("verified", ["ab", {"a": 1, "b": 2}, 5, [1, "x"], [1, None], [1, 1.5], [1, True]])
def test_parse_verify_response_refuses_tokens_that_are_not_ids(verified):
    with pytest.raises(deh.EdgeHubError) as exc:
        deh._parse_verify_response({"accepted": 2, "verified_tokens": verified}, [7, 8, 9])
    assert exc.value.phase == "verify"
    assert "verified_tokens" in str(exc.value)


def test_parse_verify_response_keeps_a_list_of_ids():
    assert deh._parse_verify_response({"accepted": 2, "verified_tokens": [7, 8]}, [7, 8, 9]) == (2, [7, 8])
    assert deh._parse_verify_response({"accepted": 2}, [7, 8, 9]) == (2, [7, 8])


def test_edge_generate_refuses_verified_tokens_that_are_not_ids(edge_hub_pair):
    hub_url, _, edge_cfg = edge_hub_pair
    cfg = dict(edge_cfg)
    cfg["hub_verify_url"] = hub_url
    with patch.object(deh, "_post", return_value={"accepted": 2, "verified_tokens": "ab"}):
        res = deh.edge_generate(cfg, {"prompt": "x", "max_tokens": 4, "block_size": 4})
    assert "verified_tokens" in res["error"]
    assert res["telemetry"]["errors"][0]["phase"] == "verify"
    assert res["telemetry"]["draft_blocks"] == 1


def _full_accept(cfg, body):
    draft = list(body.get("draft_tokens") or [])
    return {"accepted": len(draft), "verified_tokens": draft}


def _run_edge(overlap, verify_fn, draft_fn=None, max_tokens=8, block_size=4):
    port_holder = {}
    hub = _Srv("hub", port_holder, deh.hub_cfg(verify_fn=verify_fn))
    hub.start()
    try:
        cfg = deh.edge_cfg(
            hub_verify_url=f"http://127.0.0.1:{port_holder['port']}",
            block_size=block_size,
            draft_fn=draft_fn,
            overlap=overlap,
        )
        return deh.edge_generate(
            cfg, {"prompt": "hello", "max_tokens": max_tokens,
                  "block_size": block_size})
    finally:
        hub.stop()


def test_overlap_prefetch_hits_on_full_accept():
    res = _run_edge(True, _full_accept)
    assert res["completion_tokens"] == 8
    tel = res["telemetry"]
    assert tel["overlap"] is True
    assert tel["prefetch_drafts"] >= 1
    assert tel["prefetch_hits"] >= 1
    assert tel["prefetch_misses"] == 0


def test_overlap_parity_serial_vs_pipelined():
    def mixed(cfg, body):
        draft = list(body.get("draft_tokens") or [])
        if body.get("block_index") in (1, 3):
            keep = max(1, len(draft) - 1)
            return {"accepted": keep, "verified_tokens": draft[:keep]}
        return _full_accept(cfg, body)

    serial = _run_edge(False, mixed, max_tokens=10)
    piped = _run_edge(True, mixed, max_tokens=10)
    assert piped["text"] == serial["text"]
    assert piped["completion_tokens"] == serial["completion_tokens"]
    assert piped["telemetry"]["prefetch_misses"] >= 1
    assert piped["telemetry"]["errors"] == []


def test_overlap_discards_prefetch_on_partial_accept():
    contexts = []

    def draft_fn(cfg, prefix_ids, n_draft):
        contexts.append(list(prefix_ids))
        return deh.simulate_draft(cfg, prefix_ids, n_draft)

    def partial_first(cfg, body):
        draft = list(body.get("draft_tokens") or [])
        if body.get("block_index") == 0:
            keep = max(1, len(draft) - 1)
            return {"accepted": keep, "verified_tokens": draft[:keep]}
        return _full_accept(cfg, body)

    res = _run_edge(True, partial_first,
                    draft_fn=draft_fn, max_tokens=8)
    tel = res["telemetry"]
    assert res["completion_tokens"] == 8
    assert tel["prefetch_drafts"] >= 1
    assert tel["prefetch_misses"] >= 1
    # The third draft context is the TRUE committed continuation (seed +
    # one verified token), not the optimistic seed+block the prefetch used.
    assert len(contexts) >= 3
    seed_plus_block = contexts[1]           # optimistic prefetch context
    true_ctx = contexts[2]                  # re-draft after the partial accept
    assert len(seed_plus_block) == 1 + 3    # seed + full 3-token block
    assert len(true_ctx) == 1 + 2           # seed + the two kept tokens
    assert true_ctx != seed_plus_block      # discarded, not reused


def test_overlap_prefetch_drafts_while_verify_in_flight():
    saw_prefetch_in_flight = []
    prefetch_done = threading.Event()

    def draft_fn(cfg, prefix_ids, n_draft):
        if len(prefix_ids) > 1:
            prefetch_done.set()
        return deh.simulate_draft(cfg, prefix_ids, n_draft)

    def verify_fn(cfg, body):
        saw_prefetch_in_flight.append(prefetch_done.wait(5))
        return _full_accept(cfg, body)

    res = _run_edge(True, verify_fn,
                    draft_fn=draft_fn, max_tokens=8)
    assert res["telemetry"]["errors"] == []
    assert res["completion_tokens"] == 8
    # The first verify observed the block-2 draft already running.
    assert saw_prefetch_in_flight and saw_prefetch_in_flight[0] is True


def test_overlap_verify_error_propagates():
    def dead_hub(cfg, body):
        raise deh.EdgeHubError("verify", "hub down")

    res = _run_edge(True, dead_hub)
    assert res.get("error")
    assert res["telemetry"]["errors"]


def test_overlap_env_off_is_serial(monkeypatch):
    monkeypatch.setenv("OMARCHY_DFLASH_OVERLAP", "0")
    cfg = deh.edge_cfg(hub_verify_url="http://127.0.0.1:1")
    assert cfg["overlap"] is False
    monkeypatch.setenv("OMARCHY_DFLASH_OVERLAP", "1")
    cfg = deh.edge_cfg(hub_verify_url="http://127.0.0.1:1")
    assert cfg["overlap"] is True
