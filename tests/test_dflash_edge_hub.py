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


def test_edge_health_and_status(edge_hub_pair):
    hub_url, edge_url, _cfg = edge_hub_pair
    import urllib.request

    for url, path in ((hub_url, "/status"), (edge_url, "/status")):
        with urllib.request.urlopen(url + path) as r:
            st = json.loads(r.read())
        assert "tap_layers" in st
        assert st["tap_layers"] == list(spec.DEFAULT_TAP_LAYERS)
