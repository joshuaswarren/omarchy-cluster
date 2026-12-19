"""Startup P2P verification for rdma_capable routes (Project Maya #1852):
a board can advertise RDMA while the path is dead, so latency_us/path_mtu
are earned by a measured cross-host verbs exchange through the agents -
never by advertised facts alone. Anything less keeps prefer_roce on TCP."""
import hashlib
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent
from omarchy_cluster import probe
from omarchy_cluster import roce_transport
from omarchy_cluster import token as cluster_token

NODES = {"a": {"ip": "192.0.2.1", "port": 8025},
         "b": {"ip": "192.0.2.2", "port": 8025}}

INFO_A = {"qp_num": 11, "psn": 0, "gid": "00" * 10 + "ffff" + "0a000001",
          "rkey": 7, "vaddr": 4096, "buf_len": 1 << 20, "path_mtu": 1024,
          "gid_index": 3}
INFO_B = {"qp_num": 22, "psn": 0, "gid": "00" * 10 + "ffff" + "0a000002",
          "rkey": 7, "vaddr": 4096, "buf_len": 1 << 20, "path_mtu": 1024,
          "gid_index": 3}

PAYLOAD = bytes((i * 37 + 19) & 0xFF for i in range(probe.VERIFY_BYTES))
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def _route():
    return {"a_node": "a", "b_node": "b", "a_ip": "10.0.0.1",
            "b_ip": "10.0.0.2", "rdma_capable": True,
            "latency_us": None, "path_mtu": None}


def _fake_kv(calls):
    def kv(ip, port, name, data=None, method=None, timeout=30):
        calls.append((ip, name, method or "PUT"))
        return {"deleted": True}
    return kv


def test_verify_fills_roce_numbers_only_after_two_verified_hops(monkeypatch):
    calls = []

    def fake_post(ip, port, path, payload, timeout=60):
        calls.append((ip, path))
        if path == "/v1/roce-listen":
            return {"token": "tok", **INFO_B}
        if path == "/v1/roce-arm":
            return dict(INFO_A)
        if path == "/v1/roce-recv":
            return {"bytes": probe.VERIFY_BYTES, "sha256": PAYLOAD_SHA}
        if path == "/v1/roce-go":
            return {"bytes": probe.VERIFY_BYTES, "hop_us": 6.9}
        raise AssertionError("unexpected %s" % path)

    monkeypatch.setattr(probe, "post", fake_post)
    monkeypatch.setattr(probe, "_kv_request", _fake_kv(calls))
    route = _route()
    probe.verify_roce(route, NODES)
    assert route["roce_verify"] == "verified"
    assert route["latency_us"] == 6.9
    assert route["path_mtu"] == 1024
    assert roce_transport.prefer_roce(route)
    # both directions ran and both nodes' probe files were cleaned up
    assert calls.count(("192.0.2.1", "/v1/roce-arm")) == 1
    assert calls.count(("192.0.2.2", "/v1/roce-arm")) == 1
    assert (("192.0.2.1", calls[0][1], "DELETE") in calls or
            sum(1 for c in calls if len(c) == 3 and c[2] == "DELETE") == 2)


def test_failed_exchange_keeps_the_route_on_tcp(monkeypatch):
    """A dead path: the transfer test raises; latency_us/path_mtu stay
    None so prefer_roce refuses the route - the safe automatic fallback."""

    def fake_post(ip, port, path, payload, timeout=60):
        if path == "/v1/roce-listen":
            return {"token": "tok", **INFO_B}
        if path == "/v1/roce-arm":
            return dict(INFO_A)
        if path == "/v1/roce-recv":
            raise TimeoutError("chunk 0 never arrived")
        if path == "/v1/roce-go":
            return {"bytes": 0, "hop_us": None}
        raise AssertionError("unexpected %s" % path)

    monkeypatch.setattr(probe, "post", fake_post)
    monkeypatch.setattr(probe, "_kv_request", _fake_kv([]))
    route = _route()
    probe.verify_roce(route, NODES)
    assert route["latency_us"] is None
    assert route["path_mtu"] is None
    assert route["roce_verify"].startswith("failed")
    assert not roce_transport.prefer_roce(route)


def test_old_agent_without_verify_endpoints_stays_on_tcp(monkeypatch):
    """An agent that predates the endpoints answers 404; advertised
    capability is demoted, never trusted."""

    def fake_post(ip, port, path, payload, timeout=60):
        raise urllib.error.HTTPError(
            "https://x/v1/roce-listen", 404, "not found", None, None)

    monkeypatch.setattr(probe, "post", fake_post)
    monkeypatch.setattr(probe, "_kv_request", _fake_kv([]))
    route = _route()
    probe.verify_roce(route, NODES)
    assert route["roce_verify"].startswith("failed")
    assert not roce_transport.prefer_roce(route)


def test_corrupted_payload_fails_verification(monkeypatch):
    """A transfer that lands wrong bytes is a dead path, not an eligible one."""

    def fake_post(ip, port, path, payload, timeout=60):
        if path == "/v1/roce-listen":
            return {"token": "tok", **INFO_B}
        if path == "/v1/roce-arm":
            return dict(INFO_A)
        if path == "/v1/roce-recv":
            return {"bytes": probe.VERIFY_BYTES, "sha256": "0" * 64}
        if path == "/v1/roce-go":
            return {"bytes": probe.VERIFY_BYTES, "hop_us": 6.9}
        raise AssertionError("unexpected %s" % path)

    monkeypatch.setattr(probe, "post", fake_post)
    monkeypatch.setattr(probe, "_kv_request", _fake_kv([]))
    route = _route()
    probe.verify_roce(route, NODES)
    assert route["roce_verify"].startswith("failed")
    assert route["latency_us"] is None


def test_missing_reverse_hop_timing_stays_on_tcp(monkeypatch):
    """Both payloads verified but the reverse hop reported no measured
    latency: a one-direction timing is not a bidirectional bound, so the
    route must not become selectable for latency-based transport."""
    goes = [0]

    def fake_post(ip, port, path, payload, timeout=60):
        if path == "/v1/roce-listen":
            return {"token": "tok", **INFO_B}
        if path == "/v1/roce-arm":
            return dict(INFO_A)
        if path == "/v1/roce-recv":
            return {"bytes": probe.VERIFY_BYTES, "sha256": PAYLOAD_SHA}
        if path == "/v1/roce-go":
            goes[0] += 1
            if goes[0] == 1:
                return {"bytes": probe.VERIFY_BYTES, "hop_us": 4.0}
            return {"bytes": probe.VERIFY_BYTES}  # no hop_us this direction
        raise AssertionError("unexpected %s" % path)

    monkeypatch.setattr(probe, "post", fake_post)
    monkeypatch.setattr(probe, "_kv_request", _fake_kv([]))
    route = _route()
    probe.verify_roce(route, NODES)
    assert route["roce_verify"].startswith("failed")
    assert route["latency_us"] is None
    assert not roce_transport.prefer_roce(route)


def test_non_rdma_route_is_untouched(monkeypatch):
    route = _route()
    route["rdma_capable"] = False
    monkeypatch.setattr(probe, "post",
                        lambda *a, **k: pytest.fail("no calls expected"))
    probe.verify_roce(route, NODES)
    assert "roce_verify" not in route


# ---- agent endpoints, end to end on a live local server ----

TOKEN = "verify-token"


def _req(url, method, path, body=None, ctype="application/json"):
    req = urllib.request.Request(
        url + path, data=body, method=method,
        headers={"X-Cluster-Token": TOKEN, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, path, obj):
    status, body = _req(url, "POST", path, body=json.dumps(obj).encode())
    assert status == 200, (status, body)
    return json.loads(body)


@pytest.fixture
def roce_agent(monkeypatch, tmp_path):
    """The real Handler on a local server with a FakeShim pair behind
    load_shim: writes through one shim land in the other's wire, like RDMA."""
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    monkeypatch.setattr(agent, "KV_DIR", str(tmp_path))
    shims = {
        "rx": roce_transport.FakeShim(qp=22, local_ip="169.254.1.2"),
        "tx": roce_transport.FakeShim(qp=11, local_ip="169.254.1.1"),
    }
    shims["rx"].peer, shims["tx"].peer = shims["tx"], shims["rx"]
    order = iter([shims["rx"], shims["tx"]])

    def load(device_index=0):
        s = next(order)
        s.open(device_index)
        return s

    monkeypatch.setattr(agent.roce_transport, "load_shim", load)
    monkeypatch.setattr(agent.Handler, "test_shims", shims, raising=False)
    hb = SimpleNamespace(seq=0, age=lambda: 0.0)
    monkeypatch.setattr(agent.Handler, "agent",
                        SimpleNamespace(hb=hb, facts=lambda: {}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield "http://127.0.0.1:%d" % server.server_port, str(tmp_path)
    finally:
        server.shutdown()
        server.server_close()


def test_kv_delete_removes_a_slot_file(roce_agent):
    url, kv_dir = roce_agent
    status, body = _req(url, "POST", "/v1/kv?name=v1",
                        body=b"abc", ctype="application/octet-stream")
    assert status == 200
    assert os.path.exists(os.path.join(kv_dir, "v1"))
    status, body = _req(url, "DELETE", "/v1/kv?name=v1")
    assert status == 200 and json.loads(body)["deleted"] is True
    assert not os.path.exists(os.path.join(kv_dir, "v1"))
    status, body = _req(url, "DELETE", "/v1/kv?name=v1")
    assert json.loads(body)["deleted"] is False
    status, body = _req(url, "DELETE", "/v1/kv?name=../x")
    assert status == 400


def test_roce_listen_and_recv_verify_a_real_transfer(roce_agent):
    """listen -> arm -> recv || go: the payload crosses the shim pair
    (post_write lands in the peer wire) and the receiver proves the bytes."""
    url, kv_dir = roce_agent
    name = ".verify-test"
    status, _ = _req(url, "POST", "/v1/kv?name=" + name, body=PAYLOAD,
                     ctype="application/octet-stream")
    assert status == 200

    listen = _post(url, "/v1/roce-listen",
                   {"local_ip": "169.254.1.2", "path_mtu": 1024})
    assert listen["token"]
    arm = _post(url, "/v1/roce-arm",
                {"name": name, "sender_ip": "169.254.1.1",
                 **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                           "vaddr", "buf_len", "path_mtu")}})
    # one server = one kv dir: the receiver's own name stands in for the
    # second host's kv dir (production receiver and sender never share one)
    out = {}
    th = threading.Thread(target=lambda: out.update(_post(
        url, "/v1/roce-recv",
        {"token": listen["token"], "peer": arm, "name": name + "-rx",
         "seconds": 15})),
        daemon=True)
    th.start()
    import time as _t
    _t.sleep(0.2)  # receiver reaches RTS before the write lands
    go = _post(url, "/v1/roce-go",
               {"name": name,
                **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                          "vaddr", "buf_len", "path_mtu")}})
    th.join(15)
    assert go["bytes"] == len(PAYLOAD)
    assert go["hop_us"] is not None and go["hop_us"] >= 0
    assert out["bytes"] == len(PAYLOAD)
    assert out["sha256"] == PAYLOAD_SHA
    # cleanup is the probe's job (verify_roce DELETEs the sender-side probe
    # file; a real KV go must keep the slot file). The receiver already
    # dropped its copy inside /v1/roce-recv.
    status, body = _req(url, "DELETE", "/v1/kv?name=" + name)
    assert status == 200 and json.loads(body)["deleted"]
    assert not os.path.exists(os.path.join(kv_dir, name))
    status, _ = _req(url, "POST", "/v1/roce-recv",
                     body=json.dumps({"token": listen["token"], "peer": {},
                                      "name": name}).encode())
    assert status == 404


def test_reap_cannot_retire_an_active_recv_session(roce_agent):
    """The TTL reaper fires while a receiver transfer is in flight: the
    handler popped its entry at claim time, so the session shim cannot be
    closed under the in-flight recv."""
    url, kv_dir = roce_agent
    name = ".verify-reap"
    status, _ = _req(url, "POST", "/v1/kv?name=" + name, body=PAYLOAD,
                     ctype="application/octet-stream")
    assert status == 200
    listen = _post(url, "/v1/roce-listen",
                   {"local_ip": "169.254.1.2", "path_mtu": 1024})
    arm = _post(url, "/v1/roce-arm",
                {"name": name, "sender_ip": "169.254.1.1",
                 **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                           "vaddr", "buf_len", "path_mtu")}})
    out = {}
    th = threading.Thread(target=lambda: out.update(_post(
        url, "/v1/roce-recv",
        {"token": listen["token"], "peer": arm, "name": name + "-rx",
         "seconds": 15})),
        daemon=True)
    th.start()
    import time as _t
    # the handler claims the session by popping it out of the reapable
    # table; wait for the claim rather than racing it
    for _ in range(100):
        if listen["token"] not in agent.Handler.roce_recv:
            break
        _t.sleep(0.05)
    assert listen["token"] not in agent.Handler.roce_recv
    # keep the sender arm inside its TTL so only stale entries reap: the
    # recv session is stale-aged, so an unpopped entry would be retired -
    # which is exactly what must not happen mid-transfer
    with agent.Handler.roce_lock:
        shim_, link_, path_, _at = agent.Handler.roce_armed[name]
        agent.Handler.roce_armed[name] = (
            shim_, link_, path_, _t.monotonic() + agent.Handler.ROCE_ARM_TTL)
    agent.Handler.roce_reap(
        now=_t.monotonic() + agent.Handler.ROCE_ARM_TTL + 1)
    assert not agent.Handler.test_shims["rx"].closed
    go = _post(url, "/v1/roce-go",
               {"name": name,
                **{k: listen[k] for k in ("qp_num", "psn", "gid", "rkey",
                                          "vaddr", "buf_len", "path_mtu")}})
    th.join(15)
    assert go["bytes"] == len(PAYLOAD)
    assert out["sha256"] == PAYLOAD_SHA
