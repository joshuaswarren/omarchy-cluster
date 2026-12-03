"""RoCEv2 activation-hop transport: framing, dispatch, the mocked RoceLink
round trip, the agent sender endpoint, and the joint engine's zero-crash
fallback. All logic runs against FakeDevice/FakePair - no verbs, no pool."""
import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent, roce_transport, token as cluster_token


def _route(**kw):
    r = {"rdma_capable": True, "latency_us": 6.96, "path_mtu": 1024}
    r.update(kw)
    return r


def test_prefer_roce_dispatch():
    assert roce_transport.prefer_roce(_route())
    assert not roce_transport.prefer_roce(_route(rdma_capable=False))
    assert not roce_transport.prefer_roce(_route(latency_us=None))
    assert not roce_transport.prefer_roce(_route(latency_us=51.0))
    assert not roce_transport.prefer_roce(_route(path_mtu=None))
    assert not roce_transport.prefer_roce(None)


def test_frame_roundtrip_and_crc_guard():
    payload = b"kv-slot-bytes" * 100
    buf = roce_transport.frame(payload)
    assert roce_transport.unframe(buf, len(payload)) == payload
    bad = bytearray(buf)
    bad[FRAME := roce_transport.FRAME_HEAD.size + 5] ^= 0xFF
    with pytest.raises(ValueError):
        roce_transport.unframe(bytes(bad), len(payload))


def test_exchange_info_both_directions_and_empty_peer():
    sent = {}

    def send(m):
        sent.update(m)

    peer = {"qp_num": 2}
    assert roce_transport.exchange_info(send, lambda: peer, {"qp_num": 1}) is peer
    assert sent == {"qp_num": 1}
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport.exchange_info(send, lambda: {}, {"qp_num": 1})


def test_rocelink_roundtrip_and_rearm():
    pair = roce_transport.FakePair(size=1 << 20)
    rx_info = {"qp_num": 2, "psn": 0, "gid": pair.rx.gid().hex(), "rkey": 7,
               "vaddr": pair.rx.vaddr(), "buf_len": pair.rx.buf_len()}
    tx_info = {"qp_num": 1, "psn": 0, "gid": pair.tx.gid().hex(), "rkey": 7,
               "vaddr": pair.tx.vaddr(), "buf_len": pair.tx.buf_len()}
    tx = pair.bind("sender", ctl={"send": lambda m: None, "recv": lambda: rx_info})
    rx = pair.bind("receiver", ctl={"send": lambda m: None, "recv": lambda: tx_info})
    payload = os.urandom(64 * 1024)
    tx.send_bytes(payload)
    assert rx.recv_bytes(5.0) == payload
    # the flag re-armed: a second hop works on the same link
    tx.send_bytes(b"second")
    assert rx.recv_bytes(5.0) == b"second"


def test_rocelink_crc_corruption_is_caught():
    pair = roce_transport.FakePair(size=1 << 20)
    rx_info = {"qp_num": 2, "psn": 0, "gid": pair.rx.gid().hex(), "rkey": 7,
               "vaddr": pair.rx.vaddr(), "buf_len": pair.rx.buf_len()}
    tx_info = {"qp_num": 1, "psn": 0, "gid": pair.tx.gid().hex(), "rkey": 7,
               "vaddr": pair.tx.vaddr(), "buf_len": pair.tx.buf_len()}
    tx = pair.bind("sender", ctl={"send": lambda m: None, "recv": lambda: rx_info})
    rx = pair.bind("receiver", ctl={"send": lambda m: None, "recv": lambda: tx_info})
    tx.send_bytes(b"payload")
    pair.rx.wire[roce_transport.FRAME_HEAD.size + 3] ^= 0xFF  # flip a payload bit on the wire
    with pytest.raises(ValueError):
        rx.recv_bytes(5.0)


def test_agent_send_kv_requires_verbs(tmp_path):
    (tmp_path / "slot.bin").write_bytes(b"x")
    device = None
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport.agent_send_kv(str(tmp_path), "slot.bin",
                                     {"qp_num": 2, "psn": 0, "gid": "", "rkey": 7,
                                      "vaddr": 0, "buf_len": 1 << 20},
                                     device=device, loader=lambda: device)


def test_roce_kv_transport_dispatch_and_no_verbs():
    src = SimpleNamespace(ip="10.0.0.1", port=8030)
    dst = SimpleNamespace(path="/tmp/kv")
    assert roce_transport.roce_kv_transport(_route(), src, dst) is not None
    assert roce_transport.roce_kv_transport(_route(rdma_capable=False), src, dst) is None
    assert roce_transport.roce_kv_transport(_route(), SimpleNamespace(), dst) is None
    t = roce_transport.roce_kv_transport(_route(), src, dst, loader=lambda: None)
    with pytest.raises(roce_transport.RoceUnavailable):
        t("slot.bin", src, dst)


def test_joint_engine_falls_back_when_roce_unavailable(monkeypatch, tmp_path):
    """rdma_route configured but verbs absent: the joint engine must use the
    HTTP transport unchanged (telemetry path 'injected'), never crash."""
    from omarchy_cluster import joint_engine as je

    calls = []
    monkeypatch.setattr(roce_transport, "_load_verbs", lambda: None)
    monkeypatch.setattr(je, "_post", lambda url, payload, timeout=600.0:
                        {"timings": {}})

    def injected(name, src, dst, timeout=600.0):
        calls.append(name)
        return {"bytes": 3, "seconds": 0.1, "path": "injected"}

    kv = tmp_path / "kv"
    kv.mkdir()
    (kv / "slot.bin").write_bytes(b"abc")
    cfg = {"prefill_url": "http://p", "decode_url": "http://d",
           "prefill_kv": je.AgentKv("10.0.0.1", 8030),
           "decode_kv": je.LocalKv(str(kv)), "slot": 0, "kv_name": "slot.bin",
           "rdma_route": _route()}
    out = je.joint_generate(cfg, {"prompt": "hi", "max_tokens": 1},
                            transport=injected)
    assert calls == ["slot.bin"]
    assert out["telemetry"]["transport"] == "injected"


def test_joint_engine_uses_roce_hop_when_wired(monkeypatch, tmp_path):
    """The wired roce transport moves the bytes and reports path 'rocev2';
    the HTTP fallback never runs."""
    from omarchy_cluster import joint_engine as je

    pair = roce_transport.FakePair(size=1 << 20)
    kv = tmp_path / "kv"
    kv.mkdir()

    def fake_loader():
        return pair.rx  # the engine's receiver side

    def fake_post(ip, port, payload, timeout=600.0):
        """Stand-in for the agent's /v1/roce-send: the sender's WRITE lands
        in the shared wire, then the reply carries the sender info."""
        import struct
        frame = roce_transport.frame(b"roce-payload")
        pair.rx.wire[0:len(frame)] = frame
        pair.rx.wire[(1 << 20) - 4:] = struct.pack("<I", roce_transport.COMMIT_MAGIC)
        return {"qp_num": 1, "psn": 0, "gid": pair.tx.gid().hex(),
                "rkey": 7, "vaddr": pair.tx.vaddr(), "buf_len": pair.tx.buf_len()}

    monkeypatch.setattr(roce_transport, "_load_verbs", fake_loader)
    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    monkeypatch.setattr(je, "_post", lambda url, payload, timeout=600.0:
                        {"timings": {}})
    cfg = {"prefill_url": "http://p", "decode_url": "http://d",
           "prefill_kv": je.AgentKv("10.0.0.1", 8030),
           "decode_kv": je.LocalKv(str(kv)), "slot": 0, "kv_name": "slot.bin",
           "rdma_route": _route()}
    out = je.joint_generate(cfg, {"prompt": "hi", "max_tokens": 1})
    assert out["telemetry"]["transport"] == "rocev2"
    assert (kv / "slot.bin").read_bytes() == b"roce-payload"
