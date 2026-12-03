"""RoCEv2 activation-hop transport: framing, dispatch, the mocked chunked
RoceLink transfer, the agent sender endpoint, the 503 mapping and the joint
engine's zero-crash fallback. All logic runs against FakeShim - no verbs,
no pool, no pool-shaped network."""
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

from omarchy_cluster import agent, roce_transport, token as cluster_token

TOKEN = "kv-token"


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


def test_frame_chunk_roundtrip_and_crc_guard():
    payload = b"kv-slot-bytes" * 100
    buf = roce_transport.frame_chunk(payload, seq=0, total=3)
    out, seq, total = roce_transport.unframe_chunk(buf)
    assert (out, seq, total) == (payload, 0, 3)
    bad = bytearray(buf)
    bad[roce_transport.FRAME_HEAD.size + 5] ^= 0xFF
    with pytest.raises(ValueError):
        roce_transport.unframe_chunk(bytes(bad))
    with pytest.raises(ValueError):
        roce_transport.unframe_chunk(b"\x01")


def test_exchange_info_and_empty_peer():
    sent = {}
    peer = {"qp_num": 2}
    assert roce_transport.exchange_info(sent.update, lambda: peer,
                                        {"qp_num": 1}) is peer
    assert sent == {"qp_num": 1}
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport.exchange_info(lambda m: None, lambda: {}, {"qp_num": 1})


def _pair_links():
    """A sender/receiver FakeShim pair whose WRITEs land on the shared wire."""
    tx = roce_transport.FakeShim(qp=1)
    rx = roce_transport.FakeShim(qp=2)
    tx.open()
    rx.open()
    tx.peer = rx
    rx.peer = tx
    return tx, rx


def test_rocelink_chunked_transfer_over_one_mib(tmp_path):
    """A 1.5 MiB slot file streams through a 1 MiB buffer as two framed
    chunks with per-chunk commit flags, and lands byte-identical."""
    tx, rx = _pair_links()
    src = tmp_path / "slot.bin"
    payload = os.urandom((3 << 20) // 2)  # 1.5 MiB: two chunks
    src.write_bytes(payload)
    dst = tmp_path / "out.bin"

    tx_link = roce_transport.RoceLink(tx, "sender", path_mtu=1024,
                                     local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver", path_mtu=1024,
                                     local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    errs = []

    def sender():
        try:
            errs.append(tx_link.send_file(str(src), rx_link.info))
        except Exception as e:  # noqa: BLE001 - surfaced below
            errs.append(e)

    th = threading.Thread(target=sender)
    th.start()
    assert rx_link.recv_file(str(dst), 30.0) == len(payload)
    th.join(30.0)
    assert not errs or isinstance(errs[0], int) and errs[0] == len(payload)
    assert dst.read_bytes() == payload


def test_rocelink_completion_status_raises(tmp_path):
    """A non-success completion (e.g. wc status 12, retry exceeded) raises
    RoceUnavailable - the joint engine's fallback trigger."""
    tx, rx = _pair_links()
    tx.write_status = 12  # IBV_WC_RETRY_EXC_ERR
    src = tmp_path / "slot.bin"
    src.write_bytes(b"payload")
    tx_link = roce_transport.RoceLink(tx, "sender",
                                     local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                     local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    th = threading.Thread(target=rx_link.recv_file,
                          args=(str(tmp_path / "out.bin"), 30.0), daemon=True)
    th.start()
    with pytest.raises(roce_transport.RoceUnavailable):
        tx_link.send_file(str(src), rx_link.info)
    th.join(5.0)


def test_post_agent_json_maps_http_and_url_errors(monkeypatch):
    """HTTP 503 and connection errors both raise RoceUnavailable, so the
    joint engine's zero-crash fallback engages on a tool-less agent."""

    def http_error(url, timeout=600.0):
        raise urllib.error.HTTPError(url, 503, "no RoCE shim", {}, None)

    def url_error(url, timeout=600.0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", http_error)
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport._post_agent_json("10.0.0.1", 8030, {"name": "x"})
    monkeypatch.setattr(urllib.request, "urlopen", url_error)
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport._post_agent_json("10.0.0.1", 8030, {"name": "x"})


def test_roce_kv_transport_dispatch(tmp_path):
    src = SimpleNamespace(ip="10.0.0.1", port=8030)
    dst = SimpleNamespace(path=str(tmp_path / "kv"))
    assert roce_transport.roce_kv_transport(_route(), src, dst) is not None
    assert roce_transport.roce_kv_transport(_route(rdma_capable=False),
                                            src, dst) is None
    assert roce_transport.roce_kv_transport(
        _route(), SimpleNamespace(), dst) is None


def test_roce_kv_transport_without_shim_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(roce_transport, "load_shim", lambda: None)
    t = roce_transport.roce_kv_transport(
        _route(), SimpleNamespace(ip="10.0.0.1", port=8030),
        SimpleNamespace(path=str(tmp_path / "kv")))
    with pytest.raises(roce_transport.RoceUnavailable):
        t("slot.bin", None, None)


@pytest.fixture
def kv_agent(monkeypatch, tmp_path):
    """The real agent Handler on an ephemeral port, kv dir pointed at tmp."""
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    monkeypatch.setattr(agent, "KV_DIR", str(tmp_path))
    hb = SimpleNamespace(seq=0, age=lambda: 0.0)
    monkeypatch.setattr(agent.Handler, "agent",
                        SimpleNamespace(hb=hb, facts=lambda: {}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield url_with_token(server), str(tmp_path)
    finally:
        server.shutdown()
        server.server_close()


def url_with_token(server):
    return "http://127.0.0.1:%d" % server.server_port


def _post_roce(url, payload, path="/v1/roce-arm"):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data=body,
                                 headers={"Content-Type": "application/json",
                                          "X-Cluster-Token": TOKEN},
                                 method="POST")
    return urllib.request.urlopen(req, timeout=10)


def test_agent_roce_send_without_shim_is_503(kv_agent, monkeypatch):
    url, kv_dir = kv_agent
    (os.path.join(kv_dir, "slot.bin"))
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"abc")
    monkeypatch.setattr(roce_transport, "load_shim", lambda: None)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post_roce(url, {"name": "slot.bin", "qp_num": 9, "psn": 0,
                         "gid": "ab" * 16, "rkey": 7, "vaddr": 4096,
                         "buf_len": 1 << 20, "path_mtu": 1024})
    assert e.value.code == 503  # the arm step refuses without a shim


def test_agent_roce_send_sends_with_shim(kv_agent, monkeypatch, tmp_path):
    """With a shim present the arm+go endpoints run the sender link: arm
    answers with the sender's QP info without writing, and only go (after
    the receiver connected) WRITEs the file into the peer wire."""
    url, kv_dir = kv_agent
    payload_bytes = b"agent-side-payload"
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(payload_bytes)
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: tx)
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    arm = {"name": "slot.bin", "sender_ip": "169.254.162.106",
           **rx_link.info}
    with _post_roce(url, arm) as r:
        reply = json.loads(r.read())
    assert reply["qp_num"] == tx.qp_num()
    rx_link.connect(reply)
    got = tmp_path / "out.bin"
    th = threading.Thread(target=rx_link.recv_file, args=(str(got), 30.0),
                          daemon=True)
    th.start()
    go = {"name": "slot.bin", "go": True, **rx_link.info}
    with _post_roce(url, go, path="/v1/roce-go") as r:
        reply = json.loads(r.read())
    assert reply["bytes"] == len(payload_bytes)
    th.join(10.0)
    assert got.read_bytes() == payload_bytes
    head = roce_transport.FRAME_HEAD.size
    assert bytes(rx.wire[head:head + len(payload_bytes)]) == payload_bytes


def test_agent_roce_send_bad_name_is_400(kv_agent):
    url, _kv = kv_agent
    with pytest.raises(urllib.error.HTTPError) as e:
        _post_roce(url, {"name": "../escape", "qp_num": 9, "psn": 0,
                         "gid": "ab" * 16, "rkey": 7, "vaddr": 4096,
                         "buf_len": 1 << 20, "path_mtu": 1024})
    assert e.value.code == 400  # rejected at arm, before any link exists


def test_joint_engine_falls_back_when_roce_unavailable(monkeypatch, tmp_path):
    """rdma_route configured but the shim absent: the joint engine must use
    the HTTP transport unchanged (telemetry path 'injected'), never crash."""
    from omarchy_cluster import joint_engine as je

    calls = []
    monkeypatch.setattr(roce_transport, "load_shim", lambda: None)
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

    tx, rx = _pair_links()
    kv = tmp_path / "kv"
    kv.mkdir()
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "slot.bin").write_bytes(b"roce-payload")

    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx.open() or rx)

    armed = {}

    def fake_post(ip, port, payload, timeout=600.0):
        """Stand-in for the prefill agent's /v1/roce-arm + /v1/roce-go: arm
        answers with the sender's QP info; go connects and WRITEs the file
        into the receiver's buffer only then (RTS-after-peer-RTR)."""
        if payload.get("go"):
            shim, sender = armed.pop(payload["name"])
            try:
                sender.connect(payload)
                n = sender.send_file(str(remote / "slot.bin"), payload)
                return {"bytes": n, **sender.info}
            finally:
                shim.close()
        shim = tx.open() or tx
        sender = roce_transport.RoceLink(shim, "sender",
                                         buf_len=int(payload["buf_len"]),
                                         path_mtu=payload.get("path_mtu"),
                                         gid_index=1)
        armed[payload["name"]] = (shim, sender)
        return dict(sender.info)

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    monkeypatch.setattr(je, "_post", lambda url, payload, timeout=600.0:
                        {"timings": {}})
    cfg = {"prefill_url": "http://p", "decode_url": "http://d",
           "prefill_kv": je.AgentKv("10.0.0.1", 8030),
           "decode_kv": je.LocalKv(str(kv)), "slot": 0, "kv_name": "slot.bin",
           "rdma_route": _route(local_ip="169.254.162.106")}
    out = je.joint_generate(cfg, {"prompt": "hi", "max_tokens": 1})
    assert out["telemetry"]["transport"] == "rocev2"
    assert (kv / "slot.bin").read_bytes() == b"roce-payload"


def test_register_before_open_raises():
    """FakeShim mirrors the C shim: register needs an open device."""
    shim = roce_transport.FakeShim()
    with pytest.raises(roce_transport.RoceUnavailable):
        shim.register(1 << 20)
    shim.open()
    shim.register(1 << 20)


def test_resolve_gid_index_matches_ipv4_mapped_entry():
    """Index 0 is RoCEv1 on ConnectX: the lookup must pick the table entry
    whose IPv4-mapped GID carries the local IP (mlx_lat.c's rule)."""
    shim = roce_transport.FakeShim()
    shim.open()
    shim.gid_table = ["00" * 16, "00000000000000000000ffffa9fea26a"]
    assert roce_transport.resolve_gid_index(shim, "169.254.162.106") == 1
    # an IP with no table entry falls back to the first IPv4-mapped entry
    assert roce_transport.resolve_gid_index(shim, "169.254.162.1") == 1
    assert roce_transport.resolve_gid_index(shim) == 1
    shim.gid_table = ["00" * 16, "fe80" + "00" * 14]
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport.resolve_gid_index(shim, "169.254.162.1")
    shim.gid_table = ["00" * 16, "00000000000000000000ffffa9fea26a"]
    assert roce_transport.resolve_gid_index(
        shim, "169.254.162.106", explicit=3) == 3


def test_connect_requires_equal_buf_len():
    """Tail slots must line up: a peer with a different buffer length is
    refused instead of silently misaddressing flag/ack words."""
    tx, rx = _pair_links()
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    with pytest.raises(roce_transport.RoceUnavailable):
        tx_link = roce_transport.RoceLink(tx, "sender", buf_len=1 << 21,
                                          local_ip="169.254.162.106")
        tx_link.connect(rx_link.info)


def test_agent_sender_arms_peers_buffer_length(kv_agent, monkeypatch):
    """The endpoint arms the sender with the receiver's registered length so
    connect's equality check passes end to end."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x" * 64)
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: tx)
    monkeypatch.setenv("OMARCHY_ROCE_GID_INDEX", "1")
    payload = {"name": "slot.bin", "qp_num": 9, "psn": 0,
               "gid": rx.gid(1), "rkey": rx.rkey(), "vaddr": rx.vaddr(),
               "buf_len": (1 << 20) + 4096, "path_mtu": 1024}
    with _post_roce(url, payload) as r:
        reply = json.loads(r.read())
    assert reply["buf_len"] == (1 << 20) + 4096  # armed the receiver's length


def test_arm_queries_gid_with_port_and_index():
    """Regression: the armed info's GID must be read as shim.gid(port, index) -
    a bare positional call used to land the index in the port slot and arm a
    None GID."""
    shim = roce_transport.FakeShim()
    shim.open()
    shim.gid_table = ["00" * 16, "00000000000000000000ffffa9fea26a"]
    roce_transport.RoceLink(shim, "receiver", local_ip="169.254.162.106")
    assert shim.gid_query == (1, 1)


def test_write_requires_rts():
    """The FakeShim QP state machine enforces the handshake: an RDMA WRITE
    before connect (RESET) is refused - the arm+go ordering guarantee."""
    tx, rx = _pair_links()
    tx.write_local(0, b"\x00" * 32)
    with pytest.raises(roce_transport.RoceUnavailable):
        tx.post_write(0, 32)
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    tx_link = roce_transport.RoceLink(tx, "sender",
                                      local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    tx.post_write(0, 32)  # RTS now: accepted


def test_empty_payload_transfers_zero_bytes(tmp_path):
    """A 0-byte slot ships one zero-length frame: the receiver's flag poll
    terminates immediately instead of stalling for the deadline."""
    tx, rx = _pair_links()
    src = tmp_path / "empty.bin"
    src.write_bytes(b"")
    dst = tmp_path / "out.bin"
    tx_link = roce_transport.RoceLink(tx, "sender",
                                      local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    th = threading.Thread(target=tx_link.send_file, args=(str(src), rx_link.info),
                          daemon=True)
    th.start()
    assert rx_link.recv_file(str(dst), 5.0) == 0
    th.join(5.0)
    assert not th.is_alive()
    assert dst.read_bytes() == b""


def test_shim_handles_are_independent():
    """Per-handle C contexts: two Shims register different buffers without
    clobbering each other's rkey or length."""
    a = roce_transport.FakeShim(qp=1)
    b = roce_transport.FakeShim(qp=2)
    a.open()
    b.open()
    a.register(1 << 20)
    b.register(2 << 20)
    assert a.buf_len() == 1 << 20
    assert b.buf_len() == 2 << 20
    assert a.rkey() == b.rkey()  # fake rkeys are per-shim constants here
    assert a.wire is not b.wire
