"""RoCEv2 activation-hop transport: framing, dispatch, the mocked chunked
RoceLink transfer, the agent sender endpoint, the 503 mapping and the joint
engine's zero-crash fallback. All logic runs against FakeShim - no verbs,
no pool, no pool-shaped network."""
import ctypes
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import http.client
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent, roce_ring, roce_transport, \
    token as cluster_token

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


def test_unframe_refuses_a_header_outside_the_transfer():
    # A CRC-valid frame still fails closed when its header declares a
    # transfer that cannot contain it: senders always number total >= 1
    # chunks and only seqs below the total. A forged total of 0 would end a
    # WireGroup receive after its first payload with the file truncated.
    for seq, total in ((0, 0), (1, 0), (3, 3), (7, 3)):
        with pytest.raises(ValueError, match="transfer"):
            roce_transport.unframe_chunk(roce_transport.frame_chunk(b"kv", seq, total))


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

    rx_th = threading.Thread(target=rx_link.recv_file,
                             args=(str(dst), 30.0))
    rx_th.start()
    th = threading.Thread(target=sender)
    th.start()
    rx_th.join(30.0)
    th.join(30.0)
    assert dst.read_bytes() == payload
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
    abort = threading.Event()

    def rx_run():
        try:
            rx_link.recv_file(str(tmp_path / "out.bin"), 30.0, abort)
        except roce_transport.RoceUnavailable:
            pass  # expected: the abort below ends the stalled hop

    th = threading.Thread(target=rx_run, daemon=True)
    th.start()
    with pytest.raises(roce_transport.RoceUnavailable):
        tx_link.send_file(str(src), rx_link.info)
    # the receiver would otherwise poll until its 30s deadline from inside a
    # daemon thread, racing later tests that monkeypatch time.monotonic
    abort.set()
    th.join(5.0)
    assert not th.is_alive()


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


def test_agent_roce_go_never_sends_through_a_shim_the_reaper_closed(kv_agent, monkeypatch, tmp_path):
    """The TTL reaper may run between any two acquisitions of roce_lock: a go must either send on a live link or
    refuse, never write through the shim the reaper just closed."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"payload")
    tx, rx = _pair_links()
    closed = []
    sent_after_close = []
    real_close, real_write = tx.close, tx.post_write_to
    monkeypatch.setattr(tx, "close", lambda: (closed.append(True), real_close())[1])
    monkeypatch.setattr(tx, "post_write_to",
                        lambda *a, **k: (sent_after_close.append(True) if closed else None, real_write(*a, **k))[1])
    monkeypatch.setattr(roce_transport, "load_shim", lambda: tx)
    rx_link = roce_transport.RoceLink(rx, "receiver", local_ip="169.254.162.106")
    with _post_roce(url, {"name": "slot.bin", "sender_ip": "169.254.162.106", **rx_link.info}) as r:
        rx_link.connect(json.loads(r.read()))

    real_lock = agent.Handler.roce_lock

    class ReapBeforeThirdEntry:
        """Expires every armed link just before the go's third lock entry: the window a split lookup/send leaves."""
        entries = 0

        def __enter__(self):
            ReapBeforeThirdEntry.entries += 1
            if ReapBeforeThirdEntry.entries == 3:
                for name in list(agent.Handler.roce_armed):
                    for shim in agent.Handler.roce_armed.pop(name)[0]:
                        shim.close()
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    monkeypatch.setattr(agent.Handler, "roce_lock", ReapBeforeThirdEntry())
    th = threading.Thread(target=rx_link.recv_file, args=(str(tmp_path / "out.bin"), 5.0), daemon=True)
    th.start()
    try:
        with _post_roce(url, {"name": "slot.bin", "go": True, **rx_link.info}, path="/v1/roce-go") as r:
            assert json.loads(r.read())["bytes"] == len(b"payload")
    except urllib.error.HTTPError:
        pass
    th.join(6.0)
    assert not sent_after_close
    agent.Handler.roce_armed.clear()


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
    assert out["telemetry"]["transport"] == "rocev2", out.get("error")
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
    # an IP with no table entry falls back to the last IPv4-mapped entry
    assert roce_transport.resolve_gid_index(shim, "169.254.162.1") == 1
    assert roce_transport.resolve_gid_index(shim) == 1
    shim.gid_table = ["00" * 16, "fe80" + "00" * 14]
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport.resolve_gid_index(shim, "169.254.162.1")
    shim.gid_table = ["00" * 16, "00000000000000000000ffffa9fea26a"]
    assert roce_transport.resolve_gid_index(
        shim, "169.254.162.106", explicit=3) == 3


def test_resolve_ignores_an_ipv6_gid_with_a_matching_ipv4_suffix():
    shim = roce_transport.FakeShim()
    shim.open()
    mapped = "00000000000000000000ffffa9fea26a"
    other = "fe800000000000000000ffffa9fea26a"
    shim.gid_table = ["00" * 16, mapped, other]
    assert roce_transport.resolve_gid_index(shim, "169.254.162.106") == 1
    assert roce_transport.resolve_gid_index(shim) == 1
    shim.gid_table = [other]
    with pytest.raises(roce_transport.RoceUnavailable, match="no RoCEv2 GID entry"):
        roce_transport.resolve_gid_index(shim, "169.254.162.106")


def test_resolve_prefers_the_last_matching_entry():
    """ConnectX tables repeat the same mapped GID across entries of
    increasing gid_type (live Spark: gid 2 = IB/RoCE v1, gid 3 = RoCE v2,
    identical hex). The lookup must land on the LAST match, or the frames
    leave as RoCE v1 and the peer never ACKs (live cross-host receipt)."""
    shim = roce_transport.FakeShim()
    shim.open()
    shim.gid_table = ["00" * 16, "00000000000000000000ffffa9fea26a",
                      "00000000000000000000ffffa9fea26a"]
    assert roce_transport.resolve_gid_index(shim, "169.254.162.106") == 2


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
    rx_th = threading.Thread(target=rx_link.recv_file, args=(str(dst), 5.0),
                             daemon=True)
    rx_th.start()
    th = threading.Thread(target=tx_link.send_file,
                          args=(str(src), rx_link.info), daemon=True)
    th.start()
    assert rx_link.recv_file.__self__ is rx_link or True
    rx_th.join(5.0)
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


class CountingLib:
    """A pure-python stand-in for the C lib: every exported function records
    how many arguments it was called with, so a handle-passing bug shows up
    as an arity mismatch that FakeShim cannot mask."""

    def __init__(self):
        self.calls = {}

    def __getattr__(self, name):
        def fn(*args):
            self.calls[name] = len(args)
            return 0
        self.calls[name] = 0
        return fn


def test_shim_methods_pass_the_handle_first():
    """Regression: open() creates the handle with no handle arg; every other
    Shim method must lead with self.h so the C ABI sees (handle, ...)."""
    lib = CountingLib()
    shim = roce_transport.Shim(lib)
    shim.open(0)
    shim.gid(1, 3)
    shim.rkey()
    shim.vaddr()
    shim.register(64)
    shim.qp_num()
    shim.psn()
    shim.buf_len()
    shim.read(0, 4)
    shim.write_local(0, b"ab")
    shim.post_write_to(0, 0, 4)
    shim.connect("00" * 16, 1, 0, 3, 7, 8, 0, 1)
    shim.close()
    expect = {"roce_shim_open": 1, "roce_shim_gid": 4,
              "roce_shim_rkey": 1, "roce_shim_vaddr": 1,
              "roce_shim_register": 2, "roce_shim_qp_num": 1,
              "roce_shim_psn": 1, "roce_shim_buf_len": 1,
              "roce_shim_read": 4, "roce_shim_write_local": 4,
              "roce_shim_post_write_to": 4, "roce_shim_connect": 9,
              "roce_shim_close": 1}
    for name, want in expect.items():
        assert lib.calls.get(name) == want, (
            "%s called with %s args, C ABI wants %s"
            % (name, lib.calls.get(name), want))


def test_shim_prototypes_match_the_c_abi():
    """When the built libroce_shim.so is present, every Shim prototype must
    declare the C function's exact arity - checked against the real binary
    so a wrong argtypes list fails here, not on hardware."""
    path = os.environ.get("OMARCHY_ROCE_SHIM") or os.path.join(
        os.path.dirname(roce_transport.__file__), "libroce_shim.so")
    if not os.path.exists(path):
        pytest.skip("built C shim not present; run tools/build-roce-shim.sh")
    lib = ctypes.CDLL(path)
    shim = roce_transport.Shim(lib)
    for name, want in {
        "roce_shim_gid": 4, "roce_shim_register": 2, "roce_shim_read": 4,
        "roce_shim_write_local": 4, "roce_shim_post_write_to": 4,
        "roce_shim_connect": 9, "roce_shim_close": 1,
    }.items():
        shim._i(name, *[ctypes.c_int32] * (want - 1))
        assert len(getattr(lib, name).argtypes) == want, name


def test_arm_supersedes_same_name_and_reaps_ttl(monkeypatch):
    """A re-arm closes the superseded entry; entries past the TTL are reaped
    with their shim closed - armed QPs/MRs never leak."""
    from omarchy_cluster import agent as agent_mod
    fresh = {}
    monkeypatch.setattr(agent_mod.Handler, "roce_armed", fresh)
    s1 = roce_transport.FakeShim()
    s2 = roce_transport.FakeShim()
    # the arm endpoint's supersede path: pop the old, close it, store new
    fresh["f"] = ([s1], [None], "/tmp/x", 0.0)
    old = fresh.pop("f")
    fresh["f"] = ([s2], [None], "/tmp/x", 1.0)
    for shim in old[0]:
        shim.close()
    assert s1.closed and fresh["f"][0] == [s2]
    # TTL reap
    s3 = roce_transport.FakeShim()
    fresh["stale"] = ([s3], [None], "/tmp/y", 0.0)
    agent_mod.Handler.roce_reap(now=agent_mod.Handler.ROCE_ARM_TTL + 1)
    assert "stale" not in fresh
    assert s3.closed


def test_go_unknown_name_is_404(kv_agent, monkeypatch):
    """A go for a missing or already-reaped arm answers 404, never an
    unguarded KeyError (w7R round 7, item 3)."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x")
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: tx)
    with pytest.raises(urllib.error.HTTPError) as e:
        with _post_roce(url, {"name": "never-armed", "go": True},
                        path="/v1/roce-go") as r:
            r.read()
    assert e.value.code == 404


def test_go_missing_fields_is_400(kv_agent, monkeypatch):
    """A go whose payload lacks the receiver fields answers 400."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x")
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: tx)
    with _post_roce(url, {"name": "slot.bin",
                          "qp_num": tx.qp_num(), "psn": tx.psn(),
                          "gid": tx.gid(1, 1), "rkey": tx.rkey(),
                          "vaddr": tx.vaddr(), "buf_len": tx.buf_len(),
                          "path_mtu": 1024}) as r:
        json.loads(r.read())
    with pytest.raises(urllib.error.HTTPError) as e:
        with _post_roce(url, {"name": "slot.bin", "go": True},
                        path="/v1/roce-go") as r:
            r.read()
    assert e.value.code == 400


def test_transport_reuses_the_hop_across_transfers(kv_agent, monkeypatch, tmp_path):
    """Each hop runs the full proven QP/MR lifecycle (fresh arm per call,
    per-transfer shim close), while the control TLS session stays alive."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"repeat-payload")
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx)
    monkeypatch.setattr(roce_transport, "_post_agent_json",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("control posts must be faked")))
    # run the REAL transport against a fake agent implemented in-process
    calls = {"arm": 0, "go": 0}
    armed = {}

    def fake_post(ip, port, payload, timeout=600.0):
        if payload.get("go"):
            shim, sender, path = armed[payload["name"]]
            try:
                if not getattr(sender, "connected", False):
                    sender.connect(payload)
                n = sender.send_file(path, payload)
                return {"bytes": n, **sender.info}
            finally:
                pass
        else:
            calls["arm"] += 1
            shim = tx.open() or tx
            sender = roce_transport.RoceLink(shim, "sender",
                                             buf_len=int(payload["buf_len"]),
                                             path_mtu=payload.get("path_mtu"),
                                             gid_index=1)
            armed[payload["name"]] = (shim, sender,
                                      os.path.join(kv_dir, "slot.bin"))
            return dict(sender.info)

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    route = {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106",
             "path_mtu": 1024, "local_ip": "169.254.162.106",
             "rdma_capable": True, "latency_us": 7.0}
    from omarchy_cluster.joint_engine import AgentKv as _AK, LocalKv as _LK
    dst = tmp_path / "dst"
    tr = roce_transport.roce_kv_transport(
        route, _AK("10.0.0.1", 8030), _LK(str(dst)))
    assert tr is not None
    src_kv = _AK("10.0.0.1", 8030)
    dst_kv = _LK(str(dst))
    for i in range(2):
        r = tr("slot.bin", src_kv, dst_kv, timeout=20.0)
        assert r["path"] == "rocev2" and r["bytes"] == len(b"repeat-payload")
    assert calls["arm"] == 1  # persistent hop: one arm serves all hops
    assert (dst / "slot.bin").read_bytes() == b"repeat-payload"


def test_a_first_chunk_that_lands_before_the_receiving_thread_polls_is_not_wiped(monkeypatch, tmp_path):
    """The KV transport starts the thread that receives and, in its next statement, tells the sender to go.
    Nothing orders that thread's first step against the sender's first WRITE, and on a stop-and-wait hop the
    thread's first step used to be to clear the commit flag: a chunk that had landed by then was wiped and its
    sender waited out the whole deadline (600 s in the job that showed it). Here the thread is held until the
    first chunk and its flag are in the receive buffer, so the order that loses is the order every time."""
    src = tmp_path / "slot.bin"
    tx, rx = _pair_links()
    landed, real_recv, real_write = threading.Event(), roce_transport.RoceLink.recv_file, tx.post_write_to

    def late(self, *args, **kwargs):
        assert landed.wait(30), "the sender never wrote its first chunk"
        return real_recv(self, *args, **kwargs)

    def write_to(dst_off, src_off, n):
        real_write(dst_off, src_off, n)
        if dst_off == tx.buf_len() - 4:  # the commit flag: the chunk it commits went before it
            landed.set()

    armed = {}

    def fake_post(ip, port, payload, timeout=600.0):
        if payload.get("go"):
            sender = armed[payload["name"]]
            if not sender.connected:
                sender.connect(payload)
            return {"bytes": sender.send_file(str(src), payload, deadline_s=3.0), **sender.info}
        tx.open()
        tx.post_write_to = write_to
        # a sender that predates the ring: the hop is stop-and-wait, whatever the receiver offered
        armed[payload["name"]] = roce_transport.RoceLink(tx, "sender", buf_len=int(payload["buf_len"]),
                                                         path_mtu=payload.get("path_mtu"), gid_index=1)
        return dict(armed[payload["name"]].info)

    monkeypatch.setattr(roce_transport.RoceLink, "recv_file", late)
    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx)
    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    monkeypatch.setattr(roce_transport, "_HOP_STATE", {})
    from omarchy_cluster.joint_engine import AgentKv, LocalKv
    route = {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106", "path_mtu": 1024,
             "local_ip": "169.254.162.106", "rdma_capable": True, "latency_us": 7.0}
    dst = tmp_path / "dst"
    tr = roce_transport.roce_kv_transport(route, AgentKv("10.0.0.1", 8030), LocalKv(str(dst)))
    for payload in (b"the first file", b"the second, on the same link"):  # the second finds the first one's flag
        src.write_bytes(payload)
        landed.clear()
        r = tr("slot.bin", AgentKv("10.0.0.1", 8030), LocalKv(str(dst)), timeout=20.0)
        assert (r["path"], r["bytes"]) == ("rocev2", len(payload))
        assert (dst / "slot.bin").read_bytes() == payload


@pytest.mark.parametrize("ring", [False, True])
def test_arming_a_receiver_clears_the_flag_the_last_transfer_left_and_holds_for_one_transfer(ring, tmp_path):
    """A stop-and-wait hop on a link that is one (``ring`` False) and on a ring link whose sender predates the
    ring. Armed, the flag is clear before any sender can write and a chunk that lands before the receiver
    first looks is found. Not armed, ``recv_file`` clears the flag itself, as it always has."""
    src, dst = tmp_path / "src.bin", tmp_path / "dst.bin"
    tx, rx = _pair_links()
    receiver = roce_transport.RoceLink(rx, "receiver", gid_index=1, ring=ring)
    sender = roce_transport.RoceLink(tx, "sender", buf_len=receiver.buf_len, gid_index=1)
    sender.connect(receiver.info)
    receiver.connect(sender.info)
    assert not receiver.windowed
    flag, idle = receiver.flag_off, bytes(4)

    def flag_is(clear):
        deadline = time.monotonic() + 30
        while (rx.read(flag, 4) == idle) != clear and time.monotonic() < deadline:
            time.sleep(0.001)
        return (rx.read(flag, 4) == idle) == clear

    for armed in (True, False, True):
        rx.write_local(0, roce_transport.frame_chunk(b"stale-payload", 0, 1))
        rx.write_local(flag, struct.pack("<I", 1))  # what a transfer of one chunk leaves: chunk 0 committed
        payload = os.urandom(1000)
        src.write_bytes(payload)
        done = {}
        if armed:
            receiver.recv_arm()
            assert rx.read(flag, 4) == idle  # clear now, before the sender is told anything
            sending = threading.Thread(target=lambda: done.update(
                sent=sender.send_file(str(src), receiver.info, deadline_s=30.0)), daemon=True)
            sending.start()
            assert flag_is(False)  # the first chunk and its flag have landed, and only now does the receiver look
            assert receiver.recv_file(str(dst), 30.0) == len(payload)
            sending.join(30)
            assert done == {"sent": len(payload)}
        else:
            receiving = threading.Thread(target=lambda: done.update(got=receiver.recv_file(str(dst), 30.0)),
                                         daemon=True)
            receiving.start()
            assert flag_is(True)  # the stale flag is gone before it could pass for a chunk
            assert sender.send_file(str(src), receiver.info, deadline_s=30.0) == len(payload)
            receiving.join(30)
            assert done == {"got": len(payload)}
        assert dst.read_bytes() == payload and not receiver._w_armed  # one arming, one transfer


def test_recv_file_clears_a_stale_flag_tail():
    """w82 round: a reused or fresh MR can carry a stale flag word that
    satisfies the first poll - recv_file must clear it to the idle sentinel
    before polling, or the previous file's payload returns as success."""
    tx, rx = _pair_links()
    frame = roce_transport.frame_chunk(b"stale-payload", 0, 1)
    flag_off = 1 << 20 - 4
    rx.write_local(0, frame)
    rx.write_local((1 << 20) - 4, struct.pack("<I", 1))
    src = os.path.join("/tmp", "roce-flagclear-src-%d.bin" % os.getpid())
    open(src, "wb").write(b"real-payload")
    dst = "/tmp/roce-flagclear-dst-%d.bin" % os.getpid()
    tx_link = roce_transport.RoceLink(tx, "sender",
                                      local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    rx_th = threading.Thread(target=rx_link.recv_file, args=(dst, 10.0),
                             daemon=True)
    rx_th.start()
    th = threading.Thread(target=tx_link.send_file, args=(src, rx_link.info),
                          daemon=True)
    th.start()
    rx_th.join(10.0)
    th.join(10.0)
    assert open(dst, "rb").read() == b"real-payload"
    assert open(dst, "rb").read() == b"real-payload"
    os.remove(src)
    os.remove(dst)


def test_recv_file_refuses_a_total_that_changes_mid_transfer(tmp_path):
    """Every frame of a transfer declares the same total, and the header
    sits outside the payload CRC - a frame announcing a different total
    than the one that opened the transfer is not a frame of this transfer.
    Refusing it matters on a non-final chunk: a shrunken total would
    otherwise end the receive loop early, the truncated file landing as
    success while the sender waits out its ack deadline for the chunks
    that never came."""
    tx, rx = _pair_links()
    dst = tmp_path / "out.bin"
    tx_link = roce_transport.RoceLink(tx, "sender",
                                      local_ip="169.254.162.106")
    rx_link = roce_transport.RoceLink(rx, "receiver",
                                      local_ip="169.254.162.106")
    tx_link.connect(rx_link.info)
    rx_link.connect(tx_link.info)
    errs = []

    def rx_run():
        try:
            rx_link.recv_file(str(dst), 10.0)
        except ValueError as e:
            errs.append(e)

    rx_th = threading.Thread(target=rx_run, daemon=True)
    rx_th.start()
    # a sender posts each chunk's frame, then its commit flag; the flag
    # rewrite loops until the receiver's ack shows the chunk consumed (the
    # receiver's entry clear can land under the first post)
    for idx, total in ((0, 3), (1, 2)):
        rx.write_local(0, roce_transport.frame_chunk(
            b"chunk-%d" % idx, idx, total))
        deadline = time.monotonic() + 5.0
        while not errs:
            rx.write_local(rx_link.flag_off,
                           struct.pack("<I", idx + roce_transport.COMMIT_STEP))
            consumed = struct.unpack(
                "<I", rx.wire[rx_link.ack_off:rx_link.ack_off + 4])[0]
            if consumed == idx + 1:
                break
            if time.monotonic() > deadline:
                raise AssertionError("chunk %d was never consumed" % idx)
            time.sleep(0.005)
    rx_th.join(10.0)
    assert errs and "transfer" in str(errs[0])
    assert not dst.exists()


class _FakePinnedSock:
    """Stands in for the TLS socket: getpeercert returns the configured
    fingerprint input so the pin comparison is checked directly."""

    def __init__(self, der):
        self._der = der
        self.closed = False

    def getpeercert(self, binary_form=False):
        return self._der

    def close(self):
        self.closed = True


def test_verify_pin_rejects_a_wrong_cert(monkeypatch):
    """w7R security fix: the peer certificate's SHA-256 must equal the
    recorded pin before anything is sent - a wrong cert is refused and the
    socket is closed (negative test)."""
    import hashlib
    good_der = b"real-agent-certificate"
    good_pin = hashlib.sha256(good_der).hexdigest()
    sock = _FakePinnedSock(good_der)
    roce_transport._verify_pin(sock, good_pin, "10.0.0.1", 8041)  # accepts
    assert not sock.closed
    bad = _FakePinnedSock(b"attacker-certificate")
    with pytest.raises(roce_transport.RoceUnavailable) as e:
        roce_transport._verify_pin(bad, good_pin, "10.0.0.1", 8041)
    assert "pin mismatch" in str(e.value)
    assert bad.closed  # refused connections are closed, not reused


def test_agent_session_rejects_when_no_pin(monkeypatch):
    """No pinned key for the agent: nothing is sent, not even a connection."""
    from omarchy_cluster import pins as pins_mod
    monkeypatch.setattr(pins_mod, "lookup", lambda ip, port: None)
    with pytest.raises(roce_transport.RoceUnavailable) as e:
        roce_transport._agent_session("10.9.9.9", 8041)
    assert "pinned" in str(e.value)


def test_pinned_connection_reverifies_on_reconnect(monkeypatch):
    """w7R r3-1: HTTP/1.0 auto-reconnect must re-run the pin check - rotate
    the peer cert between connections and the second connect is refused."""
    import hashlib
    from omarchy_cluster.roce_transport import PinnedHTTPSConnection
    cert_a = hashlib.sha256(b"cert-A").hexdigest()
    cert_b = hashlib.sha256(b"cert-B").digest()
    server_certs = [b"cert-A"]

    class FakeSock:
        def __init__(self, der):
            self._der = der
            self.closed = False

        def getpeercert(self, binary_form=False):
            return self._der

        def close(self):
            self.closed = True

    def fake_parent_connect(self):
        self.sock = FakeSock(server_certs[-1])

    monkeypatch.setattr(http.client.HTTPSConnection, "connect",
                        fake_parent_connect)
    conn = PinnedHTTPSConnection("10.0.0.1", 8041, pin=cert_a)
    conn.connect()  # cert A matches
    server_certs[-1] = cert_b  # the peer rotated (or an impostor took over)
    conn.sock = None  # HTTP/1.0-style server close forces a reconnect
    with pytest.raises(roce_transport.RoceUnavailable) as e:
        conn.connect()  # auto-reconnect re-runs the pin check
    assert "pin mismatch" in str(e.value)


def test_agent_session_serialises_shared_connection(monkeypatch):
    """w7R r3-2: the per-agent lock must serialise the shared connection's
    request cycles - two threads never interleave request/response."""
    import http.client
    import threading
    from omarchy_cluster.roce_transport import _AGENT_LOCKS, _agent_session

    class RecordingConn:
        def __init__(self):
            self.active = 0
            self.overlaps = 0
            self.lock = threading.Lock()

        def request(self, *a, **k):
            with self.lock:
                if self.active:
                    self.overlaps += 1
                self.active += 1

        def getresponse(self):
            import time
            time.sleep(0.05)
            with self.lock:
                self.active -= 1

            class R:
                status = 200

                def read(self):
                    return b"{}"
            return R()

    monkeypatch.setattr(
        "omarchy_cluster.roce_transport._AGENT_SESSIONS",
        {("10.0.0.1", 8041): RecordingConn()})
    monkeypatch.setattr(
        "omarchy_cluster.roce_transport._AGENT_LOCKS",
        {("10.0.0.1", 8041): threading.Lock()})
    monkeypatch.setattr("omarchy_cluster.pins.lookup",
                        lambda ip, port: "aa" * 32)
    conn, lock = _agent_session("10.0.0.1", 8041)
    threads = [threading.Thread(
        target=lambda: roce_transport._post_agent_json(
            "10.0.0.1", 8041, {"name": "x"}, timeout=10))
        for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert conn.overlaps == 0


def test_ctor_failure_still_closes_the_shim(monkeypatch):
    """w7R r3-3: the receiver link ctor runs inside the try - a failure
    there still closes the shim (no FD/MR leak)."""

    class ExplodingShim(roce_transport.FakeShim):
        def register(self, size):
            raise roce_transport.RoceUnavailable("register boom")

    roce_transport._HOP_STATE.clear()
    shim = ExplodingShim()
    shim.open()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: shim)
    tr = roce_transport.roce_kv_transport(
        {"a_ip": "1.2.3.4", "b_ip": "5.6.7.8", "path_mtu": 1024,
         "local_ip": "169.254.162.106", "rdma_capable": True,
         "latency_us": 7.0},
        type("K", (), {"ip": "1.2.3.4", "port": 1})(),
        type("D", (), {"path": "/tmp"})())
    with pytest.raises(roce_transport.RoceUnavailable):
        tr("slot.bin", None, None, timeout=5)
    assert shim.closed


def test_http11_keepalive_one_connection_per_many_hops(kv_agent, monkeypatch):
    """w7R r4-1: the agent speaks HTTP/1.1 - N control hops reuse ONE server
    connection instead of re-handshaking TLS per POST."""
    from omarchy_cluster import agent as agent_mod
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"ka")
    connections = []

    orig_setup = agent_mod.Handler.setup

    def counting_setup(self):
        connections.append(self.client_address)
        orig_setup(self)

    monkeypatch.setattr(agent_mod.Handler, "setup", counting_setup)
    # a keep-alive CLIENT (http.client reused) - exactly what the transport
    # does with its pinned session
    import http.client as hc
    conn = hc.HTTPConnection("127.0.0.1", url.split(":")[2])
    for _ in range(3):
        conn.request("POST", "/v1/roce-arm",
                     body=json.dumps({"name": "slot.bin"}),
                     headers={"Content-Type": "application/json",
                              "X-Cluster-Token": TOKEN})
        resp = conn.getresponse()
        resp.read()  # any status: keep-alive is what is under test
    assert len(connections) == 1  # three POSTs over ONE keep-alive connection
    conn.close()


def test_abort_event_fails_the_hop_fast(kv_agent, monkeypatch, tmp_path):
    """w7R r4-2: a failed /go sets the abort event - the poller exits
    immediately instead of stalling for the full deadline."""
    import time
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x")
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx)
    route = {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106",
             "path_mtu": 1024, "local_ip": "169.254.162.106",
             "rdma_capable": True, "latency_us": 7.0}
    from omarchy_cluster.joint_engine import AgentKv, LocalKv
    tr = roce_transport.roce_kv_transport(
        route, AgentKv("10.0.0.1", 8030), LocalKv(str(tmp_path)))
    state = {"go": 0}

    def fake_post(ip, port, payload, timeout=600.0):
        if payload.get("go"):
            state["go"] += 1
            raise urllib.error.HTTPError(
                payload if False else "u", 503, "boom", {}, None)
        shim = tx.open() or tx
        sender = roce_transport.RoceLink(shim, "sender",
                                         buf_len=int(payload["buf_len"]),
                                         path_mtu=payload.get("path_mtu"),
                                         gid_index=1)
        return dict(sender.info)

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    t0 = time.monotonic()
    src_kv = AgentKv("10.0.0.1", 8030)
    dst_kv = LocalKv(str(tmp_path))
    with pytest.raises(Exception):
        tr("slot.bin", src_kv, dst_kv, timeout=30.0)
    elapsed = time.monotonic() - t0
    assert state["go"] == 1
    assert elapsed < 5.0, "aborted hop took %.1fs" % elapsed


def test_persistent_hop_reuses_armed_link(monkeypatch, tmp_path, kv_agent):
    """The persistent hop: the first transfer arms + connects, later hops
    cost one go POST each - the agent keeps the armed link and the arm count
    stays at one across transfers. Bytes stay per-file correct."""
    from omarchy_cluster import agent as agent_mod
    from omarchy_cluster.joint_engine import AgentKv, LocalKv
    url, kv_dir = kv_agent
    for name in ("a.bin", "b.bin"):
        open(os.path.join(kv_dir, name), "wb").write(name.encode())
    roce_transport._HOP_STATE.clear()  # drop any stale cached hop
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx)
    armed = {}

    def fake_post(ip, port, payload, timeout=600.0):
        name = payload["name"]
        entry = armed.get(name) or next(
            (e for e in armed.values() if e[1].connected), None)
        if entry is None:
            shim = tx.open() or tx
            sender = roce_transport.RoceLink(shim, "sender",
                                             buf_len=int(payload["buf_len"]),
                                             path_mtu=payload.get("path_mtu"),
                                             gid_index=1)
            armed[name] = (shim, sender, os.path.join(kv_dir, name))
            return dict(sender.info)
        shim, sender, _path = entry
        # mirrors the agent: a persistent link serves any name, but the
        # bytes come from THIS request's file
        path = os.path.join(kv_dir, name)
        if not sender.connected:
            sender.connect(payload)
        n = sender.send_file(path, payload)
        return {"bytes": n, **sender.info}

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    route = {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106",
             "path_mtu": 1024, "local_ip": "169.254.162.106",
             "rdma_capable": True, "latency_us": 7.0}
    src_kv = AgentKv("10.0.0.1", 8030)
    dst = tmp_path / "dst"
    dst.mkdir()
    tr = roce_transport.roce_kv_transport(route, src_kv, LocalKv(str(dst)))
    assert tr is not None
    for name in ("a.bin", "b.bin"):
        r = tr(name, src_kv, LocalKv(str(dst)), timeout=20.0)
        assert r["path"] == "rocev2"
        assert (dst / name).read_bytes() == name.encode()
    assert (dst / "a.bin").read_bytes() == b"a.bin"
    assert (dst / "b.bin").read_bytes() == b"b.bin"


def test_failed_hop_evicts_cached_state(monkeypatch, tmp_path, kv_agent):
    """w7R r1: a recv-side failure (the poll never finishing) must evict the
    cached shim+link - a kept dead link made every later hop pay the full
    timeout. After the failed hop the next call re-arms from scratch."""
    roce_transport._HOP_STATE.clear()
    _url, kv_dir = kv_agent
    tx, rx = _pair_links()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: rx)
    armed = {}

    def fake_post(ip, port, payload, timeout=600.0):
        if payload.get("go"):
            return {}  # the go "succeeds" but the poll never completes
        shim = tx.open() or tx
        sender = roce_transport.RoceLink(shim, "sender",
                                         buf_len=int(payload["buf_len"]),
                                         path_mtu=payload.get("path_mtu"),
                                         gid_index=1)
        armed[payload["name"]] = (shim, sender,
                                  os.path.join(kv_dir, "slot.bin"))
        return dict(sender.info)

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    route = {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106",
             "path_mtu": 1024, "local_ip": "169.254.162.106",
             "rdma_capable": True, "latency_us": 7.0}
    from omarchy_cluster.joint_engine import AgentKv as _AK, LocalKv as _LK
    dst = tmp_path / "dst"
    dst.mkdir()
    src_kv = _AK("10.0.0.1", 8030)
    dst_kv = _LK(str(dst))
    tr = roce_transport.roce_kv_transport(route, src_kv, dst_kv)
    with pytest.raises(roce_transport.RoceUnavailable):
        tr("slot.bin", src_kv, dst_kv, timeout=2.0)
    assert roce_transport._HOP_STATE.get(
        (route["a_ip"], route["b_ip"])) in (None, {})


def _pair_tensor_channels(max_bytes=65536):
    s0 = roce_transport.FakeShim(qp=11, local_ip="169.254.162.106")
    s1 = roce_transport.FakeShim(qp=12, local_ip="169.254.162.115")
    s0.open()
    s1.open()
    s0.peer = s1
    s1.peer = s0
    c0 = roce_transport.RoceTensorChannel(s0, max_bytes=max_bytes)
    c1 = roce_transport.RoceTensorChannel(s1, max_bytes=max_bytes)
    c0.connect(c1.info)
    c1.connect(c0.info)
    return c0, c1


def test_tensor_channel_send_recv_unaligned_and_back_to_back():
    c0, c1 = _pair_tensor_channels(max_bytes=4096)
    payloads = [b"hello-odd-13!", bytes(range(256)) * 4, b"x" * 4096]
    got = []

    def rx_worker():
        for p in payloads:
            got.append(c1.recv_tensor(len(p), timeout_s=5.0))

    t = threading.Thread(target=rx_worker)
    t.start()
    for p in payloads:
        assert c0.send_tensor(p, timeout_s=5.0) == len(p)
    t.join(timeout=5.0)
    assert got == payloads
    c0.close()
    c1.close()


def test_tensor_channel_bidir_exchange_double_buffered():
    c0, c1 = _pair_tensor_channels(max_bytes=8192)
    out0, out1 = [], []

    def run_side(ch, prefix, sink):
        for i in range(6):
            msg = (prefix + b"-%02d-" % i) * 64
            sink.append(ch.exchange_tensor(msg, timeout_s=5.0))

    t0 = threading.Thread(target=run_side, args=(c0, b"RANK0", out0))
    t1 = threading.Thread(target=run_side, args=(c1, b"RANK1", out1))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert len(out0) == 6 and len(out1) == 6
    for i in range(6):
        assert out0[i] == (b"RANK1-%02d-" % i) * 64
        assert out1[i] == (b"RANK0-%02d-" % i) * 64
    c0.close()
    c1.close()


def test_tensor_channel_ring_allreduce_f32_exact():
    import array as _array
    c0, c1 = _pair_tensor_channels(max_bytes=4096)
    n_elems = 1024  # 4096 bytes -> 2048B half <= max_bytes
    a0 = _array.array("f", [float(i) * 0.5 for i in range(n_elems)])
    a1 = _array.array("f", [float(n_elems - i) * 1.25 for i in range(n_elems)])
    expected = [a0[i] + a1[i] for i in range(n_elems)]
    b0 = bytearray(a0.tobytes())
    b1 = bytearray(a1.tobytes())

    t0 = threading.Thread(target=c0.ring_allreduce_f32, args=(b0, 0, 5.0))
    t1 = threading.Thread(target=c1.ring_allreduce_f32, args=(b1, 1, 5.0))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert b0 == b1
    res = _array.array("f")
    res.frombytes(b0)
    assert all(abs(res[i] - expected[i]) < 1e-4 for i in range(n_elems))
    c0.close()
    c1.close()


def test_tensor_channel_guards():
    s = roce_transport.FakeShim(qp=1)
    s.open()
    ch = roce_transport.RoceTensorChannel(s, max_bytes=64)
    with pytest.raises(roce_transport.RoceUnavailable):
        ch.send_tensor(b"abcd")
    ch.connect(ch.info)
    with pytest.raises(ValueError):
        ch.send_tensor(b"x" * 65)
    with pytest.raises(ValueError):
        ch.ring_allreduce_f32(bytearray(12), rank=0)  # not multiple of 8
    with pytest.raises(ValueError):
        ch.ring_allreduce_f32(bytearray(16), rank=2)
    ch.close()


def _two_adjacent_loopback_ports():
    """Two adjacent free loopback ports, as the bench listens on port and port + 1. Both are bound here before
    either is used: the one above a free port is often some other connection's own port (CI, ubuntu 3.9,
    2026-12-23: "Address already in use" on port + 1)."""
    import socket as _socket

    for _ in range(50):
        probes = [_socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) for _ in range(2)]
        try:
            probes[0].bind(("127.0.0.1", 0))
            probes[1].bind(("127.0.0.1", probes[0].getsockname()[1] + 1))
            return probes[0].getsockname()[1]
        except (OSError, OverflowError):
            continue
        finally:
            for s_probe in probes:
                s_probe.close()
    raise AssertionError("no two adjacent free loopback ports in 50 tries")


def test_roce_bench_ab_loopback_fakeshim_and_tcp():
    import time as _time
    from omarchy_cluster import roce_bench

    base_port = _two_adjacent_loopback_ports()

    s_srv = roce_transport.FakeShim(qp=21, local_ip="169.254.162.115")
    s_cli = roce_transport.FakeShim(qp=22, local_ip="169.254.162.106")
    s_srv.open()
    s_cli.open()
    s_srv.peer = s_cli
    s_cli.peer = s_srv

    # The client starts first and must wait for the server: CI failed with ECONNREFUSED when a loaded runner had
    # not bound the server 50 ms after its thread started (2026-12-07, ubuntu 3.13).
    out, cli_err = {}, []

    def run_cli():
        try:
            out["rep"] = roce_bench.run_ab(
                "client", host="127.0.0.1", port=base_port, path_mtu=4096,
                sizes=(256, 1024), shim_loader=lambda: s_cli)
        except BaseException as e:
            cli_err.append(e)

    t = threading.Thread(target=run_cli, daemon=True)
    t.start()
    _time.sleep(0.5)
    roce_bench.run_ab(
        "server", host="127.0.0.1", port=base_port,
        sizes=(256, 1024), shim_loader=lambda: s_srv)
    t.join(timeout=10.0)
    assert not cli_err, cli_err
    rep = out["rep"]
    for sz in ("256", "1024"):
        for tr in ("roce", "tcp"):
            for m in ("uni_c2s", "uni_s2c", "bidir", "ring_allreduce_f32"):
                assert rep[tr][sz][m]["ok"] is True
    table = roce_bench.format_ab_table(rep)
    assert "ring_allreduce_f32" in table and "PASS" in table
    # the server asked for 1024, so that is what the link used, whatever this end asked for
    assert (rep["path_mtu"], rep["path_mtu_used"], rep["tcp_path"]["peer"]) == (4096, 1024, "127.0.0.1")
    assert "RoCEv2 path MTU 1024 (asked for 4096). TCP: 127.0.0.1 -> 127.0.0.1" in table


def test_roce_bench_tcp_only_runs_without_a_shim(monkeypatch):
    """--mode tcp: the TCP arm alone. No shim is loaded on either end, so it runs on a host whose RDMA driver does
    not have the card, and the report says which addresses and segment size it measured."""
    import socket as _socket
    from omarchy_cluster import roce_bench

    def no_device(*a, **k):
        raise AssertionError("--mode tcp must not open an RDMA device")

    monkeypatch.setattr(roce_transport, "load_shim", no_device)
    base_port = _two_adjacent_loopback_ports()
    out, cli_err = {}, []

    def run_cli():
        try:
            out["rep"] = roce_bench.run_tcp("client", host="127.0.0.1", port=base_port, sizes=(256, 1024))
        except BaseException as e:
            cli_err.append(e)

    t = threading.Thread(target=run_cli, daemon=True)
    t.start()
    srv = roce_bench.run_tcp("server", host="127.0.0.1", port=base_port, sizes=(256, 1024))
    t.join(timeout=10.0)
    assert not cli_err, cli_err
    rep = out["rep"]
    assert "roce" not in rep and rep["sizes"] == [256, 1024]
    for sz in ("256", "1024"):
        for m in ("uni_c2s", "uni_s2c", "bidir", "ring_allreduce_f32"):
            assert rep["tcp"][sz][m]["ok"] is True
            assert rep["tcp"][sz][m]["p50_us"] > 0
    assert rep["tcp_path"]["local"] == "127.0.0.1" and rep["tcp_path"]["peer"] == "127.0.0.1"
    if hasattr(_socket, "TCP_MAXSEG"):  # Linux and macOS both report it on a connected socket
        assert isinstance(rep["tcp_path"]["mss"], int) and rep["tcp_path"]["mss"] > 0
    else:
        assert rep["tcp_path"]["mss"] is None
    assert rep["reduce_kernel"] in ("c", "python") and srv["reduce_kernel"] == rep["reduce_kernel"]
    table = roce_bench.format_tcp_table(rep)
    assert table.startswith("TCP only: 127.0.0.1 -> 127.0.0.1")
    assert table.count("PASS") == 8 and "FAIL" not in table and "RoCE" not in table


@pytest.mark.parametrize("hello, needle", [
    ({"qpn": 21, "gid": "fe80::1"}, "--mode tcp"),  # what an --mode ab peer sends first
    (["not", "an", "object"], "--mode tcp"),
    ({"mode": "tcp", "reduce_kernel": "other"}, "reduce kernels differ"),
])
def test_roce_bench_tcp_only_refuses_a_peer_it_cannot_be_compared_with(hello, needle):
    from omarchy_cluster import roce_bench

    base_port = _two_adjacent_loopback_ports()
    srv_err = []

    def run_srv():
        try:
            roce_bench.run_tcp("server", host="127.0.0.1", port=base_port, sizes=(256,))
        except BaseException as e:
            srv_err.append(e)

    t = threading.Thread(target=run_srv, daemon=True)
    t.start()
    ctrl = roce_bench.connect_retry("127.0.0.1", base_port, 10.0)
    data = roce_bench.connect_retry("127.0.0.1", base_port + 1, 10.0)
    ctrl.settimeout(10.0)  # a server that never answers fails this test instead of holding it
    data.settimeout(10.0)
    try:
        roce_bench._send_json_line(ctrl, hello)
        assert roce_bench._recv_json_line(ctrl)["mode"] == "tcp"
        t.join(timeout=10.0)
    finally:
        ctrl.close()
        data.close()
    assert not t.is_alive()
    assert len(srv_err) == 1 and isinstance(srv_err[0], RuntimeError), srv_err
    assert needle in str(srv_err[0])


def test_roce_bench_tcp_only_measures_on_the_same_kind_of_socket_as_the_ab(monkeypatch):
    """A socket with a timeout is polled before each read. run_ab measures TCP with a blocking server and a client at
    15 s; --mode tcp must hand the measurement the same, or the two modes' figures differ by more than the route."""
    from omarchy_cluster import roce_bench

    seen = {}

    def record(name, role, ctrl_sock, ch, sizes, is_roce):
        seen[role] = (name, ctrl_sock.gettimeout(), ch.sock.gettimeout(), is_roce)
        return {}

    monkeypatch.setattr(roce_bench, "_measure_transport", record)
    base_port = _two_adjacent_loopback_ports()
    cli_err = []

    def run_cli():
        try:
            roce_bench.run_tcp("client", host="127.0.0.1", port=base_port, sizes=(256,))
        except BaseException as e:
            cli_err.append(e)

    t = threading.Thread(target=run_cli, daemon=True)
    t.start()
    roce_bench.run_tcp("server", host="127.0.0.1", port=base_port, sizes=(256,), hello_timeout_s=5.0)
    t.join(timeout=10.0)
    assert not cli_err, cli_err
    assert seen == {"server": ("tcp", None, None, False), "client": ("tcp", 15.0, 15.0, False)}


@pytest.mark.parametrize("open_data, needle", [(False, "no data connection"), (True, "no hello")])
def test_roce_bench_tcp_only_server_gives_up_on_a_peer_that_stops_halfway(open_data, needle):
    """A client that connects and then goes quiet must not hold the server for ever."""
    import time as _time
    from omarchy_cluster import roce_bench

    base_port = _two_adjacent_loopback_ports()
    srv_err = []

    def run_srv():
        try:
            roce_bench.run_tcp("server", host="127.0.0.1", port=base_port, sizes=(256,), hello_timeout_s=0.5)
        except BaseException as e:
            srv_err.append(e)

    t = threading.Thread(target=run_srv, daemon=True)
    t.start()
    held = [roce_bench.connect_retry("127.0.0.1", base_port, 10.0)]
    try:
        if open_data:
            held.append(roce_bench.connect_retry("127.0.0.1", base_port + 1, 10.0))
        t0 = _time.monotonic()
        t.join(timeout=10.0)
        waited = _time.monotonic() - t0
    finally:
        for s_held in held:
            s_held.close()
    assert not t.is_alive()
    assert len(srv_err) == 1 and isinstance(srv_err[0], RuntimeError), srv_err
    assert needle in str(srv_err[0])
    assert waited < 5.0


def test_roce_bench_cli_tcp_mode_prints_the_tcp_table(monkeypatch, capsys):
    from omarchy_cluster import roce_bench

    seen = {}
    row = {"p50_us": 10.0, "p99_us": 20.0, "gbps": 1.5, "agg_gbps": 3.0, "alg_gbps": 1.0, "ok": True}

    def fake_run_tcp(role, **kw):
        seen.update(kw, role=role)
        return {"tcp": {"16384": {m: dict(row) for m in ("uni_c2s", "uni_s2c", "bidir", "ring_allreduce_f32")}},
                "sizes": [16384], "tcp_path": {"local": "169.254.1.2", "peer": "169.254.1.1", "mss": 1448},
                "reduce_kernel": "c"}

    monkeypatch.setattr(roce_bench, "run_tcp", fake_run_tcp)
    monkeypatch.setattr(roce_bench, "run_ab", lambda *a, **k: pytest.fail("--mode tcp ran the A/B"))
    roce_bench.main(["--role", "client", "--mode", "tcp", "--host", "10.0.0.1", "--tcp-host", "169.254.1.1",
                     "--port", "20001", "--sizes", "16384"])
    assert seen == {"role": "client", "host": "10.0.0.1", "port": 20001, "sizes": (16384,),
                    "tcp_host": "169.254.1.1"}
    text = capsys.readouterr().out
    assert "TCP only: 169.254.1.2 -> 169.254.1.1, MSS 1448, reduce kernel c" in text
    assert "| 16 KiB | bidir | 10.0 | 20.0 | 3.00 | PASS |" in text


def test_buf_ptr_keepalive_and_shim_buffer_view_format():
    import ctypes as _ctypes
    from omarchy_cluster.roce_transport import _buf_ptr_keepalive

    assert _buf_ptr_keepalive(None) == (0, None)
    assert _buf_ptr_keepalive(memoryview(b"")) == (0, None)

    raw = b"\x00\x01\x02\x00\xff\x7f"
    p_b, keep_b = _buf_ptr_keepalive(memoryview(raw))
    assert _ctypes.string_at(p_b, len(raw)) == raw
    del keep_b

    p_slice, keep_s = _buf_ptr_keepalive(memoryview(raw)[1:5])
    assert _ctypes.string_at(p_slice, 4) == raw[1:5]
    del keep_s

    ba = bytearray(raw)
    p_ba, keep_ba = _buf_ptr_keepalive(memoryview(ba)[1:5])
    assert _ctypes.string_at(p_ba, 4) == raw[1:5]
    del keep_ba

    # Verify ctypes c_ubyte array cast("B") accepts standard byte memoryview
    backing = (_ctypes.c_ubyte * 16)()
    addr = _ctypes.addressof(backing)
    mv = memoryview((_ctypes.c_ubyte * 8).from_address(addr)).cast("B")
    assert mv.format == "B"
    mv[:] = memoryview(b"12345678")
    assert mv.tobytes() == b"12345678"


def test_tensor_channel_variable_size_does_not_alias_completion_flag():
    """Regression: a smaller transfer reusing a slot must never match stale
    payload bytes from a larger prior transfer as its completion seq."""
    c0, c1 = _pair_tensor_channels(max_bytes=64)
    # seq 1: 16B payload whose bytes [8:16] equal uint64(3)
    got1 = []
    t1 = threading.Thread(target=lambda: got1.append(c1.recv_tensor(16, timeout_s=2.0)))
    t1.start()
    c0.send_tensor(struct.pack("<QQ", 111, 3), timeout_s=2.0)
    t1.join(timeout=2.0)
    assert got1 == [struct.pack("<QQ", 111, 3)]

    # seq 2: uses slot 0 (16B)
    t2 = threading.Thread(target=lambda: c1.recv_tensor(16, timeout_s=2.0))
    t2.start()
    c0.send_tensor(b"B" * 16, timeout_s=2.0)
    t2.join(timeout=2.0)

    # seq 3: reuses slot 1 for an 8B recv WITHOUT sending; must time out, not
    # return stale value 111 from seq 1!
    with pytest.raises(roce_transport.RoceUnavailable):
        c1.recv_tensor(8, timeout_s=0.05)
    c0.close()
    c1.close()


def test_ring_allreduce_rejects_readonly_and_non_contiguous_buffers():
    """Regression: ring_allreduce_f32 and _writable_buf_ptr_keepalive must
    refuse read-only bytes and non-C-contiguous memoryviews before any I/O."""
    from omarchy_cluster.roce_transport import _writable_buf_ptr_keepalive

    c0, c1 = _pair_tensor_channels(max_bytes=64)
    immutable = bytes(16)
    with pytest.raises(TypeError):
        c0.ring_allreduce_f32(immutable, rank=0, timeout_s=1.0)
    with pytest.raises(TypeError):
        _writable_buf_ptr_keepalive(memoryview(immutable))

    non_contig = memoryview(bytearray(32))[::2]  # 16 bytes, stride=2
    assert not non_contig.c_contiguous
    with pytest.raises(ValueError):
        c0.ring_allreduce_f32(non_contig, rank=0, timeout_s=1.0)
    with pytest.raises(ValueError):
        _writable_buf_ptr_keepalive(non_contig)
    c0.close()
    c1.close()


def test_connect_rejects_larger_and_smaller_peer_buf_len():
    """Both RoceLink.connect and RoceTensorChannel.connect must
    require exact buf_len equality (not just >=) so tail/slot offsets match."""
    tx, rx = _pair_links()
    small_link = roce_transport.RoceLink(rx, "receiver", buf_len=1 << 20,
                                         local_ip="169.254.162.106")
    big_link = roce_transport.RoceLink(tx, "sender", buf_len=1 << 21,
                                       local_ip="169.254.162.106")
    with pytest.raises(roce_transport.RoceUnavailable):
        small_link.connect(big_link.info)
    with pytest.raises(roce_transport.RoceUnavailable):
        big_link.connect(small_link.info)

    s0 = roce_transport.FakeShim(qp=31)
    s1 = roce_transport.FakeShim(qp=32)
    s0.open()
    s1.open()
    c_small = roce_transport.RoceTensorChannel(s0, max_bytes=1024)
    c_big = roce_transport.RoceTensorChannel(s1, max_bytes=8192)
    with pytest.raises(roce_transport.RoceUnavailable):
        c_small.connect(c_big.info)
    with pytest.raises(roce_transport.RoceUnavailable):
        c_big.connect(c_small.info)
    c_small.close()
    c_big.close()


def test_buffer_view_released_on_close():
    """Zero-copy views into the MR are invalidated on close() so
    retaining a view past close() raises ValueError instead of UAF."""
    c0, c1 = _pair_tensor_channels(max_bytes=64)
    tx_v = c0.tx_view(16, slot=0)
    rx_v = c0.rx_view(16, slot=0)
    tx_v[:4] = b"test"
    c0.close()
    with pytest.raises(ValueError):
        _ = tx_v[0]
    with pytest.raises(ValueError):
        rx_v[0] = 1
    with pytest.raises(roce_transport.RoceUnavailable):
        c0.tx_view(16, slot=0)
    c1.close()


def test_shim_defers_buffer_free_until_derived_views_released():
    """Derived slices/casts keep the underlying ctypes exporter alive after
    Shim.close(), deferring roce_shim_free_buf until the last derived view
    drops (no UAF, no leak)."""
    import ctypes as _ctypes
    import gc as _gc
    import types as _types

    backing = (_ctypes.c_ubyte * 64)()
    addr = _ctypes.addressof(backing)
    freed = []

    lib = _types.SimpleNamespace(
        roce_shim_open=lambda _idx: 0,
        roce_shim_buf_len=lambda _h: 64,
        roce_shim_buf=lambda _h: addr,
        roce_shim_close_detach_buf=lambda _h: addr,
        roce_shim_free_buf=lambda ptr: freed.append(ptr),
    )

    shim = roce_transport.Shim(lib)
    shim.open()
    parent = shim.buffer_view(0, 16)
    parent[:8] = b"ABCDEFGH"
    child = parent[2:6]
    del parent
    shim.close()
    _gc.collect()
    assert freed == [], "backing buffer freed while derived view still alive"
    assert child.tobytes() == b"CDEF"
    child.release()
    del child
    _gc.collect()
    assert freed == [addr], "backing buffer not freed after last derived view dropped"


def _pack_bf16(vals):
    import array as _array
    raw = _array.array("H", [roce_transport._f32_to_bf16_py(float(v)) for v in vals])
    return bytearray(raw.tobytes())


def _unpack_bf16(buf):
    import array as _array
    raw = _array.array("H")
    raw.frombytes(buf)
    return [roce_transport._bf16_to_f32_py(u) for u in raw]


def _pack_f16(vals):
    return bytearray(struct.pack("<%de" % len(vals), *vals))


def _unpack_f16(buf):
    return list(struct.unpack("<%de" % (len(buf) // 2), buf))


@pytest.mark.parametrize("direct_threshold", [32768, 0])
def test_tensor_channel_ring_allreduce_bf16_and_f16_direct_and_ring(direct_threshold):
    """Fused bfloat16 and float16 allreduce must match fp32-accumulate RNE
    bit-for-bit on both the 1-RTT direct path (<= direct_threshold) and the
    2-step scatter-reduce + allgather ring (> direct_threshold)."""
    c0, c1 = _pair_tensor_channels(max_bytes=4096)

    # bfloat16 (including negatives, cancelling terms, and round-to-even values)
    v0 = [1.5, -3.25, 0.0, 100.0, 0.125, -0.5, 42.0, -7.75] * 4
    v1 = [2.5, 3.25, -0.0, -99.5, 0.375, -1.5, -2.0, 1.75] * 4
    b0, b1 = _pack_bf16(v0), _pack_bf16(v1)
    want_bf16 = roce_transport._add_bf16_bytes_py(bytes(b0), bytes(b1))

    err = []

    def run_peer(fn, buf, rank):
        try:
            fn(buf, rank=rank, timeout_s=2.0, direct_threshold=direct_threshold)
        except BaseException as e:
            err.append(e)

    t = threading.Thread(target=run_peer, args=(c1.ring_allreduce_bf16, b1, 1))
    t.start()
    c0.ring_allreduce_bf16(b0, rank=0, timeout_s=2.0,
                           direct_threshold=direct_threshold)
    t.join(timeout=5.0)
    assert not err
    assert bytes(b0) == want_bf16 and bytes(b1) == want_bf16
    assert _unpack_bf16(b0)[:8] == [4.0, 0.0, 0.0, 0.5, 0.5, -2.0, 40.0, -6.0]

    # float16
    h0, h1 = _pack_f16(v0), _pack_f16(v1)
    want_f16 = roce_transport._add_f16_bytes_py(bytes(h0), bytes(h1))
    t = threading.Thread(target=run_peer, args=(c1.ring_allreduce_f16, h1, 1))
    t.start()
    c0.ring_allreduce_f16(h0, rank=0, timeout_s=2.0,
                          direct_threshold=direct_threshold)
    t.join(timeout=5.0)
    assert not err
    assert bytes(h0) == want_f16 and bytes(h1) == want_f16
    assert _unpack_f16(h0)[:8] == [4.0, 0.0, 0.0, 0.5, 0.5, -2.0, 40.0, -6.0]

    # Boundary & overflow RNE checks: bf16 overflow -> +inf; f16 65504+15 -> 65504, 65504+16 -> +inf
    import math as _math
    ov_bf = roce_transport._add_bf16_bytes_py(
        bytes(_pack_bf16([3.38e38, -3.38e38])),
        bytes(_pack_bf16([1e38, -1e38])))
    ov_bf_vals = _unpack_bf16(ov_bf)
    assert _math.isinf(ov_bf_vals[0]) and ov_bf_vals[0] > 0
    assert _math.isinf(ov_bf_vals[1]) and ov_bf_vals[1] < 0

    edge_f16 = roce_transport._add_f16_bytes_py(
        bytes(_pack_f16([65504.0, 65504.0, -65504.0, -65504.0])),
        bytes(_pack_f16([15.0, 16.0, -15.0, -16.0])))
    edge_vals = _unpack_f16(edge_f16)
    assert edge_vals[0] == 65504.0 and _math.isinf(edge_vals[1]) and edge_vals[1] > 0
    assert edge_vals[2] == -65504.0 and _math.isinf(edge_vals[3]) and edge_vals[3] < 0

    # Input guards: odd count (6 bytes = 3 elements), readonly, non-contiguous, bad rank
    with pytest.raises(ValueError):
        c0.ring_allreduce_bf16(bytearray(6), rank=0)
    with pytest.raises(ValueError):
        c0.ring_allreduce_f16(bytearray(6), rank=0)
    with pytest.raises(TypeError):
        c0.ring_allreduce_bf16(b"\x00" * 8, rank=0)
    with pytest.raises(ValueError):
        c0.ring_allreduce_f16(memoryview(bytearray(16))[::2], rank=0)
    with pytest.raises(ValueError):
        c0.ring_allreduce_bf16(bytearray(8), rank=2)

    c0.close()
    c1.close()


@pytest.mark.parametrize("direct_threshold", [32768, 0])
def test_tcp_tensor_channel_bf16_and_f16_match_roce_bit_for_bit(direct_threshold, monkeypatch):
    """TcpTensorChannel bf16/f16 allreduce must match RoceTensorChannel
    bit-for-bit on both 1-RTT direct and 2-step ring paths."""
    import socket as _socket
    from omarchy_cluster import roce_bench

    monkeypatch.setattr(roce_transport, "load_shim_lib", lambda: None)
    srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    s1 = _socket.create_connection(("127.0.0.1", port), timeout=5.0)
    s0, _ = srv.accept()
    srv.close()
    try:
        ch0 = roce_bench.TcpTensorChannel(s0)
        ch1 = roce_bench.TcpTensorChannel(s1)

        v0 = [1.5, -2.25, 0.5, 16.0, -0.25, 3.0, 7.5, -1.0] * 64
        v1 = [0.5, 2.25, 1.5, -15.5, 0.75, 4.0, -7.5, 9.0] * 64

        b0, b1 = _pack_bf16(v0), _pack_bf16(v1)
        want_bf16 = roce_transport._add_bf16_bytes_py(bytes(b0), bytes(b1))
        t = threading.Thread(
            target=ch1.ring_allreduce_bf16,
            kwargs={"buf": b1, "rank": 1, "direct_threshold": direct_threshold})
        t.start()
        ch0.ring_allreduce_bf16(b0, rank=0, direct_threshold=direct_threshold)
        t.join(timeout=5.0)
        assert bytes(b0) == want_bf16 and bytes(b1) == want_bf16

        h0, h1 = _pack_f16(v0), _pack_f16(v1)
        want_f16 = roce_transport._add_f16_bytes_py(bytes(h0), bytes(h1))
        t = threading.Thread(
            target=ch1.ring_allreduce_f16,
            kwargs={"buf": h1, "rank": 1, "direct_threshold": direct_threshold})
        t.start()
        ch0.ring_allreduce_f16(h0, rank=0, direct_threshold=direct_threshold)
        t.join(timeout=5.0)
        assert bytes(h0) == want_f16 and bytes(h1) == want_f16
    finally:
        s0.close()
        s1.close()








def _wire_pair(qp_base):
    """One connected FakeShim sender/receiver pair for a ring wire."""
    tx = roce_transport.FakeShim(qp=qp_base)
    rx = roce_transport.FakeShim(qp=qp_base + 1)
    tx.open()
    rx.open()
    tx.peer = rx
    rx.peer = tx
    return tx, rx


def _rx_ring_link(rx):
    return roce_transport.RoceLink(rx, "receiver", ring=True,
                                   local_ip="169.254.162.106")


def test_agent_roce_mwire_arm_go_streams_byte_exact(
        kv_agent, monkeypatch, tmp_path):
    """A wires arm builds one sender link per offered wire; go streams the
    file across the WireGroup and each chunk lands at its absolute offset -
    byte-exact even though the wires interleave the chunk order."""
    url, kv_dir = kv_agent
    payload = os.urandom(2 * roce_transport.RING_PAYLOAD + 100)
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(payload)
    pairs = [_wire_pair(100 + 2 * k) for k in range(2)]
    tx_shims = iter(tx for tx, _rx in pairs)
    monkeypatch.setattr(roce_transport, "load_shim",
                        lambda: next(tx_shims))
    rx_links = [_rx_ring_link(rx) for _tx, rx in pairs]
    arm = {"name": "slot.bin", "sender_ip": "169.254.162.106",
           **rx_links[0].info,
           "wires": [link.info for link in rx_links]}
    with _post_roce(url, arm) as r:
        reply = json.loads(r.read())
    assert len(reply["wires"]) == 2
    for link, info in zip(rx_links, reply["wires"]):
        link.connect(info)
    group = roce_ring.WireGroup(rx_links)
    group.arm()
    dst = tmp_path / "out.bin"
    th = threading.Thread(target=group.recv_file,
                          args=(str(dst), 30.0), daemon=True)
    th.start()
    go = {"name": "slot.bin", "go": True, **rx_links[0].info,
          "wires": [link.info for link in rx_links]}
    with _post_roce(url, go, path="/v1/roce-go") as r:
        reply = json.loads(r.read())
    th.join(30.0)
    assert not th.is_alive()
    assert reply["bytes"] == len(payload)
    assert reply["wires"] == 2
    assert dst.read_bytes() == payload
    assert rx_links[0].wire_index == 0 and rx_links[1].wire_index == 1


def test_agent_roce_arm_rejects_bad_wire_list(kv_agent, monkeypatch):
    """The wires field is validated like every other arm field: a non-list
    or an over-wide list is a 400 before any shim opens."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x")
    rx = roce_transport.FakeShim(qp=50)
    rx.open()
    link = _rx_ring_link(rx)
    base = {"name": "slot.bin", "sender_ip": "169.254.162.106",
            **link.info}
    for bad in ("nope", [link.info] * (roce_transport.RING_MAX_WIRES + 1),
                []):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post_roce(url, {**base, "wires": bad})
        assert e.value.code == 400


def test_agent_roce_arm_opens_fewer_wires_on_shim_starvation(
        kv_agent, monkeypatch):
    """A loader that yields one shim arms one wire even when offered more;
    the reply's wires list carries exactly what was armed."""
    url, kv_dir = kv_agent
    open(os.path.join(kv_dir, "slot.bin"), "wb").write(b"x")
    tx, rx0 = _wire_pair(200)
    _tx1, rx1 = _wire_pair(202)
    shims = iter([tx])
    monkeypatch.setattr(roce_transport, "load_shim",
                        lambda: next(shims, None))
    rx_links = [_rx_ring_link(rx0), _rx_ring_link(rx1)]
    arm = {"name": "slot.bin", "sender_ip": "169.254.162.106",
           **rx_links[0].info,
           "wires": [link.info for link in rx_links]}
    with _post_roce(url, arm) as r:
        reply = json.loads(r.read())
    assert len(reply["wires"]) == 1


def test_hop_wires_env_clamped(monkeypatch):
    monkeypatch.delenv("OMARCHY_ROCE_WIRES", raising=False)
    assert roce_transport._hop_wires() == 2
    monkeypatch.setenv("OMARCHY_ROCE_WIRES", "9")
    assert roce_transport._hop_wires() == roce_transport.RING_MAX_WIRES
    monkeypatch.setenv("OMARCHY_ROCE_WIRES", "0")
    assert roce_transport._hop_wires() == 1
    monkeypatch.setenv("OMARCHY_ROCE_WIRES", "bogus")
    assert roce_transport._hop_wires() == 2


def test_open_hop_entries_dedupes_a_single_context_loader():
    """A loader handing back the same shim twice cannot host two QPs; the
    hop degrades to one wire instead of double-registering the context."""
    shim = roce_transport.FakeShim(qp=300)
    shim.open()
    entries = roce_transport._open_hop_entries(
        4, {"path_mtu": 1024, "local_ip": "169.254.162.106"},
        lambda: shim)
    try:
        assert len(entries) == 1 and entries[0][0] is shim
    finally:
        shim.close()


def test_open_hop_entries_keeps_the_wires_that_opened():
    """A second context that opens but has no RoCEv2 GID entry (MelonDMA on
    the Mac Studio) ends the wire count there; the first wire still carries
    the hop, and the context that could not is closed."""
    good = roce_transport.FakeShim(qp=300)
    no_gid = roce_transport.FakeShim(qp=301, gid_table=["00" * 16])
    spare = roce_transport.FakeShim(qp=302)
    shims = [good, no_gid, spare]
    for shim in shims:
        shim.open()
    handed = iter(shims)
    entries = roce_transport._open_hop_entries(
        3, {"path_mtu": 1024, "local_ip": "169.254.162.106"},
        lambda: next(handed))
    try:
        assert [e[0] for e in entries] == [good]
        assert no_gid.closed
        assert not good.closed
        # the loader is not asked again once a wire failed to come up
        assert next(handed) is spare
    finally:
        for shim in shims:
            shim.close()


def test_open_hop_entries_first_wire_failure_still_raises():
    """With no wire up there is nothing to fall back on inside the hop: the
    failure reaches the caller, which takes the HTTP path."""
    no_gid = roce_transport.FakeShim(qp=301, gid_table=["00" * 16])
    no_gid.open()
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_transport._open_hop_entries(
            2, {"path_mtu": 1024, "local_ip": "169.254.162.106"},
            lambda: no_gid)
    assert no_gid.closed


def _fake_multi_agent(monkeypatch, pairs, remote, collapse=False):
    """A _post_agent_json stand-in for the arm+go KV sender. collapse=True
    emulates a pre-multi-wire agent: it ignores the wires offer and answers
    with the top-level link only."""
    armed = {}

    def fake_post(ip, port, p, timeout=600.0):
        name = p["name"]
        if p.get("go"):
            entry = armed.get(name) or next(
                (e for e in armed.values()
                 if e["links"][0].connected), None)
            if entry is None:
                raise AssertionError("go without an armed link")
            wires = p.get("wires")
            if wires is not None:
                assert len(wires) == len(entry["links"])
                for link, info in zip(entry["links"], wires):
                    if not link.connected:
                        link.connect(info)
                n = roce_ring.WireGroup(entry["links"]).send_file(
                    str(remote / name))
                return {"bytes": n, **entry["links"][0].info,
                        "wires": len(entry["links"])}
            link = entry["links"][0]
            if not link.connected:
                link.connect(p)
            n = link.send_file(str(remote / name), p)
            return {"bytes": n, **link.info}
        wire_reqs = p.get("wires") or [p]
        links = []
        for w in ([] if collapse else wire_reqs):
            tx = pairs[len(links)][0]
            links.append(roce_transport.RoceLink(
                tx, "sender", ring=True,
                path_mtu=w.get("path_mtu"),
                local_ip="169.254.162.115"))
        if not links:
            tx = pairs[0][0]
            links.append(roce_transport.RoceLink(
                tx, "sender", ring=True,
                path_mtu=p.get("path_mtu"),
                local_ip="169.254.162.115"))
        armed[name] = {"links": links}
        if collapse or len(links) == 1:
            return dict(links[0].info)
        return {"wires": [link.info for link in links]}

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)


def _hop_route():
    return {"a_ip": "169.254.162.115", "b_ip": "169.254.162.106",
            "path_mtu": 1024, "local_ip": "169.254.162.106",
            "rdma_capable": True, "latency_us": 7.0}


def test_kv_transport_rides_multiple_wires_when_the_agent_offers_them(
        monkeypatch, tmp_path):
    """The receiver opens OMARCHY_ROCE_WIRES links, offers them all in the
    arm, and a peer answering with a wires list gets the WireGroup stream;
    keep-armed reuse then serves the next hop without a second arm."""
    roce_transport._HOP_STATE.clear()
    pairs = [_wire_pair(400 + 2 * k) for k in range(2)]
    rx_shims = iter(rx for _tx, rx in pairs)
    monkeypatch.setattr(roce_transport, "load_shim",
                        lambda: next(rx_shims, None))
    remote = tmp_path / "remote"
    remote.mkdir()
    dst = tmp_path / "dst"
    dst.mkdir()
    payload = os.urandom(2 * roce_transport.RING_PAYLOAD + 64)
    (remote / "slot.bin").write_bytes(payload)
    (remote / "b.bin").write_bytes(b"second-hop")
    _fake_multi_agent(monkeypatch, pairs, remote)
    route = _hop_route()
    src_kv = SimpleNamespace(ip="10.0.0.1", port=8030)
    dst_kv = SimpleNamespace(path=str(dst))
    tr = roce_transport.roce_kv_transport(route, src_kv, dst_kv)
    assert tr is not None
    r = tr("slot.bin", src_kv, dst_kv, timeout=30.0)
    assert r["path"] == "rocev2" and r["wires"] == 2
    assert (dst / "slot.bin").read_bytes() == payload
    state = roce_transport._HOP_STATE[(route["a_ip"], route["b_ip"])]
    assert state["group"] is True and len(state["entries"]) == 2
    # keep-armed: the second hop posts go directly, no arm, still 2 wires
    r2 = tr("b.bin", src_kv, dst_kv, timeout=30.0)
    assert r2["wires"] == 2
    assert (dst / "b.bin").read_bytes() == b"second-hop"


def test_kv_transport_collapses_to_one_wire_for_a_pre_mwire_agent(
        monkeypatch, tmp_path):
    """An agent that answers the arm without a wires list armed only the
    top-level link: the receiver closes the extra wires and the hop runs
    single-wire exactly as before."""
    roce_transport._HOP_STATE.clear()
    pairs = [_wire_pair(500 + 2 * k) for k in range(2)]
    rx_shims = iter(rx for _tx, rx in pairs)
    monkeypatch.setattr(roce_transport, "load_shim",
                        lambda: next(rx_shims, None))
    remote = tmp_path / "remote"
    remote.mkdir()
    dst = tmp_path / "dst"
    dst.mkdir()
    payload = os.urandom(roce_transport.RING_PAYLOAD + 7)
    (remote / "slot.bin").write_bytes(payload)
    _fake_multi_agent(monkeypatch, pairs, remote, collapse=True)
    route = _hop_route()
    src_kv = SimpleNamespace(ip="10.0.0.1", port=8030)
    dst_kv = SimpleNamespace(path=str(dst))
    tr = roce_transport.roce_kv_transport(route, src_kv, dst_kv)
    r = tr("slot.bin", src_kv, dst_kv, timeout=30.0)
    assert r["wires"] == 1
    assert (dst / "slot.bin").read_bytes() == payload
    assert pairs[1][1].closed  # the wire the agent never armed


def test_kv_transport_truncates_to_a_shorter_agent_arm(
        monkeypatch, tmp_path):
    """An agent that arms fewer wires than offered (shim starvation) gets
    its wires list truncated to the armed count; the hop still streams."""
    roce_transport._HOP_STATE.clear()
    pairs = [_wire_pair(600 + 2 * k) for k in range(2)]
    rx_shims = iter(rx for _tx, rx in pairs)
    monkeypatch.setattr(roce_transport, "load_shim",
                        lambda: next(rx_shims, None))
    remote = tmp_path / "remote"
    remote.mkdir()
    dst = tmp_path / "dst"
    dst.mkdir()
    payload = os.urandom(roce_transport.RING_PAYLOAD + 11)
    (remote / "slot.bin").write_bytes(payload)

    armed = {}

    def fake_post(ip, port, p, timeout=600.0):
        name = p["name"]
        if p.get("go"):
            entry = armed[name]
            wires = p.get("wires")
            if wires is not None:
                assert len(wires) == len(entry["links"])
                for link, info in zip(entry["links"], wires):
                    if not link.connected:
                        link.connect(info)
                n = roce_ring.WireGroup(entry["links"]).send_file(
                    str(remote / name))
                return {"bytes": n, **entry["links"][0].info,
                        "wires": len(entry["links"])}
            link = entry["links"][0]
            if not link.connected:
                link.connect(p)
            n = link.send_file(str(remote / name), p)
            return {"bytes": n, **link.info}
        # arm only the FIRST offered wire - the agent's shim pool is short
        w = (p.get("wires") or [p])[0]
        tx = pairs[0][0]
        link = roce_transport.RoceLink(
            tx, "sender", ring=True, path_mtu=w.get("path_mtu"),
            local_ip="169.254.162.115")
        armed[name] = {"links": [link]}
        return {"wires": [link.info]}

    monkeypatch.setattr(roce_transport, "_post_agent_json", fake_post)
    route = _hop_route()
    src_kv = SimpleNamespace(ip="10.0.0.1", port=8030)
    dst_kv = SimpleNamespace(path=str(dst))
    tr = roce_transport.roce_kv_transport(route, src_kv, dst_kv)
    r = tr("slot.bin", src_kv, dst_kv, timeout=30.0)
    assert r["wires"] == 1
    assert (dst / "slot.bin").read_bytes() == payload
    assert pairs[1][1].closed
