"""Unit & loopback integration tests for omarchy_cluster.roce_distributed."""
from __future__ import annotations

import array
import math
import socket
import sys
import threading
import time
import types

import pytest

from omarchy_cluster import rank as rank_mod
from omarchy_cluster import roce_distributed, roce_transport


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _paired_fakeshims():
    s0 = roce_transport.FakeShim(qp=101, local_ip="169.254.162.106")
    s1 = roce_transport.FakeShim(qp=102, local_ip="169.254.162.115")
    s0.open()
    s1.open()
    s0.peer = s1
    s1.peer = s0
    return s0, s1


def _f32(values):
    """Standard Python float32 buffer (works on Python 3.9+ without PEP 688)."""
    return array.array("f", values)


def _connect_pair(transport0="auto", transport1="auto",
                  loader0=None, loader1=None, max_bytes=4096,
                  max_bytes1=None, pipelined0=None, pipelined1=None,
                  wire_bf160=None, wire_bf161=None,
                  bcast0=None, bcast1=None):
    port = _free_port()
    out0, out1 = {}, {}

    def run0():
        try:
            out0["g"] = roce_distributed.connect_distributed_group(
                rank=0, host="127.0.0.1", port=port, transport=transport0,
                max_bytes=max_bytes, connect_wait_s=5.0, shim_loader=loader0,
                pipelined=pipelined0, wire_bf16=wire_bf160,
                bcast=bcast0)
        except BaseException as e:
            out0["err"] = e

    def run1():
        try:
            out1["g"] = roce_distributed.connect_distributed_group(
                rank=1, host="127.0.0.1", port=port, transport=transport1,
                max_bytes=max_bytes if max_bytes1 is None else max_bytes1,
                connect_wait_s=5.0, shim_loader=loader1,
                pipelined=pipelined1, wire_bf16=wire_bf161,
                bcast=bcast1)
        except BaseException as e:
            out1["err"] = e

    t0 = threading.Thread(target=run0)
    t1 = threading.Thread(target=run1)
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    return out0, out1


@pytest.mark.parametrize("second_qp", ["ready", "missing", "failed"])
def test_collective_qps_negotiate_and_keep_exact_wire_order(monkeypatch, second_qp):
    from concurrent.futures import ThreadPoolExecutor
    from omarchy_cluster import roce_ring

    threshold = roce_ring.RING_MULTI_WIRE_MIN_BYTES
    workers = []
    monkeypatch.setattr(roce_ring, "_prefer_p_core",
                        lambda: workers.append(threading.get_ident()))
    monkeypatch.setenv("OMARCHY_ROCE_COLLECTIVE_WIRES", "2")
    base = _paired_fakeshims()
    extra = _paired_fakeshims()
    if second_qp == "failed":
        def fail(*args):
            raise roce_transport.RoceUnavailable("second QP failed")
        monkeypatch.setattr(extra[1], "connect", fail)
    local = iter((base[0], extra[0]))
    peer = iter((base[1], extra[1]) if second_qp != "missing" else (base[1],))
    # Equal registered layouts, different payload limits. Both ranks must
    # cut at the smaller negotiated limit, not at their own QP's max_bytes.
    a, b = _connect_pair("roce", "roce", lambda: next(local, None),
                         lambda: next(peer, None), max_bytes=16384,
                         max_bytes1=16381)
    groups = a["g"], b["g"]
    active = second_qp == "ready"
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            def both(method, args):
                futures = [pool.submit(getattr(g, method), arg)
                           for g, arg in zip(groups, args)]
                return [f.result(timeout=5) for f in futures]

            extra_before = len(extra[0].calls)
            small = b"x" * (threshold // 2 - 1)
            assert both("all_gather", (small, small)) == [small * 2] * 2
            assert len(extra[0].calls) == extra_before
            assert not workers
            for size in (len(small) + 1, len(small) + 2):
                x = (bytes(range(251)) * (size // 251 + 1))[:size]
                y = x[::-1]
                assert both("all_gather", (x, y)) == [x + y] * 2
                assert (len(extra[0].calls) > extra_before) == active
                extra_before = len(extra[0].calls)

            elems = threshold // 4 + 2  # uneven pair count
            x = _f32(i % 23 for i in range(elems))
            y = _f32(i % 13 for i in range(elems))
            expected = _f32(a + b for a, b in zip(x, y)).tobytes()
            extra_before = len(extra[0].calls)
            for _ in range(2):
                assert both("all_sum", (x, y)) == [expected] * 2
            assert (len(extra[0].calls) > extra_before) == active
            assert both("all_gather", (b"a", b"b")) == [b"ab"] * 2
            assert len(workers) == len(set(workers)) == (4 if active else 0)
    finally:
        for g in groups:
            g.close()
    assert extra[0].closed
    if second_qp != "missing":
        assert extra[1].closed


def test_gather_preplaced_panel_is_the_send_source(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    s0, s1 = _paired_fakeshims()
    a, b = _connect_pair("roce", "roce", lambda: s0, lambda: s1)
    groups = a["g"], b["g"]
    panels = b"left" * 32, b"rght" * 32
    out = [bytearray(panels[0] + bytes(len(panels[1]))),
           bytearray(bytes(len(panels[0])) + panels[1])]
    try:
        for g, buf in zip(groups, out):
            original = g._channel.exchange_tensor

            def exchange(src, *args, buf=buf, original=original, **kwargs):
                assert src.obj is buf
                return original(src, *args, **kwargs)

            monkeypatch.setattr(g._channel, "exchange_tensor", exchange)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(g._gather_raw_into, None, buf)
                    for g, buf in zip(groups, out)]
            for job in jobs:
                job.result(timeout=5)
        assert out == [b"".join(panels)] * 2
    finally:
        for g in groups:
            g.close()


def test_connect_auto_uses_rocev2_and_runs_collectives_including_chunking():
    s0, s1 = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: s1,
                               max_bytes=256)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "rocev2" and g1.transport_name == "rocev2"
    assert g0.rank() == 0 and g1.rank() == 1
    assert g0.size() == 2 and g1.size() == 2

    # 1. send / recv_like with payload > max_bytes (tests automatic chunking)
    payload = bytes((i * 13) & 0xFF for i in range(600))
    rx_box = []
    t_rx = threading.Thread(
        target=lambda: rx_box.append(g0.recv_like(bytearray(len(payload)), 1)))
    t_rx.start()
    g1.send(payload, 0)
    t_rx.join(timeout=5.0)
    assert bytes(rx_box[0]) == payload

    # 2. all_gather rank-ordered ([rank0, rank1] on both ranks)
    a0, a1 = b"RANK0-DATA-00001", b"RANK1-DATA-00002"
    ag0, ag1 = [], []
    t0 = threading.Thread(target=lambda: ag0.append(g0.all_gather(a0)))
    t1 = threading.Thread(target=lambda: ag1.append(g1.all_gather(a1)))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert bytes(ag0[0]) == a0 + a1
    assert bytes(ag1[0]) == a0 + a1

    # 3. all_sum float32 ring-allreduce exact sum
    f0 = _f32([1.5, 2.0, -3.5, 4.25])
    f1 = _f32([0.5, -1.0, 7.5, 1.75])
    sr0, sr1 = [], []
    t0 = threading.Thread(target=lambda: sr0.append(g0.all_sum(f0)))
    t1 = threading.Thread(target=lambda: sr1.append(g1.all_sum(f1)))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert bytes(sr0[0]) == bytes(sr1[0])
    got = array.array("f")
    got.frombytes(sr0[0])
    assert list(got) == [2.0, 1.0, 4.0, 6.0]

    # Telemetry populated
    d0 = g0.stats.delta({
        "sends": 0, "recvs": 0, "all_gathers": 0, "all_sums": 0,
        "bytes_sent": 0, "bytes_recv": 0, "comm_us": 0.0,
    })
    assert d0["transport"] == "rocev2"
    assert d0["recvs"] == 1 and d0["all_gathers"] == 1 and d0["all_sums"] == 1
    assert d0["bytes_recv"] == len(payload) + len(a0) + 16

    g0.close()
    g1.close()
    assert s0.closed and s1.closed


def test_connect_auto_falls_back_cleanly_to_tcp_when_peer_lacks_shim():
    s0, _ = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: None,
                               max_bytes=512)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "tcp" and g1.transport_name == "tcp"
    assert s0.closed  # partial local shim closed cleanly on fallback

    # Verify collectives work identically over TCP fallback
    msg = b"fallback-payload-" * 40  # > max_bytes to test TCP chunking too
    rx_box = []
    t = threading.Thread(
        target=lambda: rx_box.append(g0.recv_like(bytearray(len(msg)), 1)))
    t.start()
    g1.send(msg, 0)
    t.join(timeout=5.0)
    assert bytes(rx_box[0]) == msg

    f0 = _f32([10.0, 20.0, 30.0, 40.0])
    f1 = _f32([1.0, 2.0, 3.0, 4.0])
    sr0, sr1 = [], []
    t0 = threading.Thread(target=lambda: sr0.append(g0.all_sum(f0)))
    t1 = threading.Thread(target=lambda: sr1.append(g1.all_sum(f1)))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    got = array.array("f")
    got.frombytes(sr0[0])
    assert list(got) == [11.0, 22.0, 33.0, 44.0]
    assert bytes(sr0[0]) == bytes(sr1[0])

    g0.close()
    g1.close()


def test_connect_auto_falls_back_to_tcp_on_roce_connect_error():
    s0, s1 = _paired_fakeshims()

    class BrokenConnectShim(roce_transport.FakeShim):
        def connect(self, *a, **k):
            raise roce_transport.RoceUnavailable("simulated RTR failure")

    s1_bad = BrokenConnectShim(qp=102, local_ip="169.254.162.115")
    s1_bad.open()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: s1_bad)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "tcp" and g1.transport_name == "tcp"
    assert s0.closed and s1_bad.closed
    g0.close()
    g1.close()


def test_connect_roce_strict_raises_when_shim_absent():
    s0, _ = _paired_fakeshims()
    out0, out1 = _connect_pair("roce", "roce", lambda: s0, lambda: None)
    assert isinstance(out0.get("err"), roce_transport.RoceUnavailable)
    assert isinstance(out1.get("err"), roce_transport.RoceUnavailable)
    assert s0.closed


def test_connect_auto_negotiates_tcp_with_forced_tcp_peer():
    s0, _ = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "tcp", lambda: s0, lambda: None)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "tcp" and g1.transport_name == "tcp"
    assert s0.closed
    g0.close()
    g1.close()


def test_install_mx_distributed_patches_and_restores():
    orig_send = object()
    orig_recv = object()
    orig_gather = object()
    orig_sum = object()
    fake_dist = types.SimpleNamespace(
        send=orig_send, recv_like=orig_recv,
        all_gather=orig_gather, all_sum=orig_sum)
    fake_mx = types.SimpleNamespace(distributed=fake_dist)

    s0, s1 = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: s1)
    g0, g1 = out0["g"], out1["g"]

    patch = roce_distributed.install_mx_distributed(g0, mx_mod=fake_mx)
    assert fake_dist.send == g0.send
    assert fake_dist.recv_like == g0.recv_like
    assert fake_dist.all_gather == g0.all_gather
    assert fake_dist.all_sum == g0.all_sum

    patch.restore()
    assert fake_dist.send is orig_send
    assert fake_dist.recv_like is orig_recv
    assert fake_dist.all_gather is orig_gather
    assert fake_dist.all_sum is orig_sum
    g0.close()
    g1.close()


def test_rank_init_group_wires_roce_and_sets_device(monkeypatch):
    s0, s1 = _paired_fakeshims()
    port = _free_port()
    chosen_dev = []

    def make_fake_mx():
        dist = types.SimpleNamespace(
            send=None, recv_like=None, all_gather=None, all_sum=None,
            init=lambda **_k: None)
        return types.SimpleNamespace(
            cpu="CPU_DEV", gpu="GPU_DEV",
            set_default_device=lambda d: chosen_dev.append(d),
            distributed=dist)

    mx0, mx1 = make_fake_mx(), make_fake_mx()
    monkeypatch.setattr(roce_transport, "load_shim", lambda: s0)

    r1_out = {}

    def run1():
        try:
            g1 = roce_distributed.connect_distributed_group(
                rank=1, host="127.0.0.1", port=port, transport="auto",
                connect_wait_s=5.0, shim_loader=lambda: s1)
            r1_out["g"] = g1
        except BaseException as e:
            r1_out["err"] = e

    t1 = threading.Thread(target=run1)
    t1.start()
    g0, cleanup = rank_mod._init_group(mx0, {
        "transport": "auto", "rank": 0, "host": "127.0.0.1",
        "port": port, "device": "cpu",
    }, world=2)
    t1.join(timeout=5.0)
    assert "err" not in r1_out
    assert chosen_dev == ["CPU_DEV"]
    assert g0.transport_name == "rocev2"
    assert mx0.distributed.send == g0.send
    cleanup()
    r1_out["g"].close()
    assert mx0.distributed.send is None
    assert s0.closed and s1.closed


def test_closed_group_refuses_collectives():
    s0, s1 = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: s1)
    g0, g1 = out0["g"], out1["g"]
    g0.close()
    g1.close()
    with pytest.raises(roce_transport.RoceUnavailable):
        g0.send(b"abcd", 1)
    with pytest.raises(roce_transport.RoceUnavailable):
        g0.recv_like(bytearray(4), 1)
    with pytest.raises(roce_transport.RoceUnavailable):
        g0.all_gather(b"abcd")
    with pytest.raises(roce_transport.RoceUnavailable):
        g0.all_sum(_f32([1.0, 2.0]))


def _connect_chain(world, loaders=None, transports=None, max_bytes=512,
                   timeout_s=30.0, connect_wait_s=5.0, delays=None, bcasts=None):
    """Bootstrap a `world`-rank pipeline group on loopback; hosts[r] is the
    address rank r listens on for rank r+1 (the ring-hostfile shape).
    ``delays[r]`` holds rank r back that many seconds before it starts."""
    hosts = [["127.0.0.1:%d" % _free_port()] for _ in range(world)]
    outs = [{} for _ in range(world)]

    def run(r):
        if delays and delays[r]:
            time.sleep(delays[r])
        try:
            outs[r]["g"] = roce_distributed.connect_pipeline_group(
                rank=r, world=world, hosts=hosts,
                transport=(transports or ["auto"] * world)[r],
                max_bytes=max_bytes, timeout_s=timeout_s,
                connect_wait_s=connect_wait_s,
                shim_loader=(loaders or [None] * world)[r],
                bcast=(bcasts or [None] * world)[r])
        except BaseException as e:  # noqa: BLE001
            outs[r]["err"] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not any(t.is_alive() for t in threads), "bootstrap hung"
    return outs


def _run_all(fns):
    box = [None] * len(fns)

    def call(i):
        box[i] = fns[i]()

    threads = [threading.Thread(target=call, args=(i,)) for i in range(len(fns))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    return box


def test_pipeline_group_mixed_roce_tcp_hops_and_collectives(monkeypatch):
    """4 ranks: hop 0-1 has a shim on both ends (RoCE), hops 1-2 and 2-3 do
    not (TCP). Rank 1's loader hands out its shim once: the second probe
    (towards rank 2) finds none, exactly like a host whose single 100GbE
    link faces one neighbour."""
    s0, s1 = _paired_fakeshims()
    once = iter([s1])
    outs = _connect_chain(4, loaders=[lambda: s0, lambda: next(once, None),
                                       None, None], max_bytes=256)
    assert all("err" not in o for o in outs), [o.get("err") for o in outs]
    gs = [o["g"] for o in outs]
    assert [g.size() for g in gs] == [4] * 4
    assert [g.rank() for g in gs] == [0, 1, 2, 3]
    assert gs[0].hop_transports == {1: "rocev2"}
    assert gs[1].hop_transports == {0: "rocev2", 2: "tcp"}
    assert gs[2].hop_transports == {1: "tcp", 3: "tcp"}
    assert gs[3].hop_transports == {2: "tcp"}
    assert gs[1].transport_name == "rocev2+tcp"
    assert gs[3].transport_name == "tcp"

    # neighbour send/recv_like, > max_bytes so both chunk loops run
    msg = bytes(range(256)) * 5
    rx = _run_all([lambda: gs[2].recv_like(bytearray(len(msg)), 3),
                   lambda: gs[3].send(msg, 2)])
    assert bytes(rx[0]) == msg
    rx = _run_all([lambda: gs[1].recv_like(bytearray(len(msg)), 0),
                   lambda: gs[0].send(msg, 1)])
    assert bytes(rx[0]) == msg
    with pytest.raises(ValueError):
        gs[0].send(b"x", 2)
    with pytest.raises(ValueError):
        gs[3].recv_like(bytearray(1), 1)

    # The leaf sends its input directly; the broadcast fills its output.
    pieces = [bytes([65 + r]) * 4 for r in range(4)]
    leaf_hop, _ = gs[-1]._hop(2)
    original = leaf_hop.send
    sent = []

    def send(src, *args):
        sent.append(src.obj)
        return original(src, *args)

    with monkeypatch.context() as patch:
        patch.setattr(leaf_hop, "send", send)
        got = _run_all([lambda r=r: gs[r].all_gather(pieces[r])
                        for r in range(4)])
    assert [bytes(g) for g in got] == [b"AAAABBBBCCCCDDDD"] * 4
    assert len(sent) == 1 and sent[0] is pieces[-1]

    # all_sum of f32 buffers: identical total everywhere
    got = _run_all([lambda r=r: gs[r].all_sum(_f32([1.0 * (r + 1), 10.0]))
                    for r in range(4)])
    for g in got:
        arr = array.array("f")
        arr.frombytes(g)
        assert list(arr) == [10.0, 40.0]

    snap = gs[1].stats.snapshot()
    assert snap["transport"] == "rocev2+tcp"
    assert snap["sends"] >= 1 and snap["recvs"] >= 1 and snap["bytes_recv"] > 0
    for g in gs:
        g.close()
    assert s0.closed and s1.closed
    with pytest.raises(roce_transport.RoceUnavailable):
        gs[1].send(b"abcd", 0)


def test_pipeline_group_roce_strict_fails_when_any_hop_lacks_shim():
    s0, s1 = _paired_fakeshims()
    once = iter([s1])
    outs = _connect_chain(3, loaders=[lambda: s0, lambda: next(once, None), None],
                          transports=["roce", "roce", "roce"])
    assert isinstance(outs[2].get("err"), roce_transport.RoceUnavailable)
    assert isinstance(outs[1].get("err"), roce_transport.RoceUnavailable)
    assert s1.closed  # rank 1 tore down its good hop when its other hop failed
    outs[0]["g"].close()  # rank 0's hop came up; its peer's death surfaces on first use
    assert s0.closed


def test_pipeline_group_survives_upstream_rank_starting_late():
    """A leaf's hello starts as soon as its parent listens, but the parent
    answers only after its own upstream hop is done. With rank 0 arriving
    well past the 1 s data timeout the hello must still wait out the
    connect window: every rank up, or none - never a zombie hop."""
    outs = _connect_chain(3, transports=["tcp"] * 3, timeout_s=1.0,
                          connect_wait_s=10.0, delays=[2.5, 0, 0])
    assert all("err" not in o for o in outs), [o.get("err") for o in outs]
    gs = [o["g"] for o in outs]
    got = _run_all([lambda r=r: gs[r].all_gather(bytes([48 + r]) * 2)
                    for r in range(3)])
    assert [bytes(g) for g in got] == [b"001122"] * 3
    for g in gs:
        g.close()


def test_pipeline_group_leaves_bcast_and_wire_bf16_to_the_capability_barrier(monkeypatch):
    """A rank's hops only see its neighbours, so a hop-level flag is not a
    pipeline-wide fact: with OMARCHY_BCAST=0 on rank 2 of 4, rank 0's hop to
    rank 1 still negotiates broadcast, yet rank 1 and the ranks beyond would
    all_gather. _share_token ORs ``group.peer_bcast`` with the capability
    barrier, so the group must report None and let the barrier (the sum of
    every rank's local preference) be the single authority."""
    monkeypatch.setenv("OMARCHY_WIRE_BF16", "1")
    outs = _connect_chain(4, transports=["tcp"] * 4, bcasts=[True, True, False, True])
    gs = [o["g"] for o in outs]
    assert [g.hops_bcast for g in gs] == [{1: True}, {0: True, 2: False},
                                          {1: False, 3: False}, {2: False}]
    assert all(g.peer_bcast is None for g in gs)
    assert all(g.wire_bf16 is None for g in gs)
    assert not bool(getattr(gs[0], "peer_bcast", False))  # what _share_token ORs in
    # the barrier counts local preferences, one process per rank in production
    total = 0.0
    for r, pref in enumerate(["1", "1", "0", "1"]):
        monkeypatch.setenv("OMARCHY_BCAST", pref)
        total += 1.0 + rank_mod._capability_lift(None, gs[r])
    n_bcast, n_wire16 = rank_mod._capable_counts(total)
    assert (n_bcast, n_wire16) == (3, 4)  # bcast off pipeline-wide, bf16 wire on
    for g in gs:
        g.close()


def test_rank_init_group_world3_builds_pipeline_group_from_hosts():
    hosts = [["127.0.0.1:%d" % _free_port()] for _ in range(3)]
    ring_called = []
    fake_mx = types.SimpleNamespace(
        cpu="CPU", gpu="GPU", set_default_device=lambda _d: None,
        distributed=types.SimpleNamespace(
            init=lambda backend="ring": (ring_called.append(backend) or "RING_G")))
    outs = [{} for _ in range(3)]

    def run(r):
        try:
            outs[r]["g"], outs[r]["cleanup"] = rank_mod._init_group(
                fake_mx, {"transport": "tcp", "rank": r, "hosts": hosts},
                world=3)
        except BaseException as e:  # noqa: BLE001
            outs[r]["err"] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert all("err" not in o for o in outs), [o.get("err") for o in outs]
    assert ring_called == []
    assert outs[1]["g"].size() == 3 and outs[1]["g"].transport_name == "tcp"
    assert fake_mx.distributed.send in [o["g"].send for o in outs]
    for o in outs:
        o["cleanup"]()
    # no hostfile addresses: auto still falls back to the ring, roce/tcp refuse
    g, cleanup = rank_mod._init_group(fake_mx, {"transport": "auto"}, world=3)
    assert g == "RING_G" and ring_called == ["ring"]
    cleanup()
    with pytest.raises(ValueError):
        rank_mod._init_group(fake_mx, {"transport": "roce"}, world=3)


def test_tcp_fallback_negotiates_shared_chunk_size_without_deadlock():
    """Regression: asymmetric max_bytes across peers must agree on min() for
    TCP chunking so send/recv ACK boundaries never deadlock."""
    out0, out1 = _connect_pair(
        "auto", "auto", lambda: None, lambda: None,
        max_bytes=256, max_bytes1=512)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "tcp" and g1.transport_name == "tcp"
    assert g0._max_bytes == 256 and g1._max_bytes == 256

    payload = bytes((i * 7) & 0xFF for i in range(600))
    rx_box = []
    t = threading.Thread(
        target=lambda: rx_box.append(g0.recv_like(bytearray(len(payload)), 1)))
    t.start()
    g1.send(payload, 0)
    t.join(timeout=5.0)
    assert bytes(rx_box[0]) == payload
    g0.close()
    g1.close()


def test_roce_negotiates_shared_chunk_size_for_same_aligned_slot():
    """Regression: two RoCE peers with distinct max_bytes that align to the
    same 64-byte slot stride (e.g. 240 vs 256) must share min(max_bytes) so
    multi-chunk sends never misalign payload boundaries."""
    s0, s1 = _paired_fakeshims()
    out0, out1 = _connect_pair(
        "roce", "roce", lambda: s0, lambda: s1,
        max_bytes=240, max_bytes1=256)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "rocev2" and g1.transport_name == "rocev2"
    assert g0._max_bytes == 240 and g1._max_bytes == 240

    payload = bytes((i * 19 + 3) & 0xFF for i in range(600))
    rx_box = []
    t = threading.Thread(
        target=lambda: rx_box.append(g0.recv_like(bytearray(len(payload)), 1)))
    t.start()
    g1.send(payload, 0)
    t.join(timeout=5.0)
    assert bytes(rx_box[0]) == payload
    g0.close()
    g1.close()


class _TypedBytes(bytearray):
    """Python 3.9+ buffer-protocol test double carrying .dtype and .shape."""

    def __init__(self, data, dtype, shape=None):
        super().__init__(data)
        self.dtype = dtype
        self.shape = shape or (len(data),)


def _bf16_buf(vals):
    raw = array.array(
        "H", [roce_transport._f32_to_bf16_py(float(v)) for v in vals])
    return _TypedBytes(raw.tobytes(), "bfloat16", (len(vals),))


def _f16_buf(vals):
    import struct
    return _TypedBytes(
        struct.pack("<%de" % len(vals), *vals), "float16", (len(vals),))


@pytest.mark.parametrize("mode", ["roce", "tcp"])
def test_all_sum_bf16_and_f16_including_chunked_roce_and_tcp(mode):
    """TensorDistributedGroup.all_sum routes bfloat16 and float16 through
    fused ring_allreduce_{bf16,f16}, both small (1-RTT) and oversized
    (> 2 * max_bytes chunked), producing bit-identical sums across RoCE & TCP."""
    if mode == "roce":
        s0, s1 = _paired_fakeshims()
        out0, out1 = _connect_pair("roce", "roce", lambda: s0, lambda: s1,
                                   max_bytes=128)
    else:
        out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                                   max_bytes=128)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == ("rocev2" if mode == "roce" else "tcp")

    # Small (16 bytes <= max_bytes=128 -> 1-RTT direct) and large (640 bytes > 2*128 -> chunked)
    for count in (8, 320):
        v0 = [float((i % 7) - 3) * 0.5 for i in range(count)]
        v1 = [float((i % 5) - 2) * 0.25 for i in range(count)]

        for builder, py_add in (
            (_bf16_buf, roce_transport._add_bf16_bytes_py),
            (_f16_buf, roce_transport._add_f16_bytes_py),
        ):
            a0, a1 = builder(v0), builder(v1)
            want = py_add(bytes(a0), bytes(a1))
            r0, r1 = [], []
            t0 = threading.Thread(target=lambda: r0.append(g0.all_sum(a0)))
            t1 = threading.Thread(target=lambda: r1.append(g1.all_sum(a1)))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            assert bytes(r0[0]) == want
            assert bytes(r1[0]) == want

    assert g0.stats.all_sums == 4
    assert g1.stats.all_sums == 4
    g0.close()
    g1.close()


def test_install_mx_distributed_restore_deletes_added_attrs():
    """_DistributedPatch.restore() removes any collective attribute that did
    not exist on mx.distributed before install()."""
    fake_dist = types.SimpleNamespace(send="ORIG_SEND")
    fake_mx = types.SimpleNamespace(distributed=fake_dist)
    s0, s1 = _paired_fakeshims()
    out0, out1 = _connect_pair("auto", "auto", lambda: s0, lambda: s1)
    g0, g1 = out0["g"], out1["g"]

    patch = roce_distributed.install_mx_distributed(g0, mx_mod=fake_mx)
    assert fake_dist.send == g0.send and hasattr(fake_dist, "all_sum")
    patch.restore()
    assert fake_dist.send == "ORIG_SEND"
    assert not hasattr(fake_dist, "recv_like")
    assert not hasattr(fake_dist, "all_gather")
    assert not hasattr(fake_dist, "all_sum")
    g0.close()
    g1.close()


def test_share_token_supports_explicit_tensor_parallel_rank_and_size(monkeypatch):
    """_share_token(..., rank=r, size=2) works on tensor-parallel models that
    have no pipeline_rank/pipeline_size attributes."""
    import sys

    class _FakeArray:
        def __init__(self, vals):
            self.vals = list(vals)
            self.shape = (len(self.vals),)

        def reshape(self, _s):
            return self

        def astype(self, _dt):
            return self

        def __getitem__(self, sl):
            return _FakeArray(self.vals[sl])

    gathered = []
    evaled = []
    dep_args = []
    fake_mx = types.SimpleNamespace(
        float32="f32",
        int32="i32",
        zeros=lambda shape, _dt=None: _FakeArray([0.0] * shape[-1]),
        depends=lambda a, b: (dep_args.append(b) or a),
        eval=lambda x: evaled.append(x),
        distributed=types.SimpleNamespace(
            all_gather=lambda x: (gathered.append(x.vals) or _FakeArray([42.0, 0.0]))
        ),
    )
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    class _TPModel(dict):
        def __init__(self):
            super().__init__(lm_head="HEAD")
            self.model = types.SimpleNamespace()  # no pipeline_rank/pipeline_size!
            self.lm_head = lambda h: h

    m0 = _TPModel()
    rank_mod._share_token(m0, eager=True, rank=0, size=2)
    assert callable(m0.omarchy_share) and not getattr(m0, "omarchy_follow", False)
    out0 = m0.omarchy_share(_FakeArray([42]))
    assert out0.vals == [42] and gathered == [[42]]

    m1 = _TPModel()
    rank_mod._share_token(m1, eager=True, rank=1, size=2)
    assert m1.omarchy_follow is True and callable(m1.omarchy_follow_sampler)
    h_in = _FakeArray([1.0, 2.0])
    dummy = m1.lm_head(h_in)
    assert dummy.shape == (1,) and dep_args[-1] is h_in
    tok1 = m1.omarchy_follow_sampler(dummy)
    assert tok1.vals == [42.0] and evaled == [dummy]


def test_parallel_mode_validation(monkeypatch):
    monkeypatch.delenv("OMARCHY_RANK_PARALLEL", raising=False)
    assert rank_mod._parallel_mode(None) == "pipeline"
    assert rank_mod._parallel_mode({"parallel": "tensor"}) == "tensor"
    assert rank_mod._parallel_mode({"parallel": "pipeline"}) == "pipeline"
    with pytest.raises(ValueError):
        rank_mod._parallel_mode({"parallel": "invalid"})


@pytest.mark.parametrize("mode", ["auto", "tcp"])
def test_connect_rejects_parallel_mode_mismatch_fast(mode):
    """Bootstrap handshake fails fast on pipeline vs tensor mismatch instead
    of hanging until collective timeout."""
    port = _free_port()
    out0, out1 = {}, {}
    s0, s1 = _paired_fakeshims()

    def run0():
        try:
            out0["g"] = roce_distributed.connect_distributed_group(
                rank=0, host="127.0.0.1", port=port, transport=mode,
                parallel="tensor", connect_wait_s=5.0,
                shim_loader=(lambda: s0) if mode == "auto" else None)
        except BaseException as e:
            out0["err"] = e

    def run1():
        try:
            out1["g"] = roce_distributed.connect_distributed_group(
                rank=1, host="127.0.0.1", port=port, transport=mode,
                parallel="pipeline", connect_wait_s=5.0,
                shim_loader=(lambda: s1) if mode == "auto" else None)
        except BaseException as e:
            out1["err"] = e

    t0 = threading.Thread(target=run0)
    t1 = threading.Thread(target=run1)
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert isinstance(out0.get("err"), ValueError)
    assert isinstance(out1.get("err"), ValueError)
    assert "parallel mode mismatch" in str(out0["err"])
    assert "parallel mode mismatch" in str(out1["err"])
    if mode == "auto":
        assert s0.closed and s1.closed


def test_native_backend_routing_stats_seq_sync_and_kill_switch(monkeypatch):
    """TensorDistributedGroup delegates MLX GPU all_sum to _roce_mlx when
    available, merges native stats, syncs seq around Python collectives, and
    honors OMARCHY_ROCE_NATIVE=0."""
    synced = []

    class _FakeNative:
        def __init__(self, start_seq=0):
            self.seq = start_seq
            self.closed = False
            self.calls = 0

        def all_sum(self, x):
            self.calls += 1
            self.seq += 1
            return x

        def get_seq(self):
            return self.seq

        def set_seq(self, s):
            self.seq = s

        def stats(self):
            return {"all_sums": self.calls, "bytes_sent": self.calls * 16,
                    "bytes_recv": self.calls * 16, "comm_us": 25.0 * self.calls}

        def check_error(self):
            pass

        def close(self):
            self.closed = True

    fake_native_box = []

    fake_ext = types.SimpleNamespace(
        BACKEND="mock-gpu",
        make_tcp_backend=lambda _fd, _sp, _r, _mb, _dt: (
            fake_native_box.append(_FakeNative()) or fake_native_box[-1]),
    )
    fake_mx = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", float32="f32", cpu="CPU",
        synchronize=lambda: synced.append(True),
    )

    class _FakeMxArray:
        dtype = "bf16"
        nbytes = 16
        shape = (8,)

    monkeypatch.setattr(roce_distributed, "_load_native_mlx_ext", lambda: fake_ext)
    monkeypatch.setattr(roce_distributed, "_is_mx_array", lambda x: isinstance(x, _FakeMxArray))
    monkeypatch.setattr(roce_distributed, "_mx_module", lambda: fake_mx)

    out0, out1 = _connect_pair("tcp", "tcp", max_bytes=256)
    g0, g1 = out0["g"], out1["g"]
    assert g0.native_backend == "mock-gpu" and g1.native_backend == "mock-gpu"

    arr = _FakeMxArray()
    assert g0.all_sum(arr) is arr
    assert g0.all_sum(arr) is arr
    snap = g0.stats.snapshot()
    assert snap["all_sums"] == 2 and snap["bytes_sent"] == 32 and snap["comm_us"] == 50.0

    # Synchronous Python collective triggers mx.synchronize() before wire I/O
    ag0, ag1 = [], []
    t0 = threading.Thread(target=lambda: ag0.append(g0.all_gather(b"AA")))
    t1 = threading.Thread(target=lambda: ag1.append(g1.all_gather(b"BB")))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert synced == [True]
    assert bytes(ag0[0]) == b"AABB"

    g0.close()
    g1.close()
    assert all(n.closed for n in fake_native_box)

    # OMARCHY_ROCE_NATIVE=0 disables native ext cleanly
    monkeypatch.undo()
    monkeypatch.setenv("OMARCHY_ROCE_NATIVE", "0")
    assert roce_distributed._load_native_mlx_ext() is None


def test_native_sync_method_preferred_over_default_stream_sync(monkeypatch):
    """When _roce_mlx exposes native.sync(), _sync_native_before_py_locked
    calls it so thread-local streams (e.g. mlx_lm generation_stream) are
    synchronized before Python collectives touch the shared RoCE/TCP wire."""
    events = []

    class _FakeNativeWithSync:
        def __init__(self):
            self.seq = 5

        def all_sum(self, x):
            self.seq += 1
            return x

        def sync(self):
            events.append("native.sync")

        def get_seq(self):
            return self.seq

        def set_seq(self, s):
            self.seq = s

        def stats(self):
            return {"all_sums": 1, "bytes_sent": 16,
                    "bytes_recv": 16, "comm_us": 10.0}

        def check_error(self):
            events.append("check_error")

        def close(self):
            pass

    class _FakeMxArray:
        dtype = "bf16"
        nbytes = 16
        shape = (8,)

    fake_ext = types.SimpleNamespace(
        BACKEND="mock-sync",
        make_tcp_backend=lambda _fd, _sp, _r, _mb, _dt: _FakeNativeWithSync(),
    )
    fake_mx = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", float32="f32", cpu="CPU",
        synchronize=lambda: events.append("mx.synchronize"),
    )
    monkeypatch.setattr(roce_distributed, "_load_native_mlx_ext", lambda: fake_ext)
    monkeypatch.setattr(roce_distributed, "_is_mx_array", lambda x: isinstance(x, _FakeMxArray))
    monkeypatch.setattr(roce_distributed, "_mx_module", lambda: fake_mx)

    out0, out1 = _connect_pair("tcp", "tcp", max_bytes=256)
    g0, g1 = out0["g"], out1["g"]
    g0.all_sum(_FakeMxArray())
    t0 = threading.Thread(target=lambda: g0.all_gather(b"AA"))
    t1 = threading.Thread(target=lambda: g1.all_gather(b"BB"))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert events == ["native.sync"]
    g0.close()
    g1.close()


def test_configure_tp_gpu_env_defaults_on_linux_and_respects_overrides(monkeypatch):
    monkeypatch.setattr(rank_mod.sys, "platform", "linux")
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("OMARCHY_ROCE_NATIVE", raising=False)

    rank_mod._configure_tp_gpu_env({"parallel": "pipeline", "transport": "auto"})
    assert "MLX_MAX_OPS_PER_BUFFER" not in rank_mod.os.environ

    rank_mod._configure_tp_gpu_env({"parallel": "tensor", "transport": "mlx-ring"})
    assert "MLX_MAX_OPS_PER_BUFFER" not in rank_mod.os.environ

    rank_mod._configure_tp_gpu_env({"parallel": "tensor", "transport": "auto"})
    assert rank_mod.os.environ["MLX_MAX_OPS_PER_BUFFER"] == "1000"
    assert rank_mod.os.environ["MLX_MAX_MB_PER_BUFFER"] == "512"

    # Explicit env override is preserved
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "42")
    rank_mod._configure_tp_gpu_env({"parallel": "tensor", "transport": "roce"})
    assert rank_mod.os.environ["MLX_MAX_OPS_PER_BUFFER"] == "42"


def test_share_token_preserves_sharded_vlm_lm_head(monkeypatch):
    """VLM-wrapped models (e.g. qwen3_5) with language_model.sharding_group
    run gather_last_axis on lm_head across every rank, so follower ranks must
    keep lm_head intact while still syncing rank-0's sampled token."""
    evaled = []

    class _FakeArr:
        def __init__(self, vals, shape=(1,)):
            self.vals = list(vals)
            self.shape = shape

        def reshape(self, shape):
            return _FakeArr(self.vals, shape)

        def astype(self, _dt):
            return self

        def __getitem__(self, sl):
            return _FakeArr(self.vals[sl])

    fake_mx = types.SimpleNamespace(
        float32="f32", int32="i32",
        zeros=lambda shape, _dt: _FakeArr([0.0], shape),
        eval=lambda x: evaled.append(x),
        depends=lambda a, _b: a,
        distributed=types.SimpleNamespace(
            all_gather=lambda x: _FakeArr([77.0, 0.0], (2,)),
        ),
    )
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    orig_head = object()

    class _FakeLM(dict):
        def __init__(self):
            super().__init__(lm_head=orig_head)
            self.lm_head = orig_head
            self.sharding_group = object()
            self.model = types.SimpleNamespace(pipeline_rank=1, pipeline_size=2)

    m1 = types.SimpleNamespace(language_model=_FakeLM())
    rank_mod._share_token(m1, eager=True, rank=1, size=2)
    assert m1.omarchy_follow is True
    assert m1.language_model.lm_head is orig_head
    lp = _FakeArr([1.0], (1, 10))
    tok = m1.omarchy_follow_sampler(lp)
    assert evaled == [lp] and tok.vals == [77.0]


def test_enable_pipeline_layers_supports_hc_qwen4_model(monkeypatch):
    """enable_pipeline_layers wraps hyper-connection multi-stream models
    (layers + embed_tokens + hyper_connection_mixer + hc) with PipelineMixin
    and routes asymmetric first/last stages across recv_like/send/all_gather."""
    calls = []

    class _FakeArr:
        def __init__(self, shape, dtype="bf16", tag=""):
            self.shape = shape
            self.dtype = dtype
            self.tag = tag

        def __getitem__(self, sl):
            return _FakeArr(self.shape, self.dtype, self.tag + "[sl]")

    class _FakePipelineMixin:
        def pipeline(self, g):
            self.pipeline_rank = g.rank()
            self.pipeline_size = g.size()
            self.start_idx = 0
            self.end_idx = len(self.layers)

        @property
        def pipeline_layers(self):
            return [l for l in self.layers if l is not None]

    fake_mx = types.SimpleNamespace(
        zeros=lambda shape, dtype=None: _FakeArr(shape, dtype, "zeros"),
        tile=lambda x, reps: _FakeArr((x.shape[0], x.shape[1], x.shape[2] * reps[2]), x.dtype, "tiled"),
        depends=lambda a, _b: a,
        distributed=types.SimpleNamespace(
            recv_like=lambda tpl, src: (calls.append(("recv_like", src, tpl.shape)) or _FakeArr(tpl.shape, tpl.dtype, "recvd")),
            send=lambda h, dst: (calls.append(("send", dst, h.shape)) or h),
            all_gather=lambda h: (calls.append(("all_gather", h.shape)) or h),
        ),
    )
    fake_base = types.SimpleNamespace(
        create_attention_mask=lambda h, cache=None: "fa_mask",
        create_ssm_mask=lambda h, cache=None: "ssm_mask",
    )
    fake_pipe = types.SimpleNamespace(PipelineMixin=_FakePipelineMixin)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", fake_base)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.pipeline", fake_pipe)

    class _Layer:
        def __init__(self, idx, ltype):
            self.idx = idx
            self.layer_type = ltype

        def __call__(self, h, mask=None, conv_mask=None, cache=None, ids=None):
            calls.append(("layer", self.idx, mask, conv_mask))
            return h

    class _HCInner:
        def __init__(self):
            self.hc = 4
            self.embed_tokens = types.SimpleNamespace(
                weight=_FakeArr((100, 16), "bf16"),
                __call__=lambda ids: _FakeArr((ids.shape[0], ids.shape[1], 16), "bf16", "emb"),
            )
            self.layers = [_Layer(0, "linear_attention"), _Layer(1, "full_attention")]
            self.hyper_connection_mixer = lambda h: _FakeArr((h.shape[0], h.shape[1], 16), h.dtype, "mixed")

    class _HCOuter:
        def __init__(self):
            self.args = types.SimpleNamespace(text=types.SimpleNamespace(hidden_size=16))
            self.model = _HCInner()

    # Last stage (rank 0, layers [1] only, embed_tokens pruned to None!)
    m0 = roce_distributed.enable_pipeline_layers(_HCOuter())
    m0.model.pipeline_rank = 0
    m0.model.pipeline_size = 2
    m0.model.layers = [None, m0.model.layers[1]]
    m0.model.embed_tokens = None
    assert len(m0.layers) == 1
    out0 = m0.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert out0.tag == "mixed"
    assert ("recv_like", 1, (1, 3, 64)) in calls
    assert ("layer", 1, "fa_mask", None) in calls
    assert ("all_gather", (1, 3, 64)) in calls





def test_tcp_pipelined_negotiated_and_collectives_stay_exact():
    """Two pipelined-capable peers negotiate the no-app-ACK channel: one RTT
    less per send/recv pair, collectives bit-exact (incl. chunking)."""
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                               max_bytes=256)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0.transport_name == "tcp" and g1.transport_name == "tcp"
    assert g0._channel.ack is False and g1._channel.ack is False

    # 1. chunked send/recv (600B > 256B shared max) streams without acks
    payload = bytes((i * 13) & 0xFF for i in range(600))
    rx_box = []
    t = threading.Thread(
        target=lambda: rx_box.append(g0.recv_like(bytearray(len(payload)), 1)))
    t.start()
    g1.send(payload, 0)
    t.join(timeout=5.0)
    assert bytes(rx_box[0]) == payload

    # 2. the same-size second recv reuses the pooled staging buffer and
    # still returns its own copy
    rx2 = []
    t = threading.Thread(
        target=lambda: rx2.append(g0.recv_like(bytearray(len(payload)), 1)))
    t.start()
    g1.send(payload[::-1], 0)
    t.join(timeout=5.0)
    assert bytes(rx2[0]) == payload[::-1]
    assert rx2[0] is not rx_box[0]
    assert len(g0._rx_pool) >= 1

    # 3. all_gather exchange (ack-free already) keeps rank ordering
    a0, a1 = b"RANK0-TOKEN", b"RANK1-TOKEN"
    ag0, ag1 = [], []
    t0 = threading.Thread(target=lambda: ag0.append(g0.all_gather(a0)))
    t1 = threading.Thread(target=lambda: ag1.append(g1.all_gather(a1)))
    t0.start(); t1.start()
    t0.join(timeout=5.0); t1.join(timeout=5.0)
    assert bytes(ag0[0]) == a0 + a1 and bytes(ag1[0]) == a0 + a1

    # 4. all_sum ring-allreduce over the pipelined channel
    f0, f1 = _f32([1.0, 2.0, 3.0, 4.0]), _f32([10.0, 20.0, 30.0, 40.0])
    sr0, sr1 = [], []
    t0 = threading.Thread(target=lambda: sr0.append(g0.all_sum(f0)))
    t1 = threading.Thread(target=lambda: sr1.append(g1.all_sum(f1)))
    t0.start(); t1.start()
    t0.join(timeout=5.0); t1.join(timeout=5.0)
    got = array.array("f")
    got.frombytes(sr0[0])
    assert list(got) == [11.0, 22.0, 33.0, 44.0]
    assert bytes(sr0[0]) == bytes(sr1[0])

    g0.close(); g1.close()


def test_tcp_pipelined_requires_both_peers():
    """A peer not advertising pipelined (older build, or opted out) keeps
    the ACK'd wire protocol on BOTH sides - a mixed pair would corrupt."""
    for p0, p1 in ((False, True), (True, False), (False, False)):
        out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                                   pipelined0=p0, pipelined1=p1)
        assert "err" not in out0 and "err" not in out1
        g0, g1 = out0["g"], out1["g"]
        assert g0._channel.ack is True and g1._channel.ack is True
        msg = b"legacy-ack-mode"
        rx = []
        t = threading.Thread(
            target=lambda: rx.append(g0.recv_like(bytearray(len(msg)), 1)))
        t.start()
        g1.send(msg, 0)
        t.join(timeout=5.0)
        assert bytes(rx[0]) == msg
        g0.close(); g1.close()


def test_tcp_pipelined_env_opt_out(monkeypatch):
    monkeypatch.setenv("OMARCHY_TCP_PIPELINED", "0")
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    assert g0._channel.ack is True and g1._channel.ack is True
    g0.close(); g1.close()


def test_tcp_channel_unit_ack_flag():
    """Channel-level: ack=False skips the app-ACK on both halves."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c.connect(srv.getsockname())
    s, _ = srv.accept()
    srv.close()
    from omarchy_cluster import roce_bench
    ca = roce_bench.TcpTensorChannel(s, ack=False)
    cb = roce_bench.TcpTensorChannel(c, ack=False)
    data = bytes(range(256)) * 4
    buf = bytearray(len(data))
    t = threading.Thread(target=lambda: ca.send_tensor(data, wait_ack=True))
    t.start()
    cb.recv_tensor_into(buf, send_ack=True)
    t.join(timeout=5.0)
    assert bytes(buf) == data
    # nothing extra arrived on either side: poll must show no stray bytes
    for end in (s, c):
        end.setblocking(False)
        with pytest.raises((BlockingIOError, InterruptedError)):
            end.recv(8)
    s.close(); c.close()


def test_wire_bf16_negotiation_requires_both_peers():
    """bf16 wire format engages only when BOTH ranks advertise it."""
    for w0, w1, want in ((True, True, True), (True, False, False),
                         (False, True, False), (False, False, False)):
        out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                                   wire_bf160=w0, wire_bf161=w1)
        assert "err" not in out0 and "err" not in out1
        g0, g1 = out0["g"], out1["g"]
        assert g0.wire_bf16 is want and g1.wire_bf16 is want
        # non-MLX payloads are never wire-cast: exact round trip either way
        msg = bytes((i * 31) & 0xFF for i in range(512))
        rx = []
        t = threading.Thread(
            target=lambda: rx.append(g0.recv_like(bytearray(len(msg)), 1)))
        t.start()
        g1.send(msg, 0)
        t.join(timeout=5.0)
        assert bytes(rx[0]) == msg
        g0.close(); g1.close()


def test_wire_bf16_env_opt_in(monkeypatch):
    monkeypatch.setenv("OMARCHY_WIRE_BF16", "1")
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None)
    assert "err" not in out0 and "err" not in out1
    assert out0["g"].wire_bf16 is True and out1["g"].wire_bf16 is True
    out0["g"].close(); out1["g"].close()
    monkeypatch.setenv("OMARCHY_WIRE_BF16", "0")
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None)
    assert out0["g"].wire_bf16 is False and out1["g"].wire_bf16 is False
    out0["g"].close(); out1["g"].close()


def test_tcp_full_payload_exchange_above_max_bytes_no_chunk_barriers():
    """TCP exchanges the whole payload in one full-duplex op: payloads past
    max_bytes (a RoCE MR limit) and past the 64KiB threaded-exchange split
    must still land bit-exact."""
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                               max_bytes=256)
    assert "err" not in out0 and "err" not in out1
    g0, g1 = out0["g"], out1["g"]
    big0 = bytes((i * 17) & 0xFF for i in range(150_000))
    big1 = bytes((i * 29) & 0xFF for i in range(150_000))
    ag0, ag1 = [], []
    t0 = threading.Thread(target=lambda: ag0.append(g0.all_gather(big0)))
    t1 = threading.Thread(target=lambda: ag1.append(g1.all_gather(big1)))
    t0.start(); t1.start()
    t0.join(timeout=15.0); t1.join(timeout=15.0)
    assert bytes(ag0[0]) == big0 + big1
    assert bytes(ag1[0]) == big0 + big1
    g0.close(); g1.close()


def test_enable_pipeline_layers_standard_skips_discarded_embed(monkeypatch):
    """Standard models on non-last ranks must NOT run embed_tokens: recv_like
    replaces the template wholesale, so the lookup is pure waste."""
    calls = []

    class _FakeArr:
        def __init__(self, shape, dtype="bf16", tag=""):
            self.shape = shape
            self.dtype = dtype
            self.tag = tag

        def __getitem__(self, sl):
            return _FakeArr(self.shape, self.dtype, self.tag + "[sl]")

    class _FakePipelineMixin:
        def pipeline(self, g):
            self.pipeline_rank = g.rank()
            self.pipeline_size = g.size()
            self.start_idx = 0
            self.end_idx = len(self.layers)

        @property
        def pipeline_layers(self):
            return [l for l in self.layers if l is not None]

    fake_mx = types.SimpleNamespace(
        zeros=lambda shape, dtype=None: _FakeArr(shape, dtype, "zeros"),
        depends=lambda a, _b: a,
        distributed=types.SimpleNamespace(
            recv_like=lambda tpl, src: (calls.append(("recv_like", src, tpl.shape, tpl.dtype)) or _FakeArr(tpl.shape, tpl.dtype, "recvd")),
            send=lambda h, dst: (calls.append(("send", dst, h.shape)) or h),
            all_gather=lambda h: (calls.append(("all_gather", h.shape)) or h),
        ),
    )
    fake_base = types.SimpleNamespace(
        create_attention_mask=lambda h, cache=None: "mask")
    fake_pipe = types.SimpleNamespace(PipelineMixin=_FakePipelineMixin)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", fake_base)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.pipeline", fake_pipe)

    embed_calls = []

    def _emb(ids):
        embed_calls.append(ids)
        return _FakeArr((ids.shape[0], ids.shape[1], 16), "bf16", "emb")
    _emb.weight = _FakeArr((100, 16), "bf16")

    class _Inner:
        def __init__(self):
            self.embed_tokens = _emb
            self.layers = [lambda h, mask=None, cache=None: h]
            self.norm = lambda h: h

    class _Outer:
        def __init__(self):
            self.args = types.SimpleNamespace(hidden_size=16)
            self.model = _Inner()

    m = roce_distributed.enable_pipeline_layers(_Outer())
    assert m.model._pipeline_hidden_size == 16
    assert m.model._pipeline_act_dtype == "bf16"

    # non-last rank: discardable template, no embed lookup
    m.model.pipeline_rank = 0
    m.model.pipeline_size = 3
    out = m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert embed_calls == []
    assert ("recv_like", 1, (1, 3, 16), "bf16") in calls
    assert not any(c[0] == "send" for c in calls)  # rank 0 is the sink

    # middle rank: still no embed lookup, recv from next + send to previous
    embed_calls.clear(); calls.clear()
    m.model.pipeline_rank = 1
    out = m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert embed_calls == []
    assert ("recv_like", 2, (1, 3, 16), "bf16") in calls
    assert ("send", 0, (1, 3, 16)) in calls

    # last rank: real embedding lookup
    embed_calls.clear(); calls.clear()
    m.model.pipeline_rank = 2
    out = m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert len(embed_calls) == 1
    assert not any(c[0] == "recv_like" for c in calls)


class _RecTcpChannel:
    """Recording TCP-shaped channel: exposes .ack so TensorDistributedGroup
    picks the negotiated (unchunked) or compat (chunk + per-chunk ACK)
    wire without real sockets."""

    def __init__(self, ack):
        self.ack = ack
        self.sent, self.recvd, self.exch = [], [], []

    def send_tensor(self, data, wait_ack=True):
        self.sent.append(len(data))

    def recv_tensor_into(self, dst, send_ack=True):
        self.recvd.append(len(dst))

    def exchange_tensor_into(self, src, dst):
        self.exch.append((len(src), len(dst)))


def _rec_group(ch, max_bytes=8):
    return roce_distributed.TensorDistributedGroup(
        ch, rank=0, transport_name="tcp", max_bytes=max_bytes,
        native=False)


def test_tcp_unnegotiated_ack_mode_keeps_per_chunk_wire():
    """Without negotiated pipelined mode (an older peer, or
    OMARCHY_TCP_PIPELINED=0) tensors above max_bytes must stay on the
    chunk + per-chunk-ACK wire: the peer still waits/sends one app-ACK per
    max_bytes slice, so a whole-tensor send would leave stale ACKs and a
    whole-tensor recv would deadlock against its per-chunk send."""
    ch = _RecTcpChannel(ack=True)
    g = _rec_group(ch)
    assert g._tcp_unchunked is False
    g.send(bytearray(20), 1)
    assert ch.sent == [8, 8, 4]
    g.recv_like(bytearray(20), 1)
    assert ch.recvd == [8, 8, 4]
    g.all_gather(bytearray(20))
    assert ch.exch == [(8, 8), (8, 8), (4, 4)]
    g.close()


def test_tcp_pipelined_wire_is_single_shot_above_max_bytes():
    """Once pipelined is negotiated, one contiguous op replaces the
    per-chunk barriers for send, recv and exchange."""
    ch = _RecTcpChannel(ack=False)
    g = _rec_group(ch)
    assert g._tcp_unchunked is True
    g.send(bytearray(20), 1)
    assert ch.sent == [20]
    g.recv_like(bytearray(20), 1)
    assert ch.recvd == [20]
    g.all_gather(bytearray(20))
    assert ch.exch == [(20, 20)]
    g.close()


def test_bcast_negotiation_requires_both_peers():
    """peer_bcast engages only when BOTH ranks advertise it: an older or
    opted-out peer keeps every collective an exchange, which a one-way
    send/recv_like pair would corrupt."""
    for b0, b1, want in ((True, True, True), (True, False, False),
                         (False, True, False), (False, False, False)):
        out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None,
                                   bcast0=b0, bcast1=b1)
        assert "err" not in out0 and "err" not in out1
        assert out0["g"].peer_bcast is want and out1["g"].peer_bcast is want
        out0["g"].close(); out1["g"].close()


def test_bcast_env_opt_out(monkeypatch):
    monkeypatch.setenv("OMARCHY_TCP_BCAST", "0")
    out0, out1 = _connect_pair("tcp", "tcp", lambda: None, lambda: None)
    assert out0["g"].peer_bcast is False and out1["g"].peer_bcast is False
    out0["g"].close(); out1["g"].close()


def test_install_mx_distributed_marks_negotiated_bcast(monkeypatch):
    """Pipeline model code reads mx.distributed._omarchy_bcast to learn the
    negotiated broadcast mode."""
    dist = types.SimpleNamespace()
    fake_mx = types.SimpleNamespace(distributed=dist)
    g = _rec_group(_RecTcpChannel(ack=False))
    g.peer_bcast = True
    patch = roce_distributed.install_mx_distributed(g, mx_mod=fake_mx)
    assert dist._omarchy_bcast is True
    patch.restore()
    assert not hasattr(dist, "_omarchy_bcast")


def _chunk_lens(n, idx):
    prev = 0
    out = []
    for i in list(idx) + [n]:
        out.append(i - prev)
        prev = i
    return out


def test_pipeline_inner_broadcast_branch_uses_send_recv(monkeypatch):
    """On a negotiated-bcast 2-rank group the pipeline-boundary hidden
    state is a one-way broadcast, not an exchange: rank 0 sends and rank 1
    recv_likes it, and neither calls all_gather."""
    calls = []

    class _FakeArr:
        def __init__(self, shape, dtype="bf16", tag=""):
            self.shape = shape
            self.dtype = dtype
            self.tag = tag

        def __getitem__(self, sl):
            return _FakeArr(self.shape, self.dtype, self.tag + "[sl]")

        def reshape(self, shape):
            dims = (shape,) if isinstance(shape, int) else tuple(shape)
            n = 1
            for d in dims:
                n *= (int(math.prod(self.shape)) if d == -1 else d)
            return _FakeArr((n,), self.dtype, self.tag)

    class _FakePipelineMixin:
        def pipeline(self, g):
            self.pipeline_size = 2

    fake_mx = types.SimpleNamespace(
        zeros=lambda shape, dtype=None: _FakeArr(shape, dtype, "zeros"),
        depends=lambda a, _b: a,
        split=lambda flat, idx: [_FakeArr((l,), flat.dtype)
                                 for l in _chunk_lens(flat.shape[0], idx)],
        concatenate=lambda parts: _FakeArr(
            (sum(p.shape[0] for p in parts),), parts[0].dtype),
        distributed=types.SimpleNamespace(
            _omarchy_bcast=True,
            recv_like=lambda tpl, src: (calls.append(("recv_like", src, tpl.shape)) or _FakeArr(tpl.shape, tpl.dtype, "recvd")),
            send=lambda h, dst: (calls.append(("send", dst, h.shape)) or h),
            all_gather=lambda h: (calls.append(("all_gather", h.shape)) or h),
        ),
    )
    fake_base = types.SimpleNamespace(
        create_attention_mask=lambda h, cache=None: "mask")
    fake_pipe = types.SimpleNamespace(PipelineMixin=_FakePipelineMixin)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", fake_base)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.pipeline", fake_pipe)
    monkeypatch.setattr(roce_distributed, "_PIPELINED_INNER_CACHE", {})

    def _emb(ids):
        return _FakeArr((ids.shape[0], ids.shape[1], 16), "bf16", "emb")
    _emb.weight = _FakeArr((100, 16), "bf16")

    class _Inner:
        def __init__(self):
            self.embed_tokens = _emb
            self.layers = [lambda h, mask=None, cache=None: h]
            self.norm = lambda h: h

        @property
        def pipeline_layers(self):
            return [l for l in self.layers if l is not None]

    class _Outer:
        def __init__(self):
            self.args = types.SimpleNamespace(hidden_size=16)
            self.model = _Inner()

    m = roce_distributed.enable_pipeline_layers(_Outer())
    # rank 0 (the sink): recv h, then broadcasts its h back - send, no gather
    m.model.pipeline_rank = 0
    m.model.pipeline_size = 2
    m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert ("recv_like", 1, (1, 3, 16)) in calls
    assert ("send", 1, (48,)) in calls  # flattened whole-h part, one op
    assert not any(c[0] == "all_gather" for c in calls)
    calls.clear()
    # rank 1: embed, send h, then recv_likes the broadcast - no gather either
    m.model.pipeline_rank = 1
    m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert ("send", 0, (1, 3, 16)) in calls
    assert ("recv_like", 0, (48,)) in calls
    assert not any(c[0] == "all_gather" for c in calls)


def test_enable_pipeline_layers_finds_mask_helpers_in_cache_module(monkeypatch):
    """mlx_lm 0.32.3.dev moved create_attention_mask / create_ssm_mask from
    models.base to models.cache (the M5's overlay venv, 2026-12-07: rank 0
    died with ImportError at boot). Either home must work."""
    class _FakeArr:
        def __init__(self, shape, dtype="bf16"):
            self.shape, self.dtype = shape, dtype

        def __getitem__(self, sl):
            return self

    class _FakePipelineMixin:
        def pipeline(self, g):
            self.pipeline_size = 1

    used = []
    fake_mx = types.SimpleNamespace(zeros=lambda shape, dtype=None: _FakeArr(shape, dtype),
                                    distributed=types.SimpleNamespace())
    fake_cache = types.SimpleNamespace(
        create_attention_mask=lambda h, cache=None: used.append("cache-mask") or "mask")
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", types.SimpleNamespace(BaseModelArgs=object))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_cache)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.pipeline",
                        types.SimpleNamespace(PipelineMixin=_FakePipelineMixin))
    monkeypatch.setattr(roce_distributed, "_PIPELINED_INNER_CACHE", {})

    def _emb(ids):
        return _FakeArr((ids.shape[0], ids.shape[1], 16))
    _emb.weight = _FakeArr((100, 16))

    class _Inner:
        def __init__(self):
            self.embed_tokens = _emb
            self.layers = [lambda h, mask=None, cache=None: h]
            self.norm = lambda h: h

        @property
        def pipeline_layers(self):
            return [l for l in self.layers if l is not None]

    class _Outer:
        def __init__(self):
            self.args = types.SimpleNamespace(hidden_size=16)
            self.model = _Inner()

    m = roce_distributed.enable_pipeline_layers(_Outer())
    m.model(_FakeArr((1, 3), "i32"), cache=[None])
    assert used == ["cache-mask"]


def test_pipeline_inner_broadcast_relay_nrank(monkeypatch):
    """size-4 ring: the boundary broadcast relays 0 -> 1 -> 2 -> 3 in
    size-1 chunks - each middle hop recv_likes then forwards - and no rank
    calls all_gather."""
    calls = []

    class _FakeArr:
        def __init__(self, shape, dtype="bf16"):
            self.shape = shape
            self.dtype = dtype

        def reshape(self, shape):
            dims = (shape,) if isinstance(shape, int) else tuple(shape)
            dims = tuple(int(math.prod(self.shape)) if d == -1 else d
                         for d in dims)
            return _FakeArr(dims, self.dtype)

    def _flat_chunks(flat, idx):
        return [_FakeArr((l,), flat.dtype)
                for l in _chunk_lens(flat.shape[0], idx)]

    fake_mx = types.SimpleNamespace(
        zeros=lambda shape, dtype=None: _FakeArr(shape, dtype),
        depends=lambda a, _b: a,
        split=_flat_chunks,
        concatenate=lambda parts: _FakeArr(
            (sum(p.shape[0] for p in parts),), parts[0].dtype),
        distributed=types.SimpleNamespace(
            _omarchy_bcast=True,
            recv_like=lambda tpl, src: (
                calls.append(("recv_like", src, tpl.shape))
                or _FakeArr(tpl.shape, tpl.dtype)),
            send=lambda h, dst: (calls.append(("send", dst, h.shape)) or h),
            all_gather=lambda h: calls.append("all_gather") or h),
    )
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    # exercise _bcast_relay per rank on a (1, 2, 8) hidden state = 16 elems
    h = _FakeArr((1, 2, 8))
    for rank, expect in (
            (0, [("send", 1)] * 3),
            (1, [("recv_like", 0), ("send", 2)] * 3),
            (2, [("recv_like", 1), ("send", 3)] * 3),
            (3, [("recv_like", 2)] * 3)):
        calls.clear()
        out = roce_distributed._bcast_relay(h, fake_mx, rank, 4)
        assert out.shape == (1, 2, 8)
        seq = [(c[0], c[1]) for c in calls]
        assert seq == [(e[0], e[1]) for e in expect], (rank, seq)
        assert "all_gather" not in calls
    # chunk shapes: split 16 into 3 -> 5/5/6 per hop
    calls.clear()
    roce_distributed._bcast_relay(h, fake_mx, 1, 4)
    assert [c[2] for c in calls if c[0] == "recv_like"] == [(5,), (5,), (6,)]


def test_wire_send_recv_convert_f32_to_bf16_on_the_wire():
    """Negotiated bf16: _wire_send downcasts f32 payloads and _wire_recv
    receives the bf16 bytes then upcasts - the wire carries half the
    elements' bytes."""
    calls = []

    class _A:
        def __init__(self, dtype):
            self.dtype = dtype

        def astype(self, dt):
            calls.append(("astype", dt))
            return _A(dt)

    dist = types.SimpleNamespace(
        _omarchy_wire_bf16=True,
        send=lambda h, dst: (calls.append(("send", h.dtype, dst)) or h),
        recv_like=lambda tpl, src: (
            calls.append(("recv_like", tpl.dtype, src)) or tpl))
    fake_mx = types.SimpleNamespace(
        distributed=dist, float32="f32", bfloat16="bf16",
        depends=lambda a, _b: a)
    h = _A("f32")
    out = roce_distributed._wire_send(h, 1, fake_mx)
    assert ("send", "bf16", 1) in calls
    assert out.dtype == "f32"  # logical dtype, not the bf16 wire view

    calls.clear()
    tpl = _A("f32")
    back = roce_distributed._wire_recv(tpl, 0, fake_mx)
    assert ("recv_like", "bf16", 0) in calls
    assert calls[-1] == ("astype", "f32") and back.dtype == "f32"

    calls.clear()
    dist._omarchy_wire_bf16 = False
    roce_distributed._wire_send(_A("f32"), 1, fake_mx)
    assert calls == [("send", "f32", 1)]  # no conversion without the flag


def test_wire_send_preserves_logical_dtype_for_gather_fallback():
    """f32 + OMARCHY_WIRE_BF16=1 + OMARCHY_BCAST=0: _wire_send must return
    the logical f32 tensor, not the bf16 wire view - the fallback
    all_gather that follows the hop would otherwise gather mixed dtypes
    across ranks."""
    sent = []

    class _A:
        def __init__(self, dtype):
            self.dtype = dtype

        def astype(self, dt):
            return _A(dt)

    dist = types.SimpleNamespace(
        _omarchy_wire_bf16=True,   # OMARCHY_WIRE_BF16=1 negotiated
        _omarchy_bcast=False,      # OMARCHY_BCAST=0 -> gather fallback
        send=lambda h, dst: (sent.append(h.dtype) or h),
        recv_like=lambda tpl, src: tpl)
    fake_mx = types.SimpleNamespace(
        distributed=dist, float32="f32", bfloat16="bf16",
        depends=lambda a, _b: a)

    h = _A("f32")
    h = roce_distributed._wire_send(h, 1, fake_mx)
    assert h.dtype == "f32"     # the boundary gather sees uniform f32
    assert sent == ["bf16"]     # while the wire carried half the bytes


def test_rank_init_group_world2_dials_rank0_at_its_hostfile_address(monkeypatch):
    """serve hands every rank the ring hostfile. With two ranks and no OMARCHY_DIST_HOST, rank 1 dialled its own 127.0.0.1, so a
    rank on another node never met rank 0."""
    import omarchy_cluster.roce_distributed as rd
    calls = []
    monkeypatch.setattr(rd, "connect_distributed_group", lambda **k: calls.append((k["rank"], k["host"], k["port"])) or "G")
    monkeypatch.setattr(rd, "install_mx_distributed", lambda group, mx_mod: types.SimpleNamespace(restore=lambda: None))
    monkeypatch.delenv("OMARCHY_DIST_HOST", raising=False)
    monkeypatch.delenv("OMARCHY_DIST_PORT", raising=False)
    hosts = [["10.0.0.5:52100"], ["10.0.0.6:52100"]]
    for r in (0, 1):
        rank_mod._init_group(None, {"transport": "tcp", "rank": r, "hosts": hosts}, world=2)
    monkeypatch.setenv("OMARCHY_DIST_HOST", "10.9.9.9")
    monkeypatch.setenv("OMARCHY_DIST_PORT", "52405")
    rank_mod._init_group(None, {"transport": "tcp", "rank": 1, "hosts": hosts}, world=2)
    assert calls == [(0, "0.0.0.0", 52100), (1, "10.0.0.5", 52100), (1, "10.9.9.9", 52405)]
