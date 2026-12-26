"""The 2 MiB credit-paced staging ring and zero-spawn multi-wire
primitives: windowed RoceLink transfers, credit batching, the window
bound, mixed-version interop, WireGroup byte-exactness across wires, and
multi-wire f32 allreduce. All logic runs against FakeShim pairs - no
verbs, no network."""
import array
import os
import time
import struct
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import roce_ring, roce_transport
from omarchy_cluster.roce_transport import (RING_ACK_BASE, RING_BUF_LEN,
                                           RING_PAYLOAD, RING_WINDOW,
                                           RoceLink)

def _pair_links(role_a="sender", role_b="receiver", ring=False,
                buf_len=None):
    a = roce_transport.FakeShim(qp=1)
    b = roce_transport.FakeShim(qp=2)
    a.open()
    b.open()
    a.peer = b
    b.peer = a
    kw = {"ring": ring} if ring else {}
    if buf_len is not None:
        kw["buf_len"] = buf_len
    la = RoceLink(a, role_a, path_mtu=1024, local_ip="169.254.162.106", **kw)
    lb = RoceLink(b, role_b, path_mtu=1024, local_ip="169.254.162.106", **kw)
    la.connect(lb.info)
    lb.connect(la.info)
    return a, b, la, lb


def _make_file(tmp_path, name, size):
    path = tmp_path / name
    path.write_bytes(os.urandom(size))
    return str(path)


def _run_pair_transfer(la, lb, src, dst, deadline=30.0):
    errs = []
    if getattr(lb, "windowed", False):
        lb.recv_arm()  # clear slot flags before the sender can post

    def sender():
        try:
            errs.append(la.send_file(src, lb.info, deadline))
        except Exception as e:  # noqa: BLE001 - surfaced below
            errs.append(e)

    rx_th = threading.Thread(target=lb.recv_file, args=(dst, deadline))
    rx_th.start()
    th = threading.Thread(target=sender)
    th.start()
    rx_th.join(deadline * 2)
    th.join(deadline * 2)
    return errs


def test_ring_info_and_windowed_negotiation():
    a, b, la, lb = _pair_links(ring=True)
    assert la.ring is not None and la.info["ring"] == la.ring
    assert la.windowed and lb.windowed
    assert la.buf_len == RING_BUF_LEN == lb.buf_len

    # a peer without the ring key (pre-ring build) stays stop-and-wait
    c, d, lc, ld = _pair_links(ring=True)
    peer_no_ring = dict(ld.info)
    peer_no_ring.pop("ring")
    lc.connected = False
    lc.windowed = False
    lc.connect(peer_no_ring)
    assert not lc.windowed


def test_ring_transfer_byte_exact(tmp_path):
    size = 5 * (1 << 20)  # 10 chunks
    src = _make_file(tmp_path, "slot.bin", size)
    dst = tmp_path / "out.bin"
    a, b, la, lb = _pair_links(ring=True)
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert dst.read_bytes() == open(src, "rb").read()
    assert errs == [size]
    assert la.windowed and lb.windowed


def test_ring_empty_file(tmp_path):
    src = _make_file(tmp_path, "empty.bin", 0)
    dst = tmp_path / "out.bin"
    a, b, la, lb = _pair_links(ring=True)
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert dst.read_bytes() == b""
    assert errs == [0]


def test_window_bounds_inflight_posts():
    """With no receiver consuming, the sender posts at most WINDOW chunks
    (data + flag each) and then blocks on credits."""
    a, b, la, lb = _pair_links(ring=True)
    big = os.urandom(RING_PAYLOAD * (RING_WINDOW + 2))
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(big)
        src = f.name
    outcome = []

    def sender():
        try:
            la.send_file(src, lb.info, 0.8)
            outcome.append("returned")
        except roce_transport.RoceUnavailable as e:
            outcome.append(e)

    try:
        th = threading.Thread(target=sender)
        th.start()
        th.join(3.0)
        posts = [c for c in a.calls if isinstance(c, tuple)
                 and c[0] == "post_write"]
        # WINDOW data writes + WINDOW flag writes, no more
        assert len(posts) == 2 * roce_transport.RING_WINDOW
        # then the sender blocks on credits until its deadline expires
        assert len(outcome) == 1
        assert isinstance(outcome[0], roce_transport.RoceUnavailable)
    finally:
        os.unlink(src)


def test_credit_batch_acks(tmp_path):
    """The receiver acks every RING_CREDIT_BATCH consumed chunks plus the
    final one - 10 chunks produce exactly 5 ack writes, not 10."""
    src = _make_file(tmp_path, "slot.bin", 5 * (1 << 20))
    dst = tmp_path / "out.bin"
    a, b, la, lb = _pair_links(ring=True)
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert errs == [5 * (1 << 20)]
    ack_posts = [c for c in b.calls if isinstance(c, tuple)
                 and c[0] == "post_write" and c[1] == RING_ACK_BASE]
    chunks = -(-(5 << 20) // RING_PAYLOAD)
    assert len(ack_posts) == -(-chunks // roce_transport.RING_CREDIT_BATCH)


def test_recv_step_refuses_a_total_that_changes_mid_transfer():
    """The ring receive pins the transfer's chunk count on its first frame
    for the same reason recv_file does: the header sits outside the payload
    CRC, so a frame can announce a different total than the one that opened
    the transfer. A shrunken total would shrink the wire's chunk count in
    WireGroup._recv_into and end the receive early with the file truncated
    - a sender always frames every chunk of a transfer with the same
    total, so the second frame is refused."""
    _a, b, _la, lb = _pair_links(ring=True)
    lb._recv_begin()
    got = []
    deadline = time.monotonic() + 5.0

    def sink(payload, seq):
        got.append((seq, payload))

    b.write_local(0, roce_transport.frame_chunk(b"chunk-0", 0, 3))
    b.write_local(lb._w_flag_off(0), struct.pack("<I", 1))
    assert lb._recv_step(sink, deadline) == 3
    b.write_local(roce_transport.RING_SLOT_BYTES,
                  roce_transport.frame_chunk(b"chunk-1", 1, 2))
    b.write_local(lb._w_flag_off(1), struct.pack("<I", 2))
    with pytest.raises(ValueError, match="declares"):
        lb._recv_step(sink, deadline)
    assert got == [(0, b"chunk-0")]


@pytest.mark.parametrize("ring", [False, True], ids=["stop-and-wait", "windowed"])
def test_single_link_rejects_committed_frame_with_wrong_sequence(tmp_path, ring):
    a, b, la, lb = _pair_links(ring=ring)
    dst = tmp_path / "out.bin"
    dst.write_bytes(b"previous good file")
    lb.recv_arm()
    # The flag says chunk 0 arrived, but the valid frame belongs to chunk 1.
    b.write_local(0, roce_transport.frame_chunk(b"second", seq=1, total=2))
    flag_off = lb._w_flag_off(0) if ring else lb.flag_off
    b.write_local(flag_off, struct.pack("<I", roce_transport.COMMIT_STEP))

    with pytest.raises(ValueError, match="expected chunk 0, got chunk 1"):
        lb.recv_file(str(dst), deadline_s=2.0)
    ack_off = la._w_ack_off() if ring else la.ack_off
    assert a.read(ack_off, 4) == struct.pack("<I", 0)
    assert dst.read_bytes() == b"previous good file"
    assert list(tmp_path.iterdir()) == [dst]


def test_wiregroup_recv_refuses_wires_that_disagree_on_total(tmp_path):
    """A wire whose frames are each self-consistent still disagrees with
    its peers when they name different totals: _recv_step's per-wire pin
    passes it, while the group derives every wire's chunk share from the
    first wire's count. One transfer has one chunk count - the sender
    stamps it on every frame of every wire - so a disagreement is
    refused rather than scheduled into an early or stalled receive."""
    _la, lb = _wire_pair_set(2)
    gb = roce_ring.WireGroup(lb)
    for link in lb:
        link._recv_begin()
        link._w_armed = True
    for k, (seq, total) in enumerate(((0, 3), (1, 5))):
        lb[k].shim.write_local(
            0, roce_transport.frame_chunk(b"wire-%d" % k, seq, total))
        lb[k].shim.write_local(lb[k]._w_flag_off(0), struct.pack("<I", 1))
    with pytest.raises(ValueError, match="declares a 5-chunk transfer inside a 3-chunk one"):
        gb.recv_file(str(tmp_path / "out.bin"), 30.0)


def test_legacy_pair_stays_stop_and_wait(tmp_path):
    src = _make_file(tmp_path, "slot.bin", 3 * (1 << 20) // 2)
    dst = tmp_path / "out.bin"
    a, b, la, lb = _pair_links()  # no ring: legacy 1 MiB buffers
    assert not la.windowed and not lb.windowed
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert dst.read_bytes() == open(src, "rb").read()
    assert errs == [3 * (1 << 20) // 2]


def test_ring_receiver_accepts_legacy_sender(tmp_path):
    """A pre-ring sender mirrors buf_len and runs stop-and-wait against a
    ring-capable receiver: negotiation must fall back, not hang."""
    src = _make_file(tmp_path, "slot.bin", RING_PAYLOAD * 2 + 17)
    dst = tmp_path / "out.bin"
    a = roce_transport.FakeShim(qp=1)
    b = roce_transport.FakeShim(qp=2)
    a.open()
    b.open()
    a.peer = b
    b.peer = a
    la = RoceLink(a, "sender", buf_len=RING_BUF_LEN)  # legacy: no ring kwarg
    lb = RoceLink(b, "receiver", ring=True)
    la.connect(lb.info)
    lb.connect(la.info)
    assert not la.windowed and not lb.windowed
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert dst.read_bytes() == open(src, "rb").read()
    assert errs == [RING_PAYLOAD * 2 + 17]


def _wire_pair_set(wires):
    links_a, links_b = [], []
    for k in range(wires):
        a = roce_transport.FakeShim(qp=10 + 2 * k)
        b = roce_transport.FakeShim(qp=11 + 2 * k)
        a.open()
        b.open()
        a.peer = b
        b.peer = a
        links_a.append(RoceLink(a, "sender", ring=True))
        links_b.append(RoceLink(b, "receiver", ring=True))
        links_a[-1].connect(links_b[-1].info)
        links_b[-1].connect(links_a[-1].info)
    return links_a, links_b


@pytest.mark.parametrize("seq", [0, 1], ids=["duplicate-global-seq", "correct-global-seq"])
def test_wiregroup_checks_the_global_sequence_before_publishing(tmp_path, seq):
    la, lb = _wire_pair_set(2)
    roce_ring.WireGroup(la)  # assign wire indices for the sender's slot flags
    receiver = roce_ring.WireGroup(lb)
    dst = tmp_path / "out.bin"
    dst.write_bytes(b"previous good file")
    receiver.arm()
    first = b"a" * RING_PAYLOAD
    la[0]._post_chunk(first, seq=0, total=2, local_idx=0)
    # On wire 1 the first slot is local 0, but carries global chunk 1.
    la[1]._post_chunk(b"last", seq=seq, total=2, local_idx=0)

    if seq == 0:
        with pytest.raises(ValueError, match="expected chunk 1, got chunk 0"):
            receiver.recv_file(str(dst), deadline_s=2.0)
        assert la[1]._ack_count() == 0
        assert dst.read_bytes() == b"previous good file"
    else:
        assert receiver.recv_file(str(dst), deadline_s=2.0) == len(first) + 4
        assert dst.read_bytes() == first + b"last"
        assert [link._ack_count() for link in la] == [1, 1]
    assert list(tmp_path.iterdir()) == [dst]


def test_wiregroup_drains_ready_wires_before_waiting_for_a_late_wire(tmp_path, monkeypatch):
    la, lb = _wire_pair_set(4)
    roce_ring.WireGroup(la)
    rx = roce_ring.WireGroup(lb)
    rx.arm()
    dst = tmp_path / "out.bin"
    chunks = [bytes([i]) * RING_PAYLOAD for i in range(5)] + [b"tail"]
    for i in (1, 2, 3, 5):
        la[i % 4]._post_chunk(chunks[i], i, len(chunks), local_idx=i // 4)

    def pause_group(_elapsed):
        # The one-chunk wires, and both chunks of wire 1, already have
        # credit even though wire 0 has not delivered its first frame.
        assert [link._ack_count() for link in la] == [0, 2, 1, 1]
        for i in (0, 4):
            la[0]._post_chunk(chunks[i], i, len(chunks), local_idx=i // 4)

    def pause_wire(_elapsed):
        pytest.fail("a missing frame must not delay polling other wires")

    monkeypatch.setattr(roce_ring, "_spin_pause", pause_group)
    monkeypatch.setattr(roce_transport, "_spin_pause", pause_wire)
    expected = b"".join(chunks)
    assert rx.recv_file(str(dst), 2.0) == len(expected)
    assert dst.read_bytes() == expected
    assert [link._ack_count() for link in la] == [2, 2, 1, 1]


def test_wiregroup_two_wires_byte_exact(tmp_path):
    wires = 2
    size = 5 * (1 << 20)  # 10 chunks spread across both wires
    src = _make_file(tmp_path, "slot.bin", size)
    dst = tmp_path / "out.bin"
    la, lb = _wire_pair_set(wires)
    ga = roce_ring.WireGroup(la)
    gb = roce_ring.WireGroup(lb)
    gb.arm()  # clear every wire's slot flags before the sender starts
    assert [l.wire_index for l in ga.links] == [0, 1]
    errs = []

    def sender():
        try:
            errs.append(ga.send_file(src, 30.0))
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    rx_th = threading.Thread(target=gb.recv_file, args=(str(dst), 30.0))
    rx_th.start()
    th = threading.Thread(target=sender)
    th.start()
    rx_th.join(60.0)
    th.join(60.0)
    assert dst.read_bytes() == open(src, "rb").read()
    assert errs == [size]
    # both wires actually carried chunks (zero-spawn, not sequential fallback)
    for k in range(wires):
        posts = [c for c in la[k].shim.calls if isinstance(c, tuple)
                 and c[0] == "post_write"]
        assert posts, "wire %d never posted" % k


def test_wiregroup_uneven_tail(tmp_path):
    """A file of 3 chunks across 2 wires: wire 0 carries seqs 0 and 2, wire
    1 carries seq 1 - the tail wire must not stall the drain."""
    size = 2 * RING_PAYLOAD + 5
    src = _make_file(tmp_path, "slot.bin", size)
    dst = tmp_path / "out.bin"
    la, lb = _wire_pair_set(2)
    ga = roce_ring.WireGroup(la)
    gb = roce_ring.WireGroup(lb)
    gb.arm()
    errs = []

    def sender():
        try:
            errs.append(ga.send_file(src, 30.0))
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    rx_th = threading.Thread(target=gb.recv_file, args=(str(dst), 30.0))
    rx_th.start()
    th = threading.Thread(target=sender)
    th.start()
    rx_th.join(60.0)
    th.join(60.0)
    assert dst.read_bytes() == open(src, "rb").read()
    assert errs == [size]


def _channel_pair(max_bytes):
    s0 = roce_transport.FakeShim(qp=20, local_ip="169.254.162.106")
    s1 = roce_transport.FakeShim(qp=21, local_ip="169.254.162.115")
    s0.open()
    s1.open()
    s0.peer = s1
    s1.peer = s0
    c0 = roce_transport.RoceTensorChannel(s0, max_bytes=max_bytes)
    c1 = roce_transport.RoceTensorChannel(s1, max_bytes=max_bytes)
    c0.connect(c1.info)
    c1.connect(c0.info)
    return c0, c1


def _f32(buf):
    return array.array("f", buf)


@pytest.mark.parametrize("kind, elem, sample", [
    ("f32", 4, struct.pack("<f", 1.5)),
    ("bf16", 2, bytes.fromhex("c03f")),
    ("f16", 2, struct.pack("<e", 1.5)),
])
def test_ring_stream_qp_forwards_from_receive_slot(kind, elem, sample, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    channels = _channel_pair(256)
    elems = 403 * 2  # multiple wraps and a short tail
    inputs = [bytearray(sample * elems), bytearray(sample * elems)]
    forwarded = []
    for ch in channels:
        original = ch.shim.exchange_buf

        def exchange(tx_off, rx_off, flag_rel, nbytes, seq, timeout_us,
                     src=None, *, ch=ch, original=original):
            if src is None:
                assert tx_off in ch.rx_slots and rx_off in ch.rx_slots
                assert tx_off != rx_off
                forwarded.append((seq, nbytes))
            original(tx_off, rx_off, flag_rel, nbytes, seq, timeout_us, src=src)

        monkeypatch.setattr(ch.shim, "exchange_buf", exchange)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(ch.ring_stream_qp, memoryview(buf), rank, kind, elem,
                        ch.max_bytes, 2)
            for rank, (ch, buf) in enumerate(zip(channels, inputs))
        ]
        for future in futures:
            future.result(timeout=5)

    doubled = {"f32": struct.pack("<f", 3), "f16": struct.pack("<e", 3),
               "bf16": bytes.fromhex("4040")}[kind]
    assert inputs == [doubled * elems] * 2
    assert len(forwarded) > 4
    assert min(size for _, size in forwarded) < max(size for _, size in forwarded)


def test_multiwire_allreduce_f32_exact():
    wires = 2
    count_per_wire = 8
    n = count_per_wire * wires * 4
    a = array.array("f", [1.5 * (i + 1) for i in range(n // 4)])
    b = array.array("f", [2.25 * (i + 1) for i in range(n // 4)])
    expected = array.array("f", [a[i] + b[i] for i in range(n // 4)])
    # rank0 owns the 0 side of each pair, rank1 the 1 side
    pairs = [_channel_pair(4096) for _ in range(wires)]
    ca = [p[0] for p in pairs]
    cb = [p[1] for p in pairs]
    out = {}

    def rank0():
        out[0] = roce_ring.multiwire_allreduce_f32(ca, a, timeout_s=10.0)

    def rank1():
        out[1] = roce_ring.multiwire_allreduce_f32(cb, b, timeout_s=10.0)

    t0 = threading.Thread(target=rank0)
    t1 = threading.Thread(target=rank1)
    t0.start()
    t1.start()
    t0.join(30.0)
    t1.join(30.0)
    assert out[0] is a and out[1] is b
    assert a == expected
    assert b == expected


def test_wiregroup_rejects_more_than_max_wires():
    """Five wires would write flag and ack words past the registered MR
    (FakeShim's bytearray would silently grow instead) - refuse at
    construction."""
    from omarchy_cluster.roce_transport import RING_MAX_WIRES
    la, _lb = _wire_pair_set(RING_MAX_WIRES + 1)
    with pytest.raises(ValueError):
        roce_ring.WireGroup(la)


def test_recv_arm_prevents_flag_wipe(tmp_path):
    """recv_arm() before the sender posts means recv_file must NOT re-clear
    the slot flags: a flag already on the wire survives to consumption, and
    a reused link re-arms from scratch on the next transfer."""
    src = _make_file(tmp_path, "slot.bin", RING_PAYLOAD + 5)  # 2 chunks
    dst = tmp_path / "out.bin"
    payload = open(src, "rb").read()
    a, b, la, lb = _pair_links(ring=True)
    lb.recv_arm()
    # post both chunks BEFORE the receiver starts
    with open(src, "rb") as f:
        for seq in range(2):
            la._post_chunk(f.read(RING_PAYLOAD), seq, 2)
    assert lb.recv_file(str(dst), 10.0) == len(payload)
    assert dst.read_bytes() == payload
    # a second transfer re-arms from scratch: the stale consumed count must
    # not satisfy the next poll
    lb.recv_arm()
    with open(src, "rb") as f:
        for seq in range(2):
            la._post_chunk(f.read(RING_PAYLOAD), seq, 2)
    assert lb.recv_file(str(dst), 10.0) == len(payload)


def test_agent_sender_link_mirrors_ring():
    """/v1/roce-arm mirrors the receiver's ring geometry: the sender link
    goes windowed after connect; a legacy peer (no ring key) stays
    stop-and-wait."""
    from omarchy_cluster import agent as cluster_agent
    recv_shim = roce_transport.FakeShim(qp=2)
    recv_shim.open()
    ring_recv = RoceLink(recv_shim, "receiver", ring=True)
    shim = roce_transport.FakeShim(qp=9)
    shim.open()
    info = dict(ring_recv.info)
    info["buf_len"] = RING_BUF_LEN
    link = cluster_agent.build_sender_link(shim, RING_BUF_LEN, info,
                                           "169.254.162.106")
    link.connect(ring_recv.info)
    assert link.windowed
    legacy_shim = roce_transport.FakeShim(qp=3)
    legacy_shim.open()
    legacy = RoceLink(legacy_shim, "receiver", buf_len=RING_BUF_LEN)
    shim2 = roce_transport.FakeShim(qp=10)
    shim2.open()
    link2 = cluster_agent.build_sender_link(shim2, RING_BUF_LEN,
                                            {"buf_len": RING_BUF_LEN},
                                            "169.254.162.106")
    link2.connect(legacy.info)
    assert not link2.windowed


def test_multiwire_allreduce_rejects_bad_split():
    c0, c1 = _channel_pair(4096)
    buf = bytearray(4 * 3)  # 3 f32 elements does not split over 2 wires
    with pytest.raises(ValueError):
        roce_ring.multiwire_allreduce_f32([c0, c1], buf)
    with pytest.raises(ValueError):
        roce_ring.multiwire_allreduce_f32([], bytearray(16))


def test_wiregroup_refuses_empty_duplicate_mixed_and_stop_and_wait_links():
    """The group guards that keep the ring layout honest: no empty or
    duplicated link list, one role across the wires, every link windowed."""
    la, lb = _wire_pair_set(2)
    with pytest.raises(ValueError):
        roce_ring.WireGroup([])
    with pytest.raises(ValueError):
        roce_ring.WireGroup([la[0], la[0]])  # the same wire listed twice
    with pytest.raises(ValueError):
        roce_ring.WireGroup([la[0], lb[0]])  # sender and receiver mixed
    sa, sb, stop_a, stop_b = _pair_links(ring=False)  # pre-ring build
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_ring.WireGroup([stop_a])  # stop-and-wait cannot join a group


def test_wiregroup_send_and_recv_refuse_the_wrong_role():
    la, lb = _wire_pair_set(1)
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_ring.WireGroup(lb).send_file("/dev/null")
    with pytest.raises(roce_transport.RoceUnavailable):
        roce_ring.WireGroup(la).recv_file("/tmp/never-written")


def test_wiregroup_refuses_a_file_past_the_ring_seq_space(tmp_path):
    src = _make_file(tmp_path, "small.bin", RING_PAYLOAD)  # only the size is read
    la, _lb = _wire_pair_set(1)
    real_getsize = roce_ring.os.path.getsize
    roce_ring.os.path.getsize = lambda path: (1 << 31) * RING_PAYLOAD + 1
    try:
        with pytest.raises(roce_transport.RoceUnavailable):
            roce_ring.WireGroup(la).send_file(src, 0.5)
    finally:
        roce_ring.os.path.getsize = real_getsize


def test_wiregroup_recv_refuses_a_frame_outside_the_transfer(tmp_path):
    """A CRC-valid frame whose header names a transfer that cannot contain it
    (total 0, or a seq at/past that total) used to slip past framing: total 0
    ended recv_file after that one payload and returned the truncated file,
    while a seq past total would write its payload at an offset outside the
    transfer. The receive must refuse instead."""
    _la, lb = _wire_pair_set(1)
    gb = roce_ring.WireGroup(lb)
    for seq, total in ((0, 0), (4, 3)):
        for link in lb:
            link._recv_begin()
            link._w_armed = True
        lb[0].shim.write_local(0, roce_transport.frame_chunk(b"hole", seq, total))
        lb[0].shim.write_local(lb[0]._w_flag_off(0), struct.pack("<I", 1))
        with pytest.raises(ValueError, match="transfer"):
            gb.recv_file(str(tmp_path / "out.bin"), 30.0)


def test_wiregroup_recv_refuses_a_total_change_mid_transfer(tmp_path):
    """Every frame of one transfer declares the same chunk count (the sender
    computes it once), and the head is not under the payload crc. A CRC-valid
    frame naming a SMALLER total than the frames before it used to overwrite
    _w_total, end recv_file early and return the partial file as success;
    a larger one stalled the wire to its deadline. The receive must refuse
    either direction of mid-transfer drift."""
    _la, lb = _wire_pair_set(1)
    gb = roce_ring.WireGroup(lb)
    for link in lb:
        link._recv_begin()
        link._w_armed = True
    # a real first frame of a 3-chunk transfer, then a second slot whose head
    # shrinks the transfer to 1 chunk: the old code swallowed it and exited
    # the loop with one payload on disk.
    lb[0].shim.write_local(0, roce_transport.frame_chunk(b"chunk0", 0, 3))
    lb[0].shim.write_local(lb[0]._w_flag_off(0), struct.pack("<I", 1))
    lb[0].shim.write_local(
        roce_transport.RING_SLOT_BYTES,
        roce_transport.frame_chunk(b"shrunk", 0, 1))
    lb[0].shim.write_local(lb[0]._w_flag_off(1), struct.pack("<I", 2))
    with pytest.raises(ValueError, match="transfer"):
        gb.recv_file(str(tmp_path / "out.bin"), 30.0)
    # a larger-total drift is refused the same way
    for link in lb:
        link._recv_begin()
        link._w_armed = True
    lb[0].shim.write_local(0, roce_transport.frame_chunk(b"chunk0", 0, 2))
    lb[0].shim.write_local(lb[0]._w_flag_off(0), struct.pack("<I", 1))
    lb[0].shim.write_local(
        roce_transport.RING_SLOT_BYTES,
        roce_transport.frame_chunk(b"grown", 1, 5))
    lb[0].shim.write_local(lb[0]._w_flag_off(1), struct.pack("<I", 2))
    with pytest.raises(ValueError, match="transfer"):
        gb.recv_file(str(tmp_path / "out.bin"), 30.0)


def test_wiregroup_recv_refuses_a_last_frame_disagreeing_on_total(tmp_path):
    """The group's agreement check runs at the top of each receive round, but
    the loop exits inside the same round that consumed the last needed
    chunk: a disagreeing frame that arrives only after its peers pinned the
    total - and completes the receive under that total - is never compared.
    Wire 1's only chunk declaring an 8-chunk transfer inside wire 0's
    2-chunk one is consumed, the completion check passes, and the truncated
    file is renamed into place. The receive must refuse it."""
    _la, lb = _wire_pair_set(2)
    gb = roce_ring.WireGroup(lb)
    for link in lb:
        link._recv_begin()
        link._w_armed = True
    lb[0].shim.write_local(0, roce_transport.frame_chunk(b"w0", 0, 2))
    lb[0].shim.write_local(lb[0]._w_flag_off(0), struct.pack("<I", 1))
    errs = []

    def recv():
        try:
            gb.recv_file(str(tmp_path / "out.bin"), 30.0)
        except ValueError as e:
            errs.append(e)

    t = threading.Thread(target=recv)
    t.start()
    for _ in range(20000):
        if lb[0]._w_expect:
            break  # wire 0's frame pinned the transfer's chunk count
        time.sleep(0.0005)
    assert lb[0]._w_expect == 1
    # only now does wire 1's sole chunk land - declaring a different total,
    # and it is the last chunk the group is waiting on
    lb[1].shim.write_local(0, roce_transport.frame_chunk(b"w1", 1, 8))
    lb[1].shim.write_local(lb[1]._w_flag_off(0), struct.pack("<I", 1))
    t.join(30)
    assert not t.is_alive()
    assert len(errs) == 1 and "transfer" in str(errs[0])
    assert not (tmp_path / "out.bin").exists()


def test_an_empty_file_is_one_zero_length_frame(tmp_path):
    """A zero-byte file must still cross the ring as one empty frame, so the
    receiver's count is satisfied instead of hanging on a silent sender."""
    src = _make_file(tmp_path, "empty.bin", 0)
    dst = tmp_path / "out.bin"
    la, lb = _wire_pair_set(1)
    ga, gb = roce_ring.WireGroup(la), roce_ring.WireGroup(lb)
    gb.arm()
    rx = threading.Thread(target=gb.recv_file, args=(str(dst), 10.0))
    rx.start()
    assert ga.send_file(src, 10.0) == 0
    rx.join(10.0)
    assert dst.read_bytes() == b""


def test_a_receiver_that_never_consumes_times_out_on_credits():
    """Every wire's window fills while the receiver is silent: the sender
    names the credit timeout instead of spinning forever."""
    src_size = RING_PAYLOAD * (RING_WINDOW + 1)  # forces a window-full stall
    import tempfile
    with tempfile.NamedTemporaryFile() as f:
        f.truncate(src_size)
        f.flush()
        la, _lb = _wire_pair_set(1)
        with pytest.raises(roce_transport.RoceUnavailable, match="credit"):
            roce_ring.WireGroup(la).send_file(f.name, 0.05)


def test_unacked_frames_time_out_at_drain():
    """All chunks posted but no acks coming: the drain names the ack timeout,
    a different failure than the window filling mid-file."""
    import tempfile
    with tempfile.NamedTemporaryFile() as f:
        f.truncate(1)  # one frame; the window never fills
        f.flush()
        la, _lb = _wire_pair_set(1)
        with pytest.raises(roce_transport.RoceUnavailable, match="ack"):
            roce_ring.WireGroup(la).send_file(f.name, 0.05)


def test_recv_file_arms_links_that_were_not_armed(tmp_path):
    """recv_arm() is an optimization, not a requirement: an un-armed
    receiver arms its wires inside recv_file and the transfer completes."""
    src = _make_file(tmp_path, "slot.bin", RING_PAYLOAD + 5)
    dst = tmp_path / "out.bin"
    la, lb = _wire_pair_set(2)
    ga, gb = roce_ring.WireGroup(la), roce_ring.WireGroup(lb)
    payload = open(src, "rb").read()
    rx = threading.Thread(target=gb.recv_file, args=(str(dst), 30.0))
    rx.start()
    time.sleep(0.2)  # let _recv_begin clear the slot flags before posting
    assert ga.send_file(src, 30.0) == len(payload)
    rx.join(30.0)
    assert dst.read_bytes() == payload


def test_multiwire_allreduce_validates_the_buffer_before_the_wire():
    """The f32 split refuses early and in order: no channels, a buffer that
    does not split, a read-only one - and an empty buffer is returned as-is."""
    pair = _channel_pair(4096)
    with pytest.raises(ValueError):
        roce_ring.multiwire_allreduce_f32([], b"")
    with pytest.raises(ValueError):
        roce_ring.multiwire_allreduce_f32([pair[0]], b"\x00\x00\x00")  # not f32-sized
    with pytest.raises(TypeError):
        roce_ring.multiwire_allreduce_f32([pair[0]], b"\x00\x00\x00\x00")  # read-only
    assert roce_ring.multiwire_allreduce_f32([pair[0]], b"") == b""


def test_frame_chunk_into_and_unframe_chunk_view_zero_copy_and_short_reads():
    """In-place framing must match frame_chunk byte-for-byte even when the
    input stream returns short readinto chunks, and unframe_chunk_view must
    expose a zero-copy slice of the backing buffer."""
    payload = os.urandom(317)

    class ShortReader:
        def __init__(self, data):
            self._data = data
            self._pos = 0

        def readinto(self, mv):
            take = min(len(mv), 13, len(self._data) - self._pos)
            if take == 0:
                return 0
            mv[:take] = self._data[self._pos:self._pos + take]
            self._pos += take
            return take

    buf = bytearray(roce_transport.FRAME_HEAD.size + 512)
    mv = memoryview(buf)
    n = roce_transport.frame_chunk_into(mv, ShortReader(payload), 512, seq=2, total=5)
    assert n == len(payload)
    expected = roce_transport.frame_chunk(payload, seq=2, total=5)
    assert bytes(buf[:len(expected)]) == expected

    view, seq, total = roce_transport.unframe_chunk_view(mv)
    assert isinstance(view, memoryview)
    assert (seq, total) == (2, 5)
    assert view.tobytes() == payload
    # Mutating the backing buffer is immediately visible through the returned
    # view, proving no copy was made.
    buf[roce_transport.FRAME_HEAD.size] ^= 0x5A
    assert view[0] == buf[roce_transport.FRAME_HEAD.size]
    with pytest.raises(ValueError, match="crc mismatch"):
        roce_transport.unframe_chunk_view(mv)


@pytest.mark.parametrize("mode", ["stop-and-wait", "windowed", "wiregroup"])
def test_file_hops_use_zero_copy_mr_views_without_shim_copy_calls(tmp_path, mode):
    """All chunk framing, unframing, and flag/ack polling on shims that expose
    buffer_view must run directly against the MR view, making zero shim.read
    or shim.write_local copies."""
    size = 3 * (1 << 20) + 123
    src = _make_file(tmp_path, "slot.bin", size)
    dst = tmp_path / "out.bin"
    copy_calls = []

    def forbid_copy(shim):
        shim.read = lambda *a, **k: (copy_calls.append(("read", a)),
                                     roce_transport.FakeShim.read(shim, *a, **k))[1]
        shim.write_local = lambda *a, **k: (copy_calls.append(("write_local", a)),
                                            roce_transport.FakeShim.write_local(shim, *a, **k))[1]

    if mode == "wiregroup":
        la, lb = _wire_pair_set(2)
        for link in la + lb:
            forbid_copy(link.shim)
        ga, gb = roce_ring.WireGroup(la), roce_ring.WireGroup(lb)
        gb.arm()
        errs = []

        def run_tx():
            try:
                errs.append(ga.send_file(src, 30.0))
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        rx_th = threading.Thread(target=gb.recv_file, args=(str(dst), 30.0))
        tx_th = threading.Thread(target=run_tx)
        rx_th.start()
        tx_th.start()
        rx_th.join(60.0)
        tx_th.join(60.0)
        assert errs == [size]
    else:
        a, b, la, lb = _pair_links(ring=(mode == "windowed"))
        forbid_copy(a)
        forbid_copy(b)
        errs = _run_pair_transfer(la, lb, src, str(dst))
        assert errs == [size]

    assert dst.read_bytes() == open(src, "rb").read()
    assert copy_calls == []


def test_rocelink_falls_back_cleanly_when_shim_lacks_buffer_view(tmp_path):
    """Custom shims without buffer_view still transfer byte-exact via read/write_local."""
    # Hide buffer_view completely on the shim class so hasattr(..., "buffer_view") is False.
    class LegacyShim:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "buffer_view":
                raise AttributeError(name)
            return getattr(self._inner, name)

    raw_a = roce_transport.FakeShim(qp=30)
    raw_b = roce_transport.FakeShim(qp=31)
    raw_a.open()
    raw_b.open()
    raw_a.peer = raw_b
    raw_b.peer = raw_a
    la = RoceLink(LegacyShim(raw_a), "sender", ring=True)
    lb = RoceLink(LegacyShim(raw_b), "receiver", ring=True)
    assert la._mr is None and lb._mr is None
    la.connect(lb.info)
    lb.connect(la.info)
    size = RING_PAYLOAD * 2 + 77
    src = _make_file(tmp_path, "legacy.bin", size)
    dst = tmp_path / "legacy_out.bin"
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert errs == [size]
    assert dst.read_bytes() == open(src, "rb").read()


def test_rocelink_closed_shim_translates_released_view_to_roce_unavailable():
    a, _b, la, _lb = _pair_links(ring=True)
    a.close()
    with pytest.raises(roce_transport.RoceUnavailable, match="closed"):
        la._ack_count()
    with pytest.raises(roce_transport.RoceUnavailable, match="closed"):
        la._write_u32(la._w_ack_off(), 0)


def test_rocelink_respects_fakeshim_subclass_read_and_write_local_hooks(tmp_path):
    """FakeShim subclasses that override read() or write_local() (e.g. test
    harnesses observing flag clears or injecting delayed acks) must not have
    their hooks bypassed by FakeShim's inherited buffer_view."""
    class HookedWriteShim(roce_transport.FakeShim):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.wrote_offs = []

        def write_local(self, off, data):
            self.wrote_offs.append(off)
            return super().write_local(off, data)

    class HookedReadShim(roce_transport.FakeShim):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.read_offs = []

        def read(self, off, n):
            self.read_offs.append((off, n))
            return super().read(off, n)

    tx = HookedReadShim(qp=40)
    rx = HookedWriteShim(qp=41)
    tx.open()
    rx.open()
    tx.peer = rx
    rx.peer = tx
    la = RoceLink(tx, "sender", buf_len=1 << 16)
    lb = RoceLink(rx, "receiver", buf_len=1 << 16)
    assert la._mr is None and lb._mr is None
    la.connect(lb.info)
    lb.connect(la.info)
    src = _make_file(tmp_path, "hook.bin", 4096)
    dst = tmp_path / "hook_out.bin"
    errs = _run_pair_transfer(la, lb, src, str(dst))
    assert errs == [4096]
    assert dst.read_bytes() == open(src, "rb").read()
    assert lb.flag_off in rx.wrote_offs
    assert (la.ack_off, 4) in tx.read_offs
