"""tbxdma_transport: the kernel ABI as pinned, detection from sysfs, framing,
and a Link over a pretend cable that follows the kernel's rules (tbxdma_sim),
including every way the cable can fail while the message still has to arrive
once."""
import errno
import hashlib
import json
import os
import socket
import struct
import threading
import zlib
from unittest.mock import Mock

import pytest

from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx

cable = tbxdma_sim.sim_cable


class Bg:
    """Run the peer's side in a thread; result() returns or raises what it did."""

    def __init__(self, fn, *args):
        self.out = self.err = None
        self.t = threading.Thread(target=self._run, args=(fn, args), daemon=True)
        self.t.start()

    def _run(self, fn, args):
        try:
            self.out = fn(*args)
        except BaseException as e:  # noqa: BLE001 - handed to the test thread
            self.err = e

    def result(self, timeout=10):
        self.t.join(timeout)
        assert not self.t.is_alive(), "the peer thread hung"
        if self.err:
            raise self.err
        return self.out


def pair(dev_a=None, dev_b=None, **kw):
    sa, sb = socket.socketpair()
    kw.setdefault("io_timeout_s", 0.2)
    kw.setdefault("sync_timeout_s", 0.5)
    kw.setdefault("min_cable_bytes", 0)  # these tests put every body on the cable; the default has its own test
    a, b = tbx.Link(sa, dev_a, initiator=True, **kw), tbx.Link(sb, dev_b, initiator=False, **kw)
    peer = Bg(b.handshake)
    a.handshake()
    peer.result()
    return a, b


def roundtrip(a, b, payload):
    peer = Bg(b.recv, 5)
    path = a.send(payload)
    assert peer.result() == payload
    return path


# ---- kernel ABI ----

def test_ioctl_numbers_and_layouts_match_the_upstream_header():
    # Printed by a C program built against boltlink's include/tb_xdma_uapi.h at a8e96d7.
    assert (tbx.IOCTL_INFO, tbx.IOCTL_SYNC, tbx.IOCTL_SEND, tbx.IOCTL_RECV, tbx.IOCTL_EXCHANGE) == (
        0x80285801, 0xC0085802, 0xC0185803, 0xC0185804, 0xC0185805)
    assert (tbx.INFO_FMT.size, tbx.SYNC_FMT.size, tbx.XFER_FMT.size) == (40, 8, 24)
    assert (tbx.FRAME_SIZE, tbx.POOL_FRAMES, tbx.BUF_SIZE, tbx.FLAG_FLUSH) == (4096, 128, 524288, 1)
    # A burst is 16 frames, as in upstream's one-way soak; the most it may be leaves two of the 128 posted buffers.
    assert (tbx.CHUNK_BYTES, tbx.MAX_CHUNK) == (65536, 126 * 4096)


class Map(bytearray):
    closed = False

    def close(self):
        self.closed = True


def fake_os():
    calls, maps, closed = [], {}, []

    def mapper(fd, length, flags, prot, offset=0):
        maps[offset] = Map(length)
        return maps[offset]

    def ioctl(fd, request, buf):
        calls.append((request, bytes(buf)))
        if request == tbx.IOCTL_INFO:
            buf[:] = tbx.INFO_FMT.pack(0, 40, 2, 10, 10, 4096, 524288, 1, 2, 1)
        if request == tbx.IOCTL_SYNC:
            buf[:] = tbx.SYNC_FMT.pack(0, 7)
        if request in (tbx.IOCTL_RECV, tbx.IOCTL_EXCHANGE):
            maps[tbx.BUF_SIZE][:5] = b"hello"
            buf[-8:] = struct.pack("=Q", 4321)  # elapsed_ns, filled by the kernel

    return calls, maps, closed, dict(opener=lambda path, flags: 9, ioctl=ioctl, mapper=mapper, closer=closed.append)


def test_device_speaks_the_pool_mode_ioctls():
    calls, maps, closed, os_ = fake_os()
    dev = tbx.Device("/dev/tb_xdma0", **os_)
    assert sorted(maps) == [0, tbx.BUF_SIZE] and all(len(m) == tbx.BUF_SIZE for m in maps.values())
    info = dev.info()
    assert (info["link_speed_gbps"], info["crc_errors"], info["overrun_errors"], info["peer_ready"]) == (40, 1, 2, 1)
    assert dev.sync(1500) == 7 and calls[-1] == (tbx.IOCTL_SYNC, tbx.SYNC_FMT.pack(1500, 0))
    dev.sync(10 ** 9)
    assert calls[-1][1] == tbx.SYNC_FMT.pack(tbx.MAX_TIMEOUT_MS, 0)
    dev.send(b"abc", 250)
    assert bytes(maps[0][:3]) == b"abc" and calls[-1] == (tbx.IOCTL_SEND, tbx.XFER_FMT.pack(0, 3, 1, 250, 0))
    assert dev.kernel_ns == 0
    assert dev.recv(5, 100) == b"hello" and calls[-1] == (tbx.IOCTL_RECV, tbx.XFER_FMT.pack(0, 5, 0, 100, 0))
    assert dev.kernel_ns == 4321
    assert dev.exchange(b"abcde", 300) == b"hello" and bytes(maps[0][:5]) == b"abcde"
    assert calls[-1] == (tbx.IOCTL_EXCHANGE, tbx.XFER_FMT.pack(0, 5, 1, 300, 0))
    for bad in (b"", bytes(tbx.BUF_SIZE + 1)):
        with pytest.raises(ValueError):
            dev.send(bad, 1)
        with pytest.raises(ValueError):
            dev.exchange(bad, 1)
    with pytest.raises(ValueError):
        dev.recv(0, 1)
    dev.close()
    assert closed == [9] and all(m.closed for m in maps.values())


def test_a_device_that_cannot_be_opened_is_unavailable_with_the_reason():
    def refuse(code):
        def opener(path, flags):
            raise OSError(code, os.strerror(code))
        return opener
    for code, words in ((errno.EBUSY, "another process holds it"), (errno.EACCES, "no permission"),
                        (errno.ENOENT, "no such device"), (errno.ENODEV, "peer is gone")):
        with pytest.raises(tbx.TbxdmaUnavailable, match=words):
            tbx.Device("/dev/tb_xdma0", opener=refuse(code))
    closed = []

    def no_map(*a, **k):
        raise OSError(errno.ENODEV, "mmap")
    with pytest.raises(tbx.TbxdmaUnavailable):
        tbx.Device("/dev/tb_xdma0", opener=lambda p, f: 4, mapper=no_map, closer=closed.append)
    assert closed == [4]


# ---- detection ----

def sysfs(tmp_path, params=None, devices=()):
    cls, par, dev = tmp_path / "class", tmp_path / "params", tmp_path / "dev"
    cls.mkdir(parents=True)
    dev.mkdir()
    if params is not None:
        par.mkdir()
        for k, v in params.items():
            (par / k).write_text(v + "\n")
    for d in devices:
        (cls / d).mkdir()
    return dict(sys_class=str(cls), sys_params=str(par), dev_dir=str(dev), system="Linux")


def test_detect_reads_sysfs_and_never_opens_the_device(tmp_path):
    assert tbx.detect(system="Darwin") == {"available": False, "reason": "tb_xdma is a Linux kernel module",
                                           "devices": []}
    assert tbx.detect(**sysfs(tmp_path / "a"))["reason"] == "tb_xdma module not loaded"
    params = {"hopid": "10", "e2e": "N", "rx_cached": "Y"}
    want = {"hopid": 10, "e2e": False, "rx_cached": True}
    got = tbx.detect(**sysfs(tmp_path / "b", params))
    assert got == {"available": False, "reason": "module loaded, no Thunderbolt peer running it", "devices": [],
                   "params": want}
    env = sysfs(tmp_path / "c", params, ["tb_xdma0", "tb_xdma1"])
    devs = [os.path.join(env["dev_dir"], n) for n in ("tb_xdma0", "tb_xdma1")]
    got = tbx.detect(access=lambda p, mode: False, **env)
    assert not got["available"] and got["reason"] == "no read/write access to " + ", ".join(devs)
    got = tbx.detect(access=lambda p, mode: p.endswith("1"), **env)
    assert got == {"available": True, "reason": "module loaded, 1 link(s)", "devices": devs[1:], "params": want}


def facts_for(available=True, reason="module loaded, 1 link(s)", **params):
    p = {"hopid": 10, "e2e": False, "rx_cached": True}
    p.update(params)
    return {"transports": {"tb_xdma": {"available": available, "reason": reason, "devices": [], "params": p}}}


def test_a_pair_is_eligible_only_when_both_ends_agree():
    assert tbx.pair_eligible(facts_for(), facts_for()) == {"eligible": True, "reason": "both ends have a tb_xdma link"}
    assert tbx.pair_eligible({}, facts_for())["reason"] == "a: agent does not report tb_xdma"
    got = tbx.pair_eligible(facts_for(), facts_for(False, "tb_xdma module not loaded"))
    assert got == {"eligible": False, "reason": "b: tb_xdma module not loaded"}
    got = tbx.pair_eligible(facts_for(e2e=True), facts_for())
    assert not got["eligible"] and got["reason"].startswith("e2e differs (a: True, b: False)")
    assert tbx.pair_eligible(facts_for(hopid=11), facts_for())["reason"].startswith("hopid differs")
    bare = {"transports": {"tb_xdma": {"available": True, "reason": "an agent that reports no parameters"}}}
    assert tbx.pair_eligible(bare, bare) == {"eligible": False, "reason": "a: module parameter hopid not reported"}
    got = tbx.pair_eligible(facts_for(), facts_for(e2e=None))
    assert got == {"eligible": False, "reason": "b: module parameter e2e not reported"}
    got = tbx.pair_eligible(facts_for(rx_cached=False), facts_for())
    assert got["eligible"] and got["warning"].startswith("rx_cached=0 on a")


# ---- --addr ----

def test_endpoint_parses_addr_or_refuses_it():
    assert tbx._endpoint("169.254.1.2:8123") == ("169.254.1.2", 8123)
    assert tbx._endpoint(":8123") == ("0.0.0.0", 8123)  # serve on every interface
    assert tbx._endpoint("[fe80::1]:8123") == ("fe80::1", 8123)
    assert tbx._endpoint("[fe80::1%eth0]:8123") == ("fe80::1%eth0", 8123)
    # A bare IPv6 address has no place for the port: rpartition once cut it at
    # its own last colon and bound host "fe80:" port 1.
    for bad in ("fe80::1", "::1", "host", "host:", "[fe80::1]", "[fe80::1",
                "[]:8123", "[fe80::1]x:8123", "h:99999", "h:0", "h:-1", "h:x"):
        with pytest.raises(ValueError):
            tbx._endpoint(bad)


# ---- framing ----

def test_a_head_round_trips_and_a_damaged_one_is_refused():
    raw = tbx.pack_head(tbx.DATA, 77, 3, 4096, 0xDEADBEEF, tbx.VIA_TBX)
    assert len(raw) == tbx.HEAD_LEN
    assert tbx.unpack_head(raw) == tbx.Head(tbx.DATA, tbx.VIA_TBX, 77, 3, 4096, 0xDEADBEEF)
    for i in (0, 8, 12, 20, 36, 60, 63):
        bad = bytearray(raw)
        bad[i] ^= 1
        with pytest.raises(tbx.FramingError):
            tbx.unpack_head(bytes(bad))
    for bad in (raw[:-1], raw + b"\0", tbx.pack_head(99, 1, 1), tbx.pack_head(tbx.DATA, 1, 1, tbx.MAX_MESSAGE + 1)):
        with pytest.raises(tbx.FramingError):
            tbx.unpack_head(bad)


# ---- the link over a working cable ----

def test_messages_of_every_size_cross_the_cable_in_order_both_ways():
    a, b = pair(*cable())
    assert a.tb_ok and b.tb_ok and a.path() == "tb_xdma" and a.epoch == b.epoch != 0
    payloads = [b"x", os.urandom(3), os.urandom(tbx.BUF_SIZE), os.urandom(2 * tbx.BUF_SIZE + 4097), b""]
    peer = Bg(lambda: [b.recv(5) for _ in payloads])
    assert [a.send(p) for p in payloads] == ["tb_xdma"] * 4 + ["tcp"]  # nothing to put on the cable for b""
    assert peer.result() == payloads
    assert a.stats["tb_messages"] == 4 and a.stats["tb_bytes"] == sum(map(len, payloads))
    assert roundtrip(b, a, b"back") == "tb_xdma" and a.stats["tb_failures"] == b.stats["tb_failures"] == 0
    a.close()
    assert a.device.closed


# ---- bursts, and which bodies take the cable ----

def test_a_whole_pool_in_one_send_would_lose_a_frame():
    # The reason a chunk is bounded: SEND does not pace itself and 128 receive buffers are posted.
    da, db = cable()
    da.send(os.urandom(tbx.BUF_SIZE), 100)  # 128 data frames and their sentinel, nobody reading
    assert db.overrun_errors == 1


def test_a_long_body_goes_in_bursts_that_stay_far_inside_the_posted_buffers():
    da, db = cable()
    a, b = pair(da, db)
    assert a.chunk == b.chunk == tbx.CHUNK_BYTES
    assert roundtrip(a, b, os.urandom(3 * tbx.BUF_SIZE + 5)) == "tb_xdma"
    # 16 data frames, their sentinel, and at most one earlier sentinel not yet read
    assert 16 <= db.high_water <= 18 and da.overrun_errors == db.overrun_errors == 0


def test_the_ends_settle_on_the_smaller_chunk_and_the_largest_allowed_still_fits():
    def linked(chunk_a, chunk_b):
        sa, sb = socket.socketpair()
        da, db = cable()
        kw = dict(io_timeout_s=0.5, sync_timeout_s=0.5, min_cable_bytes=0)
        a = tbx.Link(sa, da, initiator=True, chunk_bytes=chunk_a, **kw)
        b = tbx.Link(sb, db, initiator=False, chunk_bytes=chunk_b, **kw)
        peer = Bg(b.handshake)
        a.handshake()
        peer.result()
        return a, b
    a, b = linked(tbx.MAX_CHUNK, 8 * tbx.FRAME_SIZE)
    assert a.chunk == b.chunk == 8 * tbx.FRAME_SIZE and roundtrip(a, b, os.urandom(100000)) == "tb_xdma"
    assert b.device.high_water <= 10
    a, b = linked(tbx.MAX_CHUNK, tbx.MAX_CHUNK)
    assert roundtrip(a, b, os.urandom(3 * tbx.MAX_CHUNK + 1)) == "tb_xdma"
    assert b.device.high_water <= tbx.POOL_FRAMES and a.device.overrun_errors == b.device.overrun_errors == 0


def test_a_chunk_size_that_cannot_work_is_refused():
    for bad in (0, 1000, tbx.MAX_CHUNK + tbx.FRAME_SIZE):
        with pytest.raises(ValueError, match="chunk_bytes"):
            tbx.Link(socket.socketpair()[0], chunk_bytes=bad)
    ours, theirs = socket.socketpair()
    link = tbx.Link(ours, cable()[0], initiator=True)
    theirs.sendall(tbx.pack_head(tbx.HELLO, 0, 5, 1000, flags=tbx.HAS_TBX))
    with pytest.raises(tbx.FramingError, match="chunk of 1000 bytes"):
        link.handshake(1)


def test_a_body_of_one_frame_rides_the_socket_and_cable_false_keeps_any_body_there():
    assert tbx.Link(socket.socketpair()[0]).min_cable_bytes == tbx.FRAME_SIZE
    da, db = cable()
    a, b = pair(da, db, min_cable_bytes=tbx.FRAME_SIZE)
    probes = da.sent
    assert roundtrip(a, b, os.urandom(tbx.FRAME_SIZE)) == "tcp" and da.sent == probes
    assert roundtrip(a, b, os.urandom(tbx.FRAME_SIZE + 1)) == "tb_xdma"
    peer = Bg(b.recv, 5)
    assert a.send(os.urandom(50000), cable=False) == "tcp" and len(peer.result()) == 50000
    assert a.tb_ok and a.stats["tb_failures"] == 0


def test_the_pretend_cable_keeps_an_exchange_of_a_whole_pool_inside_its_window():
    # About the model, not the module: the bench's exchange leg runs on it at sizes up to the pool.
    da, db = cable()
    x, y = os.urandom(tbx.BUF_SIZE), os.urandom(tbx.BUF_SIZE - 3)
    peer = Bg(db.exchange, y + b"end", 2000)
    assert da.exchange(x, 2000) == y + b"end" and peer.result() == x
    # each end runs at most 16 frames ahead of what it has received
    assert max(da.high_water, db.high_water) <= 33 and da.overrun_errors == db.overrun_errors == 0


def test_a_caller_that_borrowed_the_device_can_fail_the_cable_and_resync_it():
    a, b = pair(*cable(), cooloff_s=1000)
    a.cable_failed("a transfer of its own went wrong")
    assert not a.tb_ok and roundtrip(a, b, os.urandom(5000)) == "tcp"
    peer = Bg(b.recv, 0.5)  # the peer answers a resync from inside recv()
    assert a.resync() is True
    with pytest.raises(tbx.LinkTimeout):
        peer.result()
    assert a.tb_ok and b.tb_ok and roundtrip(a, b, os.urandom(5000)) == "tb_xdma"
    lone, _ = pair(cable()[0], None)
    assert lone.resync() is False


# ---- the socket's settings ----

class CountingSocket:
    def __init__(self, sock):
        self.sock, self.writes = sock, []

    def sendall(self, data):
        self.writes.append(len(data))
        return self.sock.sendall(data)

    def __getattr__(self, name):
        return getattr(self.sock, name)


def test_a_small_tcp_message_is_one_write_and_the_socket_does_not_hold_small_writes_back():
    srv = socket.create_server(("127.0.0.1", 0))
    sa = socket.create_connection(srv.getsockname())
    sb, _ = srv.accept()
    srv.close()
    a, b = tbx.Link(CountingSocket(sa), initiator=True), tbx.Link(sb, initiator=False)
    for sock in (sa, sb):  # Nagle off: a head followed by its body is not held for the peer's delayed ACK
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
    peer = Bg(b.handshake)
    a.handshake()
    peer.result()
    assert roundtrip(a, b, b"x" * 1000) == "tcp" and a.sock.writes[-1] == tbx.HEAD_LEN + 1000
    assert roundtrip(a, b, bytes(tbx.INLINE_BYTES + 1)) == "tcp"
    assert a.sock.writes[-2:] == [tbx.HEAD_LEN, tbx.INLINE_BYTES + 1]
    a.close()
    b.close()


# ---- fallback at setup ----

def test_without_a_device_on_both_ends_the_link_is_tcp_and_says_why():
    dev, _ = cable()
    a, b = pair(dev, None)
    assert not a.tb_ok and a.tb_reason == "the peer has no tb_xdma device"
    assert not b.tb_ok and b.tb_reason == "no local tb_xdma device"
    assert roundtrip(a, b, os.urandom(70000)) == "tcp" and roundtrip(b, a, b"ok") == "tcp"
    assert dev.sent == 0 and a.stats["tcp_messages"] == 1


def test_a_sync_that_fails_at_setup_leaves_a_working_tcp_link():
    da, db = cable()
    da.fail_sync = True
    a, b = pair(da, db)
    assert not a.tb_ok and not b.tb_ok
    assert a.tb_reason == "failed: sync or probe: ETIMEDOUT" and b.tb_reason.startswith("failed: ")
    assert roundtrip(a, b, b"still here") == "tcp"


def test_a_cable_to_some_other_machine_is_not_trusted():
    da, db = cable()
    other, _ = cable()
    da.peer = other  # a's cable does not end at b: b never sees a's SYNC or probe
    a, b = pair(da, db)
    assert not a.tb_ok and not b.tb_ok and roundtrip(a, b, b"x" * 5000) == "tcp"


# ---- failures in the middle ----

def broken_then_delivered(a, b, payload):
    path = roundtrip(a, b, payload)
    assert path == "tcp" and not a.tb_ok and not b.tb_ok
    assert a.stats["tb_failures"] == 1 and b.stats["tb_failures"] == 1 and b.rx_seq == a.tx_seq == 1
    sent = a.device.sent
    assert roundtrip(a, b, payload) == "tcp" and a.device.sent == sent  # the cable is left alone now
    return a, b


def test_a_corrupted_chunk_is_caught_and_the_message_arrives_once_on_tcp():
    da, db = cable()
    a, b = pair(da, db)
    da.corrupt = 1
    a, b = broken_then_delivered(a, b, os.urandom(tbx.BUF_SIZE + 100))
    assert a.tb_reason == "failed: the peer did not confirm chunk 0"


def test_a_lost_transfer_runs_out_its_wait_and_falls_back():
    da, db = cable()
    a, b = pair(da, db)
    da.drop = 1
    a, b = broken_then_delivered(a, b, os.urandom(9000))
    assert a.tb_reason == "failed: send: ETIMEDOUT" and b.tb_reason == "failed: receive: ETIMEDOUT"


def test_a_stale_transfer_of_another_length_is_an_error_not_data():
    da, db = cable()
    a, b = pair(da, db)
    db.inject(b"left over from a run that died")
    a, b = broken_then_delivered(a, b, os.urandom(9000))
    assert b.tb_reason == "failed: receive: EIO"


def test_a_lost_confirmation_does_not_deliver_twice():
    da, db = cable()
    a, b = pair(da, db)
    db.drop = 1  # b receives the chunk; its confirmation never reaches a
    payload = os.urandom(5000)
    peer = Bg(b.recv, 5)
    assert a.send(payload) == "tb_xdma"  # b had every byte and said so on TCP
    assert peer.result() == payload and b.rx_seq == 1
    assert not a.tb_ok and b.tb_ok  # a saw the fault; b learns when a's next head asks for TCP
    assert roundtrip(a, b, b"next") == "tcp" and b.rx_seq == 2


def test_the_cable_comes_back_after_the_cooloff_with_a_fresh_sync():
    da, db = cable()
    a, b = pair(da, db, cooloff_s=1000)
    da.corrupt = 1
    assert roundtrip(a, b, os.urandom(5000)) == "tcp"
    assert roundtrip(a, b, b"cooling off") == "tcp" and a.stats["resyncs"] == 0
    a._retry_at = 0.0  # the cool-off has passed
    assert roundtrip(a, b, os.urandom(5000)) == "tb_xdma"
    assert a.tb_ok and b.tb_ok and a.stats["resyncs"] == 1 and a.tb_reason == "in use"


def test_resync_attempts_are_bounded():
    da, db = cable()
    a, b = pair(da, db, max_resyncs=1)
    da.corrupt = 1
    assert roundtrip(a, b, os.urandom(5000)) == "tcp"
    da.fail_sync = True
    for _ in range(3):
        a._retry_at = 0.0
        assert roundtrip(a, b, b"tcp from here on") == "tcp"
    assert a.stats["resyncs"] == 1 and not a.tb_ok


# ---- liveness ----

def test_a_ping_is_answered_from_inside_the_peers_wait_and_a_quiet_line_is_not_fatal():
    a, b = pair()
    peer = Bg(b.recv, 1.0)
    assert 0 <= a.ping() < 1.0
    with pytest.raises(tbx.LinkTimeout):
        peer.result()
    assert roundtrip(a, b, b"the link outlived a quiet wait") == "tcp"


def test_a_peer_that_does_not_answer_ends_the_link():
    a, b = pair()
    with pytest.raises(tbx.LinkTimeout):
        a.ping(timeout=0.1)
    with pytest.raises(tbx.LinkError, match="finished"):
        a.send(b"x")
    with pytest.raises(tbx.LinkError, match="finished"):
        a.recv(0.1)


def test_a_peer_that_closes_is_reported():
    a, b = pair()
    b.close()
    with pytest.raises(tbx.LinkError, match="closed"):
        a.recv(1)


# ---- the socket stream itself ----

def test_heads_that_do_not_belong_end_the_link():
    for raw in (lambda b: tbx.pack_head(tbx.DATA, b.epoch ^ 1, 1), lambda b: os.urandom(tbx.HEAD_LEN),
                lambda b: tbx.pack_head(tbx.DATA, b.epoch, 3), lambda b: tbx.pack_head(tbx.ACK, b.epoch, 1)):
        a, b = pair()
        b.sock.sendall(raw(b))
        with pytest.raises(tbx.FramingError):
            a.recv(1)


def test_a_tcp_payload_that_fails_its_checksum_ends_the_link():
    a, b = pair()
    b.sock.sendall(tbx.pack_head(tbx.DATA, b.epoch, 1, 4, zlib.crc32(b"good")) + b"evil")
    with pytest.raises(tbx.FramingError, match="checksum"):
        a.recv(1)


def test_a_message_sent_again_is_confirmed_again_and_handed_out_once():
    a, b = pair()
    one = tbx.pack_head(tbx.DATA, b.epoch, 1, 3, zlib.crc32(b"one")) + b"one"
    two = tbx.pack_head(tbx.DATA, b.epoch, 2, 3, zlib.crc32(b"two")) + b"two"
    b.sock.sendall(one + one + two)
    assert a.recv(1) == b"one" and a.recv(1) == b"two"
    acks = [tbx.unpack_head(b._recv_exact(tbx.HEAD_LEN, None)) for _ in range(3)]
    assert [(h.kind, h.seq) for h in acks] == [(tbx.ACK, 1), (tbx.ACK, 1), (tbx.ACK, 2)]


def test_only_a_holder_of_the_token_gets_a_link():
    def both(key_a, key_b):
        sa, sb = socket.socketpair()
        peer = Bg(tbx.authenticate, sb, key_b, False, 2.0)
        try:
            tbx.authenticate(sa, key_a, True, 2.0)
        finally:
            peer_error = None
            try:
                peer.result()
            except tbx.LinkError as e:
                peer_error = e
        return peer_error
    assert both("secret", "secret") is None
    with pytest.raises(tbx.LinkError, match="does not hold"):
        both("secret", "other")
    with pytest.raises(tbx.LinkError, match="no cluster token"):
        tbx.authenticate(socket.socketpair()[0], None, True)


# ---- files ----

@pytest.mark.parametrize("size", [0, 1_000_001])
def test_a_file_crosses_whole_with_its_digest_confirmed(tmp_path, monkeypatch, size):
    monkeypatch.setattr(tbx, "FILE_PART", 300000)
    src, dst = tmp_path / "slot.bin", tmp_path / "out" / "slot.bin"
    dst.parent.mkdir()
    src.write_bytes(os.urandom(size))
    a, b = pair(*cable())
    peer = Bg(tbx.recv_file, b, str(dst))
    sent = tbx.send_file(a, str(src))
    got = peer.result()
    assert dst.read_bytes() == src.read_bytes() and os.listdir(dst.parent) == ["slot.bin"]
    assert sent["sha256"] == got["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (sent["bytes"], sent["sha_verified"], sent["path"], got["path"]) == (size, True, "tb_xdma", "tb_xdma")


@pytest.mark.parametrize("header", [b'{"bytes": -1}', b'{"bytes": false}', b'{"bytes": 0.5}',
                                   b'{"bytes": "0"}', b'{}', b'[]', b'not-json'])
def test_an_invalid_file_size_leaves_the_previous_checkpoint_intact(tmp_path, header):
    path = tmp_path / "slot.bin"
    path.write_bytes(b"previous checkpoint")
    link = Mock()
    link.recv.side_effect = [header]  # a bad announcement must not read another message or acknowledge one
    with pytest.raises(tbx.FramingError, match="file size"):
        tbx.recv_file(link, str(path))
    link.recv.assert_called_once()
    link.send.assert_not_called()
    assert path.read_bytes() == b"previous checkpoint" and list(tmp_path.iterdir()) == [path]


def test_a_file_that_arrives_wrong_leaves_nothing_behind(tmp_path):
    a, b = pair()
    dst = tmp_path / "slot.bin"
    peer = Bg(tbx.recv_file, b, str(dst))
    a.send(json.dumps({"bytes": 10}).encode())
    a.send(b"x" * 11)
    with pytest.raises(tbx.FramingError):
        peer.result()
    assert os.listdir(tmp_path) == []


# ---- what the rest of the package shows ----

def test_facts_probe_and_the_links_table_carry_tb_xdma(monkeypatch):
    from omarchy_cluster import cli, facts, probe
    monkeypatch.setattr(tbx, "detect", lambda: {"available": False, "reason": "stub", "devices": []})
    assert facts.transports()["tb_xdma"] == {"available": False, "reason": "stub", "devices": []}
    assert "mcdma" in facts.transports()
    pair_ = probe.pair_transports(facts_for(), facts_for(e2e=True))
    assert pair_["tb_xdma"]["eligible"] is False and "mcdma" in pair_
    table = cli.links_table({"pairs": [{"a": "m1", "b": "m2", "routes": [],
                                        "tb_xdma": tbx.pair_eligible(facts_for(), facts_for(rx_cached=False))}]})
    assert "  tb_xdma: eligible (both ends have a tb_xdma link)" in table
    assert "rx_cached=0 on b" in table
