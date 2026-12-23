"""The Link under faults injected frame by frame on the pretend cable: a lost,
repeated, cut, damaged or misplaced frame, a wait that runs out, a peer that
goes quiet. Whatever the cable does, a message arrives once, in order and
intact, or the link ends; no wait is unbounded; and when the faults stop the
cable comes back through SYNC. Also: the link adds no copy of its own."""
import os
import random
import socket
import time
import zlib

import pytest

from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_transport import Bg, pair, roundtrip

FRAME = tbx.FRAME_SIZE


def once(fault, min_frames=4):
    """Apply ``fault`` to the first transfer of at least ``min_frames`` data frames, then stand aside."""
    state = {"done": False}

    def mangle(frames, n):
        if state["done"] or len(frames) - 1 < min_frames:
            return frames
        state["done"] = True
        return fault(frames)
    return mangle


FAULTS = {
    "a frame lost in the middle": lambda f: f[:2] + f[3:],
    "a frame delivered twice": lambda f: f[:3] + [f[2]] + f[3:],
    "the last data frame cut short": lambda f: f[:-2] + [f[-2][:-8], f[-1]],
    "one byte damaged": lambda f: f[:1] + [bytes([f[1][0] ^ 1]) + f[1][1:]] + f[2:],
    "two frames in the wrong order": lambda f: [f[0], f[2], f[1]] + f[3:],
    "everything after the first frame lost": lambda f: f[:1],
    "the whole transfer lost": lambda f: [],
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_one_bad_transfer_costs_a_fallback_and_nothing_else(name):
    da, db = tbxdma_sim.sim_cable()
    a, b = pair(da, db, cooloff_s=1000)
    da.mangle = once(FAULTS[name])
    payload = os.urandom(3 * tbx.CHUNK_BYTES + 100)
    t0 = time.monotonic()
    assert roundtrip(a, b, payload) == "tcp"  # roundtrip() checks the peer got exactly these bytes
    assert time.monotonic() - t0 < 5 and (a.tx_seq, b.rx_seq) == (1, 1)
    assert a.stats["tb_failures"] == 1 and b.stats["tb_failures"] == 1 and not a.tb_ok and not b.tb_ok
    peer = Bg(b.recv, 0.5)  # the peer answers the resync from inside recv()
    assert a.resync() is True
    with pytest.raises(tbx.LinkTimeout):
        peer.result()
    again = os.urandom(3 * tbx.CHUNK_BYTES + 100)
    assert roundtrip(a, b, again) == "tb_xdma" and roundtrip(b, a, payload) == "tb_xdma"
    assert da.overrun_errors == db.overrun_errors == 0


def test_a_damaged_confirmation_fails_the_cable_but_the_message_is_not_sent_twice():
    da, db = tbxdma_sim.sim_cable()
    a, b = pair(da, db, cooloff_s=1000)
    db.mangle = once(lambda f: [bytes([f[0][0] ^ 1]) + f[0][1:], f[1]], min_frames=1)  # b's 64-byte chunk answer
    payload = os.urandom(5000)
    peer = Bg(b.recv, 5)
    assert a.send(payload) == "tb_xdma"  # b had every byte and said so on the socket
    assert peer.result() == payload and (a.tx_seq, b.rx_seq) == (1, 1)
    assert not a.tb_ok and a.tb_reason == "failed: the peer did not confirm chunk 0"
    assert roundtrip(a, b, b"next") == "tcp" and b.rx_seq == 2


def test_a_sender_that_goes_quiet_mid_message_ends_in_an_error_not_a_hang():
    da, db = tbxdma_sim.sim_cable()
    a, b = pair(da, db)
    body = os.urandom(3 * tbx.CHUNK_BYTES)
    a.sock.sendall(tbx.pack_head(tbx.DATA, a.epoch, 1, len(body), zlib.crc32(body), tbx.VIA_TBX))
    da.send(body[:tbx.CHUNK_BYTES], 100)  # one chunk of three, then nothing more, then the socket goes
    peer = Bg(b.recv, 5)
    deadline = time.monotonic() + 20
    while b.stats["tb_failures"] == 0 and time.monotonic() < deadline:
        time.sleep(0.02)  # b reads the chunk, answers it, and runs out its wait for the next
    assert b.stats["tb_failures"] == 1 and not b.tb_ok and b.tb_reason == "failed: receive: ETIMEDOUT"
    a.sock.close()
    t0 = time.monotonic()
    with pytest.raises(tbx.LinkError):
        peer.result(5)
    assert time.monotonic() - t0 < 5 and b.rx_seq == 0  # nothing was handed out as a message


def chaos(rng, on):
    """A mangle that, while ``on`` holds, hits about one transfer in seven with a random fault."""
    def mangle(frames, n):
        if not on[0] or rng.random() > 0.15:
            return frames
        data = frames[:-1]
        kind = rng.choice(("lose", "drop", "repeat", "damage", "cut"))
        if kind == "lose" or not data:
            return []
        i = rng.randrange(len(data))
        if kind == "drop":
            return data[:i] + data[i + 1:] + frames[-1:]
        if kind == "repeat":
            return data[:i + 1] + data[i:] + frames[-1:]
        if kind == "damage":
            return data[:i] + [bytes([data[i][0] ^ 0x80]) + data[i][1:]] + data[i + 1:] + frames[-1:]
        return data[:-1] + [data[-1][:max(1, len(data[-1]) - 8)]] + frames[-1:]
    return mangle


@pytest.mark.parametrize("seed", range(6))
def test_under_random_faults_every_message_arrives_once_in_order_and_intact(seed):
    rng, on = random.Random(seed), [True]
    da, db = tbxdma_sim.sim_cable()
    a, b = pair(da, db, cooloff_s=0, max_resyncs=10 ** 6, io_timeout_s=0.05, sync_timeout_s=0.5)
    da.mangle, db.mangle = chaos(random.Random(seed * 2 + 1), on), chaos(random.Random(seed * 2 + 2), on)
    sizes = (0, 1, 100, FRAME, FRAME + 1, tbx.CHUNK_BYTES, 70000, 200000)
    paths, t0 = [], time.monotonic()
    for i in range(40):
        src, dst = (a, b) if rng.random() < 0.5 else (b, a)
        payload = os.urandom(rng.choice(sizes))
        peer = Bg(dst.recv, 15)
        paths.append((src.send(payload), len(payload)))
        assert peer.result(20) == payload, "message %d" % i
    assert time.monotonic() - t0 < 120
    assert (a.tx_seq, b.tx_seq) == (b.rx_seq, a.rx_seq) and a.tx_seq + b.tx_seq == 40
    # faults struck: some body that should have crossed the cable went by TCP ...
    fell = [i for i, (path, size) in enumerate(paths) if path == "tcp" and size]
    assert fell and a.stats["tb_failures"] + b.stats["tb_failures"] > 0
    # ... and the cable came back while they were still striking: a later body crossed it
    assert any(path == "tb_xdma" for path, _ in paths[fell[0] + 1:])
    on[0] = False  # the faults stop: with no cool-off the next sends resync and the cable is in use again
    after = [roundtrip(a, b, os.urandom(70000)) for _ in range(3)] + [roundtrip(b, a, os.urandom(70000))]
    assert after[-2:] == ["tb_xdma", "tb_xdma"] and a.tb_ok and b.tb_ok


# ---- copies ----

class Recording(tbxdma_sim.SimDevice):
    """Notes what the Link hands the device: the object behind each buffer, not a copy of it."""

    def __init__(self):
        super().__init__()
        self.sent_from, self.received_into = [], []

    def send(self, data, timeout_ms):
        if len(data) > tbx.HEAD_LEN:
            self.sent_from.append((type(data), getattr(data, "obj", None)))
        return super().send(data, timeout_ms)

    def recv_into(self, dest, timeout_ms):
        self.received_into.append(dest.obj)
        return super().recv_into(dest, timeout_ms)


def test_the_link_copies_a_cable_body_once_each_way_and_never_on_its_own():
    da, db = Recording(), Recording()
    da.peer, db.peer = db, da
    a, b = pair(da, db)
    payload = os.urandom(3 * tbx.CHUNK_BYTES + 500)
    peer = Bg(b.recv, 5)
    assert a.send(payload) == "tb_xdma"
    got = peer.result()
    assert got == payload and isinstance(got, bytearray)
    # send: every chunk handed to the device is a window on the caller's own bytes
    assert len(da.sent_from) == 4 and all(kind is memoryview and obj is payload for kind, obj in da.sent_from)
    # receive: every chunk was written straight into the bytearray the caller got back
    assert len(db.received_into) == 4 and all(obj is got for obj in db.received_into)


def test_the_real_device_reads_through_a_window_it_lets_go_of_before_closing():
    import mmap
    maps = []

    def mapper(fd, length, flags, prot, offset=0):
        maps.append(mmap.mmap(-1, length))
        return maps[-1]

    def ioctl(fd, request, buf):
        if request == tbx.IOCTL_RECV:
            maps[1][:5] = b"hello"

    dev = tbx.Device("/dev/tb_xdma0", opener=lambda path, flags: 7, ioctl=ioctl, mapper=mapper, closer=lambda fd: None)
    dest = bytearray(5)
    dev.recv_into(memoryview(dest), 100)
    assert dest == b"hello"
    dev.send(memoryview(b"abcdef")[1:4], 100)  # a window is written into the pool without becoming bytes first
    assert maps[0][:3] == b"bcd"
    closed = []
    dev._closer = closed.append
    dev.close()  # a mapping with a window still on it would refuse: BufferError
    assert all(m.closed for m in maps) and closed == [7]
    dev.close()  # and closing twice is nothing
    assert closed == [7]


def test_a_device_gives_its_descriptor_back_even_when_a_mapping_will_not_close():
    class Stuck(bytearray):
        def close(self):
            raise BufferError("cannot close exported pointers exist")

    closed = []
    dev = tbx.Device("/dev/tb_xdma0", opener=lambda path, flags: 7, ioctl=lambda *a: None,
                     mapper=lambda fd, n, flags, prot, offset=0: Stuck(n), closer=closed.append)
    dev.close()
    assert closed == [7] and dev.fd is None  # the kernel's one-opener slot is free again


def test_a_tcp_body_is_read_into_place_and_any_bytes_like_payload_is_sent_as_it_is():
    a, b = pair()
    for payload in (bytearray(os.urandom(70000)), memoryview(os.urandom(3000)), os.urandom(tbx.INLINE_BYTES + 9)):
        peer = Bg(b.recv, 5)
        assert a.send(payload) == "tcp"
        got = peer.result()
        assert isinstance(got, bytearray) and got == bytes(payload)
    s1, s2 = socket.socketpair()
    with pytest.raises(TypeError):
        tbx.Link(s1).send("text is not bytes")
    s2.close()
