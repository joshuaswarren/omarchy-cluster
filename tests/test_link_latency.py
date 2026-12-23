"""A receiver that is late. Nothing is wrong with the cable or the network:
the node at the other end is slower, or still computing, and reaches
``recv()`` after the sender has started.

The link's device waits are short on purpose (a receive busy-polls a CPU),
so a sender that sat in one while its receiver was elsewhere used to see it
run out and take that for a dead cable: the cable was dropped for a cool-off,
a retry was spent, and a long body went by TCP, with not one frame lost. In a
cluster of unlike machines the slow one is late every time.

All of it runs on the pretend cable (``tbxdma_sim``) and, for the last tests,
the four pretend nodes of ``tests/hetero.py``. No clock decides an outcome.
The receiver is held back until the sender, having written its head, waits
on its socket for an answer: with the ping that is the first thing it does,
and without it the device calls come first. A device wait that would have to
sit out its timeout while the receiver is held ends at once in the error the
timeout ends in, and is counted.
"""
import errno
import os
import select
import socket
import threading
import time
import zlib

import pytest

from hetero import Cluster, Relay, lap
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_transport import Bg

OPEN = []  # links made by held_pair, closed after each test


@pytest.fixture(autouse=True)
def close_what_was_opened():
    yield
    while OPEN:
        try:
            OPEN.pop().close()
        except (OSError, tbx.LinkError):
            pass


class Watching:
    """A link's socket that says when its owner next waits on it for something to read (``Link`` selects on
    its socket before every read, and select asks for the descriptor)."""

    def __init__(self, sock):
        self._sock, self.reading = sock, threading.Event()

    def fileno(self):
        self.reading.set()
        return self._sock.fileno()

    def __getattr__(self, name):
        return getattr(self._sock, name)


def starved(dev):
    """Whether a receive on ``dev`` would have to sit out its timeout: the other end's owner is held back from
    ``recv()``, so nothing more can arrive, and no data frame is waiting. A flush sentinel left behind by an
    earlier transfer is not data: a receive skips it and goes on waiting."""
    with dev._cv:
        return dev.hold.is_set() and all(frame is tbxdma_sim.FLUSH for frame in dev._q)


class Held(tbxdma_sim.SimDevice):
    """One end of the pretend cable while the other end's owner is held back
    from ``recv()``. A receive that would sit out its whole timeout meanwhile
    ends at once in ETIMEDOUT, which is how that wait ends, and is counted in
    ``ran_out``."""

    def __init__(self):
        super().__init__()
        self.hold, self.ran_out = threading.Event(), 0

    def recv(self, nbytes, timeout_ms):
        if starved(self):
            self.ran_out += 1
            raise OSError(errno.ETIMEDOUT, "the tb_xdma wait ran out")
        return super().recv(nbytes, timeout_ms)


def held_pair(**kw):
    """Two links on one pretend cable whose two ends can each be held; device waits long enough that a
    busy machine is not a fault."""
    da, db = Held(), Held()
    da.peer, db.peer = db, da
    sa, sb = socket.socketpair()
    kw = dict({"io_timeout_s": 2.0, "sync_timeout_s": 5.0, "cooloff_s": 1000.0, "min_cable_bytes": 0}, **kw)
    a, b = tbx.Link(sa, da, initiator=True, **kw), tbx.Link(sb, db, initiator=False, **kw)
    OPEN.extend((a, b))
    peer = Bg(b.handshake)
    a.handshake()
    peer.result(30)
    assert a.tb_ok and b.tb_ok
    return a, b, da, db


def to_a_late_receiver(tx, rx, payload, hold=None, **send_kw):
    """``tx`` sends; ``rx`` reaches ``recv()`` only once the sender has written its head and is waiting on its
    socket for an answer. Whatever the sender does to the device before it asks the socket for anything, it
    has done by then, against a receiver that was not there. Returns (the path the body took, what arrived)."""
    if not isinstance(tx.sock, Watching):
        tx.sock = Watching(tx.sock)
    tx.sock.reading.clear()
    if hold is not None:
        hold.hold.set()
    sending = Bg(lambda: tx.send(payload, **send_kw))
    assert tx.sock.reading.wait(60), "the sender never waited for an answer"
    assert select.select([rx.sock], [], [], 60)[0], "the sender's head never reached the receiver"
    if hold is not None:
        hold.hold.clear()
    got = bytes(rx.recv(60))
    return sending.result(60), got


@pytest.mark.parametrize("size", [1, 5000, tbx.CHUNK_BYTES, 3 * tbx.CHUNK_BYTES + 100, 1 << 20])
def test_a_receiver_late_to_recv_costs_the_cable_nothing(size):
    a, b, da, db = held_pair()
    for tx, rx, dev in ((a, b, da), (b, a, db), (a, b, da)):
        body = os.urandom(size)
        path, got = to_a_late_receiver(tx, rx, body, hold=dev)
        assert (path, got == body) == ("tb_xdma", True)
        assert dev.ran_out == 0  # the sender sat in no device wait while its receiver was elsewhere
    for link in (a, b):
        assert link.tb_ok and link.tb_reason == "in use" and link.stats["tb_failures"] == 0
        assert link.stats["resyncs"] == 0 and link.stats["tcp_messages"] == 0
    assert (a.tx_seq, b.rx_seq, b.tx_seq, a.rx_seq) == (2, 2, 1, 1)
    assert da.overrun_errors == db.overrun_errors == 0


def test_nothing_is_put_on_the_cable_for_a_receiver_that_never_comes_and_the_wait_is_the_sends_own():
    a, b, da, db = held_pair(io_timeout_s=0.1)
    sent, waiting, t0 = da.sent, len(db._q), time.monotonic()
    with pytest.raises(tbx.LinkTimeout):
        a.send(os.urandom(70000), timeout=0.5)  # the wait is at least three device waits and a second: 1.3 s
    took = time.monotonic() - t0
    assert 1.2 < took < 30
    assert da.sent == sent and len(db._q) == waiting  # no transfer was started: nothing new sits in b's ring
    with pytest.raises(tbx.LinkError, match="finished"):
        a.send(b"x")  # unconfirmed in its time: the link is over, as it was before for a confirmation that never came


class Counting:
    """A link's socket that keeps the size of every write."""

    def __init__(self, sock):
        self._sock, self.writes = sock, []

    def sendall(self, data):
        self.writes.append(len(data))
        return self._sock.sendall(data)

    def __getattr__(self, name):
        return getattr(self._sock, name)


def test_only_a_body_for_the_cable_is_asked_about_and_the_question_rides_with_the_head():
    a, b, da, db = held_pair(min_cable_bytes=tbx.FRAME_SIZE)
    a.sock = Counting(a.sock)

    def go(body, **kw):
        peer = Bg(b.recv, 30)
        path = a.send(body, **kw)
        assert bytes(peer.result(30)) == body
        return path

    assert go(os.urandom(70000)) == "tb_xdma"
    assert a.sock.writes == [2 * tbx.HEAD_LEN]  # a ping and the head, one write; the body is on the cable
    del a.sock.writes[:]
    assert go(b"x" * 1000) == "tcp" and a.sock.writes == [tbx.HEAD_LEN + 1000]  # too small for the cable
    del a.sock.writes[:]
    assert go(os.urandom(70000), cable=False) == "tcp" and a.sock.writes == [tbx.HEAD_LEN, 70000]  # kept off it
    assert a.stats["tb_failures"] == b.stats["tb_failures"] == 0


def test_a_sender_that_does_not_ask_first_is_still_received():
    """The wire is unchanged for a peer built before this: a head with no ping ahead of it is taken as before."""
    a, b, da, db = held_pair()
    body = os.urandom(5000)
    peer = Bg(b.recv, 30)
    a.sock.sendall(tbx.pack_head(tbx.DATA, a.epoch, 1, len(body), zlib.crc32(body), tbx.VIA_TBX))
    da.send(body, 2000)
    want = tbx.pack_head(tbx.CHUNK_ACK, a.epoch, 1, 0, zlib.crc32(body))
    assert da.recv(tbx.HEAD_LEN, 2000) == want
    assert bytes(peer.result(30)) == body and b.rx_seq == 1 and b.tb_ok
    ack = tbx.unpack_head(a._recv_exact(tbx.HEAD_LEN, time.monotonic() + 30))
    assert (ack.kind, ack.seq, ack.crc) == (tbx.ACK, 1, zlib.crc32(body))


def test_a_receiver_whose_side_of_the_cable_is_out_still_answers_and_asks_for_tcp():
    """The answer to the ping says the receiver is reading, not that its cable is usable: it refuses the cable
    for this body in its next breath. The sender finds that out as it did before, after one device wait."""
    a, b, da, db = held_pair(io_timeout_s=0.2)
    b.cable_failed("pulled by the test")
    body = os.urandom(70000)
    path, got = to_a_late_receiver(a, b, body, hold=da)
    assert (path, got == body) == ("tcp", True) and da.ran_out == 0
    assert not a.tb_ok and a.stats["tb_failures"] == 1 and (a.tx_seq, b.rx_seq) == (1, 1)


def test_a_real_fault_after_a_late_start_is_still_a_fault():
    """Waiting for the receiver hides nothing: a frame lost once it is there fails the cable as before."""
    a, b, da, db = held_pair(io_timeout_s=0.2)
    da.drop = 1
    body = os.urandom(70000)
    path, got = to_a_late_receiver(a, b, body, hold=da)
    assert (path, got == body) == ("tcp", True)
    assert a.stats["tb_failures"] == 1 and b.stats["tb_failures"] == 1 and (a.tx_seq, b.rx_seq) == (1, 1)


# ---- the four pretend nodes: every stage of the ring late in its turn ----

@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def hold_device(dev):
    """Make one of the pretend cluster's own devices holdable, as ``Held`` is."""
    dev.hold, dev.ran_out, real = threading.Event(), 0, dev.recv

    def recv(nbytes, timeout_ms):
        if starved(dev):
            dev.ran_out += 1
            raise OSError(errno.ETIMEDOUT, "the tb_xdma wait ran out")
        return real(nbytes, timeout_ms)

    dev.recv = recv
    return dev


def test_round_the_four_node_ring_with_every_receiver_late_each_hop_keeps_its_own_transport(cluster):
    nodes, links = cluster.probe()
    order = next(c for c in ld.check(nodes, links)["checks"] if c["check"] == "ring")["order"]
    for dev in cluster.devices.values():
        hold_device(dev)
    relay = Relay(cluster, links)
    try:
        for lap_no in range(3):
            token, paths = os.urandom(200000), []
            data = token
            for i, src in enumerate(order):
                dst = order[(i + 1) % len(order)]
                pair = relay.pair(src, dst)
                tx, rx = pair.links[src], pair.links[dst]
                path, data = to_a_late_receiver(tx, rx, data + b"|" + src.encode(), hold=cluster.devices.get(src)
                                                if tx.device is not None else None)
                paths.append((frozenset((src, dst)), path))
            assert data == lap(order, token)
            cabled = frozenset(("m5", "m2max"))
            assert dict(paths)[cabled] == "tb_xdma" and all(p == "tcp" for k, p in paths if k != cabled), (lap_no, paths)
        for pair in relay.pairs.values():
            for link in pair.links.values():
                assert link.stats["tb_failures"] == 0 and link.stats["resyncs"] == 0
        assert [dev.ran_out for dev in cluster.devices.values()] == [0, 0]
        both = relay.pair("m5", "m2max").links
        assert both["m5"].tb_ok and both["m2max"].tb_ok
    finally:
        relay.close()
