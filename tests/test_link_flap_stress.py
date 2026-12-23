"""The BoltLink link under a cable that comes and goes, and one that loses
frames: seeded and swept, with nothing asserted that depends on how long a
thread took.

A pulled cable is modelled as the module does it (tbxdma_sim: every call
answers ENODEV, a waiting call at once, and the cable that comes back is a new
device), so a flap costs no timeout here and these runs are the same every
time. Frame loss does cost a device wait per lost transfer; there only what
holds whatever the timing is asserted: every message arrives once, in order
and intact, and the link lives. No hardware is involved."""
import itertools
import os
import random
import socket
import time

import pytest

from hetero import Cable
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_transport import Bg

SIZES = (0, 1, 100, tbx.FRAME_SIZE, tbx.FRAME_SIZE + 1, tbx.CHUNK_BYTES, 70000, 200000)


class Wire:
    """A tb_xdma cable between two links that can be pulled and put back. What comes back is a new cable with
    new devices; each link gets its end of it from ``opener``, as connect_link's ``reopen`` gets a link its
    new /dev/tb_xdmaN."""

    def __init__(self):
        self.cable, self.out = Cable(), False

    def pull(self):
        self.cable.pull()
        self.out = True

    def back(self):
        self.cable, self.out = Cable(), False

    def opener(self, end):
        return lambda: None if self.out else self.cable.ends[end]


def links(wire, clock_a=time.monotonic, **kw):
    """Two handshaken links over ``wire`` and a socket pair. ``clock_a`` is the first link's clock."""
    sa, sb = socket.socketpair()
    kw.setdefault("io_timeout_s", 2.0)  # long enough that only an injected fault runs a device wait out
    kw.setdefault("sync_timeout_s", 5.0)
    a = tbx.Link(sa, wire.cable.ends[0], initiator=True, reopen=wire.opener(0), clock=clock_a, **kw)
    b = tbx.Link(sb, wire.cable.ends[1], initiator=False, reopen=wire.opener(1), **kw)
    answering = Bg(b.handshake, 60)
    assert a.handshake(60) and answering.result(120)
    return a, b


def carry(src, dst, payload, **kw):
    """One message from ``src`` to ``dst``; returns the path it took once the receiver has exactly these bytes."""
    receiving = Bg(dst.recv, 60)
    path = src.send(payload, **kw)
    assert receiving.result(120) == payload
    return path


def in_step(a, b):
    return (a.tx_seq, b.tx_seq) == (b.rx_seq, a.rx_seq)


# ---- a cable that comes and goes ----

@pytest.mark.parametrize("seed", range(6))
def test_a_link_follows_its_cable_through_any_number_of_pulls(seed):
    """300 messages each way at random while the cable is pulled and put back at random. Each time it is back
    the link takes the new device with one SYNC, and while it is out the link asks nothing of its peer."""
    rng, wire = random.Random(seed), Wire()
    a, b = links(wire, cooloff_s=0, max_resyncs=10 ** 6)
    returns, taken, waiting = 0, 0, False  # times the cable came back; times a body first crossed a new one
    for i in range(300):
        if rng.random() < 0.12:
            if wire.out:
                wire.back()
                returns, waiting = returns + 1, True
            else:
                wire.pull()
                waiting = False  # a cable that came and went before a body needed it was never taken
        src, dst = (a, b) if rng.random() < 0.5 else (b, a)
        payload = os.urandom(rng.choice(SIZES))
        path = carry(src, dst, payload)
        assert in_step(a, b), "message %d" % i
        if wire.out or len(payload) <= tbx.FRAME_SIZE:
            assert path == "tcp", "message %d" % i  # no cable, or a body that rides the socket whatever the cable
        elif path == "tb_xdma" and waiting:
            taken, waiting = taken + 1, False
    if wire.out:
        wire.back()
        returns, waiting = returns + 1, True
    # with the cable in for good, a body of each end crosses it within two sends: one to find the old device
    # dead if that end had not yet, one that opens the new device and SYNCs
    for src, dst in ((a, b), (b, a)):
        paths = [carry(src, dst, os.urandom(70000)) for _ in range(2)]
        assert paths[-1] == "tb_xdma"
    taken += waiting
    assert returns >= 10 and 0 < taken <= returns
    # one SYNC and one newly opened device on each end for each cable that was taken, and nothing for the pulls:
    # a link that looked for its device while the cable was out spent no retry and sent its peer no request
    assert a.stats["resyncs"] + b.stats["resyncs"] == taken
    assert a.stats["reopens"] == b.stats["reopens"] == taken
    assert a.tb_ok and b.tb_ok and in_step(a, b) and a.tx_seq + b.tx_seq == 304
    for link in (a, b):
        link.close()


def test_a_cable_pulled_at_any_device_call_of_a_message_costs_the_cable_and_never_the_message():
    """A four-chunk body, with the cable going at the n-th device call the two ends make for it, for every n.
    A call that was waiting when the cable went gives up at once, so no n costs a timeout."""
    wire = Wire()
    a, b = links(wire, cooloff_s=0, max_resyncs=10 ** 6)
    body = os.urandom(3 * tbx.CHUNK_BYTES + 5000)
    before = wire.cable.calls
    assert carry(a, b, body) == "tb_xdma"
    calls = wire.cable.calls - before
    assert calls == 16  # each chunk: the sender's SEND and its RECV of the answer, the receiver's RECV and its SEND
    paths = []
    for n in range(1, calls + 2):  # every call of the message, and one after its last
        wire.cable.pull_on = wire.cable.calls + n
        t0 = time.monotonic()
        paths.append(carry(a, b, body))
        assert in_step(a, b) and time.monotonic() - t0 < 60, "call %d" % n
        if n <= calls:
            assert wire.cable.ends[0].gone, "call %d" % n
        wire.pull()  # the one past the last never came: pull it by hand so that every round ends the same way
        wire.back()
        again = [carry(a, b, body) for _ in range(2)]
        assert again[-1] == "tb_xdma", "call %d: the new cable was not taken" % n
    # pulled before the receiver confirmed the last chunk, the body went again on the socket; the round whose
    # cable outlived the message carried it
    assert paths[0] == "tcp" and paths[-1] == "tb_xdma" and set(paths) == {"tcp", "tb_xdma"}
    assert a.stats["reopens"] == b.stats["reopens"] == calls + 1
    for link in (a, b):
        link.close()


def test_a_link_without_an_opener_stays_on_tcp_after_a_pull_and_asks_its_peer_nothing():
    wire = Wire()
    sa, sb = socket.socketpair()
    a = tbx.Link(sa, wire.cable.ends[0], initiator=True, cooloff_s=0)
    b = tbx.Link(sb, wire.cable.ends[1], initiator=False, cooloff_s=0)
    answering = Bg(b.handshake)
    assert a.handshake() and answering.result(60)
    wire.pull()
    wire.back()
    assert [carry(a, b, os.urandom(70000)) for _ in range(5)] == ["tcp"] * 5
    assert a.tb_reason == "failed: send: ENODEV" and b.tb_reason == "failed: receive: ENODEV"
    assert a.stats["resyncs"] == 0 and a.stats["tb_failures"] == b.stats["tb_failures"] == 1
    assert a.resync() is False  # nor does asking by hand, without a device to ask with
    for link in (a, b):
        link.close()


def test_the_end_that_is_asked_opens_its_new_device_too_though_it_never_saw_the_old_one_fail():
    wire = Wire()
    a, b = links(wire, cooloff_s=0)
    wire.pull()
    wire.back()
    # b has not touched its device since the cable went: it finds out inside the SYNC a asks for, opens the new
    # device there and then, and the one SYNC is enough
    b.cable_failed("a caller of the device saw it fail")
    a.cable_failed("a caller of the device saw it fail")
    body = os.urandom(70000)
    receiving = Bg(b.recv, 60)  # b answers the request from here, then takes the body
    assert a.resync(60) is True
    assert (a.stats["reopens"], b.stats["reopens"], a.stats["resyncs"]) == (1, 1, 1)
    assert a.send(body) == "tb_xdma" and receiving.result(120) == body
    assert carry(b, a, os.urandom(70000)) == "tb_xdma"
    for link in (a, b):
        link.close()


def test_an_end_whose_device_is_still_gone_says_so_at_once_and_the_asker_does_not_sync_into_nothing():
    wire = Wire()
    a, b = links(wire, cooloff_s=0)
    wire.pull()
    assert carry(a, b, os.urandom(70000)) == "tcp"  # both ends saw ENODEV
    wire.back()
    b._reopen = lambda: None  # the cable is back at a's end only, as far as the two can open it
    syncs = []
    dev = wire.cable.ends[0]
    dev.sync = lambda timeout_ms, real=dev.sync: (syncs.append(1), real(timeout_ms))[1]
    answering = Bg(b.recv, 0.5)
    assert a.resync(60) is False
    with pytest.raises(tbx.LinkTimeout):
        answering.result(60)
    assert syncs == [] and a.tb_reason == "failed: the peer has no usable device"
    assert carry(a, b, os.urandom(70000)) == "tcp" and in_step(a, b)
    for link in (a, b):
        link.close()


# ---- what a retry of the cable may cost the message it rides in ----

def test_a_retry_of_the_cable_waits_for_the_peer_as_long_as_the_send_it_rides_in():
    """The peer answers a request to SYNC from recv(), like any message. A send waits 30 s for its peer by
    default; the request inside it used to wait 5 s plus one device wait, and a peer that was later than that
    into recv() ended the link over a retry the message did not need.

    The first link's clock runs fast here: eight seconds go by between any two readings, so a wait of under
    eight seconds (the old one was seven, with the 2 s device wait used here) has run out by the time it is
    looked at, and a longer one waits for real."""
    ticks = itertools.count(0.0, 8.0)
    wire = Wire()
    a, b = links(wire, clock_a=lambda: next(ticks), sync_timeout_s=10.0, cooloff_s=1000.0)
    assert a.io_timeout_s + 5 < 8.0 < min(30.0, a.sync_timeout_s + 2 * a.io_timeout_s + 5)
    wire.cable.ends[0].corrupt = 1
    body = os.urandom(70000)
    assert carry(a, b, body) == "tcp" and not a.tb_ok
    a._retry_at = 0.0  # the cool-off has passed

    def late(seconds):
        time.sleep(seconds)  # the peer is busy: it gets to recv() after the request is on the wire
        return b.recv(60)

    receiving = Bg(late, 0.3)
    assert a.send(body) == "tb_xdma"
    assert receiving.result(120) == body and a.stats["resyncs"] == 1 and a.tb_ok and b.tb_ok
    for link in (a, b):
        link.close()


def test_a_message_that_stays_on_the_socket_is_not_held_up_by_a_sync_it_has_no_use_for():
    wire = Wire()
    a, b = links(wire, cooloff_s=1000.0)
    wire.cable.ends[0].corrupt = 1
    assert carry(a, b, os.urandom(70000)) == "tcp" and not a.tb_ok
    a._retry_at = 0.0  # the cool-off has passed: the next body for the cable may try it again
    syncs = []
    for dev in wire.cable.ends:
        dev.sync = lambda timeout_ms, dev=dev, real=dev.sync: (syncs.append(dev), real(timeout_ms))[1]
    assert carry(a, b, b"a status line") == "tcp"                    # too small to ride the cable
    assert carry(a, b, os.urandom(70000), cable=False) == "tcp"      # kept on the socket on request
    assert syncs == [] and a.stats["resyncs"] == 0 and not a.tb_ok
    assert carry(a, b, os.urandom(70000)) == "tb_xdma"               # this one is what the cable is for
    assert len(syncs) == 2 and a.stats["resyncs"] == 1
    for link in (a, b):
        link.close()


# ---- a cable that loses frames ----

def lossy(rng, rate):
    """A mangle under which each frame of each transfer is lost with probability ``rate``, the frame that ends
    the transfer included."""
    return lambda frames, n: [f for f in frames if rng.random() >= rate]


@pytest.mark.parametrize("rate", [0.002, 0.02, 0.2])
def test_whatever_share_of_its_frames_the_cable_loses_every_message_arrives_once_and_intact(rate):
    rng, wire = random.Random(int(rate * 1000)), Wire()
    a, b = links(wire, cooloff_s=0, max_resyncs=10 ** 6, io_timeout_s=0.15, sync_timeout_s=0.5)
    for i, dev in enumerate(wire.cable.ends):
        dev.mangle = lossy(random.Random(1000 * i + int(rate * 1000)), rate)
    paths, count = [], 30 if rate < 0.1 else 14  # at one frame in five nearly every body costs a device wait
    for i in range(count):
        src, dst = (a, b) if rng.random() < 0.5 else (b, a)
        payload = os.urandom(rng.choice((5000, 70000, 200000, 330000)))
        paths.append(carry(src, dst, payload))
        assert in_step(a, b), "message %d" % i
    assert a.tx_seq + b.tx_seq == count
    lost = a.stats["tb_failures"] + b.stats["tb_failures"]
    if rate <= 0.002:
        assert "tb_xdma" in paths  # a frame in five hundred: most bodies cross whole
    if rate >= 0.02:
        assert lost > 0 and "tcp" in paths  # a frame in fifty or more: bodies fell to the socket, and arrived
    # no frame was ever dropped for want of a buffer: the bursts stayed inside what the module keeps posted
    assert all(dev.overrun_errors == 0 for dev in wire.cable.ends)
    # the loss stops, and with waits long enough that only a fault runs one out the cable carries again
    for dev in wire.cable.ends:
        dev.mangle = None
    for link in (a, b):
        link.io_timeout_s, link.sync_timeout_s = 2.0, 5.0
    after = [carry(a, b, os.urandom(70000)) for _ in range(2)] + [carry(b, a, os.urandom(70000)) for _ in range(2)]
    assert after[1] == after[3] == "tb_xdma" and a.tb_ok and b.tb_ok and in_step(a, b)
    for link in (a, b):
        link.close()
