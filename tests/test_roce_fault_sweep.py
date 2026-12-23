"""A RoCE hop that loses its path at every point it can: the k-th RDMA WRITE
of the transfer and every one after it end in a completion error, for every
k, in each of the three ways a file crosses (one wire stop-and-wait, one wire
on the credit-paced ring, several wires). Whatever k is, the receiver either
has the whole file, byte for byte, or has nothing under the file's name; a
sender that reports success has a receiver that has the file; and both ends
return. FakeShim pairs stand for the hardware: no RDMA NIC is involved."""
import os
import threading

import pytest

from hetero import RETRY_EXCEEDED, Shim
from omarchy_cluster import roce_ring, roce_transport
from omarchy_cluster.roce_transport import RING_PAYLOAD, RoceLink, RoceUnavailable
from test_tbxdma_transport import Bg

IP = "169.254.162.106"
SMALL = 1 << 16  # a 64 KiB registered buffer: a few hundred KiB already make several stop-and-wait chunks


class Path:
    """The path under one hop. It counts every WRITE either end posts, on any wire, and from the ``fail_at``-th
    on each ends retry-exceeded, as on a path that stopped carrying anything."""

    def __init__(self, fail_at=None):
        self.fail_at, self.writes, self._lock, self._qp = fail_at, 0, threading.Lock(), 10

    def status(self):
        with self._lock:
            n, self.writes = self.writes, self.writes + 1
        return RETRY_EXCEEDED if self.fail_at is not None and n >= self.fail_at else 0

    def wire(self):
        """One queue pair each end, joined: (sender's shim, receiver's shim)."""
        self._qp += 2
        tx, rx = Shim(qp=self._qp), Shim(qp=self._qp + 1)
        for shim, peer in ((tx, rx), (rx, tx)):
            shim.open()
            shim.peer, shim.live = peer, self.status
        return tx, rx


def links(path, mode):
    """(senders, receivers) for one hop, connected."""
    wires = [path.wire() for _ in range(2 if mode == "two wires" else 1)]
    kw = {"buf_len": SMALL} if mode == "stop and wait" else {"ring": True}
    senders = [RoceLink(tx, "sender", local_ip=IP, **kw) for tx, _ in wires]
    receivers = [RoceLink(rx, "receiver", local_ip=IP, **kw) for _, rx in wires]
    for s, r in zip(senders, receivers):
        s.connect(r.info)
        r.connect(s.info)
    return senders, receivers


def hop(path, mode, src, dst, patience):
    """Send ``src`` to ``dst`` over ``path``. Returns (what the sender got, what the receiver got): a byte
    count, or the RoceUnavailable it raised. ``patience`` is how long the sender waits for an ack."""
    senders, receivers = links(path, mode)
    abort, polling = threading.Event(), threading.Event()
    if mode == "stop and wait":
        # the receiver clears its commit flag as it starts; a WRITE that lands before that would be wiped
        receivers[0].shim.watch = (receivers[0].flag_off, polling)
        send = lambda: senders[0].send_file(src, receivers[0].info, deadline_s=patience)  # noqa: E731
        recv = lambda: receivers[0].recv_file(dst, 60.0, abort)  # noqa: E731
    else:
        for r in receivers:  # the ring's flags are cleared ahead of the sender, as roce_kv_transport does
            r.recv_arm()
        polling.set()
        one = mode == "ring"
        send = (lambda: senders[0].send_file(src, receivers[0].info, deadline_s=patience)) if one else (
            lambda: roce_ring.WireGroup(senders).send_file(src, deadline_s=patience))
        recv = (lambda: receivers[0].recv_file(dst, 60.0, abort)) if one else (
            lambda: roce_ring.WireGroup(receivers).recv_file(dst, 60.0, abort=abort))

    def caught(fn):
        try:
            return fn()
        except RoceUnavailable as e:
            return e

    receiving = Bg(caught, recv)
    assert polling.wait(60)
    sent = caught(send)
    if isinstance(sent, RoceUnavailable):
        abort.set()  # what roce_kv_transport does for its poller when the go fails
    got = receiving.result(120)
    for link in senders + receivers:
        link.shim.close()
    return sent, got


MODES = {"stop and wait": 3 * SMALL + 1234, "ring": 4 * RING_PAYLOAD + 1234, "two wires": 5 * RING_PAYLOAD + 1234}


@pytest.mark.parametrize("mode", sorted(MODES))
def test_whichever_write_the_path_dies_at_the_receiver_has_the_whole_file_or_none(mode, tmp_path):
    src, dst = str(tmp_path / "slot.bin"), str(tmp_path / "kv" / "slot.bin")
    payload = os.urandom(MODES[mode])
    with open(src, "wb") as f:
        f.write(payload)
    healthy = Path()
    assert hop(healthy, mode, src, dst, 60.0) == (len(payload), len(payload))
    with open(dst, "rb") as f:
        assert f.read() == payload
    old = b"the file a hop before this one left, whole"
    outcomes = set()
    for k in range(healthy.writes + 1):  # every WRITE of the transfer, and one past its last
        with open(dst, "wb") as f:
            f.write(old)
        sent, got = hop(Path(fail_at=k), mode, src, dst, 60.0 if k >= healthy.writes else 1.0)
        with open(dst, "rb") as f:
            there = f.read()
        if isinstance(got, RoceUnavailable):
            # nothing of a hop that failed is under the file's name: what was there before still is, whole
            assert there == old, "write %d: %d bytes under the name after a failed hop" % (k, len(there))
        else:
            assert got == len(payload) and there == payload, "write %d" % k
        if not isinstance(sent, RoceUnavailable):
            assert sent == len(payload) and got == len(payload), "write %d: the sender was told a file arrived" % k
        assert sorted(os.listdir(os.path.dirname(dst))) == ["slot.bin"], "write %d left a part behind" % k
        outcomes.add((isinstance(sent, RoceUnavailable), isinstance(got, RoceUnavailable)))
    assert (True, True) in outcomes and (False, False) in outcomes  # it failed at some writes and survived the last


def test_a_hop_that_fails_into_an_empty_directory_leaves_it_empty(tmp_path):
    src, dst = str(tmp_path / "slot.bin"), str(tmp_path / "kv" / "slot.bin")
    with open(src, "wb") as f:
        f.write(os.urandom(3 * SMALL))
    sent, got = hop(Path(fail_at=3), "stop and wait", src, dst, 1.0)  # one chunk in, then nothing
    assert isinstance(sent, RoceUnavailable) and isinstance(got, RoceUnavailable)
    assert os.listdir(os.path.dirname(dst)) == []
