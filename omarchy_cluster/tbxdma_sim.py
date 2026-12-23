"""A pretend BoltLink cable, for the tests and for checking the benchmark
harness where there is no hardware.

It models the module's pool mode as read from ``driver/tb_xdma.c`` at boltlink
commit a8e96d7. It has not been compared with a real cable, and it takes no
time: nothing timed over it says anything about a cable.

The rules it keeps:

- A transfer travels as 4096-byte data frames, the last one shorter and padded
  to 4 bytes on the wire, followed by one flush sentinel. A frame carries no
  length and no sequence number.
- A receive of n bytes takes ceil(n / 4096) data frames and fails with EIO
  when one is not the size n implies. Sentinels are skipped.
- 128 receive buffers are posted. A frame that arrives while all of them hold
  unread frames is lost and counted in ``overrun_errors``.
- EXCHANGE keeps what it has sent within 16 frames of what it has received.
- SYNC needs both ends at once and discards what was queued.
- A wait that runs out is ETIMEDOUT.
- A cable that is pulled (``unplug()``) takes both devices with it. Every
  call on them answers ENODEV from then on, and a call that was waiting gives
  up at once, not at its timeout: ``xdma_remove`` sets ``going`` so that a
  running ioctl drops the lock, then ``gone``, and the ioctl entry answers
  ENODEV for either. A cable that is plugged in again is a new device, so
  nothing brings these two back: make a new pair with ``sim_cable()``.

What it leaves out: the module's ``e2e=1`` (hardware flow control that holds a
sender back), the Thunderbolt controller's own buffers, and time. Nothing
holds a SEND back here, as with ``e2e=0``.

``corrupt``, ``drop`` and ``fail_sync`` make the next transfers go wrong.
``mangle`` is the general fault: a function given each outgoing transfer's
frames (a list of bytes, the sentinel ``FLUSH`` last) and the transfer's
number, returning the frames that actually leave. It can lose, repeat, cut,
damage or reorder single frames.
"""
from __future__ import annotations

import collections
import errno
import threading
import time

from . import tbxdma_transport as tbx

POSTED = tbx.POOL_FRAMES   # receive buffers the module keeps posted
WINDOW = 16                # frames EXCHANGE may run ahead of what it received
_FLUSH = FLUSH = None      # the sentinel after each transfer
_EMPTY = object()


def _wire(n):
    """Bytes a data frame of n payload bytes occupies on the wire."""
    return (max(n, 4) + 3) & ~3


class SimDevice:
    """One end of the pretend cable, with the methods of ``tbxdma_transport.Device``."""

    def __init__(self):
        self.peer = None
        self._q, self._cv = collections.deque(), threading.Condition()
        self._beacons = 0
        self.crc_errors = self.overrun_errors = 0
        self.sent = self.high_water = 0   # transfers started; most frames ever waiting unread
        self.corrupt = self.drop = 0
        self.fail_sync = self.closed = self.gone = False
        self.mangle = None
        self.kernel_ns = 0                # the real device reports the kernel's own time per call

    def unplug(self):
        """Pull the cable: both ends are gone, and whatever was waiting on either wakes to find that out."""
        for end in (self, self.peer):
            with end._cv:
                end.gone = True
                end._cv.notify_all()

    def _there(self):
        if self.gone:
            raise OSError(errno.ENODEV, "the Thunderbolt peer is gone")

    # -- frames --
    def _arrive(self, frame):
        with self._cv:
            if len(self._q) >= POSTED:
                self.overrun_errors += 1
                return
            self._q.append(frame)
            self.high_water = max(self.high_water, len(self._q))
            self._cv.notify_all()

    def _take(self, deadline, block=True):
        with self._cv:
            while not self._q:
                self._there()
                left = deadline - time.monotonic()
                if not block:
                    return _EMPTY
                if left <= 0:
                    raise OSError(errno.ETIMEDOUT, "the tb_xdma wait ran out")
                self._cv.wait(left)
            return self._q.popleft()

    @staticmethod
    def _split(data):
        return [data[i:i + tbx.FRAME_SIZE] for i in range(0, len(data), tbx.FRAME_SIZE)] + [_FLUSH]

    def _outgoing(self, data):
        data = bytes(data)
        if not 0 < len(data) <= tbx.BUF_SIZE:
            raise ValueError("a transfer is 1 to %d bytes, not %d" % (tbx.BUF_SIZE, len(data)))
        self.sent += 1
        if self.drop:
            self.drop -= 1
            return []
        if self.corrupt and len(data) > tbx.HEAD_LEN:  # payload transfers only, never a 64-byte head
            self.corrupt -= 1
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        frames = self._split(data)
        return list(self.mangle(frames, self.sent)) if self.mangle else frames

    @staticmethod
    def _accept(frame, total, got):
        want = min(tbx.FRAME_SIZE, total - got * tbx.FRAME_SIZE)
        if _wire(len(frame)) != _wire(want):
            raise OSError(errno.EIO, "bad data frame")
        return frame[:want].ljust(want, b"\0")

    def inject(self, data):
        """Frames left in this end's receive ring by a run that died."""
        for frame in self._split(bytes(data)):
            self._arrive(frame)

    # -- the Device methods --
    def info(self):
        self._there()
        return {"domain_index": 0, "link_speed_gbps": 0, "link_width": 0, "tx_hopid": 0, "rx_hopid": 0,
                "frame_size": tbx.FRAME_SIZE, "buf_size": tbx.BUF_SIZE, "crc_errors": self.crc_errors,
                "overrun_errors": self.overrun_errors, "peer_ready": 1}

    def sync(self, timeout_ms):
        self._there()
        if self.fail_sync:
            raise OSError(errno.ETIMEDOUT, "sync")
        peer = self.peer
        with self._cv:
            drained = len(self._q)
            self._q.clear()
        with peer._cv:
            peer._beacons += 1
            peer._cv.notify_all()
        with self._cv:
            heard = self._cv.wait_for(lambda: self._beacons > 0 or self.gone, timeout_ms / 1000.0)
            self._there()
            self._beacons = 0
        if not heard:
            with peer._cv:  # a beacon nobody answered must not complete a later handshake
                peer._beacons = max(0, peer._beacons - 1)
            raise OSError(errno.ETIMEDOUT, "sync")
        return drained

    def send(self, data, timeout_ms):
        self._there()
        for frame in self._outgoing(data):
            self.peer._arrive(frame)

    def recv(self, nbytes, timeout_ms):
        self._there()
        if not 0 < nbytes <= tbx.BUF_SIZE:
            raise ValueError("a transfer is 1 to %d bytes, not %d" % (tbx.BUF_SIZE, nbytes))
        deadline, parts = time.monotonic() + timeout_ms / 1000.0, []
        while len(parts) * tbx.FRAME_SIZE < nbytes:
            frame = self._take(deadline)
            if frame is not _FLUSH:
                parts.append(self._accept(frame, nbytes, len(parts)))
        return b"".join(parts)

    def recv_into(self, dest, timeout_ms):
        dest[:] = self.recv(len(dest), timeout_ms)

    def exchange(self, data, timeout_ms):
        self._there()
        out, total = self._outgoing(data), len(data)
        deadline, parts, sent = time.monotonic() + timeout_ms / 1000.0, [], 0
        while len(parts) * tbx.FRAME_SIZE < total or sent < len(out):
            moved = False
            while len(parts) * tbx.FRAME_SIZE < total:
                frame = self._take(deadline, block=False)
                if frame is _EMPTY:
                    break
                moved = True
                if frame is not _FLUSH:
                    parts.append(self._accept(frame, total, len(parts)))
            while sent < len(out) and (out[sent] is _FLUSH or sent < len(parts) + WINDOW):
                self.peer._arrive(out[sent])
                sent += 1
                moved = True
            if not moved:
                with self._cv:
                    self._there()
                    if not self._q:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise OSError(errno.ETIMEDOUT, "the tb_xdma wait ran out")
                        self._cv.wait(min(left, 0.05))
        return b"".join(parts)

    def close(self):
        self.closed = True


def sim_cable():
    """Both ends of one pretend cable."""
    a, b = SimDevice(), SimDevice()
    a.peer, b.peer = b, a
    return a, b
