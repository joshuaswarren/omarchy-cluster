"""BoltLink (tb_xdma) Thunderbolt transport: bulk bytes over the cable's DMA
rings, with a TCP control channel that is also the fallback data path.

BoltLink (https://github.com/zachcolem/boltlink) is an out-of-tree Linux
kernel module. Two Linux hosts joined by a Thunderbolt 3/4 or USB4 cable that
both load ``tb_xdma.ko`` each get ``/dev/tb_xdmaN``; frames written on one end
land in the other end's memory without the network stack. This module speaks
its pool-mode ioctls directly (no C library), pinned to the ABI of
``include/tb_xdma_uapi.h`` at boltlink commit a8e96d7.

What the kernel interface gives, and what it leaves to the caller:

- A frame carries no sequence number and no length. A receive must ask for
  the bytes the peer sent (the check is on each frame's size, padded to 4
  bytes), or the kernel fails it (EIO); a stream that slips by a whole
  transfer is accepted silently.
- One process may hold the device, every ioctl holds it for its whole run, and
  a receive busy-polls a CPU until its timeout. There is no poll() or select().
- Frames are raw application bytes: no peer authentication, no encryption.
- After any error both peers must run the SYNC handshake before more data.

So this module never lets the device decide what a message is. A ``Link`` is
one authenticated TCP connection plus, when both ends have one, a tb_xdma
device:

- Every message is announced on TCP by a 64-byte head: kind, link epoch,
  sequence number, length, payload CRC-32, and a CRC over the head itself. The
  receiver therefore knows each length before it touches the device, and
  waits in select() on the socket, not in a busy-polling ioctl.
- The body then crosses the cable in chunks of 64 KiB (16 frames). The
  receiver answers each chunk on the cable with the CRC it read; the sender
  goes on only when that matches, so one chunk at most is in flight. That
  pacing is the caller's job: SEND pushes a whole transfer at once and the
  module keeps 128 receive buffers posted, so a burst the receiver is not yet
  reading must fit them. Sixteen frames is the burst upstream's own one-way
  soak sends between turns. The two ends settle the chunk size at the hello.
- A body of one frame or less rides the socket with its head: the cable
  would add a round trip of its own for bytes that fit the head's segment.
- The receiver confirms the whole message on TCP (ACK) or refuses it (NAK).
  A message is delivered once, in order, or not at all.
- Any device error, timeout or checksum mismatch switches the link to TCP:
  the same message is sent again on the socket, and the cable is used again
  only after a cool-off and a fresh SYNC plus a nonce probe that both ends
  confirm (at most ``max_resyncs`` such retries in a row; the count and the
  cool-off start over once ``healthy_after`` bodies in a row have crossed the
  cable, so a link that lives for days is not held to its first week's flaps). A
  device problem never raises to the caller.
- A cable that is pulled takes its device with it: the kernel removes
  ``/dev/tb_xdmaN`` and every call on a descriptor opened before fails with
  ENODEV from then on (``xdma_remove`` in the module's source). A cable that
  returns is a new device. So after ENODEV the link asks its opener for the
  device again before it tries a SYNC, on both ends. While there is none it
  looks again every cool-off, spending neither a retry nor the peer's time.
- A retry happens inside ``send()``, and only for a message that would ride
  the cable. It asks the peer first and the peer answers from ``recv()``, so
  it waits for that answer as long as the send itself would wait.
- A fault on the TCP channel itself (peer gone, a wait that ran out half way
  through a frame, a head that fails its checks) ends the link with
  ``LinkError``: the position in the stream is then unknown, so nothing more
  is read from it.

Liveness: TCP keepalive probes run in the kernel on the control channel, so a
dead host is noticed even while this process computes; ``ping()`` measures a
round trip through the peer's ``recv()``; every device wait is bounded by
``io_timeout_s``.

A late receiver: a message is taken from inside ``recv()``, and the receiver
may get there late (a slower machine, a rank still computing). A device wait
is short and busy-polls a CPU, so a cable body is not started until the
receiver is reading: the sender puts a ping ahead of the head and waits for
its answer on the socket, for as long as the send itself may wait. The read
that answers the ping is the one that takes the head. A device wait that ran
out on a late receiver used to be taken for a dead cable. No new kind of
head: a peer without this answers the ping the same way.

What this does not do: it does not make a small message faster than TCP,
because every message pays one TCP round trip for its head and its ACK. The
cable carries the bulk. Nothing in the engines routes through it yet:
``facts`` and ``probe`` report it, ``python -m
omarchy_cluster.tbxdma_transport`` checks a link, and ``python -m
omarchy_cluster.tbxdma_bench`` measures one against TCP. Setup:
docs/thunderbolt-boltlink.md.
"""
from __future__ import annotations

import collections
import errno
import fcntl
import hashlib
import hmac
import json
import mmap
import os
import platform
import secrets
import select
import socket
import struct
import sys
import time
import zlib

# ---- kernel ABI: include/tb_xdma_uapi.h -------------------------------------
FRAME_SIZE = 4096
POOL_FRAMES = 128                    # frames in each pool, and receive buffers the module keeps posted
BUF_SIZE = FRAME_SIZE * POOL_FRAMES  # one mmap pool each way: 512 KiB
FLAG_FLUSH = 1
MAX_TIMEOUT_MS = 600000              # the module clamps longer waits to this
INFO_FMT = struct.Struct("=10I")     # struct tb_xdma_info
SYNC_FMT = struct.Struct("=II")      # struct tb_xdma_sync: timeout_ms, drained_frames
XFER_FMT = struct.Struct("=IIIIQ")   # struct tb_xdma_xfer: offset, len, flags, timeout_ms, elapsed_ns
INFO_FIELDS = ("domain_index", "link_speed_gbps", "link_width", "tx_hopid", "rx_hopid", "frame_size",
               "buf_size", "crc_errors", "overrun_errors", "peer_ready")


def _ioc(direction, nr, size):
    """asm-generic/ioctl.h, the layout arm64 and x86_64 use: dir:2 size:14 type:8 nr:8."""
    return (direction << 30) | (size << 16) | (ord("X") << 8) | nr


IOCTL_INFO = _ioc(2, 1, INFO_FMT.size)
IOCTL_SYNC = _ioc(3, 2, SYNC_FMT.size)
IOCTL_SEND = _ioc(3, 3, XFER_FMT.size)
IOCTL_RECV = _ioc(3, 4, XFER_FMT.size)
IOCTL_EXCHANGE = _ioc(3, 5, XFER_FMT.size)

# SEND does not pace itself, and a burst the receiver is not yet reading has to
# fit the posted receive buffers. Upstream's own one-way soak moves 16 frames,
# then waits for the other side's turn; EXCHANGE holds itself to the same 16.
CHUNK_BYTES = 16 * FRAME_SIZE                  # 64 KiB
# The most a burst may be: with its sentinel and one sentinel not yet read it
# still fits the 128 buffers. Larger than CHUNK_BYTES is for measurement.
MAX_CHUNK = (POOL_FRAMES - 2) * FRAME_SIZE

SYS_CLASS = "/sys/class/tb_xdma"
SYS_PARAMS = "/sys/module/tb_xdma/parameters"
SYS_TB = "/sys/bus/thunderbolt/devices"
DEV_DIR = "/dev"


class TbxdmaUnavailable(Exception):
    """The cable path cannot be used here; the caller stays on TCP."""


class LinkError(Exception):
    """The link's TCP channel failed or lost its place. The link is finished."""


class FramingError(LinkError):
    """A head or a payload failed its checks."""


class LinkTimeout(LinkError):
    """The peer did not answer in time."""


def _errname(e):
    return errno.errorcode.get(e.errno, str(e.errno)) if isinstance(e, OSError) and e.errno else str(e)


class Device:
    """One open /dev/tb_xdmaN in pool mode. The kernel allows one opener per
    device and starts the rings on open, so nothing opens it just to look.
    Methods raise OSError with the kernel's errno; ``Link`` turns those into a
    switch to TCP."""

    def __init__(self, path, opener=os.open, ioctl=fcntl.ioctl, mapper=mmap.mmap, closer=os.close):
        self.path, self._ioctl, self._closer = path, ioctl, closer
        self.fd = self.tx = self.rx = self._rxv = None
        self.kernel_ns = 0  # the module's own clock for the last transfer, without our copies or the syscall
        try:
            self.fd = opener(path, os.O_RDWR)
            self.tx = mapper(self.fd, BUF_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)
            self.rx = mapper(self.fd, BUF_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                             offset=BUF_SIZE)
            self._rxv = memoryview(self.rx)  # a window on the receive pool: reading through it copies once
        except (OSError, ValueError) as e:
            self.close()
            why = {errno.EBUSY: "another process holds it", errno.EACCES: "no permission (root-only by default)",
                   errno.ENOENT: "no such device", errno.ENODEV: "the Thunderbolt peer is gone"}
            raise TbxdmaUnavailable("%s: %s" % (path, why.get(getattr(e, "errno", None), _errname(e))))

    def info(self):
        buf = bytearray(INFO_FMT.size)
        self._ioctl(self.fd, IOCTL_INFO, buf)
        return dict(zip(INFO_FIELDS, INFO_FMT.unpack(buf)))

    def sync(self, timeout_ms):
        """The rendezvous both peers run before data and after any error.
        Returns the stale frames it discarded."""
        buf = bytearray(SYNC_FMT.pack(min(int(timeout_ms), MAX_TIMEOUT_MS), 0))
        self._ioctl(self.fd, IOCTL_SYNC, buf)
        return SYNC_FMT.unpack(buf)[1]

    def _xfer(self, request, nbytes, flags, timeout_ms):
        if not 0 < nbytes <= BUF_SIZE:
            raise ValueError("a transfer is 1 to %d bytes, not %d" % (BUF_SIZE, nbytes))
        buf = bytearray(XFER_FMT.pack(0, nbytes, flags, int(timeout_ms), 0))
        self._ioctl(self.fd, request, buf)
        self.kernel_ns = XFER_FMT.unpack(buf)[4]

    def send(self, data, timeout_ms):
        n = len(data)
        if 0 < n <= BUF_SIZE:
            self.tx[:n] = data
        self._xfer(IOCTL_SEND, n, FLAG_FLUSH, timeout_ms)

    def recv(self, nbytes, timeout_ms):
        self._xfer(IOCTL_RECV, nbytes, 0, timeout_ms)
        return bytes(self.rx[:nbytes])

    def recv_into(self, dest, timeout_ms):
        """Receive ``len(dest)`` bytes straight into ``dest`` (a writable
        buffer): one copy, out of the pool, and no object in between."""
        n = len(dest)
        self._xfer(IOCTL_RECV, n, 0, timeout_ms)
        dest[:] = self._rxv[:n]

    def exchange(self, data, timeout_ms):
        """Send ``data`` and receive as many bytes in one call. Both ends make
        the same call with the same length at the same point. The module keeps
        the two directions within 16 frames of each other, so this is paced
        for any length up to the pool."""
        n = len(data)
        if 0 < n <= BUF_SIZE:
            self.tx[:n] = data
        self._xfer(IOCTL_EXCHANGE, n, FLAG_FLUSH, timeout_ms)
        return bytes(self.rx[:n])

    def close(self):
        """Let go of the window, the two mappings and the descriptor. Each
        step is tried whatever the one before it did, so the descriptor (and
        with it the kernel's one-opener slot) is always given back."""
        steps = [self._rxv.release] if self._rxv is not None else []  # a mapping with a window on it refuses to close
        steps += [m.close for m in (self.tx, self.rx) if m is not None]
        fd, self.fd, self.tx, self.rx, self._rxv = self.fd, None, None, None, None
        for step in steps:
            try:
                step()
            except (BufferError, ValueError, OSError):
                pass
        if fd is not None:
            self._closer(fd)


# ---- detection, for facts and probe -----------------------------------------

def _param(sys_params, name):
    try:
        with open(os.path.join(sys_params, name)) as f:
            raw = f.read().strip()
    except OSError:
        return None
    if raw in ("Y", "N"):
        return raw == "Y"
    try:
        return int(raw)
    except ValueError:
        return raw


def detect(sys_class=SYS_CLASS, sys_params=SYS_PARAMS, dev_dir=DEV_DIR, system=None, access=os.access):
    """tb_xdma on this node: {"available", "reason", "devices"[, "params"]}.
    Read from sysfs only. The device is not opened: the kernel allows one
    opener, and opening starts the Thunderbolt rings."""
    if (system or platform.system()) != "Linux":
        return {"available": False, "reason": "tb_xdma is a Linux kernel module", "devices": []}
    if not os.path.isdir(sys_params):
        return {"available": False, "reason": "tb_xdma module not loaded", "devices": []}
    params = {k: _param(sys_params, k) for k in ("hopid", "e2e", "rx_cached")}
    try:
        names = sorted(n for n in os.listdir(sys_class) if n.startswith("tb_xdma"))
    except OSError:
        names = []
    if not names:
        return {"available": False, "reason": "module loaded, no Thunderbolt peer running it", "devices": [],
                "params": params}
    devices = [os.path.join(dev_dir, n) for n in names]
    usable = [d for d in devices if access(d, os.R_OK | os.W_OK)]
    if not usable:
        return {"available": False, "reason": "no read/write access to %s" % ", ".join(devices), "devices": [],
                "params": params}
    return {"available": True, "reason": "module loaded, %d link(s)" % len(usable), "devices": usable,
            "params": params}


def pair_eligible(fa, fb):
    """Whether both nodes have usable tb_xdma devices with matching parameters.
    For a known cable, rule it out if an end's usable devices are all known
    to lead elsewhere. Unknown endpoints still need ``Link.handshake``."""
    sides = []
    cabled = pair_cable(fa, fb)["cabled"]
    for side, f, peer in (("a", fa, fb), ("b", fb, fa)):
        t = (f or {}).get("transports", {}).get("tb_xdma")
        if t is None:
            return {"eligible": False, "reason": "%s: agent does not report tb_xdma" % side}
        if not t.get("available"):
            return {"eligible": False, "reason": "%s: %s" % (side, t.get("reason"))}
        devices = t.get("devices")
        if cabled is True and isinstance(devices, list) and devices:
            mine, theirs = bus_of(f), bus_of(peer)
            if mine and theirs and theirs["local_uuids"]:
                ends = [mine["device_peers"].get(d) if isinstance(d, str) else None for d in devices]
                if all(ends) and not set(ends).intersection(theirs["local_uuids"]):
                    return {"eligible": False, "reason": "%s: usable tb_xdma devices lead only to other hosts" % side}
        sides.append(t.get("params") or {})
    for key in ("hopid", "e2e"):
        for side, p in zip("ab", sides):
            if p.get(key) is None:  # unknown is not "the same": an agent that cannot read it cannot vouch for it
                return {"eligible": False, "reason": "%s: module parameter %s not reported" % (side, key)}
        if sides[0].get(key) != sides[1].get(key):
            return {"eligible": False, "reason": "%s differs (a: %s, b: %s); it must match on both peers"
                    % (key, sides[0].get(key), sides[1].get(key))}
    out = {"eligible": True, "reason": "both ends have a tb_xdma link"}
    slow = [side for side, p in zip("ab", sides) if p.get("rx_cached") is False]
    if slow:
        out["warning"] = ("rx_cached=0 on %s: on Apple M1-class Thunderbolt controllers the receive pool is "
                          "then uncached memory and reads are slow" % " and ".join(slow))
    return out


# ---- framing ----------------------------------------------------------------
MAGIC = b"OCTBX01\n"
HEAD_LEN = 64
_HEAD = struct.Struct("<8sBBHQQQI")  # magic, kind, flags, reserved, epoch, seq, length, payload crc32
_PAD = HEAD_LEN - 4 - _HEAD.size
# 1 GiB. A receiver makes room for a whole message on the word of its 64-byte head, so the limit
# is what one head may make the other end allocate. Larger payloads go as several messages
# (send_file does).
MAX_MESSAGE = 1 << 30
INLINE_BYTES = 1 << 16               # a TCP body up to this size is written together with its head
HELLO, DATA, ACK, NAK, PING, PONG, RESYNC, RESYNC_ACK, TBX_OK, TBX_BAD, BYE, CHUNK_ACK, PROBE = range(1, 14)
VIA_TBX = 1                          # DATA: the body crosses the cable, not the socket
HAS_TBX = 2                          # HELLO: this end holds a device
ECHO = 4                             # PROBE: the answer

Head = collections.namedtuple("Head", "kind flags epoch seq length crc")


def pack_head(kind, epoch, seq, length=0, crc=0, flags=0):
    body = _HEAD.pack(MAGIC, kind, flags, 0, epoch, seq, length, crc) + bytes(_PAD)
    return body + struct.pack("<I", zlib.crc32(body))


def unpack_head(buf):
    """The head in ``buf``; FramingError when it is cut short, damaged, not
    ours, of an unknown kind or names an impossible length."""
    if len(buf) != HEAD_LEN:
        raise FramingError("a head is %d bytes, got %d" % (HEAD_LEN, len(buf)))
    body, (crc,) = bytes(buf[:-4]), struct.unpack("<I", bytes(buf[-4:]))
    if zlib.crc32(body) != crc:
        raise FramingError("head checksum mismatch")
    magic, kind, flags, _reserved, epoch, seq, length, pcrc = _HEAD.unpack(body[:_HEAD.size])
    if magic != MAGIC:
        raise FramingError("not a tbxdma head (magic %r)" % magic)
    if not HELLO <= kind <= PROBE:
        raise FramingError("unknown head kind %d" % kind)
    if length > MAX_MESSAGE:
        raise FramingError("head names %d bytes, over the %d limit" % (length, MAX_MESSAGE))
    return Head(kind, flags, epoch, seq, length, pcrc)


def authenticate(sock, key, initiator, timeout=10.0):
    """Mutual proof that both ends hold ``key`` (the cluster token), before
    anything else is read from the socket. Each side sends a nonce, then an
    HMAC-SHA256 over both nonces under a label for its role, so a tag cannot
    be played back at its sender. It authenticates the connection, not each
    later frame, and nothing is encrypted: run the link on the cable's own
    network, not across a shared one."""
    if not key:
        raise LinkError("no cluster token: refusing an unauthenticated link")
    key = key.encode() if isinstance(key, str) else key
    mine = secrets.token_bytes(32)
    sock.settimeout(timeout)
    try:
        sock.sendall(mine)
        theirs = _exact(sock, 32)
        first, second = (mine, theirs) if initiator else (theirs, mine)
        tags = [hmac.new(key, label + first + second, hashlib.sha256).digest()
                for label in (b"omarchy-tbxdma-initiator", b"omarchy-tbxdma-responder")]
        sock.sendall(tags[0 if initiator else 1])
        if not hmac.compare_digest(_exact(sock, 32), tags[1 if initiator else 0]):
            raise LinkError("the peer does not hold this cluster's token")
    except (OSError, EOFError) as e:
        raise LinkError("authentication did not complete: %s" % (e,))
    finally:
        sock.settimeout(None)


def _exact(sock, n):
    out = b""
    while len(out) < n:
        part = sock.recv(n - len(out))
        if not part:
            raise EOFError("peer closed during authentication")
        out += part
    return out


class Link:
    """Ordered, checked messages between two nodes: over the cable when it
    works, over the socket when it does not. One side sends while the other
    receives; one thread at a time. See the module docstring for the rules."""

    def __init__(self, sock, device=None, initiator=True, io_timeout_s=2.0, sync_timeout_s=15.0,
                 cooloff_s=30.0, max_resyncs=3, clock=time.monotonic, chunk_bytes=CHUNK_BYTES,
                 min_cable_bytes=FRAME_SIZE, healthy_after=16, reopen=None):
        if chunk_bytes % FRAME_SIZE or not 0 < chunk_bytes <= MAX_CHUNK:
            raise ValueError("chunk_bytes is a multiple of %d up to %d, not %r" % (FRAME_SIZE, MAX_CHUNK, chunk_bytes))
        self.sock, self.device, self.initiator = sock, device, initiator
        self.io_timeout_s, self.sync_timeout_s = io_timeout_s, sync_timeout_s
        self.cooloff_s, self.max_resyncs, self._clock = cooloff_s, max_resyncs, clock
        # chunk: bytes per burst on the cable; the two ends settle on the smaller at the hello.
        # min_cable_bytes: a body up to this size rides the socket with its head. One frame by
        # default: such a body fits the segment its head is in, and the cable would add a round
        # trip of its own. Set it from a measured crossover (tbxdma_bench reports one).
        self.chunk, self.min_cable_bytes = chunk_bytes, min_cable_bytes
        self.epoch = 0
        self.tx_seq = self.rx_seq = 0
        self.tb_ok = False
        self.tb_reason = "not negotiated" if device else "no local tb_xdma device"
        self._peer_has_tb = False
        self._retry_at = 0.0
        # Since the cable last proved itself: failures (they set the cool-off), automatic resyncs
        # (held to max_resyncs), and bodies that crossed it cleanly in a row (they reset both).
        self.healthy_after, self._streak, self._resync_streak, self._good = healthy_after, 0, 0, 0
        # reopen: a callable that opens this link's device again and returns it, or None while there
        # is none (connect_link passes one). _gone: the device answered ENODEV, so it went with its cable.
        self._reopen, self._gone = reopen, False
        self._dead = None
        self.stats = {"tb_messages": 0, "tb_bytes": 0, "tcp_messages": 0, "tcp_bytes": 0, "tb_failures": 0,
                      "resyncs": 0, "reopens": 0}
        _tune(sock)

    # -- socket side: any fault here ends the link --
    def _die(self, exc):
        self._dead = self._dead or str(exc)
        raise exc

    def _alive(self):
        if self._dead:
            raise LinkError("the link is finished: %s" % self._dead)

    def _send_raw(self, data):
        try:
            self.sock.sendall(data)
        except OSError as e:
            self._die(LinkError("control channel write failed: %s" % _errname(e)))

    def _send_head(self, kind, seq=0, length=0, crc=0, flags=0):
        self._send_raw(pack_head(kind, self.epoch, seq, length, crc, flags))

    def _recv_exact(self, n, deadline, idle_ok=False):
        """n bytes from the socket. A wait that ends before the first byte of
        a head is a quiet line (LinkTimeout, the link lives on); one that ends
        inside a frame loses the stream's place and ends the link."""
        buf = bytearray(n)
        self._fill(memoryview(buf), deadline, idle_ok)
        return bytes(buf)

    def _fill(self, view, deadline, idle_ok=False):
        """Fill ``view`` from the socket, under the rules of ``_recv_exact``."""
        n, got = len(view), 0
        while got < n:
            wait = None if deadline is None else deadline - self._clock()
            try:
                ready = (wait is None or wait > 0) and select.select([self.sock], [], [], wait)[0]
                k = self.sock.recv_into(view[got:]) if ready else None
            except (OSError, ValueError) as e:
                self._die(LinkError("control channel read failed: %s" % _errname(e)))
            if k is None:
                exc = LinkTimeout("no answer from the peer in time")
                if idle_ok and got == 0:
                    raise exc
                self._die(exc)
            if k == 0:
                self._die(LinkError("the peer closed the link"))
            got += k

    def _read_head(self, timeout, expect=None, seq=None, idle_ok=False):
        deadline = None if timeout is None else self._clock() + timeout
        while True:
            raw = self._recv_exact(HEAD_LEN, deadline, idle_ok)
            try:
                h = unpack_head(raw)
            except FramingError as e:
                self._die(e)
            if h.kind != HELLO and h.epoch != self.epoch:
                self._die(FramingError("a head from a different link epoch"))
            if h.kind == PING:  # answered wherever it arrives, so a ping never waits behind our own wait
                self._send_head(PONG, h.seq)
                continue
            if h.kind == BYE:
                self._die(LinkError("the peer closed the link"))
            if expect is not None and (h.kind not in expect or (seq is not None and h.seq != seq)):
                self._die(FramingError("expected kind %s seq %s, got kind %d seq %d"
                                       % (list(expect), seq, h.kind, h.seq)))
            return h

    # -- cable side: any fault here switches to TCP --
    def _tb_fail(self, reason):
        """Stop using the cable. Each failure doubles the wait before the next SYNC attempt."""
        self.stats["tb_failures"] += 1
        self._streak, self._good = self._streak + 1, 0
        self._retry_at = self._clock() + min(600.0, self.cooloff_s * 2 ** (self._streak - 1))
        self.tb_ok, self.tb_reason = False, "failed: %s" % reason

    def _recv_body(self, view):
        """A TCP body, read into place: each mebibyte gets its own 30 s, so a
        long one is not cut off for being long."""
        for off in range(0, len(view), 1 << 20):
            self._fill(view[off:off + (1 << 20)], self._clock() + 30.0)

    def _io_ms(self):
        return max(1, int(self.io_timeout_s * 1000))

    def _device_error(self, e):
        """The name of a device error for ``tb_reason``; ENODEV also marks the device as gone with its cable."""
        if e.errno == errno.ENODEV:
            self._gone = True
        return _errname(e)

    def _revive(self):
        """Whether the link holds a device worth a SYNC. One that answered
        ENODEV is not: its descriptor is dead for good, and a cable that came
        back is a new device, which the opener is asked for here."""
        if not self._gone:
            return True
        try:
            new = self._reopen() if self._reopen is not None else None
        except (OSError, TbxdmaUnavailable):
            new = None
        if new is None:
            return False
        old, self.device, self._gone = self.device, new, False
        self.stats["reopens"] += 1
        try:
            old.close()
        except OSError:
            pass
        return True

    def _sync_and_probe(self, lead, nonce):
        """SYNC, then one head each way over the cable carrying a nonce agreed
        on the authenticated socket: the cable is this peer's and it is aligned.
        An end that finds only here that its device went with the cable opens
        the new one and tries once more: the other end's SYNC is still waiting."""
        fault = self._sync_and_probe_once(lead, nonce)
        if fault and self._gone and self._revive():
            fault = self._sync_and_probe_once(lead, nonce)
        return fault

    def _sync_and_probe_once(self, lead, nonce):
        probe, echo = pack_head(PROBE, self.epoch, nonce), pack_head(PROBE, self.epoch, nonce, flags=ECHO)
        try:
            self.device.sync(int(self.sync_timeout_s * 1000))
            if lead:
                self.device.send(probe, self._io_ms())
                return None if self.device.recv(HEAD_LEN, self._io_ms()) == echo else "the probe came back wrong"
            if self.device.recv(HEAD_LEN, self._io_ms()) != probe:
                return "the probe arrived wrong"
            self.device.send(echo, self._io_ms())
            return None
        except OSError as e:
            return "sync or probe: %s" % self._device_error(e)

    def _settle(self, mine, theirs):
        if mine is None and theirs.kind == TBX_OK:
            self.tb_ok, self.tb_reason = True, "in use"
        else:
            self._tb_fail(mine or "the peer could not bring the cable up")
        return self.tb_ok

    def _bring_up(self, wait=None):
        """Lead side of (re)starting the cable. Both ends agree on TCP first.
        The peer answers the request from ``recv()``; ``wait`` is how long it
        may take to get there, for a caller that is itself prepared to wait."""
        nonce = secrets.randbits(63) | 1
        self._send_head(RESYNC, nonce)
        if self._read_head(max(wait or 0.0, self.io_timeout_s + 5), (RESYNC_ACK, NAK)).kind == NAK:
            self._tb_fail("the peer has no usable device")
            return False
        mine = self._sync_and_probe(True, nonce)
        self._send_head(TBX_BAD if mine else TBX_OK)
        return self._settle(mine, self._read_head(self.sync_timeout_s + 2 * self.io_timeout_s + 5, (TBX_OK, TBX_BAD)))

    def _answer_resync(self, h):
        if self.device is None or not self._revive():
            self._send_head(NAK, h.seq)
            return False
        self._send_head(RESYNC_ACK, h.seq)
        mine = self._sync_and_probe(False, h.seq)
        theirs = self._read_head(self.sync_timeout_s + 2 * self.io_timeout_s + 5, (TBX_OK, TBX_BAD))
        self._send_head(TBX_BAD if mine else TBX_OK)
        return self._settle(mine, theirs)

    def handshake(self, timeout=10.0):
        """Exchange hellos, then try the cable when both ends hold a device.
        Returns True when the cable is in use; False means TCP, with the
        reason in ``tb_reason``. Call it on both ends at once."""
        self._alive()
        mine = secrets.randbits(63) | 1
        self._send_raw(pack_head(HELLO, 0, mine, self.chunk if self.device else 0,
                                 flags=HAS_TBX if self.device else 0))
        h = self._read_head(timeout, (HELLO,))
        self.epoch = (mine ^ h.seq) or 1
        self._peer_has_tb = bool(h.flags & HAS_TBX)
        if self._peer_has_tb:
            if h.length % FRAME_SIZE or not 0 < h.length <= MAX_CHUNK:
                self._die(FramingError("the peer's hello names a chunk of %d bytes" % h.length))
            self.chunk = min(self.chunk, h.length)
        if self.device is None:
            return False
        if not self._peer_has_tb:
            self.tb_reason = "the peer has no tb_xdma device"
            return False
        if self.initiator:
            return self._bring_up(timeout)
        return self._answer_resync(self._read_head(timeout, (RESYNC,)))

    def _maybe_resync(self, wait=None):
        if (self._gone and not self.tb_ok and self._resync_streak < self.max_resyncs
                and self._clock() >= self._retry_at and not self._revive()):
            # Still no cable. Look again after a cool-off: that costs a read of sysfs, where a SYNC that
            # cannot work would cost a retry and the peer's time.
            self._retry_at = self._clock() + self.cooloff_s
            return
        if (self.device is not None and self._peer_has_tb and not self.tb_ok
                and self.tb_reason.startswith("failed") and self._resync_streak < self.max_resyncs
                and self._clock() >= self._retry_at):
            self.stats["resyncs"] += 1
            self._resync_streak += 1
            self._bring_up(wait)

    def _cable_ok(self):
        """A body crossed the cable with no fault. ``healthy_after`` of them
        in a row and the cable has proven itself: its next failure starts
        from the first cool-off and a full count of retries, not from where
        an old one left off."""
        self._good += 1
        if self._good >= self.healthy_after:
            self._streak = self._resync_streak = 0

    def cable_failed(self, reason):
        """For a caller that used ``device`` itself and saw it fail: leave the
        cable alone until a resync. Messages go by the socket meanwhile."""
        self._tb_fail(reason)

    def resync(self, timeout=None):
        """Bring the cable up again now instead of after the cool-off: SYNC,
        then a probe both ends confirm. The peer must be in ``recv()``, or get
        there within ``timeout``. Returns whether the cable is in use."""
        self._alive()
        if self.device is None or not self._peer_has_tb or not self._revive():
            return False
        self.stats["resyncs"] += 1
        return self._bring_up(timeout)

    def _ask_before(self, head, wait):
        """Send ``head`` with a ping ahead of it, in one write, and return once
        the peer answered the ping: it is in the read that takes the head
        next, so the device waits that follow start against a receiver that
        is there. Waits on the socket, up to ``wait``; no answer ends the
        link, as no confirmation in that time would have."""
        nonce = secrets.randbits(32)
        self._send_raw(pack_head(PING, self.epoch, nonce) + head)
        self._read_head(wait, (PONG,), nonce)

    def _tb_send_body(self, data, seq):
        try:
            for idx, off in enumerate(range(0, len(data), self.chunk)):
                chunk = data[off:off + self.chunk]
                self.device.send(chunk, self._io_ms())
                want = pack_head(CHUNK_ACK, self.epoch, seq, idx, zlib.crc32(chunk))
                if self.device.recv(HEAD_LEN, self._io_ms()) != want:
                    return "the peer did not confirm chunk %d" % idx
        except OSError as e:
            return "send: %s" % self._device_error(e)
        return None

    def _tb_recv_body(self, view, seq):
        """A cable body, received into place chunk by chunk. Returns the fault, or None."""
        try:
            for idx, off in enumerate(range(0, len(view), self.chunk)):
                chunk = view[off:off + self.chunk]
                self.device.recv_into(chunk, self._io_ms())
                self.device.send(pack_head(CHUNK_ACK, self.epoch, seq, idx, zlib.crc32(chunk)), self._io_ms())
        except OSError as e:
            return "receive: %s" % self._device_error(e)
        return None

    def send(self, payload, timeout=30.0, cable=True):
        """Deliver one message; returns "tb_xdma" or "tcp", the path its body
        took. Returns only after the peer confirmed the exact bytes.
        ``cable=False`` keeps this message on the socket. ``payload`` is any
        bytes-like object and is not copied here: the cable path copies it
        once, chunk by chunk, into the device's pool. ``timeout`` (at least
        three device waits and a second) bounds two waits, each on its own:
        for the receiver to start reading, which a body for the cable is not
        started without, and then for its confirmation."""
        self._alive()
        data = memoryview(payload)
        if data.format != "B" or data.ndim != 1:
            data = data.cast("B")
        if len(data) > MAX_MESSAGE:
            raise ValueError("a message is at most %d bytes" % MAX_MESSAGE)
        seq, crc = self.tx_seq + 1, zlib.crc32(data)
        # The receiver may sit out a whole device wait before it can refuse.
        wait = max(timeout, 3 * self.io_timeout_s + 1)
        # Only a message that would ride the cable is worth trying it again for: a small one, or one kept on
        # the socket on request, is not held up by a SYNC it has no use for.
        rides = cable and len(data) > self.min_cable_bytes
        if rides:
            self._maybe_resync(wait)
        for via_tb in ((True, False) if rides and self.tb_ok else (False,)):
            head = pack_head(DATA, self.epoch, seq, len(data), crc, VIA_TBX if via_tb else 0)
            fault = None
            if via_tb:
                self._ask_before(head, wait)
                fault = self._tb_send_body(data, seq)
            elif len(data) <= INLINE_BYTES:
                self._send_raw(b"".join((head, data)))  # one write: the head never waits in the kernel for its body
            else:
                self._send_raw(head)
                self._send_raw(data)
            verdict = self._read_head(wait, (ACK, NAK), seq)
            if via_tb and (fault or verdict.kind == NAK):
                self._tb_fail(fault or "the peer refused the cable transfer")
            if verdict.kind == ACK:
                if verdict.crc != crc:
                    self._die(FramingError("the peer confirmed different bytes for message %d" % seq))
                self.tx_seq = seq
                if via_tb and not fault:
                    self._cable_ok()
                path = "tb_xdma" if via_tb else "tcp"
                self.stats["tb_messages" if via_tb else "tcp_messages"] += 1
                self.stats["tb_bytes" if via_tb else "tcp_bytes"] += len(data)
                return path
            if not via_tb:
                self._die(LinkError("the peer refused message %d on TCP" % seq))
        raise AssertionError("unreachable")

    def recv(self, timeout=None):
        """The next message, as a bytearray the caller owns. ``timeout``
        bounds the wait for a message to start; a quiet line raises
        LinkTimeout and the link stays usable. The body is read into place:
        one copy out of the device's pool, or none beyond the socket's."""
        self._alive()
        while True:
            h = self._read_head(timeout, idle_ok=True)
            if h.kind == RESYNC:
                self._answer_resync(h)
                continue
            if h.kind != DATA:
                self._die(FramingError("unexpected head kind %d while receiving" % h.kind))
            if h.seq > self.rx_seq + 1:
                self._die(FramingError("message %d arrived after %d: one is missing" % (h.seq, self.rx_seq)))
            if h.flags & VIA_TBX:
                if not self.tb_ok:
                    self._send_head(NAK, h.seq)  # our side of the cable is not usable: ask for TCP
                    continue
                body = bytearray(h.length)
                fault = self._tb_recv_body(memoryview(body), h.seq)
                if fault is None and zlib.crc32(body) != h.crc:
                    fault = "payload checksum mismatch"
                if fault:
                    self._tb_fail(fault)
                    self._send_head(NAK, h.seq)
                    continue
                self._cable_ok()
            else:
                body = bytearray(h.length)
                self._recv_body(memoryview(body))
                if zlib.crc32(body) != h.crc:
                    self._die(FramingError("payload checksum mismatch on TCP for message %d" % h.seq))
            self._send_head(ACK, h.seq, crc=h.crc)
            if h.seq == self.rx_seq + 1:
                self.rx_seq = h.seq
                return body
            # seq <= rx_seq: already delivered once; confirmed again, not handed out twice.

    def ping(self, timeout=5.0):
        """Seconds for a round trip through the peer's recv() or any wait of
        its own. No answer in time ends the link."""
        self._alive()
        nonce, t0 = secrets.randbits(32), self._clock()
        self._send_head(PING, nonce)
        self._read_head(timeout, (PONG,), nonce)
        return self._clock() - t0

    def path(self):
        return "tb_xdma" if self.tb_ok else "tcp"

    def close(self):
        if not self._dead:
            try:
                self.sock.sendall(pack_head(BYE, self.epoch, 0))
            except OSError:
                pass
        self._dead = self._dead or "closed"
        if self.device is not None:
            self.device.close()
        try:
            self.sock.close()
        except OSError:
            pass


def _tune(sock, idle_s=5, interval_s=2, count=3):
    """Two settings on the control channel. TCP_NODELAY: a head and its body
    are two writes and the answer is awaited after them, the pattern Nagle's
    algorithm holds back until the peer's delayed ACK; without it the echo
    of a small message took about 90 ms on loopback. Keepalive: a host
    that vanished is noticed after about idle + interval * count seconds,
    whatever this process is doing. Sockets that are not TCP (tests) are
    left alone."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for name, value in (("TCP_KEEPIDLE", idle_s), ("TCP_KEEPALIVE", idle_s), ("TCP_KEEPINTVL", interval_s),
                            ("TCP_KEEPCNT", count)):
            if hasattr(socket, name):
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
                except OSError:
                    pass
    except OSError:
        pass


def open_device(path=None):
    """(Device, None) for ``path`` or the first usable link, or (None, why)
    when the cable path is not available here. Never raises: no device means TCP."""
    if path is None:
        found = detect()
        if not found["available"]:
            return None, found["reason"]
        path = found["devices"][0]
    try:
        return Device(path), None
    except TbxdmaUnavailable as e:
        return None, str(e)


# ---- which cable goes where -----------------------------------------------------

def _attr(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def thunderbolt(sys_tb=SYS_TB):
    """The kernel's Thunderbolt bus as sysfs shows it: {"domains", "local_uuids"
    (this host's own router ids, what a peer sees as our unique_id), "peers"
    (hosts cabled to this one: XDomain devices, with link speed and lanes),
    "devices" (anything else on the bus, such as a dock or an eGPU)}. Reads
    only. The attribute names were checked on an M2 Max under linux-aurora;
    an XDomain peer has not been seen there yet."""
    out = {"domains": [], "local_uuids": [], "peers": [], "devices": []}
    try:
        names = sorted(os.listdir(sys_tb))
    except OSError:
        return out
    for name in names:
        d = os.path.join(sys_tb, name)
        kind = next((line[8:] for line in (_attr(os.path.join(d, "uevent")) or "").splitlines()
                     if line.startswith("DEVTYPE=")), None)
        info = {"name": name}
        info.update((k, _attr(os.path.join(d, k))) for k in ("unique_id", "vendor_name", "device_name", "rx_speed",
                                                               "tx_speed", "rx_lanes", "tx_lanes"))
        if kind == "thunderbolt_domain":
            out["domains"].append(name)
        elif kind == "thunderbolt_xdomain":
            out["peers"].append(info)
        elif kind == "thunderbolt_device" and name.endswith("-0"):  # route 0: this host's own router
            if info["unique_id"]:
                out["local_uuids"].append(info["unique_id"])
        elif kind == "thunderbolt_device":
            out["devices"].append(info)
    return out


def device_peers(sys_class=SYS_CLASS, dev_dir=DEV_DIR):
    """{"/dev/tb_xdmaN": unique_id of the host its cable ends at, or None}.
    The device hangs off a Thunderbolt service whose parent is that host."""
    out = {}
    try:
        names = sorted(n for n in os.listdir(sys_class) if n.startswith("tb_xdma"))
    except OSError:
        return out
    for n in names:
        service = os.path.realpath(os.path.join(sys_class, n, "device"))
        out[os.path.join(dev_dir, n)] = _attr(os.path.join(os.path.dirname(service), "unique_id"))
    return out


def bus_facts(sys_tb=SYS_TB, sys_class=SYS_CLASS, dev_dir=DEV_DIR):
    """What a node reports of its Thunderbolt bus so that the cluster can tell
    which two nodes share a cable: {"local_uuids", "peers" (hosts on the bus:
    id, bus name, speed, lanes), "device_peers" ({"/dev/tb_xdmaN": the id its
    cable ends at})}. Reads sysfs only. A node that is not Linux, or has no
    Thunderbolt domain, reports all three empty."""
    bus = thunderbolt(sys_tb)
    keep = ("name", "unique_id", "rx_speed", "tx_speed", "rx_lanes", "tx_lanes")
    return {"local_uuids": bus["local_uuids"], "peers": [{k: p.get(k) for k in keep} for p in bus["peers"]],
            "device_peers": device_peers(sys_class, dev_dir)}


def bus_of(facts):
    """A node's reported bus with every field the shape it should have, or None when it reports none."""
    bus = facts.get("thunderbolt") if isinstance(facts, dict) else None
    if not isinstance(bus, dict):
        return None
    def listed(key):
        return bus[key] if isinstance(bus.get(key), list) else []
    ends = bus.get("device_peers")
    return {"local_uuids": [u for u in listed("local_uuids") if isinstance(u, str) and u],
            "peers": [p for p in listed("peers") if isinstance(p, dict) and isinstance(p.get("unique_id"), str)],
            "device_peers": {dev: uid for dev, uid in (ends.items() if isinstance(ends, dict) else ())
                             if isinstance(dev, str) and isinstance(uid, str)}}


BOTH_ENDS = "each end's sysfs names the other"


def pair_cable(fa, fb):
    """Whether a Thunderbolt cable joins these two nodes, from both nodes'
    facts: {"cabled": True, False or None, "reason", "a_sees_b", "b_sees_a",
    "a_device", "b_device", "a_link", "b_link"}. An end "sees" the other when
    a host on its bus carries one of the other's own router ids. None means
    it cannot be told: an end reports no bus (macOS, no Thunderbolt domain,
    or an agent older than this fact). The devices are the tb_xdma devices
    sysfs places at the far end's id; the links are each end's bus entry for
    the other (speed, lanes). Like ``choose_device`` this reads sysfs ids,
    which are a hint: the handshake's nonce probe is what proves a cable."""
    out = {"cabled": None, "reason": None, "a_sees_b": None, "b_sees_a": None, "a_device": None, "b_device": None,
           "a_link": None, "b_link": None}
    a, b = bus_of(fa), bus_of(fb)
    silent = [side for side, bus in (("a", a), ("b", b)) if not bus or not bus["local_uuids"]]
    if silent:
        out["reason"] = "%s no Thunderbolt bus" % ("a and b report" if len(silent) == 2 else silent[0] + " reports")
        return out
    for side, mine, theirs in (("a", a, b), ("b", b, a)):
        link = next((p for p in mine["peers"] if p.get("unique_id") in theirs["local_uuids"]), None)
        out["%s_link" % side] = link
        out["%s_device" % side] = next((dev for dev, uid in sorted(mine["device_peers"].items())
                                       if uid in theirs["local_uuids"]), None)
    out["a_sees_b"], out["b_sees_a"] = out["a_link"] is not None, out["b_link"] is not None
    if out["a_sees_b"] and out["b_sees_a"]:
        out.update(cabled=True, reason=BOTH_ENDS)
    elif out["a_sees_b"] or out["b_sees_a"]:
        seer, blind = ("a", "b") if out["a_sees_b"] else ("b", "a")
        out.update(cabled=True, reason="only %s's sysfs names the other end: %s has not found it on its bus"
                   % (seer, blind))
    else:
        out.update(cabled=False, reason="neither end's sysfs names the other")
    return out


def choose_device(peer_uuids, path=None, found=None, peers=None):
    """(path or None, why): the device to open for a peer whose own router
    ids are ``peer_uuids``. A path named by hand wins. Otherwise the device
    whose cable, by sysfs, ends at that peer. The ids are a hint for a node
    with more than one cable, never a verdict: with no match the first usable
    device is tried, and the handshake's nonce probe decides."""
    if path:
        return path, "named by hand"
    found = detect() if found is None else found
    if not found["available"]:
        return None, found["reason"]
    peers = device_peers() if peers is None else peers
    wanted = set(peer_uuids or ())
    for dev in found["devices"]:
        if peers.get(dev) and peers[dev] in wanted:
            return dev, "sysfs says this cable ends at the peer"
    return found["devices"][0], "first usable device (sysfs does not match one to the peer)"


def device_again(peer_uuids, was=None, path=None, found=None, peers=None):
    """The device to open for a link whose cable went and came back, or None
    while there is none. The kernel may give the new device another number,
    so it is chosen afresh: a path named by hand, else the device sysfs says
    ends at the peer (by the ids the peer gave, or by ``was``, the id the
    link's first device ended at), else one whose end sysfs does not say.

    Never a device that sysfs says ends at another host. At the first choice
    such a device is tried when nothing matches, and the probe decides. Here
    it would be the cable of another pair on a node with two: the link whose
    own cable is out would take it, keep that pair off it (the kernel allows
    one opener) and spend its retries on a peer that has no device."""
    if path:
        return path
    found = detect() if found is None else found
    if not found["available"]:
        return None
    peers = device_peers() if peers is None else peers
    wanted = set(peer_uuids or ()) | ({was} if was else set())
    if not wanted:  # nothing says where the peer is: no device can be ruled out
        return found["devices"][0]
    ends = [(dev, peers.get(dev)) for dev in found["devices"]]
    at_peer, unsaid = [d for d, end in ends if end in wanted], [d for d, end in ends if not end]
    return (at_peer or unsaid or [None])[0]


def introduce(sock, timeout=10.0, uuids=None):
    """Right after authentication each end tells the other its own router
    ids, so each can pick the cable that ends at the other. Returns what the
    peer said. A hint only: nothing here is trusted for more than a choice."""
    mine = json.dumps({"uuids": thunderbolt()["local_uuids"] if uuids is None else uuids}).encode()
    sock.settimeout(timeout)
    try:
        sock.sendall(struct.pack("<I", len(mine)) + mine)
        (n,) = struct.unpack("<I", _exact(sock, 4))
        if n > 4096:
            raise LinkError("the peer's introduction is %d bytes" % n)
        said = json.loads(_exact(sock, n))
        if not isinstance(said, dict) or not isinstance(said.get("uuids", []), list):
            raise LinkError("the peer's introduction is not what one looks like")
        return said
    except (OSError, EOFError, ValueError) as e:
        raise LinkError("introduction did not complete: %s" % (e,))
    finally:
        sock.settimeout(None)


def connect_link(sock, key, initiator, device_path=None, use_cable=True, **link_kw):
    """Everything between a connected socket and a usable Link: authenticate,
    introduce, pick and open the device, handshake. Returns (link, note); the
    note says which device was chosen and why, or why none. The socket is
    closed when this raises LinkError."""
    link = device = None
    try:
        authenticate(sock, key, initiator=initiator)
        peer = introduce(sock)
        reopen = None
        if use_cable:
            path, note = choose_device(peer.get("uuids"), device_path)
            device, why = open_device(path) if path else (None, note)
            note = why or "%s: %s" % (path, note)
            was = device_peers().get(path) if device is not None else None

            def reopen():
                """The device again, after its cable came back."""
                again = device_again(peer.get("uuids"), was, device_path)
                return open_device(again)[0] if again else None
        else:
            note = "the cable was left out on request"
        link = Link(sock, device, initiator=initiator, reopen=reopen, **link_kw)
        link.handshake()
        return link, note
    except BaseException:  # whatever went wrong, the socket and the device do not outlive it
        if link is not None:
            link.close()
        else:
            if device is not None:
                device.close()
            sock.close()
        raise


# ---- files: the shape joint_engine.transport_kv reports -----------------------
FILE_PART = 8 << 20


def send_file(link, path, timeout=600.0):
    """Send one file; returns {"bytes", "seconds", "path", "sha256",
    "sha_verified"}. The receiver's SHA-256 of what it stored must equal ours."""
    t0, digest, paths = time.monotonic(), hashlib.sha256(), set()
    size = os.path.getsize(path)
    link.send(json.dumps({"bytes": size}).encode(), timeout)
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(FILE_PART), b""):
            digest.update(part)
            paths.add(link.send(part, timeout))
    stored = json.loads(link.recv(timeout))
    if stored.get("sha256") != digest.hexdigest() or stored.get("bytes") != size:
        raise LinkError("the receiver stored %s bytes hashing to %s; %d bytes hashing to %s were sent"
                        % (stored.get("bytes"), stored.get("sha256"), size, digest.hexdigest()))
    return {"bytes": size, "seconds": time.monotonic() - t0, "sha256": digest.hexdigest(), "sha_verified": True,
            "path": "+".join(sorted(paths)) or link.path()}


def recv_file(link, path, timeout=600.0):
    """Receive one file into ``path`` (chosen here, never by the peer). It
    is written beside the target and renamed when whole: a partial copy is
    not a file."""
    t0, digest, got = time.monotonic(), hashlib.sha256(), 0
    announcement = link.recv(timeout)
    try:
        header = json.loads(announcement)
    except (ValueError, RecursionError) as e:
        raise FramingError("invalid file size announcement") from e
    size = header.get("bytes") if isinstance(header, dict) else None
    if type(size) is not int or size < 0:
        raise FramingError("file size must be a non-negative integer")
    tmp = path + ".part"
    try:
        with open(tmp, "wb") as f:
            while got < size:
                part = link.recv(timeout)
                if not part or len(part) > size - got:
                    raise FramingError("a file part of %d bytes with %d left" % (len(part), size - got))
                f.write(part)
                digest.update(part)
                got += len(part)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    link.send(json.dumps({"bytes": got, "sha256": digest.hexdigest()}).encode(), timeout)
    return {"bytes": got, "seconds": time.monotonic() - t0, "sha256": digest.hexdigest(), "path": link.path()}


# ---- link check: python -m omarchy_cluster.tbxdma_transport --------------------

def _endpoint(text):
    """``--addr`` as (host, port): ``host:port``, ``[ipv6]:port`` or ``:port`` to bind all.

    A bare IPv6 address leaves no place for the port: rpartition would cut it
    at its own last colon and silently parse host and port out of the address,
    so it is refused with a hint rather than mis-bound."""
    text = (text or "").strip()
    if text.startswith("["):
        host, sep, rest = text[1:].partition("]")
        if not sep or not host or not rest.startswith(":"):
            raise ValueError("bad --addr %r: use [ipv6]:port" % text)
        port_s = rest[1:]
    else:
        host, _, port_s = text.rpartition(":")
        if ":" in host:
            raise ValueError("bad --addr %r: an IPv6 address needs [brackets]:port" % text)
    try:
        port = int(port_s)
    except ValueError:
        raise ValueError("bad --addr %r" % text) from None
    if not 1 <= port <= 65535:
        raise ValueError("bad --addr %r: port out of range" % text)
    return host or "0.0.0.0", port


def main(argv=None):
    import argparse
    from . import token
    p = argparse.ArgumentParser(prog="python -m omarchy_cluster.tbxdma_transport", description=(
        "Check a BoltLink (tb_xdma) cable between two nodes. status: what this node has. serve: echo each "
        "peer's messages, one peer at a time, until interrupted. check: connect, time echoed messages and ping. "
        "Run check once as is and once with --tcp to compare the cable with TCP on the same wire."))
    p.add_argument("mode", choices=("status", "serve", "check"))
    p.add_argument("--addr", help="IP:PORT to listen on (serve) or connect to (check); use the cable's network")
    p.add_argument("--device", help="/dev/tb_xdmaN; default: the first usable one")
    p.add_argument("--size", type=int, default=4 << 20, help="bytes per timed message (default 4 MiB)")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--tcp", action="store_true", help="check: leave the cable out, for the TCP comparison")
    o = p.parse_args(argv)
    if o.mode == "status":
        print(json.dumps(detect(), indent=2))
        return 0
    if not o.addr:
        p.error("--addr is required")
    try:
        ep = _endpoint(o.addr)
    except ValueError as e:
        p.error(str(e))
    key = token.read()
    if o.mode == "serve":
        with socket.create_server(ep) as srv:
            while True:
                sock, peer = srv.accept()
                link = None
                try:
                    link, why = connect_link(sock, key, False, o.device)
                    print("peer %s: path %s (%s; %s)" % (peer[0], link.path(), link.tb_reason, why), flush=True)
                    while True:
                        link.send(link.recv())
                except LinkError as e:
                    print("peer %s: link ended: %s" % (peer[0], e), flush=True)
                finally:
                    if link is not None:
                        link.close()
    sock = socket.create_connection(ep, timeout=10)
    sock.settimeout(None)
    link, why = connect_link(sock, key, True, o.device, use_cable=not o.tcp)
    payload = secrets.token_bytes(o.size)
    t0 = time.monotonic()
    for _ in range(o.count):
        link.send(payload)
        if link.recv(60) != payload:
            raise SystemExit("echo differs from what was sent")
    dt = time.monotonic() - t0
    out = {"path": link.path(), "tb_reason": link.tb_reason, "device": why, "round_trips": o.count,
           "bytes_each_way": o.size, "seconds": round(dt, 4),
           "gbit_s_each_way": round(o.count * o.size * 8 / dt / 1e9, 3),
           "ping_ms": [round(link.ping() * 1e3, 3) for _ in range(5)], "stats": link.stats}
    link.close()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
