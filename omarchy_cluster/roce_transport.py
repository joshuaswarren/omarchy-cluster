"""RoCEv2 activation-hop transport: RDMA WRITE for the joint engine's KV slot
file, with a zero-crash fallback to the HTTP agent path.

The live Studio<->Spark ConnectX pair measured 6.96 us typical per-hop
latency at path MTU 1024 (9.41 Gbit/s goodput, payload verified) against
~0.35 ms Ethernet TCP RTT - a 50x win for per-token activation hops. Bulk
weight moves stay on TCP: their cost is bandwidth, where TCP's 12-15 Gbit/s
beats RoCE's 9.41.

No verbs struct is touched from Python. The hardware surface is a small C
shim (``omarchy_cluster/roce_shim.c``, built by ``tools/build-roce-shim.sh``
against <infiniband/verbs.h>) exposing a flat int/pointer ABI that this
module drives with ctypes; every layout question therefore lives in real C.
The shim is loaded from ``OMARCHY_ROCE_SHIM`` or
``omarchy_cluster/libroce_shim.so``; absent shim -> ``load_shim()`` returns
None -> every caller falls back to the HTTP path.

Pieces:

- ``prefer_roce(route)``      pure dispatch from a links.json route dict.
- ``frame_chunk``/``unframe_chunk``  pure wire framing per chunk: u64 payload
                              length, u32 crc32, u32 seq, u32 total chunks,
                              payload. The crc is verified on receipt.
- ``exchange_info``           pure QP/PSN/GID/rkey/vaddr/buf_len exchange over
                              injected control pipes (the live control
                              channel is the agent's HTTP POST).
- ``load_shim``/``Shim``      the ctypes wrapper over the shim's flat ABI.
- ``RoceLink``                arm/connect/send_file/recv_file over a narrow
                              shim interface (open/register/gid/qp_num/psn/
                              rkey/vaddr/buf_len/buf/post_write/read/
                              write_local/clear_tail/connect/close) -
                              ``FakeShim`` in tests drives the identical
                              surface. Slot files stream in chunks sized to
                              the registered buffer, so >1 MiB KV slots work
                              with a 1 MiB receiver window.
- ``agent_send_kv``           agent-side sender for /v1/roce-send.
- ``roce_kv_transport``       the joint engine factory: a ``transport_kv``-
                              compatible callable for an rdma_capable route
                              with a measured sub-50 us hop, or None. The
                              joint engine catches any residual
                              ``RoceUnavailable`` - never a crash.
"""
from __future__ import annotations

from omarchy_cluster.cp_kv import stage_batches

import ctypes
import http.client
import json
import os
import ssl
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.request
import weakref
import zlib

COMMIT_STEP = 1  # the tail flag carries (seq + COMMIT_STEP); 0 means idle
FRAME_HEAD = struct.Struct("<QIII")  # payload len, crc32, chunk seq, total
MTU_ENUM = {256: 1, 512: 2, 1024: 3, 2048: 4, 4096: 5}


def _announced_mtu(value):
    """A path MTU as an end announced it, as a number of bytes; 1024 for none
    and for anything that is not a positive number."""
    try:
        n = int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 1024
    return n if n > 0 else 1024


def shared_mtu_enum(local, peer):
    """The path MTU both ends of a hop put on their queue pair: the smaller of
    the two they announced, so neither sends a packet the other's port or
    queue pair cannot take. Each end used to take the peer's figure, which
    crosses them over whenever the two differ (one end at 1024, the other at
    4096, each set to the other's). An end that announced none, or something
    that is not a number, counts as 1024; a size that is not a RoCE MTU takes
    the largest enum entry that still fits it (256 when even that is too big).
    Both ends see the same two announcements, so both arrive
    at the same answer whatever was announced."""
    smaller = min(_announced_mtu(local), _announced_mtu(peer))
    fits = [m for m in MTU_ENUM if m <= smaller]
    # The largest expressible MTU that still fits: a 700-byte announcement
    # gets 512, not the 1024 a plain table lookup would oversize it to.
    return MTU_ENUM[max(fits) if fits else min(MTU_ENUM)]
_PORT = 1
DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
ALLREDUCE_DIRECT_THRESHOLD = 32768  # 1-RTT fused exchange+reduce <=32 KiB; 2-step ring above

# Credit-paced 2 MiB staging ring (sushi v1.11.0 MSV geometry): 4 ring slots
# x 512 KiB with a 4-chunk send window and receiver credit refills every 2
# consumed chunks - the sender pipelines whole window without the per-chunk
# ack round trip the stop-and-wait path pays. Flag and ack words live in the
# buffer tail: per-(wire, slot) commit flags at RING_FLAG_BASE, one consumed
# count per wire at RING_ACK_BASE - one writer per word either way.
RING_SLOTS = 4
RING_SLOT_BYTES = 512 * 1024
RING_WINDOW = 4
RING_CREDIT_BATCH = 2
RING_MAX_WIRES = 4
RING_PAYLOAD = RING_SLOT_BYTES - FRAME_HEAD.size
RING_FLAG_BASE = RING_SLOTS * RING_SLOT_BYTES
RING_ACK_BASE = RING_FLAG_BASE + RING_MAX_WIRES * RING_SLOTS * 4
RING_BUF_LEN = RING_ACK_BASE + RING_MAX_WIRES * 4
RING_GEOMETRY = {"slots": RING_SLOTS, "slot_bytes": RING_SLOT_BYTES,
                 "window": RING_WINDOW, "credit_batch": RING_CREDIT_BATCH,
                 "buf_len": RING_BUF_LEN}


def _bf16_to_f32_py(b):
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _f32_to_bf16_py(f):
    try:
        u = struct.unpack("<I", struct.pack("<f", f))[0]
    except OverflowError:
        return 0xFF80 if f < 0 else 0x7F80
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


# Below this size the scalar loops are cheaper than setting up NumPy views.
_X16_NUMPY_MIN_BYTES = 512

_np_cache = []


def _numpy():
    # The no-shim paths also run on minimal hosts without NumPy.
    if not _np_cache:
        try:
            import numpy
        except ImportError:
            numpy = None
        _np_cache.append(numpy)
    return _np_cache[0]


def _add_bf16_bytes_np(dst_bytes, src_bytes, np):
    """The bf16 pair sum the shim's kernel does, vectorized: each code widened
    to its f32 bits, added in f32, packed back with the same RNE rules."""
    d = np.frombuffer(dst_bytes, dtype="<u2").astype(np.uint32)
    s = np.frombuffer(src_bytes, dtype="<u2").astype(np.uint32)
    with np.errstate(all="ignore"):
        total = (d << 16).view(np.float32) + (s << 16).view(np.float32)
    u = total.view(np.uint32)
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    packed = np.where(nan, (u >> 16) | np.uint32(0x40),
                      (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16)
    return packed.astype("<u2").tobytes()


def _add_f16_bytes_np(dst_bytes, src_bytes, np):
    """The f16 pair sum the shim's kernel does, vectorized: f32 accumulate and
    one IEEE round back to f16 (NumPy's cast is round-to-nearest-even)."""
    d = np.frombuffer(dst_bytes, dtype="<f2").astype(np.float32)
    s = np.frombuffer(src_bytes, dtype="<f2").astype(np.float32)
    with np.errstate(all="ignore"):
        total = d + s
        return total.astype("<f2").tobytes()


def _add_bf16_bytes_py(dst_bytes, src_bytes):
    np = _numpy() if len(dst_bytes) >= _X16_NUMPY_MIN_BYTES else None
    if np is not None:
        return _add_bf16_bytes_np(dst_bytes, src_bytes, np)
    import array
    a = array.array("H")
    b = array.array("H")
    a.frombytes(dst_bytes)
    b.frombytes(src_bytes)
    for i in range(len(a)):
        a[i] = _f32_to_bf16_py(_bf16_to_f32_py(a[i]) + _bf16_to_f32_py(b[i]))
    return a.tobytes()


def _add_f16_bytes_py(dst_bytes, src_bytes):
    np = _numpy() if len(dst_bytes) >= _X16_NUMPY_MIN_BYTES else None
    if np is not None:
        return _add_f16_bytes_np(dst_bytes, src_bytes, np)
    n = len(dst_bytes) // 2
    fmt = "<%de" % n
    a = struct.unpack(fmt, dst_bytes)
    b = struct.unpack(fmt, src_bytes)
    # struct 'e' uses IEEE-754 binary16 round-to-nearest-even (clamping overflow to inf)
    out = []
    for x, y in zip(a, b):
        s = float(x) + float(y)
        if s >= 65520.0:
            s = float("inf")
        elif s <= -65520.0:
            s = float("-inf")
        out.append(s)
    return struct.pack(fmt, *out)


class RoceUnavailable(Exception):
    """verbs/RDMA could not be set up: the caller must fall back to TCP."""


def prefer_roce(route, max_latency_us=50.0):
    """True when a links.json route is RDMA-capable with a measured
    sub-threshold hop latency and a known path MTU - i.e. a live RoCE path.
    Anything else (no measurement, tools absent) stays on TCP."""
    return bool(
        route
        and route.get("rdma_capable")
        and route.get("latency_us") is not None
        and 0 < route["latency_us"] <= max_latency_us
        and route.get("path_mtu")
    )


def frame_chunk(payload, seq, total):
    """One chunk's wire frame: head + payload."""
    return FRAME_HEAD.pack(len(payload), zlib.crc32(payload) & 0xFFFFFFFF,
                           seq, total) + payload


def frame_bytes_into(dst_mv, payload, seq, total):
    """Pack `payload` into `dst_mv` in place with zero intermediate frame copy.
    Returns total framed byte length (FRAME_HEAD.size + len(payload))."""
    src = memoryview(payload)
    if src.ndim != 1 or src.format != "B":
        src = src.cast("B")
    n = len(src)
    need = FRAME_HEAD.size + n
    if len(dst_mv) < need:
        raise ValueError("destination buffer %d too small for %d-byte frame"
                         % (len(dst_mv), need))
    dst_mv[FRAME_HEAD.size:need] = src
    crc = zlib.crc32(src) & 0xFFFFFFFF
    FRAME_HEAD.pack_into(dst_mv, 0, n, crc, seq, total)
    return need


def frame_chunk_into(dst_mv, f, max_payload, seq, total):
    """Read up to `max_payload` bytes directly from binary file `f` into
    `dst_mv` past the header, compute the CRC32 in place, and pack the frame
    header. Loops over `readinto` so `BufferedReader` short reads still fill
    a complete chunk. Returns the payload byte count read."""
    if len(dst_mv) < FRAME_HEAD.size + max_payload:
        raise ValueError("destination buffer %d too small for %d-byte payload"
                         % (len(dst_mv), max_payload))
    payload_buf = dst_mv[FRAME_HEAD.size:FRAME_HEAD.size + max_payload]
    n = 0
    while n < max_payload:
        got = f.readinto(payload_buf[n:])
        if not got:
            break
        n += got
    crc = zlib.crc32(payload_buf[:n]) & 0xFFFFFFFF
    FRAME_HEAD.pack_into(dst_mv, 0, n, crc, seq, total)
    return n


def unframe_chunk_view(buf):
    """Zero-copy inverse of frame_chunk returning `(payload_memoryview, seq, total)`.
    ValueError on truncation, crc mismatch, or a header whose transfer cannot
    contain the chunk it declares."""
    mv = memoryview(buf)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    if len(mv) < FRAME_HEAD.size:
        raise ValueError("frame truncated: %d bytes" % len(mv))
    n, crc, seq, total = FRAME_HEAD.unpack_from(mv, 0)
    if total == 0:
        raise ValueError("frame declares a 0-chunk transfer")
    if seq >= total:
        raise ValueError("chunk %d outside the %d-chunk transfer" % (seq, total))
    avail = len(mv) - FRAME_HEAD.size
    if n > avail:
        raise ValueError("frame truncated: %d of %d payload bytes"
                         % (avail, n))
    payload = mv[FRAME_HEAD.size:FRAME_HEAD.size + n]
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError("chunk %d crc mismatch" % seq)
    return payload, seq, total


def unframe_chunk(buf):
    """Inverse of frame_chunk; ValueError on truncation, crc mismatch, or a
    header whose transfer cannot contain the chunk it declares. A sender
    always numbers a nonempty transfer (total >= 1) and only chunks below
    it, so a frame outside that is not a frame of this transfer: on a
    WireGroup a total of 0 would otherwise end recv_file early and return
    the partial file as success, and a seq at or past total would write its
    payload at an offset outside the transfer."""
    payload, seq, total = unframe_chunk_view(buf)
    return payload.tobytes(), seq, total


def chunk_len(buf_len):
    """Payload bytes per chunk for a registered buffer: head + the sender's
    flag word + the receiver's ack word reserve."""
    return buf_len - FRAME_HEAD.size - 8


def exchange_info(send, recv, my):
    """QP/PSN/GID/rkey handshake over injected control pipes: send my info
    dict, return the peer's. Anything falsy from the peer is no handshake."""
    send(my)
    peer = recv()
    if not peer:
        raise RoceUnavailable("peer sent no connection info")
    return peer


def _track_view(views, mv):
    key = id(mv)
    views[key] = weakref.ref(
        mv, lambda r, d=views, k=key: d.pop(k, None) if d.get(k) is r else None)


def _release_views(views):
    for ref in list(views.values()):
        v = ref()
        if v is not None:
            try:
                v.release()
            except (ValueError, BufferError):
                pass
    views.clear()


class Shim:
    """ctypes wrapper over the flat C shim ABI (roce_shim.c). open() returns
    a per-handle context (two Shims never share device state); every method
    raises RoceUnavailable on a non-zero return so callers fall back."""

    def __init__(self, lib):
        self.lib = lib
        self.h = -1
        self._views = {}
        self._buf_array = None

    def _i(self, name, *argtypes):
        fn = getattr(self.lib, name)
        fn.restype = ctypes.c_int32
        fn.argtypes = [ctypes.c_int32] + list(argtypes)
        return fn

    def open(self, index=0):
        fn = getattr(self.lib, "roce_shim_open")
        fn.restype = ctypes.c_int32
        fn.argtypes = [ctypes.c_int32]
        rc = fn(index)
        if rc < 0:
            raise RoceUnavailable("shim open failed: %d" % rc)
        self.h = rc
        return rc

    def gid(self, port=_PORT, index=0):
        """The port's GID table entry at index, or None past the table end -
        the caller scans for the RoCEv2 (IPv4-mapped) entry."""
        out = ctypes.create_string_buffer(33)
        if self._i("roce_shim_gid", ctypes.c_int32, ctypes.c_int32,
                   ctypes.c_char_p)(self.h, port, index, out) != 0:
            return None
        return out.value.decode() or None

    def rkey(self):
        fn = getattr(self.lib, "roce_shim_rkey")
        fn.restype = ctypes.c_uint32
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h)

    def vaddr(self):
        fn = getattr(self.lib, "roce_shim_vaddr")
        fn.restype = ctypes.c_uint64
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h)

    def register(self, size):
        rc = self._i("roce_shim_register",
                     ctypes.c_size_t)(self.h, size)
        if rc != 0:
            raise RoceUnavailable("shim register failed: %d" % rc)

    def qp_num(self):
        fn = getattr(self.lib, "roce_shim_qp_num")
        fn.restype = ctypes.c_uint32
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h)

    def psn(self):
        fn = getattr(self.lib, "roce_shim_psn")
        fn.restype = ctypes.c_uint32
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h)

    def buf_len(self):
        fn = getattr(self.lib, "roce_shim_buf_len")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h)

    def buf_addr(self):
        fn = getattr(self.lib, "roce_shim_buf")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_int32]
        return fn(self.h) or 0

    def buffer_view(self, off, n):
        """Zero-copy writable memoryview into the registered RDMA MR.
        Directly returned views are released on close(); backing storage is
        owned by a shared ctypes exporter and freed only after all derived
        views (slices/casts) are gone."""
        if self.h < 0:
            raise RoceUnavailable("shim is closed")
        total = self.buf_len()
        if off < 0 or n < 0 or off + n > total:
            raise ValueError("buffer_view [%d:%d] out of bounds (%d)"
                             % (off, off + n, total))
        addr = self.buf_addr()
        if not addr:
            raise RoceUnavailable("shim buffer not registered")
        if (self._buf_array is None or
                ctypes.addressof(self._buf_array) != addr or
                len(self._buf_array) != total):
            self._buf_array = (ctypes.c_ubyte * total).from_address(addr)
        mv = memoryview(self._buf_array).cast("B")[off:off + n]
        _track_view(self._views, mv)
        return mv

    def read(self, off, n):
        out = ctypes.create_string_buffer(n)
        if self._i("roce_shim_read", ctypes.c_size_t,
                   ctypes.c_size_t, ctypes.c_void_p)(self.h, off, n, out) != 0:
            raise RoceUnavailable("shim read failed")
        return out.raw[:n]

    def write_local(self, off, data):
        if self._i("roce_shim_write_local", ctypes.c_size_t,
                   ctypes.c_char_p, ctypes.c_size_t)(self.h, off, bytes(data),
                                                     len(data)) != 0:
            raise RoceUnavailable("shim write_local failed")

    def post_write(self, off, n):
        """RDMA WRITE of the registered buffer's [off, off+n) to the peer at
        the same offset, completed and status-checked."""
        return self.post_write_to(off, off, n)

    def post_write_to(self, dst_off, src_off, n):
        """RDMA WRITE of [src_off, src_off+n) to the peer's dst_off."""
        rc = self._i("roce_shim_post_write_to", ctypes.c_size_t,
                     ctypes.c_size_t,
                     ctypes.c_size_t)(self.h, dst_off, src_off, n)
        if rc != 0:
            raise RoceUnavailable("completion status %d" % rc)

    def wait_u64(self, off, expected, timeout_us=10_000_000):
        rc = self._i("roce_shim_wait_u64", ctypes.c_size_t,
                     ctypes.c_uint64, ctypes.c_uint64)(
            self.h, off, expected, timeout_us)
        if rc != 0:
            raise RoceUnavailable("wait_u64 failed: %d" % rc)

    def stage_alloc(self, n):
        """Register the staging MR (CP-KV contiguous send-buffer staging).
        Re-allocating replaces the previous staging buffer."""
        if self._i("roce_shim_stage_alloc", ctypes.c_size_t)(self.h, n) != 0:
            raise RoceUnavailable("stage alloc failed")

    def stage_fill(self, stage_off, src_off, n):
        """Gather [src_off, src_off+n) of the data MR into the staging MR."""
        if self._i("roce_shim_stage_fill", ctypes.c_size_t, ctypes.c_size_t,
                   ctypes.c_size_t)(self.h, stage_off, src_off, n) != 0:
            raise RoceUnavailable("stage fill failed")

    def stage_write_to(self, dst_off, stage_off, n):
        """One RDMA_WRITE of the staged batch to the peer's staged window:
        a whole batch of up to 16 chunks rides one post and one poll."""
        rc = self._i("roce_shim_stage_write_to", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t)(self.h, dst_off,
                                                       stage_off, n)
        if rc != 0:
            raise RoceUnavailable("completion status %d" % rc)

    def stage_free(self):
        if self.h >= 0 and getattr(self.lib, "roce_shim_stage_free", None):
            self._i("roce_shim_stage_free")(self.h)
        # the C side freed the staging MR; drop the cached length so the
        # next stage_gather_write re-allocs instead of stage_fill'ing a
        # freed buffer (FakeShim already resets its own _stage_len)
        self._stage_len = 0

    def send_tensor(self, tx_off, rx_off, ack_off, flag_rel, payload_bytes,
                    seq, timeout_us=10_000_000, src=None):
        c_ack = ctypes.c_size_t(-1).value if ack_off is None else ack_off
        ptr, _keep = _buf_ptr_keepalive(src)
        rc = self._i("roce_shim_send_tensor", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                     ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64,
                     ctypes.c_uint64)(
            self.h, tx_off, rx_off, c_ack, flag_rel, ptr, payload_bytes,
            seq, timeout_us)
        if rc != 0:
            raise RoceUnavailable("send_tensor failed: %d" % rc)

    def recv_tensor(self, rx_off, ack_off, flag_rel, payload_bytes, seq,
                    timeout_us=10_000_000):
        c_ack = ctypes.c_size_t(-1).value if ack_off is None else ack_off
        rc = self._i("roce_shim_recv_tensor", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                     ctypes.c_uint64, ctypes.c_uint64)(
            self.h, rx_off, c_ack, flag_rel, payload_bytes, seq, timeout_us)
        if rc != 0:
            raise RoceUnavailable("recv_tensor failed: %d" % rc)

    def exchange_buf(self, tx_off, rx_off, flag_rel, payload_bytes, seq,
                     timeout_us=10_000_000, src=None):
        ptr, _keep = _buf_ptr_keepalive(src)
        rc = self._i("roce_shim_exchange_buf", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64)(
            self.h, tx_off, rx_off, flag_rel, ptr, payload_bytes,
            seq, timeout_us)
        if rc != 0:
            raise RoceUnavailable("exchange_buf failed: %d" % rc)

    def reduce_add_f32(self, dst_off, src_off, count):
        rc = self._i("roce_shim_reduce_add_f32", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t)(
            self.h, dst_off, src_off, count)
        if rc != 0:
            raise RoceUnavailable("reduce_add_f32 failed: %d" % rc)

    def reduce_copy_add_f32(self, dst_off, rx_off, keep_mv, count):
        ptr, _keep = _writable_buf_ptr_keepalive(keep_mv)
        rc = self._i("roce_shim_reduce_copy_add_f32", ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)(
            self.h, dst_off, rx_off, ptr, count)
        if rc != 0:
            raise RoceUnavailable("reduce_copy_add_f32 failed: %d" % rc)

    def reduce_copy_add_bf16(self, dst_off, rx_off, keep_mv, count):
        if hasattr(self.lib, "roce_shim_reduce_copy_add_bf16"):
            ptr, _keep = _writable_buf_ptr_keepalive(keep_mv)
            rc = self._i("roce_shim_reduce_copy_add_bf16", ctypes.c_size_t,
                         ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)(
                self.h, dst_off, rx_off, ptr, count)
            if rc != 0:
                raise RoceUnavailable("reduce_copy_add_bf16 failed: %d" % rc)
            return
        nb = count * 2
        out = _add_bf16_bytes_py(bytes(keep_mv), self.read(rx_off, nb))
        keep_mv[:] = out
        self.write_local(dst_off, out)

    def reduce_copy_add_f16(self, dst_off, rx_off, keep_mv, count):
        if hasattr(self.lib, "roce_shim_reduce_copy_add_f16"):
            ptr, _keep = _writable_buf_ptr_keepalive(keep_mv)
            rc = self._i("roce_shim_reduce_copy_add_f16", ctypes.c_size_t,
                         ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)(
                self.h, dst_off, rx_off, ptr, count)
            if rc != 0:
                raise RoceUnavailable("reduce_copy_add_f16 failed: %d" % rc)
            return
        nb = count * 2
        out = _add_f16_bytes_py(bytes(keep_mv), self.read(rx_off, nb))
        keep_mv[:] = out
        self.write_local(dst_off, out)

    def exchange_reduce(self, tx_off, rx_off, flag_rel, buf_mv, count,
                        dtype_code, seq, timeout_us=10_000_000):
        if hasattr(self.lib, "roce_shim_exchange_reduce"):
            ptr, _keep = _writable_buf_ptr_keepalive(buf_mv)
            rc = self._i("roce_shim_exchange_reduce", ctypes.c_size_t,
                         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                         ctypes.c_size_t, ctypes.c_int32, ctypes.c_uint64,
                         ctypes.c_uint64)(
                self.h, tx_off, rx_off, flag_rel, ptr, count, dtype_code,
                seq, timeout_us)
            if rc != 0:
                raise RoceUnavailable("exchange_reduce failed: %d" % rc)
            return
        elem = 4 if dtype_code == DTYPE_F32 else 2
        nb = count * elem
        self.exchange_buf(tx_off, rx_off, flag_rel, nb, seq, timeout_us,
                          src=buf_mv)
        rx_bytes = self.read(rx_off, nb)
        if dtype_code == DTYPE_F32:
            import array
            a = array.array("f")
            b = array.array("f")
            a.frombytes(buf_mv)
            b.frombytes(rx_bytes)
            for i in range(count):
                a[i] += b[i]
            buf_mv[:] = a.tobytes()
        elif dtype_code == DTYPE_BF16:
            buf_mv[:] = _add_bf16_bytes_py(bytes(buf_mv), rx_bytes)
        elif dtype_code == DTYPE_F16:
            buf_mv[:] = _add_f16_bytes_py(bytes(buf_mv), rx_bytes)
        else:
            raise RoceUnavailable("exchange_reduce failed: -6")

    def connect(self, peer_gid_hex, peer_qp, peer_psn, mtu_enum,
                peer_rkey, peer_vaddr, self_psn=0, sgid_index=0):
        rc = self._i("roce_shim_connect",
                     ctypes.c_char_p, ctypes.c_uint32,
                     ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32,
                     ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32)(
            self.h, peer_gid_hex.encode(), peer_qp, peer_psn, mtu_enum,
            peer_rkey, peer_vaddr, self_psn, sgid_index)
        if rc != 0:
            raise RoceUnavailable("shim connect failed: %d" % rc)

    def close(self):
        _release_views(self._views)
        arr = self._buf_array
        self._buf_array = None
        if self.h >= 0:
            if (arr is not None and
                    hasattr(self.lib, "roce_shim_close_detach_buf") and
                    hasattr(self.lib, "roce_shim_free_buf")):
                detach_fn = getattr(self.lib, "roce_shim_close_detach_buf")
                detach_fn.restype = ctypes.c_void_p
                detach_fn.argtypes = [ctypes.c_int32]
                free_fn = getattr(self.lib, "roce_shim_free_buf")
                free_fn.restype = None
                free_fn.argtypes = [ctypes.c_void_p]
                detached = detach_fn(self.h)
                self.h = -1
                if detached:
                    lib_ref = self.lib
                    weakref.finalize(
                        arr, lambda ptr, _l=lib_ref, _f=free_fn: _f(ptr),
                        detached)
                del arr
            else:
                fn = getattr(self.lib, "roce_shim_close")
                fn.restype = ctypes.c_int32
                fn.argtypes = [ctypes.c_int32]
                fn(self.h)
                self.h = -1


def load_shim_lib():
    """Return the loaded ctypes CDLL for libroce_shim.so without opening an
    RDMA device (useful for CPU-side C reduction kernels on TCP fallback), or
    None when the library is absent."""
    path = os.environ.get("OMARCHY_ROCE_SHIM") \
        or os.path.join(os.path.dirname(__file__), "libroce_shim.so")
    if not os.path.exists(path):
        return None
    try:
        return ctypes.CDLL(path)
    except OSError:
        return None


_IBV_PORT_ACTIVE = 4
_MAX_RDMA_DEVICES = 16


def pick_device_index(lib, port=_PORT):
    """The RDMA device a caller that named none should open.

    OMARCHY_ROCE_DEVICE, when it is a non-negative integer, wins. Otherwise
    the first device whose port is ACTIVE; 0 when none is, or when the shim
    predates roce_shim_port_state. A dual-port card shows up as two devices
    in an order the OS picks, and the port without a cable cannot carry a
    registration: on the Mac Studio's ConnectX-5 Ex, opening it made every
    register() fail with kIOReturnNotReady."""
    raw = os.environ.get("OMARCHY_ROCE_DEVICE", "").strip()
    if raw:
        try:
            forced = int(raw)
        except ValueError:
            forced = -1
        if forced >= 0:
            return forced
    fn = getattr(lib, "roce_shim_port_state", None)
    if fn is None:
        return 0
    fn.restype = ctypes.c_int32
    fn.argtypes = [ctypes.c_int32, ctypes.c_int32]
    for index in range(_MAX_RDMA_DEVICES):
        state = fn(index, port)
        if state == -1:         # past the last device
            break
        if state == _IBV_PORT_ACTIVE:
            return index
    return 0


def load_shim(device_index=None):
    """A Shim with its device opened, or None. OMARCHY_ROCE_SHIM names an
    explicit path; otherwise the package default libroce_shim.so is used
    (build it with tools/build-roce-shim.sh). device_index picks the RDMA
    device on multi-HCA hosts (the bench's --wire-devices); left as None it
    is pick_device_index()'s choice, the first device with an ACTIVE port."""
    lib = load_shim_lib()
    if lib is None:
        return None
    try:
        if device_index is None:
            device_index = pick_device_index(lib)
        shim = Shim(lib)
        shim.open(index=device_index)
        return shim
    except (OSError, RoceUnavailable):
        return None


GID_SCAN_MAX = 128
_IPV4_MAPPED_PREFIX = b"\x00" * 10 + b"\xff\xff"


def resolve_gid_index(shim, local_ip=None, explicit=None, port=_PORT):
    """The port's RoCEv2 GID index: an explicit index wins, else the table
    entry whose IPv4-mapped GID carries local_ip (the mlx_lat.c lookup rule -
    index 0 on ConnectX is RoCEv1 and would not answer), else the last
    IPv4-mapped entry. RoceUnavailable when none is available, so the caller
    falls back to TCP. The LAST match wins because ConnectX tables repeat
    the same GID across entries of increasing gid_type - the earlier one can
    be IB/RoCE v1 typed and its frames never leave the wire as RoCEv2 (seen
    live: Spark rocep1s0f0 gid 2 = v1-typed, gid 3 = RoCE v2, same GID)."""
    if explicit is not None:
        return int(explicit)
    ip_bytes = ([int(part) for part in local_ip.split(".")]
                if local_ip else None)
    last_matched = None
    last_mapped = None
    for index in range(GID_SCAN_MAX):
        gid = shim.gid(port, index)
        if gid is None:
            break
        try:
            raw = bytes.fromhex(gid)
        except (TypeError, ValueError):
            continue
        if len(raw) != 16 or not raw.startswith(_IPV4_MAPPED_PREFIX):
            continue
        if ip_bytes and list(raw[12:16]) == ip_bytes:
            last_matched = index
        last_mapped = index
    if last_matched is not None:
        return last_matched
    if last_mapped is not None:
        return last_mapped
    raise RoceUnavailable("no RoCEv2 GID entry%s" %
                          (" for %s" % local_ip if local_ip else ""))


def connect_endpoint(shim, ep, gid_index, mtu_enum=3):
    """Drive a Shim's connect from an exchanged endpoint record. The peer's
    rkey/vaddr come from the RECORD, never from shim.rkey()/shim.vaddr()
    (those are our own buffer's — passing them targets our own memory, the
    swe2high catch on #266); self_psn and sgid_index stay OUR OWN (the
    source port GID we resolved, not the peer's published one)."""
    shim.connect(ep["gid"], ep["qp"], ep["psn"], mtu_enum,
                 ep["rkey"], ep["vaddr"], shim.psn(), gid_index)


def scatter_write_chunks(shim, dst_base, chunks):
    """The pre-staging path: one RDMA_WRITE per chunk (kept as the
    comparison arm for stage_gather_write)."""
    dst = dst_base
    for src_off, n in chunks:
        shim.post_write_to(dst, src_off, n)
        dst += n
    return len(chunks)


def stage_gather_write(shim, dst_base, chunks, batch=16, stage_len=None):
    """CP-KV staged send: gather scattered [(src_off, n), ...] chunks into
    the shim's staging MR in list order and post one RDMA_WRITE per batch
    to dst_base + (sum of earlier batch totals) — the peer's staged window
    keeps the chunks in list order. Returns the post count (the
    scatter-gather path needs len(chunks) posts for the same bytes)."""
    batches = stage_batches(chunks, batch=batch, stage_len=stage_len)
    if not batches:
        return 0
    need = max(b["total"] for b in batches)
    allocated = getattr(shim, "_stage_len", 0)
    if allocated < need:
        shim.stage_alloc(need)
        shim._stage_len = need
    posts = 0
    dst = dst_base
    for b in batches:
        stage_off = 0
        for src_off, n in b["chunks"]:
            shim.stage_fill(stage_off, src_off, n)
            stage_off += n
        shim.stage_write_to(dst, 0, b["total"])
        dst += b["total"]
        posts += 1
    return posts


class FakeShim:
    """The shim's flat ABI over a shared wire bytearray - the test double.
    A pair's sender post_write lands in the receiver's buffer, matching RDMA
    WRITE semantics; write_status lets tests fail a completion."""

    def __init__(self, qp=1, wire=None, write_status=0,
                 gid_table=None, local_ip="169.254.162.106"):
        self.qp_n = qp
        self.psn_n = 0
        # RoCEv2 (IPv4-mapped) entry last, matching a ConnectX GID table
        ip_hex = "".join("%02x" % int(b) for b in
                         (int(x) for x in local_ip.split(".")))
        self.gid_table = gid_table if gid_table is not None else [
            ("%02x" * 16) % tuple(range(16)),
            "00000000000000000000ffff" + ip_hex,
        ]
        self.opened = False
        self.gid_query = None
        self.qp_state = "RESET"
        self.closed = False
        self.wire = wire if wire is not None else bytearray(1 << 20)
        self.rkey_n = 7
        self.vaddr_n = 0x1000
        self.peer = None
        self.write_status = write_status
        self.calls = []
        self._views = {}

    def open(self, index=0):
        self.calls.append("open")
        self.opened = True

    def gid(self, port=1, index=0):
        self.gid_query = (port, index)
        if not self.opened:
            raise RoceUnavailable("device not opened")
        if 0 <= index < len(self.gid_table):
            return self.gid_table[index]
        return None

    def register(self, size):
        if not self.opened:
            raise RoceUnavailable("register before open")
        self.calls.append("register")
        self.wire = bytearray(size)

    def qp_num(self):
        return self.qp_n

    def psn(self):
        return self.psn_n

    def buf_len(self):
        return len(self.wire)

    def rkey(self):
        return self.rkey_n

    def vaddr(self):
        return self.vaddr_n

    def read(self, off, n):
        return bytes(self.wire[off:off + n])

    def buffer_view(self, off, n):
        if self.closed:
            raise RoceUnavailable("shim is closed")
        if off < 0 or n < 0 or off + n > len(self.wire):
            raise ValueError("buffer_view [%d:%d] out of bounds (%d)"
                             % (off, off + n, len(self.wire)))
        mv = memoryview(self.wire)[off:off + n]
        _track_view(self._views, mv)
        return mv

    def clear_tail(self, tail_len):
        self.wire[len(self.wire) - tail_len:] = b"\x00" * tail_len

    def write_local(self, off, data):
        self.wire[off:off + len(data)] = bytes(data)

    def post_write(self, off, n):
        self.post_write_to(off, off, n)

    def post_write_to(self, dst_off, src_off, n):
        if self.qp_state != "RTS":
            raise RoceUnavailable("QP %s is not RTS: WRITE refused"
                                  % self.qp_state)
        self.calls.append(("post_write", dst_off, src_off, n))
        if self.write_status:
            raise RoceUnavailable("completion status %d" % self.write_status)
        if self.peer is not None:
            self.peer.wire[dst_off:dst_off + n] = \
                self.wire[src_off:src_off + n]

    def stage_alloc(self, n):
        if not self.opened:
            raise RoceUnavailable("register before open")
        self.calls.append(("stage_alloc", n))
        self._stage = bytearray(n)
        self._stage_len = n

    def stage_fill(self, stage_off, src_off, n):
        if getattr(self, "_stage", None) is None:
            raise RoceUnavailable("stage not allocated")
        if src_off + n > len(self.wire) or stage_off + n > self._stage_len:
            raise RoceUnavailable("stage fill out of bounds")
        self._stage[stage_off:stage_off + n] = self.wire[src_off:src_off + n]

    def stage_write_to(self, dst_off, stage_off, n):
        if self.qp_state != "RTS":
            raise RoceUnavailable("QP %s is not RTS: WRITE refused"
                                  % self.qp_state)
        self.calls.append(("stage_write", dst_off, stage_off, n))
        if self.write_status:
            raise RoceUnavailable("completion status %d" % self.write_status)
        if self.peer is not None:
            self.peer.wire[dst_off:dst_off + n] = \
                self._stage[stage_off:stage_off + n]

    def stage_free(self):
        self.calls.append("stage_free")
        self._stage = None
        self._stage_len = 0

    def wait_u64(self, off, expected, timeout_us=10_000_000):
        deadline = time.monotonic() + timeout_us / 1e6
        while True:
            if self.closed:
                raise RoceUnavailable("wait_u64 failed: -4")
            if struct.unpack_from("<Q", self.wire, off)[0] == expected:
                return
            if time.monotonic() >= deadline:
                raise RoceUnavailable("wait_u64 failed: -5")
            time.sleep(0.0001)

    def send_tensor(self, tx_off, rx_off, ack_off, flag_rel, payload_bytes,
                    seq, timeout_us=10_000_000, src=None):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("send_tensor failed: -6")
        if src is not None and payload_bytes > 0:
            self.wire[tx_off:tx_off + payload_bytes] = src
        if payload_bytes > 0:
            self.post_write_to(rx_off, tx_off, payload_bytes)
        struct.pack_into("<Q", self.wire, tx_off + flag_rel, seq)
        self.post_write_to(rx_off + flag_rel, tx_off + flag_rel, 8)
        if ack_off is not None:
            self.wait_u64(ack_off, seq, timeout_us)

    def recv_tensor(self, rx_off, ack_off, flag_rel, payload_bytes, seq,
                    timeout_us=10_000_000):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("recv_tensor failed: -6")
        self.wait_u64(rx_off + flag_rel, seq, timeout_us)
        if ack_off is not None:
            struct.pack_into("<Q", self.wire, ack_off, seq)
            self.post_write_to(ack_off, ack_off, 8)

    def exchange_buf(self, tx_off, rx_off, flag_rel, payload_bytes, seq,
                     timeout_us=10_000_000, src=None):
        if seq == 0 or flag_rel < payload_bytes or (flag_rel & 7) != 0:
            raise RoceUnavailable("exchange_buf failed: -6")
        if src is not None and payload_bytes > 0:
            self.wire[tx_off:tx_off + payload_bytes] = src
        if payload_bytes > 0:
            self.post_write_to(rx_off, tx_off, payload_bytes)
        struct.pack_into("<Q", self.wire, tx_off + flag_rel, seq)
        self.post_write_to(rx_off + flag_rel, tx_off + flag_rel, 8)
        self.wait_u64(rx_off + flag_rel, seq, timeout_us)

    def reduce_add_f32(self, dst_off, src_off, count):
        import array
        nb = count * 4
        a = array.array("f")
        b = array.array("f")
        a.frombytes(self.wire[dst_off:dst_off + nb])
        b.frombytes(self.wire[src_off:src_off + nb])
        for i in range(count):
            a[i] += b[i]
        self.wire[dst_off:dst_off + nb] = a.tobytes()

    def reduce_copy_add_f32(self, dst_off, rx_off, keep_mv, count):
        import array
        nb = count * 4
        a = array.array("f")
        b = array.array("f")
        a.frombytes(keep_mv)
        b.frombytes(self.wire[rx_off:rx_off + nb])
        for i in range(count):
            a[i] += b[i]
        out = a.tobytes()
        keep_mv[:] = out
        self.wire[dst_off:dst_off + nb] = out

    def reduce_copy_add_bf16(self, dst_off, rx_off, keep_mv, count):
        nb = count * 2
        out = _add_bf16_bytes_py(bytes(keep_mv), self.wire[rx_off:rx_off + nb])
        keep_mv[:] = out
        self.wire[dst_off:dst_off + nb] = out

    def reduce_copy_add_f16(self, dst_off, rx_off, keep_mv, count):
        nb = count * 2
        out = _add_f16_bytes_py(bytes(keep_mv), self.wire[rx_off:rx_off + nb])
        keep_mv[:] = out
        self.wire[dst_off:dst_off + nb] = out

    def exchange_reduce(self, tx_off, rx_off, flag_rel, buf_mv, count,
                        dtype_code, seq, timeout_us=10_000_000):
        elem = 4 if dtype_code == DTYPE_F32 else 2
        nb = count * elem
        self.exchange_buf(tx_off, rx_off, flag_rel, nb, seq, timeout_us,
                          src=buf_mv)
        if dtype_code == DTYPE_F32:
            import array
            a = array.array("f")
            b = array.array("f")
            a.frombytes(buf_mv)
            b.frombytes(self.wire[rx_off:rx_off + nb])
            for i in range(count):
                a[i] += b[i]
            buf_mv[:] = a.tobytes()
        elif dtype_code == DTYPE_BF16:
            buf_mv[:] = _add_bf16_bytes_py(
                bytes(buf_mv), self.wire[rx_off:rx_off + nb])
        elif dtype_code == DTYPE_F16:
            buf_mv[:] = _add_f16_bytes_py(
                bytes(buf_mv), self.wire[rx_off:rx_off + nb])
        else:
            raise RoceUnavailable("exchange_reduce failed: -6")

    def connect(self, peer_gid_hex, peer_qp, peer_psn, mtu_enum,
                peer_rkey, peer_vaddr, self_psn=0, sgid_index=0):
        self.calls.append(("connect", peer_qp, mtu_enum))
        self.peer_gid = peer_gid_hex
        self.peer_qp = peer_qp
        self.sgid_index = sgid_index
        self.connect_args = {"gid": peer_gid_hex, "qp": peer_qp,
                             "psn": peer_psn, "mtu": mtu_enum,
                             "rkey": peer_rkey, "vaddr": peer_vaddr,
                             "self_psn": self_psn, "sgid_index": sgid_index}
        self.qp_state = "RTS"

    def close(self):
        _release_views(self._views)
        self.closed = True


def _direct_mr_view(shim, buf_len):
    """Return a zero-copy MR memoryview when `shim` exposes `buffer_view` and
    does not override `read`/`write_local` with custom hooks (e.g. test doubles
    that watch flag clears or inject delayed acks via `read`/`write_local`)."""
    if not hasattr(shim, "buffer_view"):
        return None
    cls = type(shim)
    if (isinstance(shim, FakeShim)
            and cls.buffer_view is FakeShim.buffer_view
            and (cls.read is not FakeShim.read
                 or cls.write_local is not FakeShim.write_local)):
        return None
    if (isinstance(shim, Shim)
            and cls.buffer_view is Shim.buffer_view
            and (cls.read is not Shim.read
                 or cls.write_local is not Shim.write_local)):
        return None
    return shim.buffer_view(0, buf_len)


class RoceLink:
    """One direction of a RoCE hop over a shim (or FakeShim). arm() registers
    the buffer and gathers this side's connection info; connect(peer) moves
    the QP through INIT/RTR/RTS against the peer's info; send_file streams
    the file in buffer-sized framed chunks with a per-chunk commit flag in
    the registered buffer's tail; recv_file polls the flag per chunk,
    verifies each crc and streams the payload to disk."""

    def __init__(self, shim, role, buf_len=1 << 20, path_mtu=None,
                 gid_index=None, local_ip=None, ring=False):
        self.shim = shim
        self.role = role
        self.connected = False
        self.receiver = None  # the agent's sender links: receiver_id of the end this one was armed for
        self.ring = dict(RING_GEOMETRY) if ring else None
        self.wire_index = 0   # WireGroup assigns k for multi-wire streams
        self.wire_stride = 1  # WireGroup assigns the group's wire count
        self.windowed = False
        if ring:
            buf_len = RING_BUF_LEN
        shim.register(buf_len)
        self.buf_len = shim.buf_len()
        self._mr = _direct_mr_view(shim, self.buf_len)
        self.flag_off = self.buf_len - 4   # peer's tail: sender writes it
        self.ack_off = self.buf_len - 8    # our tail: receiver writes it
        self.chunk = chunk_len(self.buf_len)
        self.gid_index = resolve_gid_index(shim, local_ip, gid_index)
        self.last_ack_wait_s = None
        self.last_write_s = None
        self.info = {"qp_num": shim.qp_num(), "psn": shim.psn(),
                     "gid": shim.gid(_PORT, self.gid_index), "rkey": shim.rkey(),
                     "vaddr": shim.vaddr(), "buf_len": shim.buf_len(),
                     "path_mtu": path_mtu, "gid_index": self.gid_index,
                     "ring": self.ring}

    def _mr_slice(self, off, n):
        """Writable slice of the registered MR, or None on shims without
        buffer_view. Translates a released view after shim.close() into
        RoceUnavailable so fallback handling stays uniform."""
        mv = self._mr
        if mv is None:
            return None
        try:
            return mv[off:off + n]
        except ValueError:
            raise RoceUnavailable("shim is closed") from None

    def _read_u32(self, off):
        mv = self._mr
        if mv is not None:
            try:
                return struct.unpack_from("<I", mv, off)[0]
            except (ValueError, TypeError):
                raise RoceUnavailable("shim is closed") from None
        return struct.unpack("<I", self.shim.read(off, 4))[0]

    def _write_u32(self, off, val):
        mv = self._mr
        if mv is not None:
            try:
                struct.pack_into("<I", mv, off, val)
                return
            except (ValueError, TypeError):
                raise RoceUnavailable("shim is closed") from None
        self.shim.write_local(off, struct.pack("<I", val))

    def connect(self, peer):
        if int(peer.get("buf_len") or 0) != self.buf_len:
            raise RoceUnavailable("peer buffer %s mismatches local %d bytes"
                                  % (peer.get("buf_len"), self.buf_len))
        mtu_enum = shared_mtu_enum(self.info.get("path_mtu"), peer.get("path_mtu"))
        self.shim.connect(peer["gid"], int(peer["qp_num"]),
                          int(peer["psn"]), mtu_enum,
                          int(peer["rkey"]), int(peer["vaddr"]),
                          int(self.info["psn"]), int(self.gid_index))
        self.windowed = (self.ring is not None
                         and peer.get("ring") == self.ring)
        self.connected = True

    def _w_flag_off(self, slot):
        return RING_FLAG_BASE + (self.wire_index * RING_SLOTS + slot) * 4

    def _w_ack_off(self):
        return RING_ACK_BASE + self.wire_index * 4

    def _ack_count(self):
        return self._read_u32(self._w_ack_off())

    def _post_chunk(self, chunk, seq, total, local_idx=None):
        """Frame chunk `seq` into its ring slot and post the data write and
        the slot's commit flag. Returns the payload bytes posted.

        The slot and the flag key on this WIRE's chunk index (`local_idx`,
        defaulting to seq on a single-wire link): a multi-wire stream steps
        global seq by the wire count, so keying slots on seq would make one
        wire's chunks alias the same slots and overwrite chunks the receiver
        has not consumed."""
        idx = seq if local_idx is None else local_idx
        off = (idx % RING_SLOTS) * RING_SLOT_BYTES
        slot_mv = self._mr_slice(off, RING_SLOT_BYTES)
        if slot_mv is not None:
            frame_len = frame_bytes_into(slot_mv, chunk, seq, total)
        else:
            frame = frame_chunk(chunk, seq, total)
            self.shim.write_local(off, frame)
            frame_len = len(frame)
        self.shim.post_write(off, frame_len)
        foff = self._w_flag_off(idx % RING_SLOTS)
        self._write_u32(foff, idx + COMMIT_STEP)
        self.shim.post_write_to(foff, foff, 4)
        return len(chunk)

    def _post_chunk_from_file(self, f, seq, total, file_size, local_idx=None):
        """Read directly from `f` into the ring slot's MR slice, frame in
        place, and post data + commit flag with zero payload copies. Returns
        payload bytes posted, or None at EOF."""
        idx = seq if local_idx is None else local_idx
        off = (idx % RING_SLOTS) * RING_SLOT_BYTES
        slot_mv = self._mr_slice(off, RING_SLOT_BYTES)
        if slot_mv is not None:
            n = frame_chunk_into(slot_mv, f, RING_PAYLOAD, seq, total)
            if n == 0 and not (seq == 0 and file_size == 0):
                return None
            self.shim.post_write(off, FRAME_HEAD.size + n)
            foff = self._w_flag_off(idx % RING_SLOTS)
            self._write_u32(foff, idx + COMMIT_STEP)
            self.shim.post_write_to(foff, foff, 4)
            return n
        chunk = f.read(RING_PAYLOAD)
        if not chunk:
            if seq == 0 and file_size == 0:
                chunk = b""
            else:
                return None
        return self._post_chunk(chunk, seq, total, local_idx=local_idx)

    def _send_windowed(self, path, deadline_s=600.0):
        """Credit-paced ring stream: keep RING_WINDOW chunks in flight, wait
        on the receiver's consumed count only when the window is full (and
        once more for the drain). One ack round trip per window, not per
        chunk."""
        if self.role != "sender":
            raise RoceUnavailable("send on a receiver link")
        # a reused QP carries the previous transfer's consumed count in our
        # ack word; clear it before the first post or the credit wait passes
        # on stale state
        self._write_u32(self._w_ack_off(), 0)
        size = os.path.getsize(path)
        total = max(1, -(-max(size, 1) // RING_PAYLOAD))
        if total >= (1 << 31):
            raise RoceUnavailable("file too large for the ring seq space")
        deadline = time.monotonic() + deadline_s
        ack_wait_s = 0.0
        seq = 0
        sent = 0
        with open(path, "rb") as f:
            while True:
                if seq - self._ack_count() >= RING_WINDOW:
                    t_wait = time.monotonic()
                    while seq - self._ack_count() >= RING_WINDOW:
                        now = time.monotonic()
                        if now > deadline:
                            raise RoceUnavailable("receiver credit timeout")
                        _spin_pause(now - t_wait)
                    ack_wait_s += time.monotonic() - t_wait
                n = self._post_chunk_from_file(f, seq, total, size)
                if n is None:
                    break
                sent += n
                seq += 1
        # drain: the receiver consumed every chunk
        t_wait = time.monotonic()
        while self._ack_count() < seq:
            now = time.monotonic()
            if now > deadline:
                raise RoceUnavailable("receiver ack timeout")
            _spin_pause(now - t_wait)
        ack_wait_s += time.monotonic() - t_wait
        self.last_ack_wait_s = ack_wait_s
        return sent

    def send_file(self, path, peer, deadline_s=600.0):
        """Stream the file in framed chunks. Layout (both buffers symmetric):
        data at [0, chunk), the sender's chunk flag at the receiver's tail,
        and the receiver's consumed-count ack in the sender's tail - one
        writer per word, so no ack is ever lost. The QPs run RTS both ways
        (the ack is itself an RDMA WRITE)."""
        if self.role != "sender":
            raise RoceUnavailable("send on a receiver link")
        self.last_write_s = None  # of this transfer only: a send that fails, or a ring send, reports none
        if self.windowed:
            return self._send_windowed(path, deadline_s)
        # a reused QP carries the PREVIOUS transfer's consumed-count ack in
        # our tail; clear it before the first flag write or the flow-control
        # wait passes on stale state while the peer still reads old data
        self._write_u32(self.ack_off, 0)
        size = os.path.getsize(path)
        # an empty payload still ships one zero-length frame so the
        # receiver's flag poll terminates instead of stalling
        total = max(1, -(-max(size, 1) // self.chunk))
        sent = 0
        seq = 0
        deadline = time.monotonic() + deadline_s
        ack_wait_s = 0.0
        write_s = None
        frame_cap = FRAME_HEAD.size + self.chunk
        with open(path, "rb") as f:
            while True:
                slot_mv = self._mr_slice(0, frame_cap)
                if slot_mv is not None:
                    n = frame_chunk_into(slot_mv, f, self.chunk, seq, total)
                    if n == 0 and not (seq == 0 and size == 0):
                        break
                    frame_len = FRAME_HEAD.size + n
                else:
                    chunk = f.read(self.chunk)
                    if not chunk:
                        if seq == 0 and size == 0:
                            chunk = b""  # one zero-length frame for an empty file
                        else:
                            break
                    frame = frame_chunk(chunk, seq, total)
                    self.shim.write_local(0, frame)
                    n = len(chunk)
                    frame_len = len(frame)
                self.shim.post_write(0, frame_len)
                self._write_u32(self.flag_off, seq + COMMIT_STEP)
                t_post = time.monotonic()
                self.shim.post_write_to(self.flag_off, self.flag_off, 4)
                took = time.monotonic() - t_post
                write_s = took if write_s is None else min(write_s, took)
                sent += n
                seq += 1
                # flow control: the ack word lives in OUR tail and only
                # the receiver writes it - wait until it consumed this
                # chunk (the last one too: go's caller closes the shim the
                # moment send_file returns, which would kill an in-flight
                # ack otherwise).
                t_wait = time.monotonic()
                while self._read_u32(self.ack_off) != seq:
                    now = time.monotonic()
                    if now > deadline:
                        raise RoceUnavailable("receiver ack timeout")
                    _spin_pause(now - t_wait)
                ack_wait_s += time.monotonic() - t_wait
        # Two timings, and they are different things.
        # last_write_s: the shortest 4-byte flag WRITE of this transfer, from
        # the post to its completion. The queue pair is reliable-connected
        # (roce_shim.c, IBV_QPT_RC) and the shim polls for the completion, so
        # the call returns once the peer's adapter has acknowledged the
        # WRITE: a round trip on the live path that no software on the other
        # host takes part in (the chunk's data WRITE goes first and takes
        # any first-packet cost).
        # last_ack_wait_s: the wait, summed over chunks, for the peer's
        # receive loop to consume a chunk and write its ack back. That loop
        # sleeps between polls, 1 ms at a time once it has waited 5 ms, so
        # this one is mostly the peer's pause and its scheduling: it says how
        # late the receiving process was, not how fast the link is.
        self.last_ack_wait_s = ack_wait_s
        self.last_write_s = write_s
        return sent

    def recv_file(self, dst_path, deadline_s=600.0, abort=None):
        """Poll the commit flag per chunk, verify, stream to dst_path.
        Returns bytes written. `abort` (a threading.Event) breaks the wait
        immediately when a caller gives up on the hop."""
        if self.role != "receiver":
            raise RoceUnavailable("recv on a sender link")
        if self.windowed:
            return self._recv_windowed(dst_path, deadline_s, abort)
        deadline = time.monotonic() + deadline_s
        expect = 0
        total = None
        written = 0
        frame_cap = FRAME_HEAD.size + self.chunk
        # the flag tail must start at the idle sentinel: a reused or fresh
        # MR can carry a stale frame flag that would satisfy the first poll
        # and return the previous file's payload as this one. A link that
        # was armed (recv_arm) cleared it then, before its sender could
        # write: clearing it again here would wipe a first chunk that has
        # landed since, and that chunk's sender then waits out its deadline
        # for an ack that never comes.
        if not getattr(self, "_w_armed", False):
            self._write_u32(self.flag_off, 0)
        try:
            with whole_file(dst_path) as f:
                t_wait = time.monotonic()
                while total is None or expect < total:
                    now = time.monotonic()
                    if now > deadline:
                        raise RoceUnavailable("chunk %d never arrived within %ss"
                                              % (expect, deadline_s))
                    consumed = self._read_u32(self.flag_off)
                    if consumed != expect + COMMIT_STEP:
                        if abort is not None and abort.is_set():
                            raise RoceUnavailable("hop aborted")
                        _spin_pause(now - t_wait)
                        continue
                    t_wait = time.monotonic()
                    slot_mv = self._mr_slice(0, frame_cap)
                    if slot_mv is not None:
                        payload, seq, frame_total = unframe_chunk_view(slot_mv)
                    else:
                        head = self.shim.read(0, FRAME_HEAD.size)
                        payload, seq, frame_total = unframe_chunk(
                            head + self.shim.read(FRAME_HEAD.size,
                                                  struct.unpack_from("<Q", head)[0]))
                    if total is None:
                        total = frame_total
                    elif frame_total != total:
                        # The header words sit outside the payload CRC, so a
                        # frame can declare a different total than the frame
                        # that opened the transfer. A shrunken total would
                        # otherwise end this loop early and hand back the
                        # truncated file as success while the sender waits
                        # out its ack deadline for the chunks that never
                        # came. A sender frames every chunk of a transfer
                        # with the same total, so refuse the frame.
                        raise ValueError(
                            "chunk %d declares a %d-chunk transfer; "
                            "the transfer opened with %d"
                            % (seq, frame_total, total))
                    if seq != expect:
                        raise ValueError("expected chunk %d, got chunk %d" % (expect, seq))
                    f.write(payload)
                    written += len(payload)
                    expect += 1
                    # ack: RDMA-WRITE the consumed count into the sender's tail
                    # slot (its ack word; the sender's flag word lives in ours -
                    # one writer per word, no lost acks).
                    self._write_u32(self.ack_off, expect)
                    self.shim.post_write_to(self.ack_off, self.ack_off, 4)
        finally:
            self._w_armed = False
        return written

    def _recv_begin(self):
        """Reset ring receive state: clear every slot's commit flag (a stale
        flag from a prior transfer would satisfy the first poll and replay
        the old payload) and zero the per-wire counters."""
        for slot in range(RING_SLOTS):
            self._write_u32(self._w_flag_off(slot), 0)
        self._w_consumed = 0
        self._w_expect = 0
        self._w_total = None
        self._w_wait_start = time.monotonic()

    def _recv_step(self, sink, deadline, abort=None, local_total=None,
                   zero_copy=False, *, backoff=True):
        """Consume this wire's next ring chunk when its flag has landed.
        `sink(payload, seq)` files the payload away (sequential write or a
        seeked multi-wire write). Returns the frame's total chunk count when
        a chunk was consumed, None when the slot has not landed yet. Acks
        every RING_CREDIT_BATCH consumed chunks and at the final chunk -
        `local_total` is this WIRE's chunk count (a WireGroup wire owns a
        fraction of the file; None falls back to the frame's global total,
        exact on a single-wire link). When `zero_copy=True`, `sink` must
        consume `payload` synchronously before returning so the MR slot may
        be reused once acked. WireGroup disables per-wire backoff and
        waits only after a sweep finds no ready work on any wire."""
        # _w_expect counts THIS wire's chunks: the slot and the commit flag
        # key on that per-wire index, while the sink addresses the file by
        # the global seq = wire_index + n * wire_stride
        gseq = self.wire_index + self._w_expect * self.wire_stride
        slot = self._w_expect % RING_SLOTS
        off = slot * RING_SLOT_BYTES
        now = time.monotonic()
        if now > deadline:
            raise RoceUnavailable("chunk %d never arrived within the deadline"
                                  % self._w_expect)
        if self._read_u32(self._w_flag_off(slot)) != self._w_expect + COMMIT_STEP:
            if abort is not None and abort.is_set():
                raise RoceUnavailable("hop aborted")
            if backoff:
                _spin_pause(now - self._w_wait_start)
            return None
        if backoff:
            self._w_wait_start = time.monotonic()
        slot_mv = self._mr_slice(off, RING_SLOT_BYTES)
        if slot_mv is not None:
            payload_mv, seq, total = unframe_chunk_view(slot_mv)
            payload = payload_mv if zero_copy else payload_mv.tobytes()
        else:
            head = self.shim.read(off, FRAME_HEAD.size)
            payload, seq, total = unframe_chunk(
                head + self.shim.read(off + FRAME_HEAD.size,
                                      struct.unpack_from("<Q", head)[0]))
        if self._w_total is not None and total != self._w_total:
            # As in recv_file: the header is outside the payload CRC, and a
            # shrunken total would shrink this wire's chunk count in
            # WireGroup._recv_into and end the receive early - the truncated
            # file handed back as success.
            raise ValueError(
                "chunk %d declares a %d-chunk transfer; "
                "the transfer opened with %d"
                % (seq, total, self._w_total))
        # The commit flag identifies a wire-local slot; the frame must still
        # carry the global chunk number assigned to that slot.
        if seq != gseq:
            raise ValueError("expected chunk %d, got chunk %d" % (gseq, seq))
        sink(payload, gseq)
        self._w_expect += 1
        self._w_total = total
        self._w_consumed += 1
        done = local_total if local_total is not None else total
        if self._w_consumed >= RING_CREDIT_BATCH or self._w_expect == done:
            self._recv_flush_ack()
        return total

    def _recv_flush_ack(self):
        """Post the consumed count now (credit batch reached, the wire's
        final chunk, or a WireGroup flush once the group size is known)."""
        aoff = self._w_ack_off()
        self._write_u32(aoff, self._w_expect)
        self.shim.post_write_to(aoff, aoff, 4)
        self._w_consumed = 0

    def recv_arm(self):
        """Clear the commit flags ahead of the transfer. Call BEFORE the
        sender starts: a flag that lands before the clear would be wiped and
        its chunk never consumed. The KV transport orders this with the
        arm/go handshake; WireGroup pairs call it on the receiver group
        first. Idempotent for one transfer: recv_file skips the clear while
        the link stays armed, and the armed state clears when the transfer
        ends.

        Both layouts are cleared, the ring's slot flags and the one flag
        word of a stop-and-wait link: this is called before the peer's
        answer says which of the two the hop will use (a ring link whose
        peer predates the ring falls back to stop-and-wait in connect).
        The one flag word used to be left for recv_file to clear, which the
        KV transport runs on a thread it starts just before it tells the
        sender to go, so the sender's first chunk could land first and be
        wiped."""
        self._write_u32(self.flag_off, 0)
        if self.ring is not None:
            self._recv_begin()
        self._w_armed = True

    def _recv_windowed(self, dst_path, deadline_s=600.0, abort=None):
        if self.role != "receiver":
            raise RoceUnavailable("recv on a sender link")
        if not getattr(self, "_w_armed", False):
            # not pre-armed: the clear must happen here, but a sender that
            # already posted a flag can lose it to this clear - the KV
            # transport calls recv_arm() before the arm POST to avoid that
            self._recv_begin()
        deadline = time.monotonic() + deadline_s
        written = 0
        try:
            with whole_file(dst_path) as f:
                def sink(payload, _seq):
                    nonlocal written
                    f.write(payload)
                    written += len(payload)
                while (self._w_total is None
                       or self._w_expect < self._w_total):
                    self._recv_step(sink, deadline, abort, zero_copy=True)
        finally:
            self._w_armed = False
        return written


class whole_file:
    """The file a hop is received into, as a context: written beside its name
    (a dotfile, ``.<name>.<random>.part``) and given the name only once the
    hop delivered all of it. A hop that dies part way then leaves nothing
    under the name that was not there before: not a truncated file, not one
    with holes where the wires that failed would have written, and not an
    empty file where the last good one was. Before this the receive paths
    opened the name itself for writing, which emptied the file there at the
    first poll. The agent's HTTP path (``kv_put``) writes the same way, and
    its listing of slot files leaves dotfiles out."""

    def __init__(self, dst_path):
        self.path, self.part, self._f = dst_path, None, None

    def __enter__(self):
        folder, name = os.path.split(self.path)
        os.makedirs(folder or ".", exist_ok=True)
        fd, self.part = tempfile.mkstemp(dir=folder or ".", prefix=".%s." % name[:128], suffix=".part")
        self._f = os.fdopen(fd, "wb")
        return self._f

    def __exit__(self, kind, _exc, _tb):
        self._f.close()
        if kind is None:
            os.replace(self.part, self.path)
        else:
            try:
                os.unlink(self.part)
            except OSError:
                pass
        return False


def _spin_pause(elapsed_s):
    """Adaptive wait for RoceLink file hops: avoid sleeping 1 ms on sub-100 us
    RoCE completions while yielding CPU if a peer stalls."""
    if elapsed_s < 0.0005:
        return
    if elapsed_s < 0.005:
        time.sleep(0.0001)
    else:
        time.sleep(0.001)


def _buf_ptr_keepalive(mv):
    """Return (void_ptr_int, keepalive_obj) for a 1-D byte memoryview or None.
    Zero-copy for writable C-contiguous buffers and whole bytes objects."""
    if mv is None:
        return 0, None
    n = len(mv)
    if n == 0:
        return 0, None
    if not mv.readonly and mv.c_contiguous:
        arr = (ctypes.c_char * n).from_buffer(mv)
        return ctypes.addressof(arr), arr
    if isinstance(mv.obj, bytes) and mv.c_contiguous and len(mv.obj) == n:
        cp = ctypes.c_char_p(mv.obj)
        return ctypes.cast(cp, ctypes.c_void_p).value, (cp, mv.obj)
    raw = mv.tobytes()
    cp = ctypes.c_char_p(raw)
    return ctypes.cast(cp, ctypes.c_void_p).value, (cp, raw)


def _writable_buf_ptr_keepalive(mv):
    """Return (void_ptr_int, keepalive_obj) for a writable C-contiguous
    memoryview. Rejects read-only or non-contiguous views so C kernels never
    mutate immutable Python objects or write into discarded temp copies."""
    if mv is None:
        return 0, None
    if mv.readonly:
        raise TypeError("writable buffer required")
    if not mv.c_contiguous:
        raise ValueError("C-contiguous buffer required")
    n = len(mv)
    if n == 0:
        return 0, None
    arr = (ctypes.c_char * n).from_buffer(mv)
    return ctypes.addressof(arr), arr


def _align64(n):
    return (n + 63) & ~63


def tensor_mr_layout(max_bytes):
    """Completion flag offset, slot stride and total registered bytes per peer."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    flag_rel = _align64(max_bytes)
    slot_stride = flag_rel + 64
    return flag_rel, slot_stride, 4 * slot_stride + 64


class RoceTensorChannel:
    """Persistent in-memory RoCEv2 tensor & ring-allreduce channel over Shim
    (Linux libibverbs / macOS MelonDMA) or FakeShim.

    Registered MR layout (symmetric on both peers, double-buffered so back-to-
    back exchanges never overwrite an unread peer buffer with zero extra ACKs):
      tx_slots[0]: [0, slot_stride)
      tx_slots[1]: [slot_stride, 2 * slot_stride)
      rx_slots[0]: [2 * slot_stride, 3 * slot_stride)
      rx_slots[1]: [3 * slot_stride, 4 * slot_stride)
      ack_off:     [4 * slot_stride, 4 * slot_stride + 8)
    Each slot reserves [0, max_bytes) for payload and a disjoint 8-byte
    completion flag at fixed offset flag_rel = _align64(max_bytes).
    Per-side monotonic sequence counters advance on every op, so both peers
    must issue ops in paired lockstep order. Zero-copy views returned by
    tx_view()/rx_view() or copy=False are valid only while open and are
    released on close().
    """

    def __init__(self, shim, max_bytes=16 << 20, path_mtu=1024,
                 gid_index=None, local_ip=None):
        self.shim = shim
        self.max_bytes = max_bytes
        # Keep each slot's 8-byte completion flag strictly outside [0, max_bytes)
        # so variable-size payloads can never alias a prior transfer's payload.
        self.flag_rel, self.slot_stride, self.buf_len = tensor_mr_layout(max_bytes)
        self.tx_slots = (0, self.slot_stride)
        self.rx_slots = (2 * self.slot_stride, 3 * self.slot_stride)
        self.ack_off = 4 * self.slot_stride
        self.connected = False
        self._seq = 0

        shim.register(self.buf_len)
        self.gid_index = resolve_gid_index(shim, local_ip=local_ip,
                                           explicit=gid_index)
        gid = shim.gid(_PORT, self.gid_index)
        if not gid:
            raise RoceUnavailable("no GID at port %d index %d"
                                  % (_PORT, self.gid_index))
        self.info = {
            "gid": gid,
            "qp_num": shim.qp_num(),
            "psn": shim.psn(),
            "rkey": shim.rkey(),
            "vaddr": shim.vaddr(),
            "buf_len": shim.buf_len(),
            "max_bytes": self.max_bytes,
            "flag_rel": self.flag_rel,
            "path_mtu": int(path_mtu or 1024),
            "gid_index": self.gid_index,
        }

    def connect(self, peer):
        if int(peer.get("buf_len") or 0) != self.buf_len:
            raise RoceUnavailable("peer buffer %s mismatches local %d bytes"
                                  % (peer.get("buf_len"), self.buf_len))
        if peer.get("flag_rel") is not None and int(peer["flag_rel"]) != self.flag_rel:
            raise RoceUnavailable("peer flag_rel %s mismatches local %d"
                                  % (peer.get("flag_rel"), self.flag_rel))
        mtu_enum = shared_mtu_enum(self.info.get("path_mtu"), peer.get("path_mtu"))
        self.shim.connect(peer["gid"], int(peer["qp_num"]),
                          int(peer["psn"]), mtu_enum,
                          int(peer["rkey"]), int(peer["vaddr"]),
                          int(self.info["psn"]), int(self.gid_index))
        self.connected = True

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def tx_view(self, nbytes, slot=0):
        if nbytes < 0 or nbytes > self.max_bytes:
            raise ValueError("tensor size %d exceeds max_bytes %d"
                             % (nbytes, self.max_bytes))
        return self.shim.buffer_view(self.tx_slots[slot & 1], nbytes)

    def rx_view(self, nbytes, slot=0):
        if nbytes < 0 or nbytes > self.max_bytes:
            raise ValueError("tensor size %d exceeds max_bytes %d"
                             % (nbytes, self.max_bytes))
        return self.shim.buffer_view(self.rx_slots[slot & 1], nbytes)

    def send_tensor(self, data, timeout_s=10.0, wait_ack=True):
        """Send an in-memory tensor payload (bytes/bytearray/memoryview) over
        one RDMA WRITE. Uses double-buffered slots keyed on seq&1."""
        if not self.connected:
            raise RoceUnavailable("channel not connected")
        mv = memoryview(data)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        n = len(mv)
        if n > self.max_bytes:
            raise ValueError("tensor size %d exceeds max_bytes %d"
                             % (n, self.max_bytes))
        seq = self._next_seq()
        slot = seq & 1
        self.shim.send_tensor(
            self.tx_slots[slot], self.rx_slots[slot],
            self.ack_off if wait_ack else None, self.flag_rel,
            n, seq, int(timeout_s * 1_000_000), src=mv)
        return n

    def recv_tensor(self, nbytes, timeout_s=10.0, send_ack=True, copy=True):
        """Receive one in-memory tensor payload of nbytes. Returns bytes when
        copy=True or a zero-copy memoryview into the registered MR otherwise."""
        if not self.connected:
            raise RoceUnavailable("channel not connected")
        if nbytes < 0 or nbytes > self.max_bytes:
            raise ValueError("tensor size %d exceeds max_bytes %d"
                             % (nbytes, self.max_bytes))
        seq = self._next_seq()
        slot = seq & 1
        self.shim.recv_tensor(
            self.rx_slots[slot],
            self.ack_off if send_ack else None, self.flag_rel,
            nbytes, seq, int(timeout_s * 1_000_000))
        view = self.rx_view(nbytes, slot)
        return view.tobytes() if copy else view

    def exchange_tensor(self, data, timeout_s=10.0, copy=True):
        """Simultaneous bidirectional RDMA tensor swap in one C call (the core
        primitive for distributed LLM activation/KV handoff and ring steps)."""
        if not self.connected:
            raise RoceUnavailable("channel not connected")
        mv = memoryview(data)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        n = len(mv)
        if n > self.max_bytes:
            raise ValueError("tensor size %d exceeds max_bytes %d"
                             % (n, self.max_bytes))
        seq = self._next_seq()
        slot = seq & 1
        self.shim.exchange_buf(
            self.tx_slots[slot], self.rx_slots[slot], self.flag_rel,
            n, seq, int(timeout_s * 1_000_000), src=mv)
        view = self.rx_view(n, slot)
        return view.tobytes() if copy else view

    def _allreduce_typed(self, buf, rank, dtype_code, elem_bytes, name,
                         timeout_s=10.0,
                         direct_threshold=ALLREDUCE_DIRECT_THRESHOLD):
        if not self.connected:
            raise RoceUnavailable("channel not connected")
        if rank not in (0, 1):
            raise ValueError("2-node %s expects rank 0 or 1" % name)
        mv = memoryview(buf)
        if mv.readonly:
            raise TypeError("%s requires a writable buffer" % name)
        if not mv.c_contiguous:
            raise ValueError("%s requires a C-contiguous buffer" % name)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        total_bytes = len(mv)
        if total_bytes == 0:
            return
        min_step = 2 * elem_bytes
        if total_bytes % min_step != 0:
            raise ValueError("%s requires a multiple of %d bytes "
                             "(even count of elements), got %d"
                             % (name, min_step, total_bytes))
        timeout_us = int(timeout_s * 1_000_000)

        # Latency-optimal 1-RTT fused exchange+reduce for small TP activations
        if total_bytes <= direct_threshold and total_bytes <= self.max_bytes:
            seq = self._next_seq()
            slot = seq & 1
            self.shim.exchange_reduce(
                self.tx_slots[slot], self.rx_slots[slot], self.flag_rel,
                mv, total_bytes // elem_bytes, dtype_code, seq, timeout_us)
            return

        # Bandwidth-optimal 2-step scatter-reduce + allgather for larger tensors
        half = total_bytes // 2
        if half > self.max_bytes:
            raise ValueError("half-tensor %d exceeds max_bytes %d"
                             % (half, self.max_bytes))
        send_slice = (half, total_bytes) if rank == 0 else (0, half)
        keep_slice = (0, half) if rank == 0 else (half, total_bytes)

        seq1 = self._next_seq()
        slot1 = seq1 & 1
        self.shim.exchange_buf(
            self.tx_slots[slot1], self.rx_slots[slot1], self.flag_rel,
            half, seq1, timeout_us, src=mv[send_slice[0]:send_slice[1]])

        seq2 = self._next_seq()
        slot2 = seq2 & 1
        keep_mv = mv[keep_slice[0]:keep_slice[1]]
        count = half // elem_bytes
        if dtype_code == DTYPE_F32:
            self.shim.reduce_copy_add_f32(
                self.tx_slots[slot2], self.rx_slots[slot1], keep_mv, count)
        elif dtype_code == DTYPE_BF16:
            self.shim.reduce_copy_add_bf16(
                self.tx_slots[slot2], self.rx_slots[slot1], keep_mv, count)
        else:
            self.shim.reduce_copy_add_f16(
                self.tx_slots[slot2], self.rx_slots[slot1], keep_mv, count)

        self.shim.exchange_buf(
            self.tx_slots[slot2], self.rx_slots[slot2], self.flag_rel,
            half, seq2, timeout_us)

        mv[send_slice[0]:send_slice[1]] = self.rx_view(half, slot2)

    def ring_stream_qp(self, mv, rank, kind, elem_bytes, max_bytes, timeout_s):
        """Stream an even typed slice on one QP, forwarding directly from RX."""
        half = len(mv) // 2
        keep_start, send_start = rank * half, (1 - rank) * half
        keep = mv[keep_start:keep_start + half]
        send = mv[send_start:send_start + half]
        step = (min(max_bytes, 1 << 20) // elem_bytes) * elem_bytes
        timeout_us = int(timeout_s * 1_000_000)
        shim = self.shim
        reduce = getattr(shim, "reduce_copy_add_" + kind)
        for off in range(0, half, step):
            to_send = send[off:off + step]
            n = len(to_send)
            scatter = self._next_seq()
            slot = scatter & 1
            rx = self.rx_slots[slot]
            shim.exchange_buf(self.tx_slots[slot], rx, self.flag_rel,
                              n, scatter, timeout_us, src=to_send)
            # Finish and forward the chunk while it still owns the RX slot.
            reduce(rx, rx, keep[off:off + n], n // elem_bytes)
            gather = self._next_seq()
            shim.exchange_buf(rx, self.rx_slots[slot ^ 1], self.flag_rel,
                              n, gather, timeout_us)
            to_send[:] = self.rx_view(n, slot ^ 1)

    def ring_allreduce_f32(self, buf, rank, timeout_s=10.0,
                           direct_threshold=ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank float32 allreduce (sum) in-place on `buf`. Uses a
        single-RTT fused RDMA exchange+reduce up to `direct_threshold` and a
        2-step scatter-reduce + allgather ring above it."""
        self._allreduce_typed(buf, rank, DTYPE_F32, 4, "ring_allreduce_f32",
                              timeout_s=timeout_s,
                              direct_threshold=direct_threshold)

    def ring_allreduce_bf16(self, buf, rank, timeout_s=10.0,
                            direct_threshold=ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank bfloat16 allreduce (fp32-accumulate RNE sum in C)
        in-place on `buf`."""
        self._allreduce_typed(buf, rank, DTYPE_BF16, 2, "ring_allreduce_bf16",
                              timeout_s=timeout_s,
                              direct_threshold=direct_threshold)

    def ring_allreduce_f16(self, buf, rank, timeout_s=10.0,
                           direct_threshold=ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank float16 allreduce (fp32-accumulate RNE sum in C)
        in-place on `buf`."""
        self._allreduce_typed(buf, rank, DTYPE_F16, 2, "ring_allreduce_f16",
                              timeout_s=timeout_s,
                              direct_threshold=direct_threshold)

    def close(self):
        self.connected = False
        self.shim.close()


def _hop_wires():
    """Wires per KV hop: OMARCHY_ROCE_WIRES, default 2, clamped to the ring
    layout's RING_MAX_WIRES. A pre-multi-wire agent answers the arm without
    a wires list and the hop collapses to one wire, so the default is safe
    on a mixed fleet."""
    try:
        n = int(os.environ.get("OMARCHY_ROCE_WIRES", "2"))
    except ValueError:
        n = 2
    return max(1, min(n, RING_MAX_WIRES))


def _open_hop_entries(count, route, loader):
    """(shim, receiver RoceLink) pairs for one hop, up to `count` wires.
    A loader that cannot open another distinct context (None, or the same
    shim twice - one context hosts one QP) simply yields fewer wires, and so
    does a context that opens but cannot carry a link once one wire is up:
    under MelonDMA a second context has no RoCEv2 GID entry, and letting
    that failure out sent every hop on the Mac Studio back to HTTP."""
    entries = []
    seen = set()
    try:
        for _ in range(count):
            shim = (loader or load_shim)()
            if shim is None or id(shim) in seen:
                break
            seen.add(id(shim))
            try:
                link = RoceLink(shim, "receiver", ring=True,
                                path_mtu=route.get("path_mtu"),
                                local_ip=route.get("local_ip"))
            except RoceUnavailable:
                shim.close()
                if entries:
                    break       # the wires already up carry the hop
                raise
            except BaseException:
                shim.close()
                raise
            entries.append((shim, link))
    except BaseException:
        for shim, _link in entries:
            shim.close()
        raise
    if not entries:
        raise RoceUnavailable("no RoCE shim on this host")
    return entries


def roce_kv_transport(route, src, dst, loader=None):
    """The joint engine factory: a ``transport_kv``-compatible callable for
    the KV hop over RoCE, or None when this pair must stay on the HTTP path.
    src is the remote prefill AgentKv (its agent RDMA-SENDs the slot file),
    dst the local decode LocalKv (this process polls it in)."""
    if not prefer_roce(route):
        return None
    if not (hasattr(src, "ip") and hasattr(dst, "path")):
        return None  # only remote-agent -> local-dir hops use RoCE here
    wires = _hop_wires()

    def transport(name, src_kv, dst_kv, timeout=600.0):
        """One hop over the per-transfer QP/MR lifecycle that survived 500
        live cross-host transfers. The CONTROL plane is what this respin
        keeps alive: _post_agent_json reuses one pinned TLS session per
        agent instead of handshaking per POST. Large hops can ride several
        wires: the arm offers every opened link and a peer that answers
        with a wires list gets a WireGroup stream; anything else collapses
        to the first wire."""
        state = _HOP_STATE.setdefault((route.get("a_ip"), route.get("b_ip")), {})
        entries = state.get("entries")
        if entries is None:
            # inside the try-equivalent: a failed ctor closes what opened
            # and drops the half-built hop state, not leaks it
            entries = _open_hop_entries(wires, route, loader)
            state["entries"] = entries
        group = bool(state.get("group"))
        t0 = time.monotonic()
        import threading
        out = {}
        abort = threading.Event()
        poller = None
        try:
            # clear every wire's slot flags BEFORE the arm POST: the
            # sender's QP only enters RTS inside the go handler, so no flag
            # can land before this clear, and recv_file then skips the wipe
            for _shim, link in entries:
                link.recv_arm()
            poller = threading.Thread(
                target=lambda: poll_in(entries if group else entries[0][1],
                                       name, dst_kv, timeout, out, abort),
                daemon=True)
            # 2-step arm+go: the sender's QP only enters RTS inside the go
            # handler - after this side has connected its own QP to RTR - so
            # no WRITE can ever arrive at an unconfigured QP.
            route_ips = (route.get("a_ip"), route.get("b_ip"))
            sender_ip = (route_ips[0] if route.get("local_ip") == route_ips[1]
                         else route_ips[1])
            if not all(link.connected for _s, link in entries):
                arm = _post_agent_json(
                    src_kv.ip, src_kv.port,
                    {"name": name, "sender_ip": sender_ip,
                     **entries[0][1].info,
                     **({"wires": [link.info for _s, link in entries]}
                        if len(entries) > 1 else {})},
                    timeout)
                wire_reply = arm.get("wires")
                if wire_reply is not None:
                    # a multi-wire peer: it may have armed fewer wires than
                    # offered (shim starvation) - truncate to its count
                    if not isinstance(wire_reply, list) \
                            or not wire_reply \
                            or len(wire_reply) > len(entries):
                        raise RoceUnavailable(
                            "agent wires reply malformed")
                    keep = len(wire_reply)
                    for shim, _link in entries[keep:]:
                        shim.close()
                    entries = entries[:keep]
                    state["entries"] = entries
                    for (_shim, link), info in zip(entries, wire_reply):
                        if not link.connected:
                            link.connect(info)
                    state["group"] = len(entries) > 1
                    group = state["group"]
                else:
                    # a pre-multi-wire agent armed one link off the top-level
                    # fields: close the wires it never heard about
                    for shim, _link in entries[1:]:
                        shim.close()
                    entries = entries[:1]
                    state["entries"] = entries
                    state["group"] = False
                    group = False
                    if not entries[0][1].connected:
                        entries[0][1].connect(arm)
            poller.start()
            try:
                _post_agent_json(
                    src_kv.ip, src_kv.port,
                    {"name": name, "go": True, **entries[0][1].info,
                     **({"wires": [link.info for _s, link in entries]}
                        if group else {})},
                    timeout)
            except BaseException:
                abort.set()  # the poller must not outlive the failed hop
                raise
            # inside the try: a failed hop must evict the cached state
            # (w7R r1: an escape after the except left the dead link in
            # _HOP_STATE and every later hop paid the full timeout).
            # join BEFORE checking out (w7R r2): the checks racing the
            # poller turned a slow-but-successful hop into a spurious
            # eviction + TCP fallback.
            poller.join(timeout + 5)
            if "err" in out:
                raise out["err"]
            if "n" not in out:
                raise RoceUnavailable("receiver poll did not finish")
            result = {"bytes": out["n"],
                      "seconds": max(time.monotonic() - t0, 1e-6),
                      "path": "rocev2",
                      "wires": len(entries)}
        except RoceUnavailable:
            for shim, _link in entries:
                shim.close()
            _HOP_STATE.pop((route.get("a_ip"), route.get("b_ip")), None)
            raise
        except BaseException:
            for shim, _link in entries:
                shim.close()
            _HOP_STATE.pop((route.get("a_ip"), route.get("b_ip")), None)
            raise
        finally:
            if poller is not None and poller.is_alive():
                poller.join(timeout + 5)
        return result

    def poll_in(target, name, dst_kv, timeout, out, abort):
        try:
            if isinstance(target, list):
                from . import roce_ring
                links = [link for _shim, link in target]
                out["n"] = roce_ring.WireGroup(links).recv_file(
                    os.path.join(dst_kv.path, name), timeout, abort=abort)
            else:
                out["n"] = target.recv_file(
                    os.path.join(dst_kv.path, name), timeout, abort=abort)
        except BaseException as e:  # surfaced on the joiner thread
            out["err"] = e

    return transport


_HOP_STATE = {}


_AGENT_SESSIONS = {}
_AGENT_LOCKS = {}
_AGENT_LOCKS_GUARD = threading.Lock()


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that re-verifies the peer certificate pin on EVERY
    connect - including the silent auto-reconnect after a server close,
    which would otherwise skip the check and send the token to an
    unverified peer."""

    def __init__(self, *args, pin=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._roce_pin = pin

    def connect(self):
        super().connect()
        _verify_pin(self.sock, self._roce_pin, self.host, self.port)


def _agent_session(ip, port):
    """One pinned-TLS HTTPS connection per agent, kept alive across hops:
    the per-transfer TLS handshake dominated the hop latency (measured
    36.7-40.5 ms per 4-64 KiB transfer, ~7 us of which is the WRITE).
    Returns (connection, lock) - the lock serialises the shared
    connection's request cycles across threads."""
    import http.client
    from . import pins
    key = (ip, int(port))
    with _AGENT_LOCKS_GUARD:
        conn = _AGENT_SESSIONS.get(key)
        if conn is None:
            pin = pins.lookup(ip, int(port))
            if not pin:
                raise RoceUnavailable("no key is pinned for %s:%d"
                                      % (ip, port))
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            conn = PinnedHTTPSConnection(ip, int(port), context=ctx,
                                         timeout=600.0, pin=pin)
            conn.connect()  # verifies the pin on the first handshake too
            _AGENT_SESSIONS[key] = conn
            _AGENT_LOCKS[key] = threading.Lock()
        return conn, _AGENT_LOCKS[key]


def _verify_pin(sock, pin, ip, port):
    """SHA-256 of the peer certificate must equal the recorded pin."""
    import hashlib
    der = sock.getpeercert(binary_form=True)
    got = hashlib.sha256(der).hexdigest()
    if got != pin.replace(":", "").lower():
        try:
            sock.close()
        except OSError:
            pass
        raise RoceUnavailable("cert pin mismatch for %s:%d" % (ip, port))


def _post_agent_json(ip, port, payload, timeout=600.0, _retry=True):
    """Control POST to the file's home agent over the kept-alive pinned
    session: /v1/roce-arm (or -go) carries the receiver's QP/PSN/GID/rkey/
    vaddr/buf_len and returns the sender's. HTTP 503 (verbs absent) and
    connection errors both raise RoceUnavailable so the joint engine's
    zero-crash fallback engages."""
    import http.client
    from . import client, tls
    path = "/v1/roce-go" if payload.get("go") else "/v1/roce-arm"
    try:
        conn, lock = _agent_session(ip, port)
        headers = client._headers({"Content-Type": "application/json"})
        with lock:  # the shared connection is not thread-safe
            conn.request("POST", path, body=json.dumps(payload),
                         headers=headers)
            resp = conn.getresponse()
            body = resp.read()
        if resp.status != 200:
            raise RoceUnavailable("agent roce-send answered %d" % resp.status)
        return json.loads(body)
    except RoceUnavailable:
        raise
    except (OSError, http.client.HTTPException) as e:
        _AGENT_SESSIONS.pop((ip, int(port)), None)
        if _retry:
            return _post_agent_json(ip, port, payload, timeout,
                                    _retry=False)  # stale keep-alive
        raise RoceUnavailable("agent roce-send failed: %s" % e) from None
    except urllib.error.URLError as e:
        raise RoceUnavailable("agent roce-send unreachable: %s" % e.reason) from None
    except OSError as e:
        raise RoceUnavailable("agent roce-send failed: %s" % e) from None
