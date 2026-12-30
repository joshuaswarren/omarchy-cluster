"""RoCEv2 distributed collective backend for MLX inference.

Wires ``RoceTensorChannel`` (RDMA WRITE + fused ring-allreduce over 100GbE
RoCEv2, bridging Linux libibverbs and macOS MelonDMA) directly into
``mlx.core.distributed`` (``send``, ``recv_like``, ``all_gather``, ``all_sum``)
so pipeline-parallel hidden-state handoffs and tensor-parallel allreduces run
over RDMA when available, with automatic zero-crash fallback to persistent
``TCP_NODELAY``.

Two group shapes share one hop negotiation:

- ``TensorDistributedGroup`` (``connect_distributed_group``): 2 ranks, one
  channel, pipeline or tensor parallel.
- ``PipelineGroup`` (``connect_pipeline_group``): N ranks in a chain, one
  independently negotiated channel per neighbour pair, so a 100GbE RoCEv2
  hop and plain-LAN TCP hops coexist in one pipeline.
"""
from __future__ import annotations

import array
import json
import os
import socket
import threading
import time

from . import roce_bench, roce_ring, roce_transport


class DistributedStats:
    """Per-rank wire telemetry counters for distributed collectives."""

    def __init__(self, transport, native_stats_fn=None):
        self.transport = transport
        self._native_stats_fn = native_stats_fn
        self.sends = 0
        self.recvs = 0
        self.all_gathers = 0
        self.all_sums = 0
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.comm_us = 0.0

    def snapshot(self):
        ns = self._native_stats_fn() if self._native_stats_fn is not None else {}
        return {
            "transport": self.transport,
            "sends": self.sends,
            "recvs": self.recvs,
            "all_gathers": self.all_gathers,
            "all_sums": self.all_sums + int(ns.get("all_sums", 0)),
            "bytes_sent": self.bytes_sent + int(ns.get("bytes_sent", 0)),
            "bytes_recv": self.bytes_recv + int(ns.get("bytes_recv", 0)),
            "comm_us": self.comm_us + float(ns.get("comm_us", 0.0)),
        }

    def delta(self, prev):
        cur = self.snapshot()
        sends = cur["sends"] - prev["sends"]
        recvs = cur["recvs"] - prev["recvs"]
        gathers = cur["all_gathers"] - prev["all_gathers"]
        sums = cur["all_sums"] - prev["all_sums"]
        return {
            "transport": self.transport,
            "ops": sends + recvs + gathers + sums,
            "sends": sends,
            "recvs": recvs,
            "all_gathers": gathers,
            "all_sums": sums,
            "bytes_sent": cur["bytes_sent"] - prev["bytes_sent"],
            "bytes_recv": cur["bytes_recv"] - prev["bytes_recv"],
            "comm_ms": round((cur["comm_us"] - prev["comm_us"]) / 1e3, 3),
        }


def _mx_module():
    import mlx.core as mx
    return mx


def _is_mx_array(x):
    cls = type(x)
    return cls.__module__.startswith("mlx.") and cls.__name__ == "array"


def _to_raw_mv(x):
    """Evaluate and extract a contiguous 1-D byte memoryview from an MLX array
    or plain buffer-protocol object. Returns (mv, nbytes, shape, dtype, keep)."""
    if _is_mx_array(x):
        mx = _mx_module()
        flat = x.reshape(-1).view(mx.uint8)
        mx.eval(flat)
        mv = memoryview(flat)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        return mv, len(mv), x.shape, x.dtype, flat
    mv = memoryview(x)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    return mv, len(mv), getattr(x, "shape", (len(mv),)), getattr(x, "dtype", None), x


def _from_raw_mv(mv, shape, dtype, template):
    """Reconstruct an MLX array (preserving bf16/fp16/fp32/int32 bit-for-bit)
    or a plain bytearray for non-MLX test buffers."""
    if _is_mx_array(template):
        mx = _mx_module()
        if len(mv) == 0:
            return mx.zeros(shape, dtype=dtype)
        # Construct common fp32 activations directly with their final shape.
        # Casting the Python buffer is metadata-only; mx.array still eagerly
        # copies it before the receive slot can be reused. Avoid leaving
        # view/reshape nodes for the next layer to schedule and evaluate.
        if dtype == mx.float32:
            try:
                typed = mv.cast("f", shape=shape)
            except (TypeError, ValueError):
                pass  # e.g. more dimensions than Python's buffer permits
            else:
                return mx.array(typed, dtype=dtype)
        return mx.array(mv, dtype=mx.uint8).view(dtype).reshape(shape)
    return bytearray(mv)


def _concat_rank_order(mine, peer, rank):
    a, b = (mine, peer) if rank == 0 else (peer, mine)
    if _is_mx_array(mine):
        mx = _mx_module()
        if mine.ndim == 0:
            return mx.stack([a, b], axis=0)
        return mx.concatenate([a, b], axis=0)
    return bytearray(bytes(a) + bytes(b))


def _elementwise_add(mine, peer):
    if _is_mx_array(mine):
        return mine + peer
    raise TypeError("elementwise add requires MLX arrays or even float32 buffers")


def _allreduce_dtype(x):
    """Return ('bf16', 2) | ('f16', 2) | ('f32', 4) | (None, 0) for fused C
    allreduce dispatch."""
    if _is_mx_array(x):
        mx = _mx_module()
        dt = x.dtype
        if dt == mx.bfloat16:
            return "bf16", 2
        if dt == mx.float16:
            return "f16", 2
        if dt == mx.float32:
            return "f32", 4
        return None, 0
    if isinstance(x, array.array) and x.typecode == "f":
        return "f32", 4
    dt = getattr(x, "dtype", None)
    if dt == "bfloat16":
        return "bf16", 2
    if dt == "float16":
        return "f16", 2
    if dt == "float32":
        return "f32", 4
    return None, 0


def _is_float32_array(x):
    return _allreduce_dtype(x)[0] == "f32"


def _load_native_mlx_ext():
    """Load the optional native GPU-stream C++ MLX extension (_roce_mlx)
    unless disabled via OMARCHY_ROCE_NATIVE=0."""
    if os.environ.get("OMARCHY_ROCE_NATIVE", "1").strip().lower() in (
            "0", "false", "no", "off"):
        return None
    try:
        from . import _roce_mlx
        return _roce_mlx
    except Exception:  # noqa: BLE001
        return None


class TensorDistributedGroup:
    """2-rank distributed collective group backed by ``RoceTensorChannel`` or
    ``TcpTensorChannel``, with optional native C++ GPU-stream ``all_sum``
    acceleration via ``_roce_mlx`` (CUDA cuGraphAddHostNode / Metal
    MTLSharedEvent).

    Implements the ``mx.distributed`` group & collective contract (``rank()``,
    ``size()``, ``send``, ``recv_like``, ``all_gather``, ``all_sum``) over one
    persistent point-to-point channel. Payloads exceeding ``max_bytes`` are
    chunked automatically so long prefill prompts never hit MR size limits.
    """

    def __init__(self, channel, rank, transport_name="rocev2",
                 max_bytes=None, timeout_s=30.0, native=True, wire_bf16=False,
                 peer_bcast=False, q6_score_overlap=False, extra_channels=()):
        if rank not in (0, 1):
            raise ValueError("2-node TensorDistributedGroup expects rank 0 or 1")
        self._channel = channel
        self._rank = int(rank)
        self.transport_name = str(transport_name)
        # wire_bf16 (negotiated): float32 activation tensors cross send /
        # recv_like as bfloat16, halving per-hop bytes - meant for models
        # whose hidden state stays f32 end to end (Ergo's f32 embedding).
        # all_gather / all_sum / raw bytes are untouched so token ids and
        # reductions stay exact.
        self.wire_bf16 = bool(wire_bf16)
        # peer_bcast (negotiated): both peers run broadcast-capable rank
        # code, so one-way all_gather uses (the decode token and the
        # pipeline-boundary hidden state, whose all_gather results are
        # consumed only via [:1]/[:h.shape[0]] = rank 0's own element)
        # may run as plain send/recv_like - dropping the peer's discarded
        # payload and, under pipelined mode, the sender's whole exchange
        # wait. Off (older peer) keeps every collective an exchange.
        self.peer_bcast = bool(peer_bcast)
        self.q6_score_overlap = q6_score_overlap
        self._is_roce = isinstance(channel, roce_transport.RoceTensorChannel)
        self._max_bytes = int(
            max_bytes or getattr(channel, "max_bytes", 16 << 20))
        self._collective_wires = (
            roce_ring.CollectiveWires((channel, *extra_channels), self._max_bytes)
            if extra_channels else None)
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._closed = False
        # Host rx staging buffers pooled by size: per-token decode recv_like
        # calls arrive with a handful of repeating sizes, and every consumer
        # (_from_raw_mv / bytearray copy) duplicates the payload before the
        # group lock releases, so a pooled buffer can never alias a live out.
        self._rx_pool = {}
        # Unchunked whole-tensor TCP transfers are only valid once the
        # no-app-ACK ("pipelined") wire is negotiated - the same flag is the
        # capability boundary proving BOTH peers run post-#212 code. An
        # ACK-mode peer still speaks chunk + app-ACK per max_bytes slice:
        # a whole-tensor send would leave its extra ACKs in the stream, and
        # a whole-tensor recv would deadlock against its per-chunk send /
        # ACK wait. RoCE always keeps the MR-size chunk loop.
        self._tcp_unchunked = (
            not self._is_roce and not getattr(channel, "ack", True))
        self._native = None
        self._native_dirty = False
        self.native_backend = None
        if native:
            self._attach_native()
        self.stats = DistributedStats(
            self.transport_name,
            native_stats_fn=(self._native.stats
                             if self._native is not None else None),
        )

    def _attach_native(self):
        ext = _load_native_mlx_ext()
        if ext is None:
            return
        shim_path = (os.environ.get("OMARCHY_ROCE_SHIM") or
                     os.path.join(os.path.dirname(roce_transport.__file__),
                                  "libroce_shim.so"))
        direct_thr = min(roce_transport.ALLREDUCE_DIRECT_THRESHOLD,
                         self._max_bytes)
        try:
            if self._is_roce:
                shim = getattr(self._channel, "shim", None)
                if (not isinstance(shim, roce_transport.Shim) or
                        getattr(shim, "h", -1) < 0 or
                        not os.path.exists(shim_path)):
                    return
                self._native = ext.make_roce_backend(
                    shim_path,
                    int(shim.h),
                    self._rank,
                    int(self._channel.tx_slots[0]),
                    int(self._channel.tx_slots[1]),
                    int(self._channel.rx_slots[0]),
                    int(self._channel.rx_slots[1]),
                    int(self._channel.flag_rel),
                    int(self._max_bytes),
                    int(direct_thr),
                    int(self._timeout_s * 1_000_000),
                    int(self._channel._seq),
                )
            else:
                sock = getattr(self._channel, "sock", None)
                if sock is None:
                    return
                self._native = ext.make_tcp_backend(
                    int(sock.fileno()),
                    shim_path if os.path.exists(shim_path) else "",
                    self._rank,
                    int(self._max_bytes),
                    int(direct_thr),
                )
            self.native_backend = str(getattr(ext, "BACKEND", "native"))
        except Exception as e:  # noqa: BLE001 - clean fallback to Python path
            import sys
            print("warning: _roce_mlx native attach failed (%s); falling back to Python"
                  % (e,), file=sys.stderr, flush=True)
            self._native = None
            self.native_backend = None

    def _sync_native_before_py_locked(self):
        if self._native is not None and self._native_dirty:
            if hasattr(self._native, "sync"):
                self._native.sync()
            else:
                _mx_module().synchronize()
                self._native.check_error()
            if self._is_roce:
                self._channel._seq = int(self._native.get_seq())
            self._native_dirty = False

    def _sync_native_after_py_locked(self):
        if self._native is not None and self._is_roce:
            self._native.set_seq(int(self._channel._seq))

    def rank(self):
        return self._rank

    def size(self):
        return 2

    def _peer(self):
        return 1 - self._rank

    def _rx_buf(self, nbytes):
        buf = self._rx_pool.get(nbytes)
        if buf is None:
            buf = bytearray(nbytes)
            if len(self._rx_pool) < 16:
                self._rx_pool[nbytes] = buf
        return buf

    def _send_bytes(self, mv):
        n = len(mv)
        if not self._is_roce:
            if n == 0 or self._tcp_unchunked:
                # TCP has no MR size cap: one sendall streams the tensor.
                self._channel.send_tensor(mv, wait_ack=True)
                return
            step = self._max_bytes
            for off in range(0, n, step):
                self._channel.send_tensor(mv[off:off + step], wait_ack=True)
            return
        if n == 0:
            self._channel.send_tensor(b"", timeout_s=self._timeout_s,
                                      wait_ack=True)
            return
        step = self._max_bytes
        for off in range(0, n, step):
            self._channel.send_tensor(mv[off:off + step],
                                      timeout_s=self._timeout_s,
                                      wait_ack=True)

    def _recv_bytes(self, nbytes, out_mv=None):
        if not self._is_roce:
            if out_mv is None:
                out_mv = memoryview(self._rx_buf(nbytes) if nbytes else bytearray())
            if nbytes == 0 or self._tcp_unchunked:
                self._channel.recv_tensor_into(out_mv, send_ack=True)
                return out_mv
            step = self._max_bytes
            for off in range(0, nbytes, step):
                self._channel.recv_tensor_into(
                    out_mv[off:off + step], send_ack=True)
            return out_mv
        step = self._max_bytes
        if nbytes <= step:
            received = self._channel.recv_tensor(
                nbytes, timeout_s=self._timeout_s,
                send_ack=True, copy=False)
            if out_mv is None:
                return received
            out_mv[:] = received
            return out_mv
        if out_mv is None:
            out_mv = memoryview(self._rx_buf(nbytes))
        for off in range(0, nbytes, step):
            cnt = min(step, nbytes - off)
            v = self._channel.recv_tensor(
                cnt, timeout_s=self._timeout_s,
                send_ack=True, copy=False)
            out_mv[off:off + cnt] = v
        return out_mv

    def _exchange_bytes(self, mv, out_mv=None):
        n = len(mv)
        if not self._is_roce:
            if n == 0:
                self._channel.exchange_tensor_into(b"", bytearray())
                return memoryview(b"")
            if out_mv is None:
                out_mv = memoryview(self._rx_buf(n))
            if self._tcp_unchunked:
                # One full-duplex exchange: per-chunk exchanges added a
                # join barrier per max_bytes slice on top of the wire time.
                self._channel.exchange_tensor_into(mv, out_mv)
                return out_mv
            step = self._max_bytes
            for off in range(0, n, step):
                self._channel.exchange_tensor_into(
                    mv[off:off + step], out_mv[off:off + step])
            return out_mv
        if n == 0:
            self._channel.exchange_tensor(b"", timeout_s=self._timeout_s,
                                          copy=False)
            return memoryview(b"")
        step = self._max_bytes
        if n <= step:
            rx = self._channel.exchange_tensor(
                mv, timeout_s=self._timeout_s, copy=False)
            if out_mv is None:
                return rx
            out_mv[:] = rx
            return out_mv
        if out_mv is None:
            out_mv = memoryview(self._rx_buf(n))
        for off in range(0, n, step):
            cnt = min(step, n - off)
            v = self._channel.exchange_tensor(
                mv[off:off + cnt], timeout_s=self._timeout_s, copy=False)
            out_mv[off:off + cnt] = v
        return out_mv

    def _gather_peer(self, src, dst=None):
        if (self._collective_wires is None or
                2 * len(src) < roce_ring.RING_MULTI_WIRE_MIN_BYTES):
            return self._exchange_bytes(src, dst)
        if dst is None:
            dst = memoryview(self._rx_buf(len(src)))
        self._collective_wires.exchange_into(src, dst, self._timeout_s)
        return dst
    def _ensure_open(self):
        if self._closed:
            raise roce_transport.RoceUnavailable("distributed group is closed")

    def _recv_into(self, dst):
        """Receive raw bytes from this hop's peer into a caller-owned byte view."""
        with self._lock:
            self._ensure_open()
            self._sync_native_before_py_locked()
            t0 = time.perf_counter()
            self._recv_bytes(len(dst), dst)
            self._sync_native_after_py_locked()
            self.stats.comm_us += (time.perf_counter() - t0) * 1e6
            self.stats.recvs += 1
            self.stats.bytes_recv += len(dst)

    def send(self, x, dst, group=None, stream=None):
        if int(dst) != self._peer():
            raise ValueError("2-node send dst=%s mismatches peer=%d"
                             % (dst, self._peer()))
        mv, nbytes, _shape, _dtype, _keep = _to_raw_mv(x)
        if self.wire_bf16 and _is_mx_array(x) and _dtype == _mx_module().float32:
            mx = _mx_module()
            flat = x.astype(mx.bfloat16).reshape(-1).view(mx.uint8)
            mx.eval(flat)
            mv, nbytes, _keep = memoryview(flat), len(flat), flat
        with self._lock:
            self._ensure_open()
            self._sync_native_before_py_locked()
            t0 = time.perf_counter()
            self._send_bytes(mv)
            self._sync_native_after_py_locked()
            self.stats.comm_us += (time.perf_counter() - t0) * 1e6
            self.stats.sends += 1
            self.stats.bytes_sent += nbytes
        return x

    def recv_like(self, x, src, group=None, stream=None):
        if int(src) != self._peer():
            raise ValueError("2-node recv_like src=%s mismatches peer=%d"
                             % (src, self._peer()))
        if _is_mx_array(x):
            nbytes, shape, dtype = int(x.nbytes), x.shape, x.dtype
        else:
            mv = memoryview(x)
            if mv.ndim != 1 or mv.format != "B":
                mv = mv.cast("B")
            nbytes = len(mv)
            shape = getattr(x, "shape", (nbytes,))
            dtype = getattr(x, "dtype", None)
        wire_dtype = dtype
        if (self.wire_bf16 and _is_mx_array(x)
                and dtype == _mx_module().float32):
            wire_dtype = _mx_module().bfloat16
            nbytes = nbytes // 2
        with self._lock:
            self._ensure_open()
            self._sync_native_before_py_locked()
            t0 = time.perf_counter()
            rx_mv = self._recv_bytes(nbytes)
            self._sync_native_after_py_locked()
            out = _from_raw_mv(rx_mv, shape, wire_dtype, x)
            if wire_dtype is not dtype:
                out = out.astype(dtype)
            self.stats.comm_us += (time.perf_counter() - t0) * 1e6
            self.stats.recvs += 1
            self.stats.bytes_recv += nbytes
        return out

    def _gather_raw_into(self, src, dst):
        """Gather into an owned rank-major slot; None means self is in place."""
        dst = memoryview(dst)
        nbytes = len(dst) // 2 if src is None else len(src)
        start = self._rank * nbytes
        own = dst[start:start + nbytes]
        other = self._peer() * nbytes
        self._gather(src if src is not None else own, dst[other:other + nbytes])
        if src is not None:
            own[:] = src

    def all_gather(self, x, group=None, stream=None):
        mv, nbytes, shape, dtype, _keep = _to_raw_mv(x)
        if not _is_mx_array(x):
            out = bytearray(2 * nbytes)
            self._gather_raw_into(mv, out)
            return out
        peer = self._gather(
            mv, materialize=lambda rx: _from_raw_mv(rx, shape, dtype, x))
        return _concat_rank_order(x, peer, self._rank)

    def _gather(self, mv, dst=None, materialize=None):
        nbytes = len(mv)
        with self._lock:
            self._ensure_open()
            self._sync_native_before_py_locked()
            t0 = time.perf_counter()
            rx_mv = self._gather_peer(mv, dst)
            self._sync_native_after_py_locked()
            out = materialize(rx_mv) if materialize is not None else None
            self.stats.comm_us += (time.perf_counter() - t0) * 1e6
            self.stats.all_gathers += 1
            self.stats.bytes_sent += nbytes
            self.stats.bytes_recv += nbytes
            return out

    def _use_collective_wires(self, nbytes, elem_bytes):
        return (self._collective_wires is not None and elem_bytes and
                self._max_bytes >= elem_bytes and
                nbytes >= roce_ring.RING_MULTI_WIRE_MIN_BYTES and
                nbytes % (2 * elem_bytes) == 0)

    def _can_sum_native(self, x, stream, elem_bytes):
        if self._native is None or not _is_mx_array(x) or not elem_bytes:
            return False
        nbytes = int(x.nbytes)
        direct_thr = min(roce_transport.ALLREDUCE_DIRECT_THRESHOLD, self._max_bytes)
        return ((stream is None or stream != _mx_module().cpu) and
                nbytes >= elem_bytes and
                not self._use_collective_wires(nbytes, elem_bytes) and
                (nbytes <= direct_thr or nbytes % (2 * elem_bytes) == 0))

    def _sum_in_place(self, mv, kind, elem_bytes):
        if self._use_collective_wires(len(mv), elem_bytes):
            self._collective_wires.all_reduce(
                mv, self._rank, kind, elem_bytes, self._timeout_s)
            return
        ar_fn = getattr(self._channel, "ring_allreduce_" + kind)
        direct_thr = min(roce_transport.ALLREDUCE_DIRECT_THRESHOLD, self._max_bytes)
        step = 2 * (self._max_bytes // elem_bytes) * elem_bytes
        kwargs = {"timeout_s": self._timeout_s} if self._is_roce else {}
        for off in range(0, len(mv), step):
            ar_fn(mv[off:off + step], rank=self._rank,
                  direct_threshold=direct_thr, **kwargs)

    def all_sum(self, x, group=None, stream=None):
        dt_name, elem_bytes = _allreduce_dtype(x)
        if self._can_sum_native(x, stream, elem_bytes):
            with self._lock:
                self._ensure_open()
                self._native_dirty = True
                return self._native.all_sum(x)
        mv, nbytes, shape, dtype, _keep = _to_raw_mv(x)
        min_step = 2 * elem_bytes
        with self._lock:
            self._ensure_open()
            self._sync_native_before_py_locked()
            t0 = time.perf_counter()
            if (min_step and nbytes >= min_step and
                    nbytes % min_step == 0 and self._max_bytes >= elem_bytes):
                bmv = memoryview(bytearray(mv))
                self._sum_in_place(bmv, dt_name, elem_bytes)
                out = _from_raw_mv(bmv, shape, dtype, x)
            else:
                rx_mv = self._exchange_bytes(mv)
                peer = _from_raw_mv(rx_mv, shape, dtype, x)
                out = _elementwise_add(x, peer)
            self._sync_native_after_py_locked()
            self.stats.comm_us += (time.perf_counter() - t0) * 1e6
            self.stats.all_sums += 1
            self.stats.bytes_sent += nbytes
            self.stats.bytes_recv += nbytes
        return out

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._native is not None:
                try:
                    self._native.close()
                except Exception:  # noqa: BLE001
                    pass
                self._native = None
            if self._is_roce:
                if self._collective_wires is not None:
                    self._collective_wires.close()
                self._channel.close()
            else:
                sock = getattr(self._channel, "sock", None)
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass


def _send_json_line(sock, obj):
    roce_bench._send_json_line(sock, obj)


def _recv_json_line(sock):
    return roce_bench._recv_json_line(sock)


def _listen(host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port)))
    srv.listen(1)
    return srv


def _accept(srv, wait_s):
    srv.settimeout(max(1.0, float(wait_s)))
    conn, _ = srv.accept()
    conn.settimeout(None)
    return conn


def _open_bootstrap_socket(rank, host, port, wait_s=60.0):
    """Establish the paired bootstrap TCP socket between rank 0 and rank 1.
    Either rank may start first."""
    if rank == 0:
        srv = _listen(host, port)
        try:
            return _accept(srv, wait_s)
        finally:
            srv.close()
    return roce_bench.connect_retry(host, port, wait_s)


def _mx_alloc(shape, dtype):
    """Uninitialized storage for a recv_like template: recv_like overwrites
    the values wholesale, so mx.empty is ideal - but stock mlx.core has no
    mx.empty on some shipped versions, so fall back to mx.zeros."""
    mx = _mx_module()
    return getattr(mx, "empty", mx.zeros)(shape, dtype=dtype)


def _wire16(mx, dtype):
    """True when the negotiated bf16 activation wire is on and this tensor
    is float32 (halves boundary bytes; token ids and non-f32 payloads are
    untouched). Read at call time: install/the load-time capability sum
    publishes the flag before the first forward."""
    return (getattr(mx.distributed, "_omarchy_wire_bf16", False)
            and dtype == mx.float32)


def _wire_send(h, dst, mx):
    """send() with the negotiated bf16 wire: downcast f32 payloads so the
    peer's recv_like waits on the same byte count. Returns h itself
    (depends-ordered after the send) - callers keep the logical f32
    tensor; handing back the bf16 wire view would silently change the
    tensor a fallback all_gather then gathers."""
    if _wire16(mx, h.dtype):
        return mx.depends(h, mx.distributed.send(h.astype(mx.bfloat16), dst))
    return mx.distributed.send(h, dst)


def _wire_recv(tpl, src, mx):
    """recv_like() matching _wire_send: receive bf16 bytes into a bf16
    template, then upcast to the template's logical dtype."""
    if _wire16(mx, tpl.dtype):
        y = mx.distributed.recv_like(tpl.astype(mx.bfloat16), src)
        return y.astype(tpl.dtype)
    return mx.distributed.recv_like(tpl, src)


def _bcast_relay(h, mx, pipeline_rank, pipeline_size):
    """One-way broadcast of rank 0's pipeline-boundary hidden state to all
    followers, replacing all_gather(h)[:h.shape[0]] (whose gathered peer
    elements are always discarded).

    Ring backends connect only neighbours, so the broadcast relays
    0 -> 1 -> ... -> size-1 in ``size-1`` chunks: each hop forwards a chunk
    as soon as it lands, pipelining the whole ring the way the all_gather's
    rounds did - while every follower still drops its discarded half of
    the exchange and rank 0 leaves after its sends instead of waiting for
    the full collective. On a 2-rank pair this is a single send/recv_like,
    exactly the pre-relay negotiated broadcast."""
    flat = h.reshape(-1)
    n = int(flat.shape[0])
    k = max(1, min(pipeline_size - 1, n))  # never split into empty parts
    idx = [(i * n) // k for i in range(1, k)]
    parts = mx.split(flat, idx) if idx else [flat]
    out = []
    for part in parts:
        if pipeline_rank == 0:
            p = _wire_send(part, 1, mx)
        else:
            p = _wire_recv(part, pipeline_rank - 1, mx)
            if pipeline_rank < pipeline_size - 1:
                p = _wire_send(p, pipeline_rank + 1, mx)
        out.append(p)
    h = (out[0] if len(out) == 1 else mx.concatenate(out)).reshape(h.shape)
    return h


def _check_parallel_match(local_parallel, peer):
    peer_parallel = peer.get("parallel")
    if (local_parallel is not None and peer_parallel is not None and
            local_parallel != peer_parallel):
        raise ValueError(
            "parallel mode mismatch: local=%s, peer=%s"
            % (local_parallel, peer_parallel))


def _tcp_pipelined_default():
    """Local preference for the negotiated no-app-ACK TCP mode. Default on;
    ``OMARCHY_TCP_PIPELINED=0`` opts out (rollback / matched A/B)."""
    return os.environ.get("OMARCHY_TCP_PIPELINED", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _tcp_bcast_default():
    """Local preference for the negotiated rank-code broadcast mode: the
    decode token and the pipeline-boundary hidden state are all_gather
    results consumed only through rank 0's element, so broadcast-capable
    peers may run them as one-way send/recv_like (no dead payload, no
    sender-side exchange wait). Default on; ``OMARCHY_BCAST=0`` opts out
    everywhere, ``OMARCHY_TCP_BCAST=0`` only on the TCP transport."""
    def _on(name):
        return os.environ.get(name, "1").strip().lower() not in (
            "0", "false", "no", "off")
    return _on("OMARCHY_BCAST") and _on("OMARCHY_TCP_BCAST")


def _wire_bf16_default():
    """Local preference for the negotiated bf16 activation wire format.
    Default OFF: it trades hidden-state mantissa bits for halved per-hop
    bytes (opt-in for f32-hidden models like Ergo on 1GbE); enable on BOTH
    ranks with ``OMARCHY_WIRE_BF16=1``."""
    return os.environ.get("OMARCHY_WIRE_BF16", "0").strip().lower() not in (
        "0", "false", "no", "off")


def connect_distributed_group(
    rank,
    host,
    port=19490,
    *,
    transport="auto",
    parallel=None,
    max_bytes=16 << 20,
    path_mtu=1024,
    gid_index=None,
    local_ip=None,
    timeout_s=30.0,
    connect_wait_s=60.0,
    shim_loader=None,
    pipelined=None,
    wire_bf16=None,
    bcast=None,
):
    """Bootstrap a 2-rank distributed collective group over RoCEv2 with
    automatic zero-crash fallback to persistent TCP_NODELAY.

    ``transport``:
      - ``"auto"``: try RoCEv2 (``RoceTensorChannel``) on both ranks; fall back
        cleanly to persistent TCP on the already-open socket if either rank
        lacks a working shim or QP setup fails.
      - ``"roce"``: require RoCEv2 (raise ``RoceUnavailable`` on failure).
      - ``"tcp"``: use persistent ``TCP_NODELAY`` directly (for matched A/B).

    ``pipelined`` (TCP path only): advertise the no-app-ACK channel mode. It
    is enabled only when BOTH ranks advertise it - peers built before this
    flag negotiate the ACK'd wire protocol exactly as before - and drops one
    full RTT of handshake from every send/recv pair and every chunk. ``None``
    reads ``OMARCHY_TCP_PIPELINED`` (default on).

    ``wire_bf16``: advertise bf16 activation wire format for send/recv_like
    on float32 MLX tensors (halves per-hop bytes). Enabled only when BOTH
    ranks advertise it; ``None`` reads ``OMARCHY_WIRE_BF16`` (default off -
    it changes boundary numerics by design, so it is strictly opt-in).

    ``bcast``: advertise broadcast-capable rank code so the one-way
    all_gathers of decode (token, pipeline-boundary hidden state) may run
    as send/recv_like. Enabled only when BOTH ranks advertise it;
    ``None`` reads ``OMARCHY_TCP_BCAST`` (default on).
    """
    if rank not in (0, 1):
        raise ValueError("2-node connect_distributed_group expects rank 0 or 1")
    _check_transport(transport, max_bytes)
    sock = _open_bootstrap_socket(rank, host, port, wait_s=connect_wait_s)
    return _negotiate_hop(
        sock, rank, transport=transport, parallel=parallel,
        max_bytes=max_bytes, path_mtu=path_mtu, gid_index=gid_index,
        local_ip=local_ip, timeout_s=timeout_s, shim_loader=shim_loader,
        pipelined=pipelined, wire_bf16=wire_bf16, bcast=bcast)


def _check_transport(transport, max_bytes):
    if transport not in ("auto", "roce", "tcp"):
        raise ValueError("unknown transport %r (expected auto|roce|tcp)"
                         % (transport,))
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")


def _open_collective_channels(loader, max_bytes, path_mtu, gid_index, local_ip):
    """Open distinct QPs, keeping the base QP if an optional one fails."""
    try:
        count = int(os.environ.get("OMARCHY_ROCE_COLLECTIVE_WIRES", "1"))
    except ValueError:
        count = 1
    channels = []
    reason = None
    for _ in range(max(1, min(count, roce_transport.RING_MAX_WIRES))):
        try:
            shim = loader()
            if shim is None or any(ch.shim is shim for ch in channels):
                reason = "no RoCE shim available"
                break
            try:
                channels.append(roce_transport.RoceTensorChannel(
                    shim, max_bytes=max_bytes, path_mtu=path_mtu,
                    gid_index=gid_index, local_ip=local_ip))
            except BaseException:
                shim.close()
                raise
        except Exception as e:  # noqa: BLE001 - keep any usable QPs
            reason = str(e) or repr(e)
            break
        except BaseException:
            for channel in channels:
                channel.close()
            raise
    return channels, reason


def _connect_extra_qps(channels, peer_infos):
    count = 0
    if isinstance(peer_infos, list):
        for channel, info in zip(channels, peer_infos):
            try:
                channel.connect(info)
            except Exception:  # noqa: BLE001 - negotiate the connected prefix
                break
            count += 1
    return count


def _negotiate_hop(sock, rank, *, transport, parallel, max_bytes, path_mtu,
                   gid_index, local_ip, timeout_s, shim_loader, pipelined,
                   wire_bf16, bcast, hello_wait_s=None):
    """Negotiate one 2-rank ``TensorDistributedGroup`` over an open bootstrap
    socket (``rank`` is the local role within the pair: 0 accepted, 1
    connected). Closes the socket and any half-built channel on failure.

    ``hello_wait_s`` bounds the handshake itself (default: ``timeout_s``,
    the per-transfer data timeout). A chain hop needs the longer connect
    window here: a downstream rank's hello lands as soon as its parent
    listens, and the parent answers only after its own upstream hop is up."""
    if pipelined is None:
        pipelined = _tcp_pipelined_default()
    pipelined = bool(pipelined)
    if wire_bf16 is None:
        wire_bf16 = _wire_bf16_default()
    wire_bf16 = bool(wire_bf16)
    if bcast is None:
        bcast = _tcp_bcast_default()
    bcast = bool(bcast)
    from .q6_score import requested as q6_score_requested
    q6_score_overlap = parallel == "pipeline" and q6_score_requested()

    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(max(1.0, float(timeout_s if hello_wait_s is None else hello_wait_s)))

        if transport == "tcp":
            _send_json_line(sock, {"mode": "tcp", "rank": rank, "roce_ok": False,
                                   "info": None, "max_bytes": max_bytes,
                                   "parallel": parallel,
                                   "pipelined": pipelined,
                                   "wire_bf16": wire_bf16,
                                   "bcast": bcast,
                                   "q6_score_overlap": q6_score_overlap,
                                   "reason": "tcp requested"})
            peer = _recv_json_line(sock)
            _check_parallel_match(parallel, peer)
            if peer.get("mode") == "roce":
                raise roce_transport.RoceUnavailable(
                    "peer required roce while local forced tcp")
            peer_max = int(peer.get("max_bytes") or max_bytes)
            if peer_max <= 0:
                raise ValueError("peer max_bytes must be positive")
            shared_max = min(max_bytes, peer_max)
            sock.settimeout(None)
            tcp_ch = roce_bench.TcpTensorChannel(
                sock, ack=not (pipelined and bool(peer.get("pipelined"))))
            return TensorDistributedGroup(
                tcp_ch, rank=rank, transport_name="tcp",
                max_bytes=shared_max, timeout_s=timeout_s,
                wire_bf16=wire_bf16 and bool(peer.get("wire_bf16")),
                peer_bcast=bcast and bool(peer.get("bcast")),
                q6_score_overlap=q6_score_overlap and peer.get("q6_score_overlap") is True)
    except BaseException:
        sock.close()
        raise

    channels = []
    try:
        channels, reason = _open_collective_channels(
            shim_loader or roce_transport.load_shim, max_bytes, path_mtu,
            gid_index, local_ip)
        roce_ch = channels[0] if channels else None
        extra = channels[1:]
        _send_json_line(sock, {
            "mode": transport,
            "rank": rank,
            "roce_ok": roce_ch is not None,
            "info": roce_ch.info if roce_ch is not None else None,
            "collective_qps": [ch.info for ch in extra],
            "max_bytes": max_bytes,
            "parallel": parallel,
            "pipelined": pipelined,
            "wire_bf16": wire_bf16,
            "bcast": bcast,
            "q6_score_overlap": q6_score_overlap,
            "reason": reason,
        })
        peer = _recv_json_line(sock)
        _check_parallel_match(parallel, peer)
        peer_max = int(peer.get("max_bytes") or max_bytes)
        if peer_max <= 0:
            raise ValueError("peer max_bytes must be positive")
        shared_max = min(max_bytes, peer_max)
        peer_reason = peer.get("reason")

        if roce_ch is not None and peer.get("roce_ok") and peer.get("info"):
            reason = None
            connected = 0
            try:
                roce_ch.connect(peer["info"])
                connected = _connect_extra_qps(extra, peer.get("collective_qps"))
            except Exception as e:  # noqa: BLE001
                reason = str(e) or repr(e)
            _send_json_line(sock, {"connected": reason is None,
                                   "reason": reason, "collective_qps": connected})
            peer_conn = _recv_json_line(sock)
            if reason is None and peer_conn.get("connected"):
                peer_count = peer_conn.get("collective_qps", 0)
                shared = min(connected, max(0, peer_count)) if type(peer_count) is int else 0
                while len(channels) > 1 + shared:
                    channels.pop().close()
                sock.close()
                return TensorDistributedGroup(
                    roce_ch, rank=rank, transport_name="rocev2",
                    max_bytes=shared_max, timeout_s=timeout_s,
                    wire_bf16=wire_bf16 and bool(peer.get("wire_bf16")),
                    peer_bcast=bcast and bool(peer.get("bcast")),
                    q6_score_overlap=q6_score_overlap and peer.get("q6_score_overlap") is True,
                    extra_channels=channels[1:])
            if not peer_conn.get("connected"):
                peer_reason = peer_conn.get("reason") or "connect failed"

        # RoCE could not come up on both ranks
        while channels:
            channels.pop().close()
        why = "local=%s, peer=%s" % (reason or "ready", peer_reason or "ready")
        if transport == "roce":
            sock.close()
            raise roce_transport.RoceUnavailable("RoCEv2 setup failed (%s)" % why)
        if peer.get("mode") == "roce":  # that rank has ended: its end of this socket is closed
            sock.close()
            raise roce_transport.RoceUnavailable(
                "the other rank requires RoCEv2, and it did not come up (%s)" % why)
        print("this hop runs over TCP, not RoCEv2 (%s)" % why, flush=True)
        sock.settimeout(None)
        tcp_ch = roce_bench.TcpTensorChannel(
            sock, ack=not (pipelined and bool(peer.get("pipelined"))))
        return TensorDistributedGroup(
            tcp_ch, rank=rank, transport_name="tcp",
            max_bytes=shared_max, timeout_s=timeout_s,
            wire_bf16=wire_bf16 and bool(peer.get("wire_bf16")),
            peer_bcast=bcast and bool(peer.get("bcast")),
            q6_score_overlap=q6_score_overlap and peer.get("q6_score_overlap") is True)
    except BaseException:
        for channel in channels:
            channel.close()
        try:
            sock.close()
        except OSError:
            pass
        raise


class _HopStats(DistributedStats):
    """Wire telemetry summed over a rank's hops."""

    def __init__(self, transport, hops):
        super().__init__(transport)
        self._hops = list(hops)

    def snapshot(self):
        out = {"transport": self.transport, "sends": 0, "recvs": 0,
               "all_gathers": 0, "all_sums": 0, "bytes_sent": 0,
               "bytes_recv": 0, "comm_us": 0.0}
        for g in self._hops:
            for k, v in g.stats.snapshot().items():
                if k != "transport":
                    out[k] += v
        return out


class PipelineGroup:
    """N-rank chain group for pipeline parallelism: rank r talks only to
    r-1 and r+1, each pair over its own negotiated ``TensorDistributedGroup``
    (``hop_transports`` names the result per neighbour). ``send`` /
    ``recv_like`` go straight to the neighbour's hop; ``all_gather`` /
    ``all_sum`` walk the chain (up to rank 0, then back down), which is all
    the pipeline needs of them: the load-time barrier, capability sums and
    the split measurement rows.

    shortcut: all_sum gathers size x nbytes per rank and reduces locally;
    fine for the scalars pipeline mode reduces, upgrade to a ring reduce
    before using this group for tensor parallelism."""

    def __init__(self, rank, world, hops):
        self._rank = int(rank)
        self._size = int(world)
        self._hops = dict(hops)
        self.hop_transports = {p: g.transport_name
                               for p, g in sorted(self._hops.items())}
        self.transport_name = "+".join(sorted(set(self.hop_transports.values())))
        # Hop flags are neighbour-local facts. The pipeline-wide decision
        # (one-way token/hidden relay, bf16 wire) belongs to the load-time
        # capability barrier, which sums every rank's own preference, so
        # None here makes rank.py read that preference and never OR a
        # local hop result in: a mid-pipeline rank with OMARCHY_BCAST=0
        # would otherwise leave rank 0 sending one-way into followers that
        # all_gather.
        self.peer_bcast = None
        self.wire_bf16 = None
        self.hops_bcast = {p: g.peer_bcast for p, g in sorted(self._hops.items())}
        self.native_backend = None
        self.stats = _HopStats(self.transport_name, self._hops.values())

    def rank(self):
        return self._rank

    def size(self):
        return self._size

    def _hop(self, peer):
        g = self._hops.get(int(peer))
        if g is None:
            raise ValueError("rank %d has no hop to %s (neighbours: %s)"
                             % (self._rank, peer, sorted(self._hops)))
        return g, 1 - g.rank()

    def send(self, x, dst, group=None, stream=None):
        g, peer = self._hop(dst)
        return g.send(x, peer)

    def recv_like(self, x, src, group=None, stream=None):
        g, peer = self._hop(src)
        return g.recv_like(x, peer)

    def _gather_bytes(self, mv):
        """Every rank's ``len(mv)`` bytes in rank order: ranks r..size-1
        fold upward (each prepends its own bytes to what arrived from
        below), rank 0 holds the total and it flows back down."""
        n = len(mv)
        r, size = self._rank, self._size
        full = bytearray(n * size)
        out = memoryview(full)
        start, end = n * r, n * (r + 1)
        if r < size - 1:
            out[start:end] = mv
            below, below_peer = self._hop(r + 1)
            # TCP receives straight into the result; RDMA copies each
            # registered slot into its final offset before reusing it.
            below._recv_into(out[end:])
        if r > 0:
            above, above_peer = self._hop(r - 1)
            # A strided leaf view can't go to sendall raw; stage it in `out`.
            if r == size - 1 and not mv.c_contiguous:
                out[start:end] = mv
            above.send(mv if r == size - 1 and mv.c_contiguous else out[start:], above_peer)
            # send() has consumed the suffix, so the broadcast can now
            # overwrite it in place. The result never aliases hop staging.
            above._recv_into(out)
        if r < size - 1:
            below.send(out, below_peer)
        return full

    def all_gather(self, x, group=None, stream=None):
        mv, _nbytes, shape, dtype, _keep = _to_raw_mv(x)
        full = self._gather_bytes(mv)
        if not _is_mx_array(x):
            return full
        gshape = ((self._size,) if x.ndim == 0
                  else (self._size * shape[0],) + tuple(shape[1:]))
        return _from_raw_mv(memoryview(full), gshape, dtype, x)

    def all_sum(self, x, group=None, stream=None):
        mv, nbytes, shape, dtype, _keep = _to_raw_mv(x)
        full = self._gather_bytes(mv)
        if _is_mx_array(x):
            stacked = _from_raw_mv(memoryview(full), (self._size,) + tuple(shape),
                                   dtype, x)
            return stacked.sum(axis=0)
        if _allreduce_dtype(x)[0] != "f32":
            raise TypeError("elementwise add requires MLX arrays or float32 buffers")
        total = array.array("f")
        total.frombytes(full[:nbytes])
        for off in range(nbytes, len(full), nbytes):
            part = array.array("f")
            part.frombytes(full[off:off + nbytes])
            for i, v in enumerate(part):
                total[i] += v
        return bytearray(total.tobytes())

    def close(self):
        for g in self._hops.values():
            g.close()


def _split_addr(entry):
    """``"ip:port"`` or the ring hostfile's ``["ip:port"]`` -> (ip, port)."""
    addr = entry[0] if isinstance(entry, (list, tuple)) else entry
    host, _, port = str(addr).rpartition(":")
    return host, int(port)


def connect_pipeline_group(
    rank,
    world,
    hosts,
    *,
    bind_host="0.0.0.0",
    transport="auto",
    parallel=None,
    max_bytes=16 << 20,
    path_mtu=1024,
    gid_index=None,
    local_ip=None,
    timeout_s=30.0,
    connect_wait_s=60.0,
    shim_loader=None,
    pipelined=None,
    wire_bf16=None,
    bcast=None,
):
    """Bootstrap an N-rank ``PipelineGroup``. ``hosts[r]`` is where rank r
    listens for rank r+1 (the ring hostfile, so one file serves both
    backends). Each hop runs the 2-rank negotiation on its own: ``auto``
    lands on RoCEv2 where both ends hold a working shim and on TCP
    elsewhere, ``roce`` demands RoCEv2 on every hop, ``tcp`` forces TCP.
    The listening socket is opened before the upstream connect so a rank
    that starts late never refuses its downstream neighbour."""
    if world < 2 or not 0 <= rank < world:
        raise ValueError("rank %s out of range for world %s" % (rank, world))
    if len(hosts) < world:
        raise ValueError("hostfile holds %d addresses for world %d"
                         % (len(hosts), world))
    _check_transport(transport, max_bytes)
    neg = {"transport": transport, "parallel": parallel, "max_bytes": max_bytes,
           "path_mtu": path_mtu, "gid_index": gid_index, "local_ip": local_ip,
           "timeout_s": timeout_s, "shim_loader": shim_loader,
           "pipelined": pipelined, "wire_bf16": wire_bf16, "bcast": bcast,
           "hello_wait_s": connect_wait_s}
    hops = {}
    srv = None
    try:
        if rank < world - 1:
            srv = _listen(bind_host, _split_addr(hosts[rank])[1])
        if rank > 0:
            host, port = _split_addr(hosts[rank - 1])
            sock = roce_bench.connect_retry(host, port, connect_wait_s)
            hops[rank - 1] = _negotiate_hop(sock, 1, **neg)
        if srv is not None:
            hops[rank + 1] = _negotiate_hop(_accept(srv, connect_wait_s), 0, **neg)
    except BaseException:
        for g in hops.values():
            g.close()
        raise
    finally:
        if srv is not None:
            srv.close()
    return PipelineGroup(rank, world, hops)


class _DistributedPatch:
    """Context manager / handle installing a TensorDistributedGroup onto
    ``mlx.core.distributed``."""

    def __init__(self, group, mx_mod=None):
        self.group = group
        self._mx = mx_mod or _mx_module()
        self._saved = None

    def install(self):
        dist = self._mx.distributed
        self._saved = {
            name: getattr(dist, name)
            for name in ("send", "recv_like", "all_gather", "all_sum")
            if hasattr(dist, name)
        }
        self._added = [
            name for name in ("send", "recv_like", "all_gather", "all_sum")
            if name not in self._saved
        ]
        dist.send = self.group.send
        dist.recv_like = self.group.recv_like
        dist.all_gather = self.group.all_gather
        dist.all_sum = self.group.all_sum
        # Capability marker read by pipeline model code (and _stream): when
        # the negotiated broadcast flag is on, the one-way all_gathers of
        # decode can be send/recv_like instead of exchanges.
        dist._omarchy_bcast = bool(getattr(self.group, "peer_bcast", False))
        self._added.append("_omarchy_bcast")
        if getattr(self.group, "q6_score_overlap", False):
            dist._omarchy_q6_score_exchange = self.group._gather_raw_into
            self._added.append("_omarchy_q6_score_exchange")
        return self

    def restore(self):
        if self._saved is None:
            return
        dist = self._mx.distributed
        for name, fn in self._saved.items():
            setattr(dist, name, fn)
        for name in getattr(self, "_added", ()):
            if hasattr(dist, name):
                delattr(dist, name)
        self._saved = None
        self._added = ()

    def __enter__(self):
        return self.install()

    def __exit__(self, *_exc):
        self.restore()


def install_mx_distributed(group, mx_mod=None):
    """Install ``group`` onto ``mlx.core.distributed`` and return a handle
    whose ``restore()`` reverts the patch."""
    return _DistributedPatch(group, mx_mod=mx_mod).install()


_PIPELINED_INNER_CACHE = {}
_PIPELINED_OUTER_CACHE = {}


def _mlx_lm_mask_helper(name):
    """``create_attention_mask`` / ``create_ssm_mask`` from whichever module
    this mlx_lm keeps them in: ``models.base`` through 0.32.2,
    ``models.cache`` from 0.32.3.dev (the M5 overlay venv, 2026-12-07)."""
    import importlib
    for mod in ("mlx_lm.models.base", "mlx_lm.models.cache"):
        try:
            fn = getattr(importlib.import_module(mod), name, None)
        except ImportError:
            continue
        if fn is not None:
            return fn
    raise ImportError("no %s in mlx_lm.models.base or mlx_lm.models.cache" % name)


def enable_pipeline_layers(model):
    """Ensure ``model`` supports ``PipelineMixin`` layer splitting.

    Models that already inherit ``PipelineMixin`` (e.g. DeepSeek-V3, GLM-4 MoE,
    Ministral-3, Ergo, Muse Spark) are returned untouched. Standard transformer
    models with ``model.model.{layers, embed_tokens, norm}`` (e.g. Qwen3,
    Qwen2, Llama) and multi-stream hyper-connection models with
    ``model.model.{layers, embed_tokens, hyper_connection_mixer, hc}`` (e.g.
    Qwen4Exp / Qwen4-MoE) get dynamically mixed with ``PipelineMixin`` forward
    semantics so they can run pipeline-parallel across hosts without modifying
    upstream ``mlx-lm``.
    """
    inner = getattr(model, "model", None)
    if inner is None or hasattr(inner, "pipeline"):
        return model
    is_standard = (hasattr(inner, "layers") and hasattr(inner, "embed_tokens")
                   and hasattr(inner, "norm"))
    is_hc = (hasattr(inner, "layers") and hasattr(inner, "embed_tokens")
             and hasattr(inner, "hyper_connection_mixer")
             and hasattr(inner, "hc"))
    if not (is_standard or is_hc):
        return model

    import mlx.core as mx
    from mlx_lm.models.pipeline import PipelineMixin
    create_attention_mask = _mlx_lm_mask_helper("create_attention_mask")

    inner_cls = type(inner)
    if is_hc:
        create_ssm_mask = _mlx_lm_mask_helper("create_ssm_mask")
        if inner_cls not in _PIPELINED_INNER_CACHE:
            class _PipelinedHCInner(PipelineMixin, inner_cls):
                def __call__(self, ids, cache=None, input_embeddings=None):
                    pipeline_rank = self.pipeline_rank
                    pipeline_size = self.pipeline_size
                    held = self.pipeline_layers
                    if cache is None:
                        cache = [None] * len(held)
                    else:
                        cache = cache[: len(held)]

                    if pipeline_rank == pipeline_size - 1:
                        h = (self.embed_tokens(ids)
                             if input_embeddings is None
                             else input_embeddings)
                        h = mx.tile(h, (1, 1, self.hc))
                    else:
                        h_shape = (
                            (input_embeddings.shape[0],
                             input_embeddings.shape[1],
                             self.hc * self._pipeline_hidden_size)
                            if input_embeddings is not None else
                            (ids.shape[0], ids.shape[1],
                             self.hc * self._pipeline_hidden_size)
                        )
                        h = _wire_recv(
                            _mx_alloc(h_shape, self._pipeline_act_dtype),
                            pipeline_rank + 1, mx,
                        )

                    fa_idx = next(
                        (i for i, l in enumerate(held)
                         if getattr(l, "layer_type", None) == "full_attention"),
                        None,
                    )
                    la_idx = next(
                        (i for i, l in enumerate(held)
                         if getattr(l, "layer_type", None) == "linear_attention"),
                        None,
                    )
                    mask = (
                        create_attention_mask(
                            h,
                            cache=(cache[fa_idx][0]
                                   if cache[fa_idx] is not None else None),
                        )
                        if fa_idx is not None else None
                    )
                    conv_mask = (
                        create_ssm_mask(h, cache=cache[la_idx])
                        if la_idx is not None else None
                    )

                    for layer, c in zip(held, cache):
                        h = layer(h, mask=mask, conv_mask=conv_mask,
                                  cache=c, ids=ids)

                    if pipeline_rank != 0:
                        h = _wire_send(
                            h, (pipeline_rank - 1) % pipeline_size, mx)
                        if cache and cache[-1] is not None:
                            last = cache[-1]
                            if (hasattr(last, "keys") and
                                    last.keys is not None):
                                last.keys = mx.depends(last.keys, h)
                            elif hasattr(last, "caches") and last.caches:
                                c0 = last.caches[0]
                                if (hasattr(c0, "keys") and
                                        c0.keys is not None):
                                    c0.keys = mx.depends(c0.keys, h)
                            elif (hasattr(last, "__getitem__") and
                                    hasattr(last, "__setitem__")):
                                try:
                                    c0 = last[0]
                                except (IndexError, KeyError, TypeError):
                                    c0 = None
                                if c0 is not None:
                                    if (hasattr(c0, "keys") and
                                            c0.keys is not None):
                                        c0.keys = mx.depends(c0.keys, h)
                                    else:
                                        last[0] = mx.depends(c0, h)
                    if (pipeline_size >= 2 and getattr(
                            mx.distributed, "_omarchy_bcast", False)):
                        h = _bcast_relay(h, mx, pipeline_rank, pipeline_size)
                    elif pipeline_size > 1:
                        h = mx.distributed.all_gather(h)[: h.shape[0]]
                    return self.hyper_connection_mixer(h)

            _PipelinedHCInner.__name__ = "Pipelined" + inner_cls.__name__
            _PIPELINED_INNER_CACHE[inner_cls] = _PipelinedHCInner

        emb = inner.embed_tokens
        text_args = getattr(getattr(model, "args", None), "text", None)
        if text_args is not None and hasattr(text_args, "hidden_size"):
            inner._pipeline_hidden_size = int(text_args.hidden_size)
        elif hasattr(emb, "scales"):
            inner._pipeline_hidden_size = (
                int(emb.weight.shape[-1]) * 32 // int(getattr(emb, "bits", 4)))
        else:
            inner._pipeline_hidden_size = int(emb.weight.shape[-1])
        inner._pipeline_act_dtype = (
            emb.scales.dtype if hasattr(emb, "scales") else emb.weight.dtype)
    elif inner_cls not in _PIPELINED_INNER_CACHE:
        class _PipelinedInner(PipelineMixin, inner_cls):
            _omarchy_score_panels = True

            def __call__(self, inputs, cache=None, input_embeddings=None, *, score_finish=None):
                pipeline_rank = self.pipeline_rank
                pipeline_size = self.pipeline_size
                if pipeline_rank < pipeline_size - 1:
                    # recv_like discards its template's values - an
                    # uninitialized tensor carries the same shape/dtype
                    # without paying for an embedding lookup the ring
                    # would throw away.
                    t_shape = (input_embeddings.shape
                               if input_embeddings is not None else
                               (*inputs.shape, self._pipeline_hidden_size))
                    h = _mx_alloc(t_shape, self._pipeline_act_dtype)
                else:
                    h = (input_embeddings if input_embeddings is not None
                         else self.embed_tokens(inputs))
                if cache is None:
                    cache = [None] * len(self.pipeline_layers)
                mask = create_attention_mask(h, cache[0] if cache else None)
                if pipeline_rank < pipeline_size - 1:
                    h = _wire_recv(h, pipeline_rank + 1, mx)
                for layer, c in zip(self.pipeline_layers, cache):
                    h = layer(h, mask, c)
                if pipeline_rank != 0:
                    h = _wire_send(
                        h, (pipeline_rank - 1) % pipeline_size, mx)
                    if (cache and cache[-1] is not None and
                            getattr(cache[-1], "keys", None) is not None):
                        cache[-1].keys = mx.depends(cache[-1].keys, h)
                if score_finish is not None:
                    return score_finish(h)
                if (pipeline_size >= 2 and getattr(
                        mx.distributed, "_omarchy_bcast", False)):
                    h = _bcast_relay(h, mx, pipeline_rank, pipeline_size)
                elif pipeline_size > 1:
                    h = mx.distributed.all_gather(h)[: h.shape[0]]
                return self.norm(h)

        _PipelinedInner.__name__ = "Pipelined" + inner_cls.__name__
        _PIPELINED_INNER_CACHE[inner_cls] = _PipelinedInner

    if not is_hc:
        emb = inner.embed_tokens
        inner._pipeline_hidden_size = (
            int(emb.weight.shape[-1]) * 32 // int(getattr(emb, "bits", 4))
            if hasattr(emb, "scales") else int(emb.weight.shape[-1]))
        inner._pipeline_act_dtype = (
            emb.scales.dtype if hasattr(emb, "scales") else emb.weight.dtype)

    inner.__class__ = _PIPELINED_INNER_CACHE[inner_cls]
    inner.pipeline_rank = 0
    inner.pipeline_size = 1
    inner.start_idx = 0
    inner.end_idx = None

    outer_cls = type(model)
    if outer_cls not in _PIPELINED_OUTER_CACHE:
        class _PipelinedOuter(outer_cls):
            @property
            def layers(self):
                return self.model.pipeline_layers

        _PipelinedOuter.__name__ = "Pipelined" + outer_cls.__name__
        _PIPELINED_OUTER_CACHE[outer_cls] = _PipelinedOuter

    model.__class__ = _PIPELINED_OUTER_CACHE[outer_cls]
    return model
