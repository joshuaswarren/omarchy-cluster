"""Matched A/B benchmark: RoCEv2 RoceTensorChannel vs persistent TCP_NODELAY.

Measures 16 KiB, 64 KiB, 1 MiB, and 16 MiB tensor transfers (unidirectional
both directions, simultaneous bidirectional exchange, and 2-node float32
ring-allreduce) across Linux libibverbs (e.g. DGX Spark CX7) and macOS
MelonDMA (e.g. Mac Studio CX5).

Usage:
  Server (e.g. Mac Studio):
    python3 -m omarchy_cluster.roce_bench --role server --port 19485 \
        --local-ip 169.254.162.115
  Client (e.g. DGX Spark):
    python3 -m omarchy_cluster.roce_bench --role client --host <peer-ip> \
        --port 19485 --local-ip 169.254.162.106 --tcp-host <peer-ip>

TCP arm alone (``--mode tcp`` on both ends, no RDMA device needed):
  On a Mac the RDMA driver takes the card away from the Ethernet driver, so
  the cable carries either TCP or RoCE, never both. ``--mode ab`` then runs
  its TCP arm over some other route. To compare the two on one cable, run
  ``--mode tcp`` on the cable while the Ethernet driver still has the card,
  then ``--mode ab`` after the RDMA driver has it. The report names the
  addresses and segment size the TCP run used.
"""
from __future__ import annotations

import argparse
import array
import ctypes
import errno
import functools
import json
import select
import socket
import struct
import sys
import threading
import time

from . import roce_transport

DEFAULT_SIZES = (16 * 1024, 64 * 1024, 1024 * 1024, 16 * 1024 * 1024)
_U64 = struct.Struct("<Q")
_MSG_DONTWAIT = getattr(socket, "MSG_DONTWAIT", 0)
_DARWIN_MSG_NBIO = 0x20000  # XNU bsd/sys/socket_private.h
_POLL = getattr(select, "poll", None)


def connect_retry(host, port, wait_s):
    """A blocking TCP connection to host:port, retried until `wait_s` while the peer is not listening yet: either side
    of a pair may start first."""
    deadline = time.monotonic() + float(wait_s)
    while True:
        try:
            conn = socket.create_connection((host, int(port)), timeout=5.0)
            conn.settimeout(None)
            return conn
        except OSError as e:
            if time.monotonic() >= deadline or e.errno not in (
                    errno.ECONNREFUSED, errno.ETIMEDOUT, errno.EHOSTUNREACH, None):
                raise
            time.sleep(0.25)


def _default_iters(nbytes):
    if nbytes <= 64 * 1024:
        return (10, 100)
    if nbytes <= 1024 * 1024:
        return (4, 32)
    return (2, 12)


def _pct(samples_s, p):
    if not samples_s:
        return 0.0
    s = sorted(samples_s)
    idx = int(round(p * (len(s) - 1)))
    return s[max(0, min(idx, len(s) - 1))]


def _recv_exact(sock, buf):
    view = memoryview(buf)
    got = 0
    total = len(view)
    while got < total:
        n = sock.recv_into(view[got:])
        if n == 0:
            raise ConnectionError("peer closed TCP socket")
        got += n


def _exchange_ready(sock, src, dst):
    """Progress both directions on the calling thread without changing fd mode."""
    tx = memoryview(src).cast("B")
    rx = memoryview(dst).cast("B")
    # XNU's sosendcheck uses MSG_NBIO, not MSG_DONTWAIT. Without it both
    # peers can block in send before either gets to read a full socket buffer.
    send_flags = _MSG_DONTWAIT | (_DARWIN_MSG_NBIO if sys.platform == "darwin" else 0)
    waiter = None
    while tx and rx:
        sent = received = 0
        try:
            sent = sock.send(tx, send_flags)
            if not sent:
                raise ConnectionError("peer closed TCP socket during send")
            tx = tx[sent:]
        except BlockingIOError:
            pass
        try:
            received = sock.recv_into(rx, len(rx), _MSG_DONTWAIT)
            if not received:
                raise ConnectionError("peer closed TCP socket")
            rx = rx[received:]
        except BlockingIOError:
            pass
        if not (sent or received):
            # Neither side can advance. Sleep until the kernel reports
            # readiness (or hangup) rather than spinning or spawning a writer.
            if waiter is None:
                waiter = _POLL()
                waiter.register(sock, select.POLLIN | select.POLLOUT)
            waiter.poll()
    # Once a direction has finished, blocking on the other cannot cause
    # both peers to wait for send-buffer space at the same time.
    if tx:
        sock.sendall(tx)
    if rx:
        _recv_exact(sock, rx)


def watch_peer(sock, idle_s=15, interval_s=5, count=6):
    """TCP keepalive on a hop's socket, so a peer whose machine is gone
    (power, cable, kernel) ends a wait instead of holding it for ever. The
    hop's socket has no timeout, because a rank may rightly wait a long time
    for its neighbour's compute; without keepalive a ``recv`` from a machine
    that vanished never returned. With it the kernel probes after ``idle_s``
    quiet seconds, every ``interval_s``, and gives the connection up after
    ``count`` unanswered probes: the blocked ``recv`` raises. A peer that is
    alive and merely busy answers the probes from its kernel, so a long
    compute costs nothing.

    Not covered: a peer whose machine answers while its process has stopped,
    and a send already in flight when the peer went, which ends when the
    kernel's own retransmissions give up (about a quarter of an hour on Linux
    defaults). Returns whether keepalive is on; an option this system does
    not have is skipped."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        return False
    idle = getattr(socket, "TCP_KEEPIDLE", None)
    if idle is None:  # macOS calls it TCP_KEEPALIVE, which Python exports there only from 3.10
        idle = getattr(socket, "TCP_KEEPALIVE", 0x10 if sys.platform == "darwin" else None)
    for opt, value in ((idle, idle_s), (getattr(socket, "TCP_KEEPINTVL", None), interval_s),
                       (getattr(socket, "TCP_KEEPCNT", None), count)):
        if opt is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, opt, int(value))
            except OSError:
                pass
    return True


def _send_all(sock, data):
    sock.sendall(data)


def _send_json_line(sock, obj):
    _send_all(sock, (json.dumps(obj) + "\n").encode("utf-8"))


def _recv_json_line(sock):
    chunks = []
    while True:
        b = sock.recv(1)
        if not b:
            raise ConnectionError("EOF reading control line")
        if b == b"\n":
            break
        chunks.append(b)
    return json.loads(b"".join(chunks).decode("utf-8"))


_C_ADD_SYMS = {
    roce_transport.DTYPE_F32: ("roce_shim_add_f32_buf", 4),
    roce_transport.DTYPE_BF16: ("roce_shim_add_bf16_buf", 2),
    roce_transport.DTYPE_F16: ("roce_shim_add_f16_buf", 2),
}


# Below this size the scalar loop is cheaper than setting up NumPy views.
_NUMPY_MIN_BYTES = 512


@functools.lru_cache(maxsize=1)
def _numpy():
    # TCP also ships on minimal hosts with neither the shim nor NumPy.
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _add_bf16_inplace(dst_buf, src_ba):
    np = _numpy() if len(dst_buf) >= _NUMPY_MIN_BYTES else None
    if np is not None:
        dst = np.frombuffer(dst_buf, dtype=np.uint16)
        src = np.frombuffer(src_ba, dtype=np.uint16)
        bits = np.left_shift(dst, 16, dtype=np.uint32)
        right = np.left_shift(src, 16, dtype=np.uint32).view(np.float32)
        total = bits.view(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            np.add(total, right, out=total)
        # NumPy SIMD and scalar Python can pick different NaN payloads.
        if not np.isnan(total).any():
            rounding = bits >> 16
            rounding &= 1
            rounding += 0x7FFF
            bits += rounding
            bits >>= 16
            dst[:] = bits
            return
    dst_buf[:] = roce_transport._add_bf16_bytes_py(dst_buf, src_ba)


def _add_typed_inplace(dst_buf, src_ba, dtype_code, shim_or_lib=None):
    """Add dst_buf += src_ba in-place using the exact same C fp32-accumulate
    RNE kernel as RoCE when libroce_shim is available so TCP vs RoCE allreduce
    A/B isolates transport only and produces bit-identical results."""
    sym, elem = _C_ADD_SYMS[dtype_code]
    nbytes = len(dst_buf)
    count = nbytes // elem
    lib = getattr(shim_or_lib, "lib", shim_or_lib)
    if lib is not None and hasattr(lib, sym):
        fn = getattr(lib, sym)
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        d_arr = (ctypes.c_ubyte * nbytes).from_buffer(dst_buf)
        s_arr = (ctypes.c_ubyte * len(src_ba)).from_buffer(src_ba)
        fn(ctypes.addressof(d_arr), ctypes.addressof(s_arr), count)
        return
    if dtype_code == roce_transport.DTYPE_F32:
        np = _numpy() if nbytes >= _NUMPY_MIN_BYTES else None
        if np is not None:
            dst = np.frombuffer(dst_buf, dtype=np.float32)
            src = np.frombuffer(src_ba, dtype=np.float32)
            # Match Python float addition's non-signalling IEEE behavior.
            with np.errstate(all="ignore"):
                np.add(dst, src, out=dst)
            return
        a = array.array("f")
        b = array.array("f")
        a.frombytes(dst_buf)
        b.frombytes(src_ba)
        for i in range(count):
            a[i] += b[i]
        dst_buf[:] = a.tobytes()
    elif dtype_code == roce_transport.DTYPE_BF16:
        _add_bf16_inplace(dst_buf, src_ba)
    elif dtype_code == roce_transport.DTYPE_F16:
        dst_buf[:] = roce_transport._add_f16_bytes_py(
            bytes(dst_buf), bytes(src_ba))
    else:
        raise ValueError("unsupported dtype_code %r" % (dtype_code,))


def _add_f32_inplace(dst_ba, src_ba, shim=None):
    """Add float32 arrays dst_ba += src_ba using the same C kernel as RoCE when
    available so TCP vs RoCE ring-allreduce A/B isolates transport only."""
    _add_typed_inplace(dst_ba, src_ba, roce_transport.DTYPE_F32, shim)


class TcpTensorChannel:
    """Persistent TCP_NODELAY baseline with the exact same tensor/allreduce
    semantics as RoceTensorChannel for matched A/B benchmarking."""

    def __init__(self, sock, shim_for_reduce=None, ack=True):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        watch_peer(self.sock)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        except OSError:
            pass
        self._shim = shim_for_reduce
        self._lib = (getattr(shim_for_reduce, "lib", shim_for_reduce)
                     if shim_for_reduce is not None
                     else roce_transport.load_shim_lib())
        # ack=False ("pipelined") drops the 8-byte app-level ACK handshake:
        # one full RTT less per send/recv pair and per chunk, and send()
        # returns once the payload is in the kernel so the caller's compute
        # overlaps the wire flight. Both peers must agree (negotiated in the
        # connect handshake) - a mixed ack/no-ack pair corrupts the stream.
        self.ack = bool(ack)
        self._ack = bytearray(8)

    def send_tensor(self, data, wait_ack=True):
        _send_all(self.sock, data)
        if wait_ack and self.ack:
            _recv_exact(self.sock, self._ack)
        return len(data)

    def recv_tensor_into(self, dst, send_ack=True):
        _recv_exact(self.sock, dst)
        if send_ack and self.ack:
            _send_all(self.sock, b"\x01" * 8)
        return len(dst)

    def exchange_tensor_into(self, src, dst):
        """Full-duplex concurrent send + recv over one TCP socket."""
        if len(src) <= 65536:
            _send_all(self.sock, src)
            _recv_exact(self.sock, dst)
            return
        if _MSG_DONTWAIT and _POLL is not None and self.sock.gettimeout() is None:
            _exchange_ready(self.sock, src, dst)
            return
        # Keep timeout semantics and the portable path on other platforms.
        err = []

        def _tx():
            try:
                _send_all(self.sock, src)
            except BaseException as e:
                err.append(e)

        t = threading.Thread(target=_tx, daemon=True)
        t.start()
        _recv_exact(self.sock, dst)
        t.join()
        if err:
            raise err[0]

    def _allreduce_typed(self, buf, rank, dtype_code, elem_bytes, name,
                         direct_threshold=roce_transport.ALLREDUCE_DIRECT_THRESHOLD):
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

        # Match RoCE's 1-RTT direct exchange fast-path for small TP tensors
        if total_bytes <= direct_threshold:
            rx = bytearray(total_bytes)
            self.exchange_tensor_into(mv, rx)
            _add_typed_inplace(mv, rx, dtype_code, self._lib)
            return

        half = total_bytes // 2
        send_slice = (half, total_bytes) if rank == 0 else (0, half)
        keep_slice = (0, half) if rank == 0 else (half, total_bytes)

        rx1 = bytearray(half)
        self.exchange_tensor_into(mv[send_slice[0]:send_slice[1]], rx1)

        keep_ba = bytearray(mv[keep_slice[0]:keep_slice[1]])
        _add_typed_inplace(keep_ba, rx1, dtype_code, self._lib)

        rx2 = bytearray(half)
        self.exchange_tensor_into(keep_ba, rx2)

        mv[keep_slice[0]:keep_slice[1]] = keep_ba
        mv[send_slice[0]:send_slice[1]] = rx2

    def ring_allreduce_f32(self, buf, rank,
                           direct_threshold=roce_transport.ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank float32 allreduce over persistent TCP."""
        self._allreduce_typed(buf, rank, roce_transport.DTYPE_F32, 4,
                              "ring_allreduce_f32",
                              direct_threshold=direct_threshold)

    def ring_allreduce_bf16(self, buf, rank,
                            direct_threshold=roce_transport.ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank bfloat16 allreduce (fp32-accumulate RNE) over TCP."""
        self._allreduce_typed(buf, rank, roce_transport.DTYPE_BF16, 2,
                              "ring_allreduce_bf16",
                              direct_threshold=direct_threshold)

    def ring_allreduce_f16(self, buf, rank,
                           direct_threshold=roce_transport.ALLREDUCE_DIRECT_THRESHOLD):
        """Exact 2-rank float16 allreduce (fp32-accumulate RNE) over TCP."""
        self._allreduce_typed(buf, rank, roce_transport.DTYPE_F16, 2,
                              "ring_allreduce_f16",
                              direct_threshold=direct_threshold)


def _make_f32_pattern(nbytes, val):
    arr = array.array("f", [float(val)]) * (nbytes // 4)
    return bytearray(arr.tobytes())


def _verify_f32_sum(buf, expected):
    count = len(buf) // 4
    head = struct.unpack_from("<f", buf, 0)[0]
    mid = struct.unpack_from("<f", buf, (count // 2) * 4)[0]
    tail = struct.unpack_from("<f", buf, (count - 1) * 4)[0]
    return (abs(head - expected) < 1e-4 and
            abs(mid - expected) < 1e-4 and
            abs(tail - expected) < 1e-4)


def _measure_transport(name, role, ctrl_sock, ch, sizes, is_roce):
    """Run matched uni_c2s, uni_s2c, bidir_exchange, and ring_allreduce_f32
    on `ch` (either RoceTensorChannel or TcpTensorChannel). Returns a dict of
    results on client (and server-side uni_s2c stats)."""
    rank = 0 if role == "client" else 1
    results = {}

    def barrier(tag):
        _send_json_line(ctrl_sock, {"b": tag})
        got = _recv_json_line(ctrl_sock)
        if got.get("b") != tag:
            raise RuntimeError("barrier mismatch %s vs %s" % (tag, got))

    for sz in sizes:
        warm, iters = _default_iters(sz)
        tx = bytearray(sz)
        rx = bytearray(sz)
        # Stamp deterministic canary at head/mid/tail
        _U64.pack_into(tx, 0, 0xC11E000000000001 if rank == 0 else 0x5E20000000000001)
        _U64.pack_into(tx, sz - 8, sz)
        key = str(sz)
        row = {"bytes": sz, "iters": iters}

        # 1. Unidirectional client -> server (e.g. Spark -> Studio)
        barrier("uni_c2s_%d" % sz)
        samples = []
        for i in range(warm + iters):
            t0 = time.perf_counter()
            if role == "client":
                ch.send_tensor(tx, wait_ack=True)
            else:
                if is_roce:
                    v = ch.recv_tensor(sz, send_ack=True, copy=False)
                    if i == warm + iters - 1:
                        rx[:] = v
                else:
                    ch.recv_tensor_into(rx, send_ack=True)
            dt = time.perf_counter() - t0
            if i >= warm:
                samples.append(dt)
        if role == "server":
            ok = (_U64.unpack_from(rx, 0)[0] == 0xC11E000000000001 and
                  _U64.unpack_from(rx, sz - 8)[0] == sz)
            _send_json_line(ctrl_sock, {"ok": ok})
        else:
            ok = _recv_json_line(ctrl_sock)["ok"]
            p50 = _pct(samples, 0.50)
            row["uni_c2s"] = {
                "p50_us": round(p50 * 1e6, 2),
                "p99_us": round(_pct(samples, 0.99) * 1e6, 2),
                "gbps": round((sz * 8.0 * iters) / (sum(samples) * 1e9), 2),
                "ok": ok,
            }

        # 2. Unidirectional server -> client (e.g. Studio -> Spark)
        barrier("uni_s2c_%d" % sz)
        samples = []
        for i in range(warm + iters):
            t0 = time.perf_counter()
            if role == "server":
                ch.send_tensor(tx, wait_ack=True)
            else:
                if is_roce:
                    v = ch.recv_tensor(sz, send_ack=True, copy=False)
                    if i == warm + iters - 1:
                        rx[:] = v
                else:
                    ch.recv_tensor_into(rx, send_ack=True)
            dt = time.perf_counter() - t0
            if i >= warm:
                samples.append(dt)
        if role == "client":
            ok = (_U64.unpack_from(rx, 0)[0] == 0x5E20000000000001 and
                  _U64.unpack_from(rx, sz - 8)[0] == sz)
            p50 = _pct(samples, 0.50)
            row["uni_s2c"] = {
                "p50_us": round(p50 * 1e6, 2),
                "p99_us": round(_pct(samples, 0.99) * 1e6, 2),
                "gbps": round((sz * 8.0 * iters) / (sum(samples) * 1e9), 2),
                "ok": ok,
            }

        # 3. Simultaneous bidirectional tensor exchange
        barrier("bidir_%d" % sz)
        samples = []
        for i in range(warm + iters):
            t0 = time.perf_counter()
            if is_roce:
                v = ch.exchange_tensor(tx, copy=False)
                if i == warm + iters - 1:
                    rx[:] = v
            else:
                ch.exchange_tensor_into(tx, rx)
            dt = time.perf_counter() - t0
            if i >= warm:
                samples.append(dt)
        exp_head = 0x5E20000000000001 if rank == 0 else 0xC11E000000000001
        local_ok = (_U64.unpack_from(rx, 0)[0] == exp_head and
                    _U64.unpack_from(rx, sz - 8)[0] == sz)
        if role == "server":
            _send_json_line(ctrl_sock, {"ok": local_ok})
        else:
            peer_ok = _recv_json_line(ctrl_sock)["ok"]
            p50 = _pct(samples, 0.50)
            # Aggregate bidirectional throughput = 2 * sz bytes per iteration
            row["bidir"] = {
                "p50_us": round(p50 * 1e6, 2),
                "p99_us": round(_pct(samples, 0.99) * 1e6, 2),
                "agg_gbps": round((2.0 * sz * 8.0 * iters) / (sum(samples) * 1e9), 2),
                "ok": bool(local_ok and peer_ok),
            }

        # 4. 2-node Ring-AllReduce (float32 sum: rank 0 = 1.5, rank 1 = 2.25 -> 3.75)
        barrier("allreduce_%d" % sz)
        base = _make_f32_pattern(sz, 1.5 if rank == 0 else 2.25)
        work = bytearray(sz)
        samples = []
        for i in range(warm + iters):
            work[:] = base
            t0 = time.perf_counter()
            ch.ring_allreduce_f32(work, rank=rank)
            dt = time.perf_counter() - t0
            if i >= warm:
                samples.append(dt)
        ar_ok = _verify_f32_sum(work, 3.75)
        if role == "server":
            _send_json_line(ctrl_sock, {"ok": ar_ok})
        else:
            peer_ok = _recv_json_line(ctrl_sock)["ok"]
            p50 = _pct(samples, 0.50)
            # Standard NCCL busbw for 2-rank ring allreduce = 2*(N-1)/N * sz = sz
            # (two half-chunk full-duplex exchanges = 1x sz sent + 1x sz recv)
            row["ring_allreduce_f32"] = {
                "p50_us": round(p50 * 1e6, 2),
                "p99_us": round(_pct(samples, 0.99) * 1e6, 2),
                "alg_gbps": round((sz * 8.0 * iters) / (sum(samples) * 1e9), 2),
                "ok": bool(ar_ok and peer_ok),
            }

        results[key] = row
    return results


def run_ab(role, host="127.0.0.1", port=19485, local_ip=None, gid_index=None,
           path_mtu=1024, sizes=DEFAULT_SIZES, tcp_host=None,
           shim_loader=None):
    """Run matched RoCEv2 vs TCP A/B benchmark between server and client."""
    max_bytes = max(sizes)
    shim = (shim_loader or roce_transport.load_shim)()
    if shim is None:
        raise roce_transport.RoceUnavailable("no RoCE shim available")
    roce_ch = roce_transport.RoceTensorChannel(
        shim, max_bytes=max_bytes, path_mtu=path_mtu,
        gid_index=gid_index, local_ip=local_ip)

    srv_ctrl = srv_data = ctrl = data = None
    try:
        if role == "server":
            srv_ctrl = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_ctrl.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_ctrl.bind((host, port))
            srv_ctrl.listen(1)

            srv_data = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_data.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_data.bind((host, port + 1))
            srv_data.listen(1)

            ctrl, _ = srv_ctrl.accept()
            data, _ = srv_data.accept()
            ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            peer_info = _recv_json_line(ctrl)
            _send_json_line(ctrl, roce_ch.info)
            roce_ch.connect(peer_info)
        else:
            ctrl = connect_retry(host, port, 15.0)
            ctrl.settimeout(15.0)
            ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            data = connect_retry(tcp_host or host, port + 1, 15.0)
            data.settimeout(15.0)
            _send_json_line(ctrl, roce_ch.info)
            peer_info = _recv_json_line(ctrl)
            roce_ch.connect(peer_info)

        tcp_ch = TcpTensorChannel(data, shim_for_reduce=shim)
        roce_res = _measure_transport("roce", role, ctrl, roce_ch, sizes, True)
        tcp_res = _measure_transport("tcp", role, ctrl, tcp_ch, sizes, False)
        used = roce_transport.shared_mtu_enum(path_mtu, peer_info.get("path_mtu"))
        return {"roce": roce_res, "tcp": tcp_res, "sizes": list(sizes),
                "path_mtu": path_mtu,  # what this end asked for
                "path_mtu_used": next(size for size, code in roce_transport.MTU_ENUM.items() if code == used),
                "tcp_path": _tcp_path(data)}
    finally:
        for s in (ctrl, data, srv_ctrl, srv_data):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        roce_ch.close()


def _tcp_path(sock):
    """Where a TCP data socket ran: both addresses and the segment size the
    kernel settled on, so a receipt shows which route and framing it measured.
    A field the system does not report is None."""
    path = {"local": None, "peer": None, "mss": None}
    try:
        path["local"] = sock.getsockname()[0]
        path["peer"] = sock.getpeername()[0]
    except OSError:
        pass
    try:
        path["mss"] = int(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG))
    except (OSError, AttributeError):
        pass
    return path


def run_tcp(role, host="127.0.0.1", port=19485, sizes=DEFAULT_SIZES,
            tcp_host=None, hello_timeout_s=15.0):
    """The TCP arm of the A/B alone: the same four measurements over a
    persistent TCP_NODELAY socket, with no RDMA device on either end.

    For a cable that carries TCP or RoCE but not both at once (see the module
    docstring). Both ends must run this mode. The control socket goes to
    `host`, the data socket to `tcp_host` (default `host`), as in run_ab.

    The reduce step uses the C kernel of libroce_shim when the library is
    present and plain Python otherwise; "reduce_kernel" records which, and
    either end refuses a pair that differs, since the allreduce rows would not
    be comparable.

    The server waits for a client as long as it takes. Once one has connected,
    its data connection and its hello must arrive within `hello_timeout_s`, so
    a peer that stops halfway ends the server instead of holding it. After the
    hello the server's sockets block without a timeout and the client's carry
    15 s, exactly as in run_ab: a socket with a timeout is polled before each
    read, and the two modes' TCP figures must come from the same kind of
    socket."""
    lib = roce_transport.load_shim_lib()
    kernel = "c" if lib is not None and hasattr(lib, _C_ADD_SYMS[roce_transport.DTYPE_F32][0]) else "python"
    hello = {"mode": "tcp", "reduce_kernel": kernel}
    srv_ctrl = srv_data = ctrl = data = None
    try:
        if role == "server":
            srv_ctrl = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_ctrl.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_ctrl.bind((host, port))
            srv_ctrl.listen(1)

            srv_data = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_data.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_data.bind((host, port + 1))
            srv_data.listen(1)

            ctrl, _ = srv_ctrl.accept()
            srv_data.settimeout(hello_timeout_s)
            try:
                data, _ = srv_data.accept()
                ctrl.settimeout(hello_timeout_s)
                ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                peer = _recv_json_line(ctrl)
            except socket.timeout:
                raise RuntimeError(
                    "peer connected and then sent no %s within %.0f s"
                    % ("hello" if data is not None else "data connection", hello_timeout_s))
            _send_json_line(ctrl, hello)
            ctrl.settimeout(None)
            data.settimeout(None)
        else:
            ctrl = connect_retry(host, port, 15.0)
            ctrl.settimeout(15.0)
            ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            data = connect_retry(tcp_host or host, port + 1, 15.0)
            data.settimeout(15.0)
            _send_json_line(ctrl, hello)
            peer = _recv_json_line(ctrl)
        if not isinstance(peer, dict) or peer.get("mode") != "tcp":
            raise RuntimeError(
                "peer is not in --mode tcp (it sent %r): run the same mode on both ends"
                % (sorted(peer) if isinstance(peer, dict) else peer,))
        if peer.get("reduce_kernel") != kernel:
            raise RuntimeError(
                "reduce kernels differ (here %s, peer %s): build libroce_shim on both ends or neither"
                % (kernel, peer.get("reduce_kernel")))

        tcp_ch = TcpTensorChannel(data, shim_for_reduce=lib)
        path = _tcp_path(data)
        tcp_res = _measure_transport("tcp", role, ctrl, tcp_ch, sizes, False)
        return {"tcp": tcp_res, "sizes": list(sizes), "tcp_path": path,
                "reduce_kernel": kernel}
    finally:
        for s in (ctrl, data, srv_ctrl, srv_data):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass


def _pattern_bytes(n, seed=20261219):
    """Deterministic payload both peers regenerate independently: the server
    announces its sha256 and the client refuses to send on a mismatch."""
    import random
    return random.Random(seed).randbytes(n)


def run_file_ring(role, host="0.0.0.0", port=19485, wires=2,
                  file_bytes=64 << 20, modes=("swait", "ring", "mwire"),
                  reps=3, device_indices=None, local_ip=None,
                  gid_index=None, path_mtu=1024, deadline_s=120.0):
    """Matched file-transfer A/B/C over RoceLink: swait = pre-ring
    stop-and-wait 1 MiB chunks, ring = the 2 MiB credit-paced window on one
    wire, mwire = WireGroup across `wires` ring links. One thread drives
    every wire (zero spawn). Server receives, client sends and reports."""
    import hashlib
    import os
    import tempfile

    from . import roce_ring

    dev_idx = device_indices or [0]
    digest = hashlib.sha256(_pattern_bytes(file_bytes)).hexdigest()

    def open_shims(n):
        shims = []
        for i in range(n):
            shim = roce_transport.load_shim(
                device_index=dev_idx[i % len(dev_idx)])
            if shim is None:
                raise roce_transport.RoceUnavailable("no RoCE shim available")
            shims.append(shim)
        return shims

    srv_ctrl = ctrl = None
    results = {}
    tmp = None
    try:
        if role == "server":
            srv_ctrl = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_ctrl.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_ctrl.bind((host, port))
            srv_ctrl.listen(1)
            ctrl, _ = srv_ctrl.accept()
        else:
            ctrl = connect_retry(host, port, 15.0)
            ctrl.settimeout(15.0)
            ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for mode in modes:
            w = wires if mode == "mwire" else 1
            shims = open_shims(w)
            links = []
            try:
                if role == "server":
                    for shim in shims:
                        links.append(roce_transport.RoceLink(
                            shim, "receiver",
                            ring=(mode != "swait"),
                            path_mtu=path_mtu, local_ip=local_ip,
                            gid_index=gid_index))
                    _send_json_line(ctrl, {"infos": [l.info for l in links]})
                    # the receiver's QP must reach RTR before the sender's
                    # first WRITE: the client answers with its own infos and
                    # the server connects back before announcing the payload
                    peer_infos = _recv_json_line(ctrl)
                    for link, info in zip(links, peer_infos["infos"]):
                        link.connect(info)
                    _send_json_line(ctrl, {"size": file_bytes,
                                           "sha256": digest})
                    tmp = tempfile.mkdtemp(prefix="roce-ring-")
                    src = os.path.join(tmp, "payload.bin")
                    with open(src, "wb") as f:
                        f.write(_pattern_bytes(file_bytes))
                    samples = []
                    ok = True
                    for rep in range(1 + reps):
                        dst = os.path.join(tmp, "out-%d.bin" % rep)
                        t0 = time.perf_counter()
                        if mode == "mwire":
                            n = roce_ring.WireGroup(links).recv_file(
                                dst, deadline_s)
                        else:
                            n = links[0].recv_file(dst, deadline_s)
                        dt = time.perf_counter() - t0
                        got = hashlib.sha256()
                        with open(dst, "rb") as f:
                            for blk in iter(lambda: f.read(1 << 20), b""):
                                got.update(blk)
                        ok &= (n == file_bytes
                               and got.hexdigest() == digest)
                        os.unlink(dst)
                        if rep:
                            samples.append(dt)
                    _send_json_line(ctrl, {"sha_ok": ok})
                    results[mode] = {"recv_p50_s": round(_pct(samples, 0.5), 4),
                                     "ok": ok}
                else:
                    infos = _recv_json_line(ctrl)["infos"]
                    for i, shim in enumerate(shims):
                        info = infos[i]
                        links.append(roce_transport.RoceLink(
                            shim, "sender",
                            ring=(mode != "swait"),
                            path_mtu=info.get("path_mtu"),
                            local_ip=local_ip, gid_index=gid_index))
                    for link, info in zip(links, infos):
                        link.connect(info)
                    _send_json_line(ctrl, {"ready": True,
                                           "infos": [l.info for l in links]})
                    ann = _recv_json_line(ctrl)  # {"size", "sha256"}
                    tmp = tempfile.mkdtemp(prefix="roce-ring-")
                    src = os.path.join(tmp, "payload.bin")
                    with open(src, "wb") as f:
                        f.write(_pattern_bytes(file_bytes))
                    local_digest = hashlib.sha256()
                    with open(src, "rb") as f:
                        for blk in iter(lambda: f.read(1 << 20), b""):
                            local_digest.update(blk)
                    # the announced payload must be exactly the bytes this
                    # client rebuilt: a different pattern, size or hash means
                    # the peers would time different files - refuse to send
                    if (int(ann.get("size") or 0) != file_bytes
                            or ann.get("sha256") != local_digest.hexdigest()):
                        raise roce_transport.RoceUnavailable(
                            "server announced size %s sha %s but this client "
                            "rebuilt size %d sha %s; refusing to send"
                            % (ann.get("size"), ann.get("sha256"),
                               file_bytes, local_digest.hexdigest()))
                    samples = []
                    sent = 0
                    for rep in range(1 + reps):
                        t0 = time.perf_counter()
                        if mode == "mwire":
                            sent = roce_ring.WireGroup(links).send_file(
                                src, deadline_s)
                        else:
                            sent = links[0].send_file(src, links[0].info,
                                                      deadline_s)
                        dt = time.perf_counter() - t0
                        if rep:
                            samples.append(dt)
                    res = _recv_json_line(ctrl)
                    p50 = _pct(samples, 0.5)
                    gibps = (file_bytes / (1 << 30)) / p50 if p50 else 0.0
                    results[mode] = {"send_p50_s": round(p50, 4),
                                     "gib_s": round(gibps, 3),
                                     "bytes": sent,
                                     "sha_ok": res["sha_ok"]}
            finally:
                for shim in shims:
                    shim.close()
                links.clear()
    finally:
        for s in (ctrl, srv_ctrl):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
    return results


def format_ab_table(report):
    lines = [
        "| Size | Metric | RoCEv2 p50 (us) | TCP p50 (us) | Speedup (lat) | RoCEv2 Gbps | TCP Gbps | Speedup (bw) | OK |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sz in report["sizes"]:
        k = str(sz)
        label = ("%d KiB" % (sz // 1024)) if sz < (1 << 20) else ("%d MiB" % (sz >> 20))
        r_row = report["roce"][k]
        t_row = report["tcp"][k]
        for metric, bw_key in (
            ("uni_c2s", "gbps"),
            ("uni_s2c", "gbps"),
            ("bidir", "agg_gbps"),
            ("ring_allreduce_f32", "alg_gbps"),
        ):
            r = r_row[metric]
            t = t_row[metric]
            lat_x = (t["p50_us"] / r["p50_us"]) if r["p50_us"] > 0 else 0.0
            bw_x = (r[bw_key] / t[bw_key]) if t[bw_key] > 0 else 0.0
            ok = "PASS" if (r["ok"] and t["ok"]) else "FAIL"
            lines.append(
                "| %s | %s | %.1f | %.1f | **%.2fx** | %.2f | %.2f | **%.2fx** | %s |"
                % (label, metric, r["p50_us"], t["p50_us"], lat_x,
                   r[bw_key], t[bw_key], bw_x, ok)
            )
    path = report.get("tcp_path") or {}
    lines += ["", "RoCEv2 path MTU %s (asked for %s). TCP: %s -> %s, MSS %s"
              % (report.get("path_mtu_used"), report.get("path_mtu"), path.get("local"), path.get("peer"), path.get("mss"))]
    return "\n".join(lines)


def format_tcp_table(report):
    """The TCP-only report as a table, one row per size and measurement."""
    path = report.get("tcp_path") or {}
    lines = [
        "TCP only: %s -> %s, MSS %s, reduce kernel %s"
        % (path.get("local"), path.get("peer"), path.get("mss"),
           report.get("reduce_kernel")),
        "",
        "| Size | Metric | TCP p50 (us) | TCP p99 (us) | TCP Gbps | OK |",
        "|---|---|---:|---:|---:|---|",
    ]
    for sz in report["sizes"]:
        label = ("%d KiB" % (sz // 1024)) if sz < (1 << 20) else ("%d MiB" % (sz >> 20))
        row = report["tcp"][str(sz)]
        for metric, bw_key in (
            ("uni_c2s", "gbps"),
            ("uni_s2c", "gbps"),
            ("bidir", "agg_gbps"),
            ("ring_allreduce_f32", "alg_gbps"),
        ):
            t = row[metric]
            lines.append("| %s | %s | %.1f | %.1f | %.2f | %s |"
                         % (label, metric, t["p50_us"], t["p99_us"], t[bw_key],
                            "PASS" if t["ok"] else "FAIL"))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Matched RoCEv2 vs TCP tensor A/B bench")
    p.add_argument("--role", choices=("server", "client"), required=True)
    p.add_argument("--mode", choices=("ab", "tcp", "file-ring"), default="ab",
                   help="ab: tensor vs TCP; tcp: the TCP arm alone, no RDMA device needed; "
                        "file-ring: RoceLink swait/ring/mwire A/B/C")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--tcp-host", default=None,
                   help="Optional separate IP for TCP data socket (defaults to --host)")
    p.add_argument("--port", type=int, default=19485)
    p.add_argument("--local-ip", default=None)
    p.add_argument("--gid-index", type=int, default=None)
    p.add_argument("--path-mtu", type=int, default=1024)
    p.add_argument("--sizes", default="16384,65536,1048576,16777216")
    p.add_argument("--wires", type=int, default=2,
                   help="file-ring mwire wire count")
    p.add_argument("--wire-devices", default="0",
                   help="comma list of RDMA device indices the wires cycle over")
    p.add_argument("--file-bytes", type=lambda x: int(x, 0), default=64 << 20)
    p.add_argument("--file-modes", default="swait,ring,mwire")
    p.add_argument("--file-reps", type=int, default=3)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if args.mode == "file-ring":
        rep = run_file_ring(
            args.role, host=args.host, port=args.port, wires=args.wires,
            file_bytes=args.file_bytes,
            modes=tuple(m for m in args.file_modes.split(",") if m),
            reps=args.file_reps,
            device_indices=[int(x) for x in args.wire_devices.split(",")
                            if x.strip()],
            local_ip=args.local_ip, gid_index=args.gid_index,
            path_mtu=args.path_mtu)
    elif args.mode == "tcp":
        sizes = tuple(int(x) for x in args.sizes.split(",") if x.strip())
        rep = run_tcp(args.role, host=args.host, port=args.port, sizes=sizes,
                      tcp_host=args.tcp_host)
    else:
        sizes = tuple(int(x) for x in args.sizes.split(",") if x.strip())
        rep = run_ab(args.role, host=args.host, port=args.port,
                     local_ip=args.local_ip, gid_index=args.gid_index,
                     path_mtu=args.path_mtu, sizes=sizes,
                     tcp_host=args.tcp_host)
    if args.role == "client":
        if args.json:
            print(json.dumps(rep, indent=2))
        elif args.mode == "ab":
            print(format_ab_table(rep))
        elif args.mode == "tcp":
            print(format_tcp_table(rep))
        else:
            print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
