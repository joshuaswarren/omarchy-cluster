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

import ctypes
import http.client
import json
import os
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib

COMMIT_STEP = 1  # the tail flag carries (seq + COMMIT_STEP); 0 means idle
FRAME_HEAD = struct.Struct("<QIII")  # payload len, crc32, chunk seq, total
MTU_ENUM = {256: 1, 512: 2, 1024: 3, 2048: 4, 4096: 5}
_PORT = 1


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


def unframe_chunk(buf):
    """Inverse of frame_chunk; ValueError on truncation or crc mismatch."""
    if len(buf) < FRAME_HEAD.size:
        raise ValueError("frame truncated: %d bytes" % len(buf))
    n, crc, seq, total = FRAME_HEAD.unpack_from(buf, 0)
    payload = bytes(buf[FRAME_HEAD.size:FRAME_HEAD.size + n])
    if len(payload) != n:
        raise ValueError("frame truncated: %d of %d payload bytes"
                         % (len(payload), n))
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError("chunk %d crc mismatch" % seq)
    return payload, seq, total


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


class Shim:
    """ctypes wrapper over the flat C shim ABI (roce_shim.c). open() returns
    a per-handle context (two Shims never share device state); every method
    raises RoceUnavailable on a non-zero return so callers fall back."""

    def __init__(self, lib):
        self.lib = lib
        self.h = -1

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
        if self.h >= 0:
            fn = getattr(self.lib, "roce_shim_close")
            fn.restype = ctypes.c_int32
            fn.argtypes = [ctypes.c_int32]
            fn(self.h)
            self.h = -1


def load_shim():
    """A Shim with its device opened, or None. OMARCHY_ROCE_SHIM names an
    explicit path; otherwise the package default libroce_shim.so is used
    (build it with tools/build-roce-shim.sh)."""
    path = os.environ.get("OMARCHY_ROCE_SHIM") \
        or os.path.join(os.path.dirname(__file__), "libroce_shim.so")
    if not os.path.exists(path):
        return None
    try:
        shim = Shim(ctypes.CDLL(path))
        shim.open()
        return shim
    except (OSError, RoceUnavailable):
        return None


GID_SCAN_MAX = 128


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
        raw = bytes.fromhex(gid)
        if raw[10:12] != b"\xff\xff":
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

    def connect(self, peer_gid_hex, peer_qp, peer_psn, mtu_enum,
                peer_rkey, peer_vaddr, self_psn=0, sgid_index=0):
        self.calls.append(("connect", peer_qp, mtu_enum))
        self.peer_gid = peer_gid_hex
        self.peer_qp = peer_qp
        self.sgid_index = sgid_index
        self.qp_state = "RTS"

    def close(self):
        self.closed = True


class RoceLink:
    """One direction of a RoCE hop over a shim (or FakeShim). arm() registers
    the buffer and gathers this side's connection info; connect(peer) moves
    the QP through INIT/RTR/RTS against the peer's info; send_file streams
    the file in buffer-sized framed chunks with a per-chunk commit flag in
    the registered buffer's tail; recv_file polls the flag per chunk,
    verifies each crc and streams the payload to disk."""

    def __init__(self, shim, role, buf_len=1 << 20, path_mtu=None,
                 gid_index=None, local_ip=None):
        self.shim = shim
        self.role = role
        self.connected = False
        shim.register(buf_len)
        self.buf_len = shim.buf_len()
        self.flag_off = self.buf_len - 4   # peer's tail: sender writes it
        self.ack_off = self.buf_len - 8    # our tail: receiver writes it
        self.chunk = chunk_len(self.buf_len)
        self.gid_index = resolve_gid_index(shim, local_ip, gid_index)
        self.info = {"qp_num": shim.qp_num(), "psn": shim.psn(),
                     "gid": shim.gid(_PORT, self.gid_index), "rkey": shim.rkey(),
                     "vaddr": shim.vaddr(), "buf_len": shim.buf_len(),
                     "path_mtu": path_mtu, "gid_index": self.gid_index}

    def connect(self, peer):
        if int(peer.get("buf_len") or 0) < self.buf_len:
            raise RoceUnavailable("peer buffer %s too small for %d bytes"
                                  % (peer.get("buf_len"), self.buf_len))
        mtu_enum = MTU_ENUM.get(int(peer.get("path_mtu") or 1024), 3)
        self.shim.connect(peer["gid"], int(peer["qp_num"]),
                          int(peer["psn"]), mtu_enum,
                          int(peer["rkey"]), int(peer["vaddr"]),
                          int(self.info["psn"]), int(self.gid_index))
        self.connected = True

    def send_file(self, path, peer, deadline_s=600.0):
        """Stream the file in framed chunks. Layout (both buffers symmetric):
        data at [0, chunk), the sender's chunk flag at the receiver's tail,
        and the receiver's consumed-count ack in the sender's tail - one
        writer per word, so no ack is ever lost. The QPs run RTS both ways
        (the ack is itself an RDMA WRITE)."""
        if self.role != "sender":
            raise RoceUnavailable("send on a receiver link")
        # a reused QP carries the PREVIOUS transfer's consumed-count ack in
        # our tail; clear it before the first flag write or the flow-control
        # wait passes on stale state while the peer still reads old data
        self.shim.write_local(self.ack_off, struct.pack("<I", 0))
        size = os.path.getsize(path)
        # an empty payload still ships one zero-length frame so the
        # receiver's flag poll terminates instead of stalling
        total = max(1, -(-max(size, 1) // self.chunk))
        sent = 0
        seq = 0
        deadline = time.monotonic() + deadline_s
        with open(path, "rb") as f:
            while True:
                chunk = f.read(self.chunk)
                if not chunk:
                    if seq == 0 and size == 0:
                        chunk = b""  # one zero-length frame for an empty file
                    else:
                        break
                frame = frame_chunk(chunk, seq, total)
                self.shim.write_local(0, frame)
                self.shim.post_write(0, len(frame))
                self.shim.write_local(self.flag_off,
                                      struct.pack("<I", seq + COMMIT_STEP))
                self.shim.post_write_to(self.flag_off, self.flag_off, 4)
                sent += len(chunk)
                seq += 1
                # flow control: the ack word lives in OUR tail and only
                # the receiver writes it - wait until it consumed this
                # chunk (the last one too: go's caller closes the shim the
                # moment send_file returns, which would kill an in-flight
                # ack otherwise).
                while struct.unpack("<I", self.shim.read(
                        self.ack_off, 4))[0] != seq:
                    if time.monotonic() > deadline:
                        raise RoceUnavailable("receiver ack timeout")
                    time.sleep(0.001)
        return sent

    def recv_file(self, dst_path, deadline_s=600.0, abort=None):
        """Poll the commit flag per chunk, verify, stream to dst_path.
        Returns bytes written. `abort` (a threading.Event) breaks the wait
        immediately when a caller gives up on the hop."""
        if self.role != "receiver":
            raise RoceUnavailable("recv on a sender link")
        deadline = time.monotonic() + deadline_s
        expect = 0
        total = None
        written = 0
        # the flag tail must start at the idle sentinel: a reused or fresh
        # MR can carry a stale frame flag that would satisfy the first poll
        # and return the previous file's payload as this one
        self.shim.write_local(self.flag_off, struct.pack("<I", 0))
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        with open(dst_path, "wb") as f:
            while total is None or expect < total:
                if time.monotonic() > deadline:
                    raise RoceUnavailable("chunk %d never arrived within %ss"
                                          % (expect, deadline_s))
                consumed = struct.unpack("<I",
                                         self.shim.read(self.flag_off, 4))[0]
                if consumed != expect + COMMIT_STEP:
                    if abort is not None and abort.is_set():
                        raise RoceUnavailable("hop aborted")
                    time.sleep(0.001)
                    continue
                head = self.shim.read(0, FRAME_HEAD.size)
                payload, _seq, total = unframe_chunk(
                    head + self.shim.read(FRAME_HEAD.size,
                                          struct.unpack_from("<Q", head)[0]))
                f.write(payload)
                written += len(payload)
                expect += 1
                # ack: RDMA-WRITE the consumed count into the sender's tail
                # slot (its ack word; the sender's flag word lives in ours -
                # one writer per word, no lost acks).
                self.shim.write_local(self.ack_off,
                                      struct.pack("<I", expect))
                self.shim.post_write_to(self.ack_off, self.ack_off, 4)
        return written


def roce_kv_transport(route, src, dst, loader=None):
    """The joint engine factory: a ``transport_kv``-compatible callable for
    the KV hop over RoCE, or None when this pair must stay on the HTTP path.
    src is the remote prefill AgentKv (its agent RDMA-SENDs the slot file),
    dst the local decode LocalKv (this process polls it in)."""
    if not prefer_roce(route):
        return None
    if not (hasattr(src, "ip") and hasattr(dst, "path")):
        return None  # only remote-agent -> local-dir hops use RoCE here

    def transport(name, src_kv, dst_kv, timeout=600.0):
        """One hop over the per-transfer QP/MR lifecycle that survived 500
        live cross-host transfers. The CONTROL plane is what this respin
        keeps alive: _post_agent_json reuses one pinned TLS session per
        agent instead of handshaking per POST."""
        state = _HOP_STATE.setdefault((route.get("a_ip"), route.get("b_ip")), {})
        shim = state.get("shim") or (loader or load_shim)()
        if shim is None:
            raise RoceUnavailable("no RoCE shim on this host")
        t0 = time.monotonic()
        import threading
        out = {}
        abort = threading.Event()
        poller = None
        try:
            # inside the try: a failed ctor (register/open) must close the
            # shim and drop the half-built hop state, not leak it
            link = state.get("link")
            if link is None:
                link = RoceLink(shim, "receiver",
                                path_mtu=route.get("path_mtu"),
                                local_ip=route.get("local_ip"))
                state["shim"] = shim
                state["link"] = link
            poller = threading.Thread(
                target=lambda: poll_in(link, name, dst_kv, timeout, out,
                                       abort),
                daemon=True)
            # 2-step arm+go: the sender's QP only enters RTS inside the go
            # handler - after this side has connected its own QP to RTR - so
            # no WRITE can ever arrive at an unconfigured QP.
            route_ips = (route.get("a_ip"), route.get("b_ip"))
            sender_ip = (route_ips[0] if route.get("local_ip") == route_ips[1]
                         else route_ips[1])
            if not link.connected:
                arm = _post_agent_json(src_kv.ip, src_kv.port,
                                       {"name": name, "sender_ip": sender_ip,
                                        **link.info}, timeout)
                link.connect(arm)
            poller.start()
            try:
                _post_agent_json(src_kv.ip, src_kv.port,
                                 {"name": name, "go": True, **link.info},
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
                      "path": "rocev2"}
        except RoceUnavailable:
            shim.close()
            _HOP_STATE.pop((route.get("a_ip"), route.get("b_ip")), None)
            raise
        except BaseException:
            shim.close()
            _HOP_STATE.pop((route.get("a_ip"), route.get("b_ip")), None)
            raise
        finally:
            if poller is not None and poller.is_alive():
                poller.join(timeout + 5)
        return result

    def poll_in(link, name, dst_kv, timeout, out, abort):
        try:
            out["n"] = link.recv_file(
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
