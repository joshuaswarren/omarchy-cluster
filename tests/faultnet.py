"""A pretend cluster on one machine, for taking nodes and links away at a
chosen point and seeing what the rest does.

Nothing here touches a cable or a ConnectX card. A RoCE link is
``roce_transport.FakeShim`` (WRITEs land in the peer's bytearray; nothing is
packetised, so a path MTU is a number the ends agree on, not a frame size) and
a TCP hop is a loopback socket. What is real is the code under test: the hop
negotiation, ``TensorDistributedGroup`` and ``PipelineGroup`` run unchanged.

A fault is placed by what the node itself has done, never by a clock: "node 2
leaves before its step 3", "the 17th WRITE from this port fails", "this end's
socket goes after 412 bytes". The same seed therefore breaks the same
transfer at the same byte every time, whatever the machine's load.

- ``Net``: the nodes and what joins them. Every pair has the network (TCP);
  some pairs also have a ``Cable`` (a pretend RoCE link, up or gone).
- ``Net.chain(order)``: bring a pipeline up over those nodes, hop by hop, as
  ``connect_pipeline_group`` does, without picking a port number first.
- ``run(chain, steps, seed, fault)``: every rank runs the same steps in its
  own thread (a relay down the chain, a gather of what each rank saw, now and
  then a sum) and checks every byte it is handed. A rank that hits an error
  closes its hops, as a rank process that exits does.
"""
import array
import hashlib
import random
import socket
import struct
import threading
import time

from omarchy_cluster import roce_distributed as rd
from omarchy_cluster import roce_transport as rt

# How a rank may end when a neighbour or a link is gone. Anything else is a bug in the code under test.
CLEAN = (ConnectionError, OSError, rt.RoceUnavailable)
SIZES = (0, 1, 7, 255, 256, 257, 700, 1024, 1500)  # around the chunk sizes the nodes ask for, and across several


def tcp_pair():
    """Two connected loopback TCP sockets (dialer, listener's end). The port is the kernel's choice and is
    listening before it is known, so no other process can take it in between. Both carry SO_REUSEADDR, so
    the minute their ports spend in TIME_WAIT after they close does not refuse a later test's listener that
    happens to be given the same port."""
    srv = socket.create_server(("127.0.0.1", 0))
    try:
        a = socket.create_connection(srv.getsockname(), timeout=20)
        b, _ = srv.accept()
    finally:
        srv.close()
    a.settimeout(None)
    for s in (a, b):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    return a, b


class Cable:
    """One pretend RoCE link. It outlives the queue pairs opened on it: once it is gone, WRITEs from either
    end fail and a new queue pair cannot connect, until ``mend()``."""

    def __init__(self):
        self.up = True
        self.fail = {}     # side -> WRITEs that side may still post before the link goes
        self.refuse = set()  # sides whose queue pair cannot connect just now (the link flapped at setup)
        self.writes = [0, 0]

    def cut(self, side=0, after=0):
        self.fail[side] = after

    def mend(self):
        self.up, self.fail, self.refuse = True, {}, set()


class Port(rt.FakeShim):
    """One end of a ``Cable``: a FakeShim that reports completion status 12 (retries ran out) for every
    WRITE once its cable is gone, and that cannot connect a queue pair over a cable that is gone.

    A wait that can no longer be answered (the cable is gone, or the peer's queue pair is closed) ends at
    once with the error its timeout would have ended in. The outcome is the one the real shim reaches when
    its clock runs out; not sitting the clock out keeps a run independent of how busy this machine is.
    ``patient=True`` sits it out, for the one test that checks the wait really is bounded by its timeout."""

    def __init__(self, cable, side, patient=False, **kw):
        super().__init__(**kw)
        self.cable, self.side, self.patient = cable, side, patient

    def wait_u64(self, off, expected, timeout_us=10_000_000):
        deadline = time.monotonic() + timeout_us / 1e6
        while True:
            if self.closed:
                raise rt.RoceUnavailable("wait_u64 failed: -4")
            if struct.unpack_from("<Q", self.wire, off)[0] == expected:
                return
            lost = not self.patient and (not self.cable.up or (self.peer is not None and self.peer.closed))
            if lost or time.monotonic() >= deadline:
                if struct.unpack_from("<Q", self.wire, off)[0] == expected:
                    return  # written just before the peer went
                raise rt.RoceUnavailable("wait_u64 failed: -5")
            time.sleep(0.0001)

    def connect(self, *args, **kw):
        if not self.cable.up or self.side in self.cable.refuse:
            raise rt.RoceUnavailable("the port is not active")
        return super().connect(*args, **kw)

    def post_write_to(self, dst_off, src_off, n):
        cable = self.cable
        left = cable.fail.get(self.side)
        if cable.up and left is not None:
            if left <= 0:
                cable.up = False
            else:
                cable.fail[self.side] = left - 1
        if not cable.up:
            raise rt.RoceUnavailable("completion status 12")
        cable.writes[self.side] += 1
        super().post_write_to(dst_off, src_off, n)


class Wire:
    """A hop's TCP socket as one end holds it: counts the bytes this end sent, and can be pulled after a set
    number of them, part way through whatever was being sent."""

    def __init__(self, sock):
        self._sock, self.sent, self.cut_after = sock, 0, None

    def sendall(self, data):
        data = memoryview(data)
        if self.cut_after is not None and self.sent + len(data) > self.cut_after:
            keep = max(0, self.cut_after - self.sent)
            if keep:
                self._sock.sendall(data[:keep])
                self.sent += keep
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            raise ConnectionAbortedError("the pretend link was pulled after %d bytes" % self.sent)
        self._sock.sendall(data)
        self.sent += len(data)

    def __getattr__(self, name):
        return getattr(self._sock, name)


class Net:
    """``n`` nodes. ``cables`` maps a pair ``(a, b)`` to its ``Cable``; every other pair talks TCP. Each node
    has its own largest transfer (``max_bytes``), its own RoCE path MTU and its own preference for the TCP
    wire without application ACKs, as the machines of a mixed cluster do."""

    def __init__(self, n, cables=None, max_bytes=None, mtu=None, pipelined=None, patient=False,
                 transport="auto"):
        self.n, self.patient, self.transport = n, patient, transport
        self.cables = {tuple(sorted(k)): v for k, v in (cables or {}).items()}
        self.max_bytes = list(max_bytes or [256] * n)
        self.mtu = list(mtu or [1024] * n)
        self.pipelined = list(pipelined or [True] * n)
        self.socks, self.ports = [], []
        self._qp = 100

    def cable(self, a, b):
        return self.cables.get(tuple(sorted((a, b))))

    def _hop(self, a, b, timeout_s):
        """Nodes a (the upper rank) and b bring their hop up. Returns (group at a, group at b)."""
        dial, listen = tcp_pair()
        self.socks += [dial, listen]
        cable, ports = self.cable(a, b), [None, None]
        if cable is not None:
            for side, node in enumerate((a, b)):
                self._qp += 1
                ports[side] = Port(cable, side, patient=self.patient, qp=self._qp,
                                   local_ip="169.254.%d.%d" % (10 + node, 1 + side))
                ports[side].open()
            ports[0].peer, ports[1].peer = ports[1], ports[0]
            self.ports += ports
        out = [None, None]

        def bring_up(i, sock, node):
            try:
                out[i] = rd._negotiate_hop(
                    sock, i, transport=self.transport if isinstance(self.transport, str) else self.transport[node],
                    parallel="pipeline", max_bytes=self.max_bytes[node],
                    path_mtu=self.mtu[node], gid_index=None, local_ip=None, timeout_s=timeout_s,
                    shim_loader=lambda: ports[i], pipelined=self.pipelined[node], wire_bf16=False, bcast=False,
                    hello_wait_s=30.0)
            except BaseException as e:  # noqa: BLE001 - handed to the caller
                out[i] = e

        threads = [threading.Thread(target=bring_up, args=(0, listen, a), daemon=True),
                   threading.Thread(target=bring_up, args=(1, dial, b), daemon=True)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not any(t.is_alive() for t in threads), "the hop between nodes %d and %d never came up" % (a, b)
        failed = [got for got in out if isinstance(got, BaseException)]
        if failed:
            for got in out:  # an end that did come up gives its hop back
                if not isinstance(got, BaseException):
                    got.close()
            raise failed[0]
        for g in out:  # a TCP hop keeps its socket: count what each end sends on it
            if g.transport_name == "tcp":
                g._channel.sock = Wire(g._channel.sock)
        return out[0], out[1], ports

    def chain(self, order, timeout_s=30.0):
        return Chain(self, order, timeout_s)

    def leaks(self):
        """Sockets still open and ports still held once every rank has ended."""
        return ([s for s in self.socks if s.fileno() != -1], [p for p in self.ports if not p.closed])


class Chain:
    """A pipeline over ``order`` (node ids, rank 0 first): one ``PipelineGroup`` per rank."""

    def __init__(self, net, order, timeout_s):
        self.net, self.order, self.world, self.timeout_s = net, list(order), len(order), timeout_s
        hops, self.ports = [dict() for _ in order], []
        try:
            for r in range(self.world - 1):
                up, low, ports = net._hop(self.order[r], self.order[r + 1], timeout_s)
                hops[r][r + 1], hops[r + 1][r] = up, low
                self.ports.append(ports)
        except BaseException:
            for held in hops:
                for g in held.values():
                    g.close()
            raise
        self.groups = [rd.PipelineGroup(r, self.world, hops[r]) for r in range(self.world)]
        self.transports = [self.groups[r].hop_transports[r + 1] for r in range(self.world - 1)]

    def hop(self, r, side):
        """The 2-rank group that rank ``r + side`` holds for the hop between ranks r and r + 1."""
        return self.groups[r + side]._hops[r + 1 - side]

    def wire(self, r, side):
        return self.hop(r, side)._channel.sock

    def traffic(self):
        """Per hop: ("rocev2", WRITEs from each end) or ("tcp", bytes from each end)."""
        out = []
        for r, kind in enumerate(self.transports):
            if kind == "rocev2":
                out.append((kind, tuple(self.net.cable(self.order[r], self.order[r + 1]).writes)))
            else:
                out.append((kind, (self.wire(r, 0).sent, self.wire(r, 1).sent)))
        return out

    def close(self):
        for g in self.groups:
            g.close()


class _Leave(Exception):
    """The rank's process ends here."""


def _digest(data, rank):
    return hashlib.sha256(bytes(data) + bytes([rank])).digest()[:16]


def step(g, r, world, seed, k):
    """What every rank does in step k. Each rank checks every byte it is handed."""
    rng = random.Random(seed * 7919 + k)
    data = rng.randbytes(rng.choice(SIZES))
    # the hidden state goes down the chain, hop by hop
    if r == 0:
        seen = data
        g.send(data, 1)
    else:
        seen = bytes(g.recv_like(bytearray(len(data)), r - 1))
        if r < world - 1:
            g.send(seen, r + 1)
    assert seen == data, "rank %d was handed other bytes in step %d" % (r, k)
    # every rank learns what every rank saw
    full = bytes(g.all_gather(_digest(seen, r)))
    assert full == b"".join(_digest(data, q) for q in range(world)), "rank %d: the gather of step %d is wrong" % (r, k)
    if k % 3 == 2:
        total = array.array("f")
        total.frombytes(bytes(g.all_sum(array.array("f", [float(r + 1), float(k), 1.0]))))
        assert list(total) == [world * (world + 1) / 2.0, float(k * world), float(world)], \
            "rank %d: the sum of step %d is wrong" % (r, k)


def run(chain, steps, seed, fault=None, wait_s=None):
    """Run ``steps`` steps on every rank of ``chain``. ``fault`` is None or one of

    - ``("exit", rank, k)``: that rank's process ends before its step k;
    - ``("roce-cut", hop, side, n)``: the cable of that hop goes at the (n + 1)th WRITE from that end;
    - ``("tcp-cut", hop, side, n)``: that end's socket goes after n bytes, and its rank with it.

    Returns one record per rank: ``{"done": steps completed, "end": "done" | "exit" | "error" | "bug",
    "detail": ...}``. Every rank closes its hops when it ends. A rank still running after ``wait_s``
    (default 120 s) keeps the end ``"hung"``."""
    world, out = chain.world, [{"done": 0, "end": "hung", "detail": ""} for _ in range(chain.world)]
    leave = {}
    if fault and fault[0] == "exit":
        leave[fault[1]] = fault[2]
    elif fault and fault[0] == "roce-cut":
        chain.net.cable(chain.order[fault[1]], chain.order[fault[1] + 1]).cut(fault[2], fault[3])
    elif fault and fault[0] == "tcp-cut":
        chain.wire(fault[1], fault[2]).cut_after = chain.wire(fault[1], fault[2]).sent + fault[3]

    def rank(r):
        rec, g = out[r], chain.groups[r]
        try:
            for k in range(steps):
                if leave.get(r) == k:
                    raise _Leave()
                step(g, r, world, seed, k)
                rec["done"] = k + 1
            rec["end"] = "done"
        except _Leave:
            rec["end"] = "exit"
        except CLEAN as e:
            rec["end"], rec["detail"] = "error", "%s: %s" % (type(e).__name__, e)
        except BaseException as e:  # noqa: BLE001 - reported, and failed on, by the test
            rec["end"], rec["detail"] = "bug", "%s: %s" % (type(e).__name__, e)
        finally:
            g.close()

    threads = [threading.Thread(target=rank, args=(r,), daemon=True) for r in range(world)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    deadline = t0 + (120.0 if wait_s is None else wait_s)
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    return out


def summary(records):
    """What must repeat from run to run: how far each rank got and how it ended (not the error's wording)."""
    return [(rec["done"], rec["end"]) for rec in records]
