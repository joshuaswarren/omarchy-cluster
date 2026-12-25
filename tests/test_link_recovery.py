"""What a link does besides carry bytes: come up at a size its two ends did
not agree on, and go away and come back.

All of it runs on the doubles: ``FakeShim`` for RoCE (nothing is packetised,
so a path MTU here is the number each end puts on its queue pair, which is
the thing that went wrong), ``tbxdma_sim`` for the BoltLink cable, loopback
TCP. The BoltLink cable's frame is fixed at 4096 bytes by the module, so
there is no MTU to negotiate on it; its part here is the flapping.
"""
import os
import socket
import sys
import time

import pytest

from omarchy_cluster import roce_bench
from omarchy_cluster import roce_transport as rt
from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx

from faultnet import Cable, Net, run, summary, tcp_pair
from test_tbxdma_transport import Bg, pair, roundtrip

MTUS = (256, 512, 1024, 2048, 4096)
SIZE_OF = {v: k for k, v in rt.MTU_ENUM.items()}


# ---- RoCE path MTU ----

def test_both_ends_of_a_hop_arrive_at_the_same_path_mtu_and_it_is_the_smaller_one():
    said = MTUS + (None, 0, 700, 300, 1500, 9000, "2048")
    for a in said:
        for b in said:
            got = rt.shared_mtu_enum(a, b)
            assert got == rt.shared_mtu_enum(b, a), (a, b)
            assert SIZE_OF[got] <= int(a or 1024) and SIZE_OF[got] <= int(b or 1024), (a, b)
    # an announcement that is not a size is no reason to fail the hop: it counts as none, on both ends alike
    for junk in ("abc", "", -1, [], 4096.5, float("inf"), float("nan")):
        for b in said:
            assert rt.shared_mtu_enum(junk, b) == rt.shared_mtu_enum(b, junk), (junk, b)
    assert SIZE_OF[rt.shared_mtu_enum("abc", 4096)] == SIZE_OF[rt.shared_mtu_enum(-1, 4096)] == 1024
    assert SIZE_OF[rt.shared_mtu_enum(4096.5, 4096)] == 4096 and SIZE_OF[rt.shared_mtu_enum(float("inf"), 512)] == 512
    assert [SIZE_OF[rt.shared_mtu_enum(a, a)] for a in MTUS] == list(MTUS)  # two ends that agree keep their size
    assert SIZE_OF[rt.shared_mtu_enum(None, None)] == SIZE_OF[rt.shared_mtu_enum(4096, None)] == 1024
    assert SIZE_OF[rt.shared_mtu_enum(9000, 4096)] == 4096 and SIZE_OF[rt.shared_mtu_enum(1500, 4096)] == 1024


def shims():
    a, b = rt.FakeShim(qp=1), rt.FakeShim(qp=2)
    a.open()
    b.open()
    a.peer, b.peer = b, a
    return a, b


@pytest.mark.parametrize("mine,theirs", [(1024, 4096), (4096, 1024), (2048, None), (None, 4096), (512, 256),
                                         (4096, 4096)])
def test_a_file_link_and_a_tensor_channel_put_one_mtu_on_both_queue_pairs(mine, theirs):
    """Each end used to take the other's figure: with 1024 on one end and 4096 on the other, the first set
    4096 and the second 1024."""
    want = rt.MTU_ENUM[min(mine or 1024, theirs or 1024)]
    a, b = shims()
    la = rt.RoceLink(a, "sender", path_mtu=mine, local_ip="169.254.162.106")
    lb = rt.RoceLink(b, "receiver", path_mtu=theirs, local_ip="169.254.162.106")
    la.connect(lb.info)
    lb.connect(la.info)
    assert a.connect_args["mtu"] == b.connect_args["mtu"] == want
    a, b = shims()
    ca = rt.RoceTensorChannel(a, max_bytes=4096, path_mtu=mine)
    cb = rt.RoceTensorChannel(b, max_bytes=4096, path_mtu=theirs)
    ca.connect(cb.info)
    cb.connect(ca.info)
    assert a.connect_args["mtu"] == b.connect_args["mtu"] == want


def test_a_mac_held_at_1024_and_a_linux_peer_started_at_4096_meet_at_1024():
    """docs/m1-rdma.md: the Mac's port forwards at 1024 whatever is asked, and a queue pair set higher there
    posts WRITEs that run out of retries. The Linux rank was started with --roce-mtu 4096."""
    net = Net(2, {(0, 1): Cable()}, mtu=[1024, 4096])
    chain = net.chain([0, 1])
    assert chain.transports == ["rocev2"]
    mac, linux = chain.ports[0]
    assert SIZE_OF[mac.connect_args["mtu"]] == SIZE_OF[linux.connect_args["mtu"]] == 1024
    assert summary(run(chain, 4, 2)) == [(4, "done")] * 2 and net.leaks() == ([], [])


@pytest.mark.parametrize("hop", ["rocev2", "tcp with ACKs", "tcp without ACKs"])
def test_transfers_a_byte_either_side_of_every_mtu_and_of_the_chunk_cross_whole_both_ways(hop):
    """The two ends ask for chunks of 1024 and 1008 bytes and for different MTUs. Every size from one byte
    under to one byte over each MTU, the agreed chunk and a few chunks crosses in both directions, and so
    does a gather of the same sizes."""
    net = Net(2, {(0, 1): Cable()} if hop == "rocev2" else None, max_bytes=[1024, 1008], mtu=[4096, 2048],
              pipelined=[hop != "tcp with ACKs"] * 2)
    chain = net.chain([0, 1])
    g0, g1 = chain.hop(0, 0), chain.hop(0, 1)
    assert g0.transport_name == g1.transport_name == hop.split()[0] and g0._max_bytes == g1._max_bytes == 1008
    sizes = sorted({0} | {n + d for n in MTUS + (1008, 3 * 1008, 4 * 4096) for d in (-1, 0, 1)})
    for n in sizes:
        body = os.urandom(n)
        for tx, rx in ((g0, g1), (g1, g0)):
            got = Bg(rx.recv_like, bytearray(n), tx.rank())
            tx.send(body, rx.rank())
            assert bytes(got.result(60)) == body, n
        other = os.urandom(n)
        far = Bg(g1.all_gather, other)
        assert bytes(g0.all_gather(body)) == body + other and bytes(far.result(60)) == body + other, n
    chain.close()
    assert net.leaks() == ([], [])


def test_two_ends_whose_buffers_are_laid_out_differently_get_a_working_tcp_hop_not_a_broken_roce_one():
    """A RoCE hop needs both ends to register the same layout. Ends that ask for transfers more than a
    64-byte slot apart cannot have it; under ``auto`` the hop comes up on TCP and carries the smaller size."""
    net = Net(2, {(0, 1): Cable()}, max_bytes=[256, 512])
    chain = net.chain([0, 1])
    assert chain.transports == ["tcp"] and chain.hop(0, 0)._max_bytes == chain.hop(0, 1)._max_bytes == 256
    assert summary(run(chain, 4, 3)) == [(4, "done")] * 2 and net.leaks() == ([], [])
    strict = Net(2, {(0, 1): Cable()}, max_bytes=[256, 512], transport="roce")
    with pytest.raises(rt.RoceUnavailable, match="mismatches"):
        strict.chain([0, 1])
    assert strict.leaks() == ([], [])


# ---- a RoCE link that flaps while the hop is being set up ----

@pytest.mark.parametrize("sides", [{0}, {1}, {0, 1}])
def test_a_queue_pair_that_cannot_connect_on_either_end_leaves_both_ends_on_tcp_and_roce_returns_later(sides):
    cable = Cable()
    cable.refuse = set(sides)
    net = Net(3, {(0, 1): cable})
    chain = net.chain(range(3))
    assert chain.transports == ["tcp", "tcp"]  # both ends agree, whichever of them could not connect
    assert summary(run(chain, 4, 7)) == [(4, "done")] * 3 and net.leaks() == ([], [])
    cable.mend()
    chain = net.chain(range(3))
    assert chain.transports == ["rocev2", "tcp"]
    assert summary(run(chain, 4, 8)) == [(4, "done")] * 3 and net.leaks() == ([], [])


@pytest.mark.parametrize("sides", [{0}, {1}])
def test_where_roce_is_required_a_flap_at_setup_is_an_error_on_both_ends_and_nothing_is_left_open(sides):
    cable = Cable()
    cable.refuse = set(sides)
    net = Net(3, {(0, 1): cable}, transport="roce")
    with pytest.raises(rt.RoceUnavailable):
        net.chain(range(3))
    assert net.leaks() == ([], [])


# ---- a TCP hop whose peer vanishes ----

def test_a_tcp_hop_asks_the_kernel_to_notice_a_peer_that_vanished():
    """A hop's socket has no timeout (a rank may wait long for its neighbour's compute), so without keepalive
    a recv from a machine that lost power never returned. This checks the setting, on both kinds of TCP hop;
    a machine actually vanishing needs a second machine and is not tested here."""
    for pipelined in (True, False):
        net = Net(2, pipelined=[pipelined] * 2)
        chain = net.chain([0, 1])
        for side in (0, 1):
            sock = chain.wire(0, side)
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
            assert sock.gettimeout() is None
            if sys.platform.startswith("linux"):
                probe = [sock.getsockopt(socket.IPPROTO_TCP, opt)
                         for opt in (socket.TCP_KEEPIDLE, socket.TCP_KEEPINTVL, socket.TCP_KEEPCNT)]
                assert probe == [15, 5, 6]  # given up on after 45 quiet seconds
        chain.close()


def test_keepalive_is_set_where_the_system_has_it_and_skipped_where_it_has_not():
    a, b = tcp_pair()
    assert roce_bench.watch_peer(a, idle_s=7, interval_s=3, count=2) is True
    assert a.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
    if sys.platform.startswith("linux"):
        assert a.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 7
    elif sys.platform == "darwin":
        assert a.getsockopt(socket.IPPROTO_TCP, 0x10) == 7  # TCP_KEEPALIVE, by number: Python 3.9 has no name for it
    for name, want in (("TCP_KEEPINTVL", 3), ("TCP_KEEPCNT", 2)):  # set wherever this Python names them
        if hasattr(socket, name):
            assert a.getsockopt(socket.IPPROTO_TCP, getattr(socket, name)) == want
    a.close()
    b.close()

    class Refuses:
        def setsockopt(self, *args):
            raise OSError("not a TCP socket")

    assert roce_bench.watch_peer(Refuses()) is False


# ---- a peer that announces other bytes ----

def test_a_file_ring_client_refuses_a_payload_that_is_not_the_one_it_rebuilt(monkeypatch):
    """The refusal named an exception this module never imported, so the client died of a NameError
    instead of saying what was wrong."""
    tx, rx = shims()
    receiver = rt.RoceLink(rx, "receiver", path_mtu=1024, local_ip="169.254.162.106")
    srv = socket.create_server(("127.0.0.1", 0))

    def server():
        conn, _ = srv.accept()
        roce_bench._send_json_line(conn, {"infos": [receiver.info]})
        roce_bench._recv_json_line(conn)
        roce_bench._send_json_line(conn, {"size": 4096, "sha256": "0" * 64})  # not the digest of the pattern
        return conn

    peer = Bg(server)
    monkeypatch.setattr(rt, "load_shim", lambda device_index=0: tx)
    with pytest.raises(rt.RoceUnavailable, match="refusing to send"):
        roce_bench.run_file_ring("client", "127.0.0.1", srv.getsockname()[1], file_bytes=4096, modes=("swait",),
                                 reps=1)
    peer.result(30).close()
    srv.close()
    assert not any(call[0] == "post_write" for call in tx.calls if isinstance(call, tuple))  # nothing was sent


# ---- a BoltLink cable that flaps ----

class Skew:
    """The link's clock, which a test can move ahead to let a cool-off pass without waiting for it."""

    def __init__(self):
        self.ahead = 0.0

    def __call__(self):
        return time.monotonic() + self.ahead


def flapping(**kw):
    """A link on a pretend cable with the shipped cool-off and retry count, a short stretch to prove health,
    and device waits long enough that a busy machine does not look like a fault."""
    clock = Skew()
    da, db = tbxdma_sim.sim_cable()
    a, b = pair(da, db, cooloff_s=30, max_resyncs=3, healthy_after=4, clock=clock, io_timeout_s=1.0,
                sync_timeout_s=2.0, **kw)
    return a, b, da, db, clock


def break_once(a, b, da, size=5000):
    da.corrupt = 1
    assert roundtrip(a, b, os.urandom(size)) == "tcp"  # roundtrip() checks the peer got exactly these bytes


def test_a_cable_that_flaps_now_and_then_all_its_life_keeps_coming_back():
    """The link used to count its resyncs and its failures for life: after three flaps, however far apart,
    the cable was never tried again, and each one doubled the wait before the next try."""
    a, b, da, db, clock = flapping()
    for flap in range(1, 9):
        break_once(a, b, da)
        for end in (a, b):
            assert 0 < end._retry_at - clock() <= 30  # the first cool-off again, not 30 s doubled per flap
        assert roundtrip(a, b, os.urandom(5000)) == "tcp" and a.stats["resyncs"] == flap - 1  # cooling off
        clock.ahead += 31
        assert [roundtrip(a, b, os.urandom(5000)) for _ in range(4)] == ["tb_xdma"] * 4
        assert a.stats["resyncs"] == flap and a.tb_ok and b.tb_ok
    assert a.stats["tb_failures"] == b.stats["tb_failures"] == 8 and (a.tx_seq, b.rx_seq) == (48, 48)


def test_a_cable_that_fails_again_before_it_has_proven_itself_waits_longer_each_time_and_is_then_left_alone():
    a, b, da, db, clock = flapping()
    waits = []
    for _ in range(4):  # each try comes up, and the first body over it fails
        break_once(a, b, da)
        waits.append(a._retry_at - clock())
        clock.ahead += 601
    assert [round(w / 30) for w in waits] == [1, 2, 4, 8] and a.stats["resyncs"] == 3
    for _ in range(3):
        clock.ahead += 601
        assert roundtrip(a, b, os.urandom(5000)) == "tcp"
    assert a.stats["resyncs"] == 3 and not a.tb_ok  # three tries without one healthy stretch: no fourth
    # the caller can still ask, and a cable that then holds earns its tries back
    peer = Bg(b.recv, 60)  # the peer answers the resync from inside recv(), then takes the message
    assert a.resync() is True and a.send(b"back" * 2000) == "tb_xdma" and peer.result(60) == b"back" * 2000
    assert [roundtrip(a, b, os.urandom(5000)) for _ in range(3)] == ["tb_xdma"] * 3
    break_once(a, b, da)
    assert 0 < a._retry_at - clock() <= 30
    clock.ahead += 31
    assert roundtrip(a, b, os.urandom(5000)) == "tb_xdma" and a.stats["resyncs"] == 5


def test_a_cable_still_out_when_the_link_tries_again_is_tried_again_later_and_used_once_it_is_back():
    a, b, da, db, clock = flapping()
    break_once(a, b, da)
    da.fail_sync = True  # the cable is still out
    for doubled in (2, 4):
        clock.ahead += 601
        assert roundtrip(a, b, os.urandom(5000)) == "tcp"
        assert round((a._retry_at - clock()) / 30) == doubled and a.tb_reason == "failed: sync or probe: ETIMEDOUT"
    da.fail_sync = False
    clock.ahead += 601
    assert roundtrip(a, b, os.urandom(5000)) == "tb_xdma" and a.stats["resyncs"] == 3 and b.tb_ok


def test_health_is_counted_by_each_end_from_what_it_saw_and_a_fault_starts_the_count_again():
    a, b, da, db, clock = flapping()
    break_once(a, b, da)
    clock.ahead += 31
    assert [roundtrip(a, b, os.urandom(5000)) for _ in range(3)] == ["tb_xdma"] * 3
    assert (a._good, b._good, a._streak, b._streak) == (3, 3, 1, 1)  # one short of proven, on both ends
    break_once(a, b, da)
    assert (a._good, b._good) == (0, 0) and round((a._retry_at - clock()) / 30) == 2
    clock.ahead += 61
    assert [roundtrip(b, a, os.urandom(5000)) for _ in range(4)] == ["tb_xdma"] * 4  # the other way round
    assert (a._streak, b._streak, a._resync_streak, b._resync_streak) == (0, 0, 0, 0)


@pytest.mark.parametrize("whose", ["the sender's data", "the receiver's confirmation"])
@pytest.mark.parametrize("which", [0, 2, 4])
def test_the_cable_going_at_any_chunk_of_a_long_body_costs_one_fallback_and_the_body_arrives_once(whose, which):
    a, b, da, db, clock = flapping(chunk_bytes=tbx.FRAME_SIZE)
    dev = da if whose == "the sender's data" else db
    doomed = dev.sent + 1 + which  # the transfers so far were the probe and its echo
    dev.mangle = lambda frames, n: [] if n == doomed else frames
    body = os.urandom(5 * tbx.FRAME_SIZE)  # five chunks
    peer = Bg(b.recv, 30)
    path = a.send(body)
    assert peer.result(30) == body and (a.tx_seq, b.rx_seq) == (1, 1)
    # only a lost confirmation of the last chunk leaves the peer holding every byte: it says so on the socket
    assert path == ("tb_xdma" if (whose, which) == ("the receiver's confirmation", 4) else "tcp")
    assert not a.tb_ok and a.stats["tb_failures"] == 1
    assert roundtrip(a, b, body) == "tcp" and b.rx_seq == 2
    clock.ahead += 31
    assert roundtrip(a, b, body) == "tb_xdma" and roundtrip(b, a, body) == "tb_xdma" and a.tb_ok and b.tb_ok
