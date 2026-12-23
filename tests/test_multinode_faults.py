"""Nodes and links taken away in the middle of a run, on a pretend cluster of
three to five nodes (``faultnet``: FakeShim for the RoCE hops, loopback TCP for
the rest; no cable, no ConnectX card).

What must hold whatever is lost, and wherever:

- no rank hangs, and none is handed a byte other than the ones sent;
- nobody runs ahead: no rank finishes a step unless every rank finished the
  one before;
- every socket and queue pair is given back;
- the same seed breaks the same way twice;
- the nodes that are left bring a pipeline up again and run it clean, over
  TCP where a cable went and over RoCE again once the cable is back.

The second half does the same to three ``tbxdma_transport.Link``s in a ring
on pretend BoltLink cables (``tbxdma_sim``).
"""
import os
import random
import threading
import time

import pytest

from omarchy_cluster import roce_transport as rt
from omarchy_cluster import tbxdma_sim
from omarchy_cluster import tbxdma_transport as tbx

import faultnet
from faultnet import Cable, Net, run, summary
from test_tbxdma_faults import chaos
from test_tbxdma_transport import Bg, pair, roundtrip

STEPS = 7


def build(seed, patient=False):
    """The pretend cluster of a seed: 3 to 5 nodes in a line, at least one neighbouring pair on a RoCE cable
    and at least one on TCP, and every node with its own chunk size, path MTU and TCP wire preference.

    The two ends of a cable ask for sizes 0 or 16 bytes apart: a RoCE hop needs both registered buffers laid
    out alike (the same 64-byte slot), and ends further apart than that come up on TCP instead
    (test_link_recovery pins that)."""
    rng = random.Random(seed)
    n = 3 + seed % 3
    cabled = [i for i in range(n - 1) if rng.random() < 0.5] or [rng.randrange(n - 1)]
    if len(cabled) == n - 1:
        cabled.pop(rng.randrange(len(cabled)))
    sizes = [rng.choice((128, 256, 512)) for _ in range(n)]
    for i in cabled:
        sizes[i + 1] = sizes[i] - rng.choice((0, 16))
    return Net(n, {(i, i + 1): Cable() for i in cabled}, max_bytes=sizes,
               mtu=[rng.choice((1024, 4096)) for _ in range(n)],
               pipelined=[rng.random() < 0.7 for _ in range(n)], patient=patient)


def pick_fault(seed, chain):
    """The seed's fault, placed inside the traffic a clean run of ``chain`` was seen to carry."""
    rng = random.Random(seed + 1000)
    kind = ("exit", "roce-cut", "tcp-cut")[(seed // 3) % 3]
    if kind == "exit":
        return ("exit", rng.randrange(chain.world), rng.randrange(STEPS))
    traffic = chain.traffic()
    hop = rng.choice([r for r, (name, _) in enumerate(traffic) if name == ("rocev2" if kind == "roce-cut" else "tcp")])
    counts, side = traffic[hop][1], rng.randrange(2)
    if not counts[side]:
        side = 1 - side
    return (kind, hop, side, rng.randrange(counts[side]))


@pytest.mark.parametrize("seed", range(18))  # each of the three faults on each of the three sizes, twice
def test_a_node_or_link_lost_mid_run_ends_every_rank_cleanly_and_the_rest_recover(seed):
    net = build(seed)
    chain = net.chain(range(net.n))
    assert sorted(set(chain.transports)) == ["rocev2", "tcp"]
    for r, ports in enumerate(chain.ports):
        if ports[0] is not None:  # both ends put the smaller of their two path MTUs on the queue pair
            want = rt.MTU_ENUM[min(net.mtu[r], net.mtu[r + 1])]
            assert ports[0].connect_args["mtu"] == ports[1].connect_args["mtu"] == want
    clean = run(chain, STEPS, seed)
    assert summary(clean) == [(STEPS, "done")] * net.n, clean
    fault = pick_fault(seed, chain)
    assert net.leaks() == ([], [])

    net = build(seed)
    chain = net.chain(range(net.n))
    t0 = time.monotonic()
    recs = run(chain, STEPS, seed, fault)
    assert time.monotonic() - t0 < 100
    ends, done = [r["end"] for r in recs], [r["done"] for r in recs]
    assert "bug" not in ends and "hung" not in ends, (fault, recs)
    assert "error" in ends and max(done) - min(done) <= 1, (fault, recs)
    if fault[0] == "exit":  # the rank left before its step k: nobody finishes step k, everybody finished k - 1
        assert summary(recs) == [(fault[2], "exit" if r == fault[1] else "error") for r in range(net.n)], recs
    assert net.leaks() == ([], [])

    again = build(seed)
    assert summary(run(again.chain(range(again.n)), STEPS, seed, fault)) == summary(recs), fault

    # what is left carries on
    lost = {"exit": fault[1], "tcp-cut": fault[1] + fault[2], "roce-cut": None}[fault[0]]
    left = [x for x in range(net.n) if x != lost]
    chain = net.chain(left)
    if fault[0] == "roce-cut":
        assert not net.cable(fault[1], fault[1] + 1).up and chain.transports[fault[1]] == "tcp"
    assert summary(run(chain, STEPS, seed + 1)) == [(STEPS, "done")] * len(left)
    if fault[0] == "roce-cut":
        net.cable(fault[1], fault[1] + 1).mend()
        chain = net.chain(left)
        assert chain.transports[fault[1]] == "rocev2"
        assert summary(run(chain, STEPS, seed + 2)) == [(STEPS, "done")] * len(left)
    assert net.leaks() == ([], [])


def test_a_cable_that_goes_at_any_write_of_a_run_never_costs_a_wrong_byte_or_a_hang():
    """Not a sample: the cable of the one RoCE hop is cut at every WRITE of a short run in turn, from each end."""
    def cluster():
        return Net(3, {(0, 1): Cable()}, max_bytes=[256, 240, 128], mtu=[4096, 1024, 1024])

    net = cluster()
    chain = net.chain(range(3))
    assert chain.transports == ["rocev2", "tcp"] and summary(run(chain, 2, 5)) == [(2, "done")] * 3
    writes = chain.traffic()[0][1]
    assert min(writes) >= 8
    for side in (0, 1):
        for n in range(writes[side]):
            net = cluster()
            recs = run(net.chain(range(3)), 2, 5, ("roce-cut", 0, side, n))
            ends, done = [r["end"] for r in recs], [r["done"] for r in recs]
            assert set(ends) <= {"done", "error"} and "error" in ends, (side, n, recs)
            assert max(done) - min(done) <= 1 and net.leaks() == ([], []), (side, n, recs)


def test_a_socket_that_goes_at_any_byte_boundary_of_a_run_never_costs_a_wrong_byte_or_a_hang():
    """The TCP hop is pulled at a dozen points spread over everything each end sends in a short run, the
    first byte and the last among them, with and without application ACKs on the wire."""
    for pipelined in (True, False):
        def cluster():
            return Net(3, {(0, 1): Cable()}, max_bytes=[256, 240, 128], pipelined=[pipelined] * 3)

        net = cluster()
        chain = net.chain(range(3))
        assert chain.transports == ["rocev2", "tcp"] and summary(run(chain, 2, 5)) == [(2, "done")] * 3
        sent = chain.traffic()[1][1]
        assert min(sent) > 0
        for side in (0, 1):
            for n in sorted({0, sent[side] - 1} | set(range(0, sent[side], max(1, sent[side] // 10)))):
                net = cluster()
                recs = run(net.chain(range(3)), 2, 5, ("tcp-cut", 1, side, n))
                ends, done = [r["end"] for r in recs], [r["done"] for r in recs]
                assert set(ends) <= {"done", "error"} and recs[1 + side]["end"] == "error", (side, n, recs)
                assert max(done) - min(done) <= 1 and net.leaks() == ([], []), (side, n, recs)


def test_a_rank_waiting_on_a_roce_hop_whose_peer_is_gone_gives_up_when_the_hop_timeout_runs_out():
    """Nothing tells the far end of a RoCE hop that its peer is gone: the wait for the next transfer is the
    hop's timeout, and it is sat out here in real time (every other test skips the clock, see faultnet.Port)."""
    net = Net(3, {(0, 1): Cable()}, patient=True)
    chain = net.chain(range(3), timeout_s=1.5)
    t0 = time.monotonic()
    recs = run(chain, 4, 1, ("exit", 0, 2))
    took = time.monotonic() - t0
    assert summary(recs) == [(2, "exit"), (2, "error"), (2, "error")], recs
    assert "wait_u64 failed: -5" in recs[1]["detail"] and 1.5 <= took < 60
    assert net.leaks() == ([], [])


# ---- three Links in a ring ----

def ring(n, **kw):
    """n nodes; edge i joins node i to node (i + 1) % n over its own pretend cable. Each edge is
    (the end at node i, the end at the next node, the device at node i, the device at the next node)."""
    edges = []
    for _ in range(n):
        da, db = tbxdma_sim.sim_cable()
        a, b = pair(da, db, **kw)
        edges.append((a, b, da, db))
    return edges


def go_round(edges, messages, before_forward=None):
    """Node 0 sends each message round the ring and takes it back; every other node forwards what it is
    handed. Returns what node 0 got back and the path every hop of every round took."""
    n, paths = len(edges), [[] for _ in edges]

    def forward(i):
        for j in range(len(messages)):
            body = edges[i - 1][1].recv(60)
            if before_forward:
                before_forward(i, j)
            paths[i].append(edges[i][0].send(body))

    nodes = [Bg(forward, i) for i in range(1, n)]
    back = []
    for body in messages:
        paths[0].append(edges[0][0].send(body))
        back.append(bytes(edges[-1][1].recv(60)))
    for node in nodes:
        node.result(60)
    return back, paths


@pytest.mark.parametrize("seed", range(4))
def test_round_a_ring_of_links_under_random_cable_faults_every_message_comes_back_once_and_intact(seed):
    rng, on = random.Random(seed), [True]
    edges = ring(3, cooloff_s=0, max_resyncs=10 ** 6, io_timeout_s=0.05, sync_timeout_s=0.5)
    for i, (_, _, da, db) in enumerate(edges):
        da.mangle, db.mangle = chaos(random.Random(seed * 16 + 2 * i), on), chaos(random.Random(seed * 16 + 2 * i + 1), on)
    messages = [os.urandom(rng.choice((1, 100, tbx.FRAME_SIZE + 1, 70000, 200000))) for _ in range(24)]
    t0 = time.monotonic()
    back, paths = go_round(edges, messages)
    assert time.monotonic() - t0 < 120
    assert back == messages
    for a, b, _, _ in edges:  # each hop carried each message once, in order
        assert (a.tx_seq, b.rx_seq) == (24, 24) and (a.rx_seq, b.tx_seq) == (0, 0)
    flat = [p for hop in paths for p in hop]
    assert "tcp" in flat and "tb_xdma" in flat  # faults struck, and the cables came back while they did
    assert sum(a.stats["tb_failures"] + b.stats["tb_failures"] for a, b, _, _ in edges) > 0
    on[0] = False  # the faults stop; from here a device wait is long enough that a busy machine is not a fault
    for a, b, _, _ in edges:
        a.io_timeout_s = b.io_timeout_s = 2.0
    back, paths = go_round(edges, [os.urandom(70000) for _ in range(3)])
    assert [hop[-1] for hop in paths] == ["tb_xdma"] * 3 and all(a.tb_ok and b.tb_ok for a, b, _, _ in edges)


def test_a_cable_lost_for_good_moves_its_own_hop_to_tcp_and_leaves_the_other_hops_on_their_cables():
    edges = ring(3, cooloff_s=0, max_resyncs=2, io_timeout_s=2.0)
    messages = [os.urandom(70000) for _ in range(8)]

    def pull(i, j):  # node 1, about to forward round 3: its cable to node 2 is gone, and stays gone
        if (i, j) == (1, 3):
            edges[1][2].fail_sync, edges[1][2].drop = True, 10 ** 9

    back, paths = go_round(edges, messages, pull)
    assert back == messages
    assert paths[0] == paths[2] == ["tb_xdma"] * 8
    assert paths[1] == ["tb_xdma"] * 3 + ["tcp"] * 5
    a, b = edges[1][0], edges[1][1]
    assert not a.tb_ok and not b.tb_ok and a.stats["resyncs"] == 2  # tried twice, then left alone
    assert (a.tx_seq, b.rx_seq) == (8, 8)
    for i in (0, 2):
        assert edges[i][0].tb_ok and edges[i][1].tb_ok and edges[i][0].stats["tb_failures"] == 0


def test_a_node_of_the_ring_that_dies_is_an_error_at_both_neighbours_and_the_third_hop_lives_on():
    edges = ring(3, io_timeout_s=2.0)
    back, _ = go_round(edges, [b"round the ring" * 500])
    assert back == [b"round the ring" * 500]
    waiting = Bg(edges[1][1].recv, 60)  # node 2 waits for node 1's next message
    for sock in (edges[0][1].sock, edges[1][0].sock):  # node 1 is gone: no goodbye on either of its links
        sock.close()
    t0 = time.monotonic()
    with pytest.raises(tbx.LinkError):
        waiting.result(30)
    with pytest.raises(tbx.LinkError):
        edges[0][0].send(os.urandom(70000))
    assert time.monotonic() - t0 < 30
    with pytest.raises(tbx.LinkError, match="finished"):
        edges[0][0].send(b"again")
    a, b = edges[2][0], edges[2][1]  # node 2 to node 0: untouched
    assert roundtrip(a, b, os.urandom(70000)) == "tb_xdma" and roundtrip(b, a, os.urandom(70000)) == "tb_xdma"


def test_the_harness_reports_a_wrong_byte_as_a_bug_and_a_stuck_rank_as_hung(monkeypatch):
    """The checks above would be empty if the harness could not see what they forbid."""
    seed = next(s for s in range(99) if random.Random(s * 7919).choice(faultnet.SIZES))  # step 0 carries bytes
    net = Net(3)
    chain = net.chain(range(3))
    forward = chain.groups[1].send
    chain.groups[1].send = lambda x, dst: forward(bytes([x[0] ^ 1]) + bytes(x[1:]), dst)  # rank 1 passes on a wrong byte
    recs = run(chain, 2, seed)
    assert recs[2]["end"] == "bug" and "other bytes" in recs[2]["detail"], recs
    assert net.leaks() == ([], [])

    net = Net(3)
    chain = net.chain(range(3))
    gate = threading.Event()
    real_step = faultnet.step

    def stuck(g, r, world, seed, k):
        if r == 1 and k == 1:
            gate.wait(30)  # rank 1 stops and holds its hops open: its neighbours wait on TCP with nothing to end it
        return real_step(g, r, world, seed, k)

    monkeypatch.setattr(faultnet, "step", stuck)
    recs = run(chain, 2, 0, wait_s=1.0)
    assert [r["end"] for r in recs] == ["hung"] * 3
    gate.set()  # let them finish, so nothing is left open behind this test
    deadline = time.monotonic() + 60
    while net.leaks() != ([], []) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert net.leaks() == ([], []) and [r["end"] for r in recs] == ["done"] * 3
