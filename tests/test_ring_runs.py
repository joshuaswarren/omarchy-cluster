"""A model over the three laptops in a ring of Thunderbolt cables, from the probe to its answer, with cables and machines that
go while it answers. No machine or cable is involved.

``test_ring_failover`` shows that the addresses ``serve`` hands out connect, and on which link. Here three ranks run on
them. Real: the probe, the pins, the planner, ``serve`` with its hostfile, and ``PipelineGroup`` with its negotiation and
its TCP hops. Pretend: the machines and their routing (``Ring``), the agents, and the wires: a dial goes to a loopback
socket when ``Ring.connect`` says that the address answers, and fails when it does not.

The model is pretend too. A layer hashes its number, what comes in and what it has seen before, so a layer that is left out,
runs twice, runs in the wrong order or gets another byte changes every token from there on. ``answer`` runs it in one piece.

``PipelineGroup`` is a chain and leaves one cable of a ring unused. The other backend, the MLX ring, uses all three and needs
MLX, so no data goes over that one here.
"""
import errno
import hashlib
import socket
import threading
from unittest import mock

import pytest

import chain_shapes as cs
from omarchy_cluster import planner, roce_bench
from omarchy_cluster import roce_distributed as rd
from test_placement_failover import hold, lab_model, ring_of
from test_ring_failover import AT, CABLE_OF, CHOICES, ENDS, FAULTS, MEMORY, Ring, expected, named
from test_serve_ring_links import Serve

LAYERS, TOKENS = 64, 6
WIDTH = 10240  # bytes of one hidden state: 5120 numbers of two bytes, so three chunks of MAX_BYTES
MAX_BYTES = 4096
ALL_THREE, ANY_TWO = 220, 112  # GB of weights: more than any two of them hold, and more than any one of them holds


def layers(numbers, state, seen):
    for i in numbers:
        state = seen[i] = hashlib.sha256(bytes([i]) + state + seen.get(i, b"")).digest()
    return state


def embed(token):
    return hashlib.sha256(token).digest()


def answer(tokens=TOKENS):
    """What one machine that held all of it would say."""
    token, seen, out = b"what", {}, []
    for _ in range(tokens):
        token = layers(range(LAYERS), embed(token), seen)[:4]
        out.append(token)
    return out


ANSWER = answer()


class Wires:
    """The network between the ranks. Each rank is a thread, and ``here.node`` is the machine it is on."""

    def __init__(self, ring):
        self.ring, self.here, self.changed = ring, threading.local(), threading.Condition()
        self.listening, self.rides, self.socks = {}, {}, []

    def listen(self, host, port):
        srv = socket.create_server(("127.0.0.1", 0))
        with self.changed:
            self.listening[self.here.node, int(port)] = srv.getsockname()
            self.changed.notify_all()
        return srv

    def dial(self, host, port, wait_s):
        me = self.here.node
        conn = self.ring.connect(me, host)
        if conn is None:
            raise OSError(errno.ETIMEDOUT, "%s gets no answer from %s" % (me, host))
        peer, = (node for node in AT if node != me and any(ip == host for _, ip, _ in self.ring._addresses(node)))
        with self.changed:
            assert self.changed.wait_for(lambda: (peer, int(port)) in self.listening, wait_s), "%s does not listen" % peer
            at = self.listening[peer, int(port)]
        sock = socket.create_connection(at, timeout=20)
        sock.settimeout(None)
        self.rides[tuple(sorted((me, peer)))] = conn.link
        self.socks.append((sock, me, peer, conn.link))
        return sock

    def lose(self, what):
        """A cable is pulled or a machine loses its power: the connections on it end."""
        (self.ring.off if what in AT else self.ring.out).add(what)
        for sock, me, peer, link in self.socks:
            if what in (me, peer, link):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class Cluster:
    def __init__(self, tmp_path, monkeypatch, weights_gb=ALL_THREE, first=None):
        self.ring, self.info = Ring(first).install(monkeypatch), lab_model(weights_gb, LAYERS)
        self.serve = Serve(tmp_path, monkeypatch)
        monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: self.info)

    def place(self):
        """Probe, plan and serve on what is there now. False, and nothing started, when no plan holds the model."""
        links = self.ring.probe()
        self.serve.stored = links
        self.serve.nodes = {name: {"name": name, "ip": cs.LAN[name], "port": 8025, "facts": dict(
            node["facts"], memory_total_bytes=MEMORY[name], memory_free_bytes=int(MEMORY[name] * 0.85), unified_memory=True)}
            for name, node in self.ring.nodes().items() if node["facts"]}
        plan, _ = hold({name: node["facts"] for name, node in self.serve.nodes.items()}, links, self.info)
        self.order, self.counts = ring_of(plan), []
        for stage in plan["stages"] if self.order else ():
            others = len(self.order) - len(self.counts) - 1  # each of them runs a layer at least
            self.counts.append(min(stage["max_layers"], LAYERS - sum(self.counts) - others))
        if self.order:
            self.serve.run(self.order, "auto", split=",".join(map(str, self.counts)))
            self.hosts = self.serve.started[0]["hostfile"]
        return bool(self.order)

    def run(self, lose=None, at=None, counts=None):
        """The ranks that serve started come up and answer. ``lose`` goes when the first of them begins token ``at``.
        Returns (tokens, how it ended) of each rank."""
        world, wires, out = len(self.order), Wires(self.ring), []
        self.rides, counts = wires.rides, counts or [self.counts] * len(self.order)
        out = [([], "hung")] * world

        def rank(r):
            wires.here.node, group, said = self.order[r], None, []
            first = sum(counts[r][r + 1:])  # rank 0 runs the last layers
            mine, token, seen = range(first, first + counts[r][r]), b"what", {}
            try:
                group = rd.connect_pipeline_group(r, world, self.hosts, transport="auto", shim_loader=lambda: None,
                                                  max_bytes=MAX_BYTES, connect_wait_s=20.0)
                for k in range(TOKENS):
                    if r == world - 1:
                        if lose and k == at:
                            wires.lose(lose)
                        state = embed(token)
                    else:
                        hidden = bytes(group.recv_like(bytearray(WIDTH), r + 1))
                        state = hidden[:32]
                        assert hidden == state * (WIDTH // 32), "a hidden state with other bytes in it"
                    state = layers(mine, state, seen)
                    if r:
                        group.send(state * (WIDTH // 32), r - 1)
                    token = bytes(group.all_gather(state[:4]))[:4]  # rank 0's part
                    said.append(token)
                out[r] = said, "done"
            except OSError:
                out[r] = said, "error"
            except BaseException as e:  # noqa: BLE001 - the test fails on it
                out[r] = said, "bug: %r" % e
            finally:
                if group:
                    group.close()
        with mock.patch.object(rd, "_listen", wires.listen), mock.patch.object(roce_bench, "connect_retry", wires.dial):
            threads = [threading.Thread(target=rank, args=(r,), daemon=True) for r in range(world)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
        return out

    def whole(self):
        """Place it, run it, and hold it against one machine: every rank has the answer and each hop is on its link."""
        assert self.place()
        want = expected(self.ring)
        assert self.run() == [(ANSWER, "done")] * len(self.order)
        assert self.rides == {pair: want[pair] for pair in (tuple(sorted(p)) for p in zip(self.order, self.order[1:]))}
        return self.rides


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return lambda *args, **kw: Cluster(tmp_path, monkeypatch, *args, **kw)


@pytest.mark.parametrize("out", FAULTS, ids=named)
def test_whatever_is_out_the_three_give_the_answer_of_one_machine_on_the_best_links_left(cluster, out):
    it = cluster()
    it.ring.out |= out
    it.whole()
    assert sorted(it.order) == sorted(AT) and sum(it.counts) == LAYERS


@pytest.mark.parametrize("first", CHOICES, ids=lambda first: ",".join(first.values()))
def test_with_all_cables_in_one_network_the_answer_is_the_same_and_at_most_one_hop_is_on_a_cable(cluster, first):
    rides = cluster(first=first).whole()
    assert sum(link in ENDS for link in rides.values()) <= 1


@pytest.mark.parametrize("at", [0, 3, TOKENS - 1])
@pytest.mark.parametrize("cable", list(ENDS))
def test_a_cable_pulled_while_they_answer(cluster, cable, at):
    """On a cable that a hop uses every rank ends, with the tokens it had, all of them right. The third cable of the ring is not
    used and can go unnoticed. After a new probe and serve the answer is whole, and again when the cable is back."""
    it = cluster()
    built = dict(it.whole())
    used = cable in built.values()
    assert it.run(lose=cable, at=at) == [(ANSWER[:at], "error") if used else (ANSWER, "done")] * 3
    now = it.whole()
    assert used == ("lan" in now.values()) and cable not in now.values()
    it.ring.out.clear()
    assert it.whole() == built


@pytest.mark.parametrize("off", list(AT))
def test_a_machine_that_goes_while_they_answer_leaves_no_plan_for_a_model_that_needs_all_three(cluster, off):
    it = cluster()
    built = dict(it.whole())
    order, split = it.order, ",".join(map(str, it.counts))
    assert it.run(lose=off, at=2) == [(ANSWER[:2], "error")] * 3
    assert not it.place()
    with pytest.raises(SystemExit, match="not discovered: %s" % off):
        it.serve.run(order, "auto", split=split)
    assert it.serve.started == []
    it.ring.off.clear()
    assert it.whole() == built


@pytest.mark.parametrize("off", list(AT))
def test_a_model_that_fits_two_of_them_goes_on_over_the_cable_between_the_two_that_are_left(cluster, off):
    it = cluster(ANY_TWO)
    it.whole()
    assert len(it.order) == 2
    hit = off in it.order
    assert it.run(lose=off, at=2) == [(ANSWER[:2], "error") if hit else (ANSWER, "done")] * 2
    pair, = (p for p in CABLE_OF if off not in p)
    assert it.whole() == {pair: CABLE_OF[pair]}


@pytest.mark.parametrize("rank, told, what", [
    (2, (0, 0, -1), "the layer between ranks 2 and 1 is left out"),
    (2, (0, 0, 1), "the layer between ranks 2 and 1 runs twice"),
    (1, (0, 0, 1), "rank 1 is one layer late: one left out and one twice"),
    (0, (1, 0, 0), "rank 0 runs a layer after the last one"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_the_pretend_model_answers_otherwise_when_a_rank_runs_the_wrong_layers(cluster, rank, told, what):
    """The comparisons above would be empty if it did not. One rank is told another split than the others."""
    it = cluster()
    it.whole()
    given = [list(it.counts) for _ in range(3)]
    given[rank] = [n + more for n, more in zip(it.counts, told)]
    for tokens, how in it.run(counts=given):
        assert how == "done" and not set(tokens) & set(ANSWER)
