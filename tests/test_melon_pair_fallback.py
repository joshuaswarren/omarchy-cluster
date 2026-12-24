"""The Mac Studio and DGX Spark pair, from `melon_pair` to two ranks that exchange data, when RoCEv2 does not come up, goes
away in the middle, or is there again. No machine, card or cable is involved.

Real here: the command `melon_pair` writes, `serve` with its hostfile, the agent's `rank_start`, the arguments and the
environment that a rank gets, the rank's own parser, `_init_group` and the negotiation of the hop. Pretend: discovery, the
process that `rank_start` would start, the network between the two (one loopback connection), the card (`faultnet.Port`,
which does not packetise), and the model: `step` moves what a model would and checks every byte that a rank is handed.

"registers nothing" is what the Mac did on 2026-12-23: the device opened and refused every registration.
"""
import array
import json
import os
import random
import threading
import types
from unittest import mock

import pytest

import faultnet
from omarchy_cluster import agent, cli, melon_pair, rank
from omarchy_cluster import roce_distributed as rd
from omarchy_cluster import roce_transport as rt
from omarchy_cluster.cli import _launch_rank_via_agent as LAUNCH  # Serve puts a stub in its place
from test_melon_pair import machines, pair
from test_serve_ring_links import GB, Serve

SIDES = ("mac", "linux")  # in rank order, and the order of the two ends of the pretend cable
STEPS = 7
REASON = {"no driver": "no RoCE shim available", "registers nothing": "shim register failed: -1",
          "no address": "no RoCEv2 GID entry", "queue pair": "the port is not active", "cable out": "the port is not active"}
AT_ONE_END = ("no driver", "registers nothing", "no address")  # an end sees these without the other one
FAULTS = [(fault, ends) for fault in REASON for ends in ((SIDES,) if fault == "cable out" else (("mac",), ("linux",), SIDES))]


def step(g, number, world, seed, k):
    """A hidden state from rank 1, which has the first layers, to rank 0; what each rank says to both; and the sum that a
    tensor-parallel layer makes. An even count of floats: the two-rank group takes an odd one only as an MLX array."""
    rng = random.Random(seed * 7919 + k)
    hidden = rng.randbytes(rng.choice(faultnet.SIZES))
    if number == 1:
        g.send(hidden, 0)
    else:
        assert bytes(g.recv_like(bytearray(len(hidden)), 1)) == hidden, "rank 0 was handed other bytes in step %d" % k
    said = [bytes([k, r]) * 8 for r in range(world)]
    assert bytes(g.all_gather(said[number])) == b"".join(said), "rank %d: the gather of step %d is wrong" % (number, k)
    parts = [[float(rng.randrange(-999, 999)) for _ in range(2 * rng.randrange(1, 400))]]
    parts.append([float(rng.randrange(-999, 999)) for _ in parts[0]])
    total = array.array("f")
    total.frombytes(bytes(g.all_sum(array.array("f", parts[number]))))
    assert list(total) == [a + b for a, b in zip(*parts)], "rank %d: the sum of step %d is wrong" % (number, k)


class Card(faultnet.Port):
    fault = None

    def register(self, size):
        if self.fault == "registers nothing":
            raise rt.RoceUnavailable(REASON[self.fault])
        super().register(size)

    def gid(self, port=1, index=0):
        return super().gid(port, index) if self.fault != "no address" or index == 0 else None


class Lab:
    """The pair as one `melon_pair` command starts it. The cable outlives the runs over it."""

    def __init__(self, tmp_path, monkeypatch, transport, path_mtu=1024):
        self.monkeypatch, self.pair, self.cable = monkeypatch, pair(path_mtu=path_mtu), faultnet.Cable()
        self.commands, self.cards, self.socks, self.dialled = [], [], [], {}
        serve = Serve(tmp_path, monkeypatch)
        serve.nodes = {end["node"]: {"name": end["node"], "ip": end["lan_ip"], "port": 8025, "facts": {
            "os": system, "memory_free_bytes": 64 * GB, "memory_total_bytes": 64 * GB,
            "interfaces": [{"name": "eth0", "ips": [{"ip": end["lan_ip"], "prefix": 24}]}]}}
            for end, system in ((self.pair["mac"], "macOS 26.6.2"), (self.pair["linux"], "Linux"))}
        monkeypatch.setattr(cli, "_launch_rank_via_agent", LAUNCH)
        monkeypatch.setattr(cli, "_read_local_token", lambda: "t")
        monkeypatch.setattr(cli.client, "urlopen", self._agent)
        argv = melon_pair.serve_argv(self.pair, serve.model, "8,4", transport)
        cli.main(argv[argv.index("serve"):])
        self.configs = [self._config(*command) for command in self.commands]

    def _agent(self, request, timeout):
        """POST /v1/rank/start, answered by the agent's own code."""
        assert request.full_url.endswith("/v1/rank/start")

        def popen(command, env=None, **kw):
            self.commands.append((command, env))
            return types.SimpleNamespace(pid=1000 + len(self.commands))
        with mock.patch.object(agent.subprocess, "Popen", popen):
            answer = json.dumps(agent.rank_start(json.loads(request.data))).encode()
        return mock.MagicMock(__enter__=lambda s: types.SimpleNamespace(read=lambda: answer))

    def _config(self, command, env):
        """What the rank's own command line and environment come to."""
        got = []

        def keep(*args, dist_cfg=None, **kw):
            got.append(dist_cfg)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(rank, "serve_engine", keep), \
                mock.patch.object(rank, "rank1_worker", keep), mock.patch.object(rank, "_raise_nofile", lambda: None):
            rank.main(command[command.index("omarchy_cluster.rank") + 1:])
        return dict(got[0], max_bytes=1024)  # not the 16 MiB of a rank: then a step's larger payloads take several chunks

    def start(self, fault=None, ends=()):
        """Both ranks come up as `rank` does it. Returns what each got: its group, or the error it ended with."""
        self.cable.up = fault != "cable out"
        self.cable.refuse = {SIDES.index(end) for end in ends} if fault == "queue pair" else set()
        cards = [Card(self.cable, side, qp=101 + side, local_ip=self.pair[SIDES[side]]["roce_ip"]) for side in (0, 1)]
        cards[0].peer, cards[1].peer = cards[1], cards[0]
        for card, end in zip(cards, SIDES):
            card.open()
            card.fault = fault if end in ends else None
        dialler, listener = faultnet.tcp_pair()
        socks, got = (listener, dialler), [None, None]
        self.cards, self.socks = [c for c in cards if c.fault != "no driver"], list(socks)
        me = threading.local()

        def bootstrap(number, host, port, wait_s=60.0):
            self.dialled[number] = (host, port)
            return socks[number]

        def come_up(number):
            me.card = None if cards[number].fault == "no driver" else cards[number]
            mx = types.SimpleNamespace(distributed=types.SimpleNamespace(send=None, recv_like=None, all_gather=None, all_sum=None))
            try:
                got[number] = rank._init_group(mx, self.configs[number], world=2)[0]
            except Exception as e:  # noqa: BLE001 - the test looks at it
                got[number] = e
        with mock.patch.object(rd, "_open_bootstrap_socket", bootstrap), mock.patch.object(rt, "load_shim", lambda: me.card):
            threads = [threading.Thread(target=come_up, args=(number,), daemon=True) for number in (0, 1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
        assert None not in got, "a rank never came up and never gave up"
        return got

    def run(self, groups, seed=1):
        """The ranks do their steps and end. Returns how far each got and how it ended."""
        with mock.patch.object(faultnet, "step", step):
            return faultnet.summary(faultnet.run(types.SimpleNamespace(world=2, groups=groups), STEPS, seed))

    def left_open(self):
        return [c for c in self.cards if not c.closed], [s for s in self.socks if s.fileno() != -1]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return lambda transport="auto", **kw: Lab(tmp_path, monkeypatch, transport, **kw)


def test_rank_processes_import_from_the_checked_checkout(lab):
    run = lab()
    for side, (command, env) in zip(SIDES, run.commands):
        assert command[0] == run.pair[side]["python"]
        assert env["PYTHONPATH"] == run.pair[side]["src"]


def kinds(groups):
    return [getattr(g, "transport_name", g) for g in groups]


WHOLE = [(STEPS, "done")] * 2


@pytest.mark.parametrize("transport", ["auto", "roce"])
def test_the_command_brings_both_ranks_up_over_roce_with_the_settings_of_the_pair_file(lab, transport):
    it = lab(transport, path_mtu=4096)
    pythons = [command[0] for command, _ in it.commands]
    assert pythons == [it.pair["mac"]["python"], it.pair["linux"]["python"]]
    assert ["MELONDMA_LOCAL_IP" in env for _, env in it.commands] == [True, False]
    groups = it.start()
    assert kinds(groups) == ["rocev2"] * 2
    assert it.dialled == {0: ("0.0.0.0", 19490), 1: (it.pair["mac"]["lan_ip"], 19490)}  # they meet over the LAN
    assert [card.connect_args["mtu"] for card in it.cards] == [rt.MTU_ENUM[4096]] * 2
    assert it.run(groups) == WHOLE and min(it.cable.writes) > 0
    assert it.left_open() == ([], [])


@pytest.mark.parametrize("fault, ends", FAULTS, ids=lambda v: v if isinstance(v, str) else "+".join(v))
def test_with_auto_a_fault_at_either_end_puts_both_ranks_on_the_lan_and_the_run_is_whole(lab, fault, ends):
    it = lab("auto")
    groups = it.start(fault, ends)
    assert kinds(groups) == ["tcp"] * 2
    assert it.left_open()[0] == []  # the end whose card was fine has given it back
    assert it.run(groups) == WHOLE and it.cable.writes == [0, 0]
    assert it.left_open() == ([], [])


@pytest.mark.parametrize("fault, ends", FAULTS, ids=lambda v: v if isinstance(v, str) else "+".join(v))
def test_with_roce_the_same_fault_ends_both_ranks_and_each_names_the_cause(lab, fault, ends):
    it = lab("roce")
    for error in it.start(fault, ends):
        assert isinstance(error, rt.RoceUnavailable) and REASON[fault] in str(error)
    assert it.left_open() == ([], [])


@pytest.mark.parametrize("fault, ends", [f for f in FAULTS if f[0] != "cable out"], ids=lambda v: v if isinstance(v, str) else "+".join(v))
def test_check_names_the_end_whose_card_would_not_do_for_a_rank(fault, ends):
    """By the `here` of each end. A queue pair that is refused shows only when the two ends connect, which `check` does not do.
    The cable is not in this test: `here` does not see it."""
    both, said = pair(), {}
    for end in SIDES:
        card = Card(faultnet.Cable(), 0, local_ip=both[end]["roce_ip"])
        card.open()
        card.fault = fault if end in ends else None
        result = melon_pair.here(both[end]["roce_ip"], shim_loader=lambda: None if card.fault == "no driver" else card)
        assert result["ok"] == (end not in ends or fault not in AT_ONE_END)
        said[end] = (0 if result["ok"] else 1, json.dumps(result), "")
    failed = {row["side"] for row in melon_pair.check(both, machines(**said)) if row["status"] == melon_pair.FAIL}
    assert failed == (set() if fault == "queue pair" else set(ends))


@pytest.mark.parametrize("end", SIDES)
@pytest.mark.parametrize("when", ["first", "middle", "last"])
def test_a_link_lost_in_a_run_ends_both_ranks_and_the_same_command_starts_again_on_what_is_left(lab, end, when):
    it, side = lab("auto"), SIDES.index(end)
    assert it.run(it.start()) == WHOLE
    writes = it.cable.writes[side]
    it.cable.cut(side, {"first": 0, "middle": writes // 2, "last": writes - 1}[when])
    ended = it.run(it.start())
    assert ended[side][1] == "error" and {how for _, how in ended} <= {"error", "done"}  # and no rank had a wrong byte
    assert it.left_open() == ([], [])

    groups = it.start("cable out")
    assert kinds(groups) == ["tcp"] * 2 and it.run(groups) == WHOLE
    it.cable.mend()
    groups = it.start()
    assert kinds(groups) == ["rocev2"] * 2 and it.run(groups) == WHOLE
    assert it.left_open() == ([], [])


def test_with_roce_a_lost_link_does_not_become_a_run_over_the_lan(lab):
    it = lab("roce")
    it.cable.cut(0, 5)
    assert "error" in [how for _, how in it.run(it.start())]
    assert all(isinstance(error, rt.RoceUnavailable) for error in it.start("cable out"))
    it.cable.mend()
    assert it.run(it.start()) == WHOLE
