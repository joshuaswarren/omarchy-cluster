"""serve picks every rank's ring address from the route table, for any number of ranks.

Three machines in a row on two cables (``big`` - ``mid`` - ``lap``) and a wired network all three are on. The
table below is what ``probe`` pins for them once each cable has a network of its own: the cable for the two
cabled pairs, the network for the two ends. Before this, three ranks or more took each node's first address,
which is the network, and a row of cabled machines never used its cables unless every address was given by
hand.

One hostfile serves two backends that dial in opposite directions (read from their sources, see
``cli._ring_diallers``): in the upstream MLX ring rank r dials rank r+1 and the last dials rank 0; in
``PipelineGroup`` rank r dials rank r-1 and nothing wraps. ``dials()`` below is that rule, written out again
here, and ``reaches()`` is the route table read as "who can reach which address": every test starts ranks
through ``cmd_serve`` and then checks that each dial the backend will make lands on an address its rank can
reach. Nothing here opens a socket to another machine or runs a rank; no machine has run this selection.
"""
import argparse
import json

import pytest

from omarchy_cluster import cli, llamacpp_engine, probe

GB = 10 ** 9
LAN = {"big": "10.20.10.109", "mid": "10.20.10.218", "lap": "10.20.10.244", "far": "10.20.10.9"}
CABLE = {("big", "mid"): ("10.78.0.2", "10.78.0.1"), ("mid", "lap"): ("169.254.200.1", "169.254.30.1")}


def node(name, *cable_ips):
    ifaces = [{"name": "eth0", "ips": [{"ip": LAN[name], "prefix": 24}]}]
    ifaces += [{"name": "thunderbolt%d" % i, "thunderbolt": True, "ips": [{"ip": ip, "prefix": 16}]}
               for i, ip in enumerate(cable_ips)]
    return {"name": name, "ip": LAN[name], "port": 8025,
            "facts": {"os": "Linux", "memory_free_bytes": 64 * GB, "memory_total_bytes": 64 * GB, "interfaces": ifaces}}


def nodes():
    return {"big": node("big", "10.78.0.2"), "mid": node("mid", "169.254.200.1", "10.78.0.1"),
            "lap": node("lap", "169.254.30.1"), "far": node("far")}


def route(a, a_ip, b, b_ip, gbps):
    return {"a_node": a, "a_ip": a_ip, "b_node": b, "b_ip": b_ip, "gbps_a2b": gbps, "gbps_b2a": gbps,
            "rtt_tcp_ms": 0.2, "eligible_for_decode": True}


def pair(a, b, cable=True):
    """The pair as probed: its wired route always, its cable when it has one and ``cable`` is set; the fastest
    is pinned."""
    routes = [route(a, LAN[a], b, LAN[b], 2.3)]
    ends = CABLE.get((a, b)) if cable else None
    if ends:
        routes.append(route(a, ends[0], b, ends[1], 8.8))
    return {"a": a, "b": b, "routes": routes, "pinned": probe.pin_pair(routes)}


def table(cables=True):
    return {"generated": "by hand", "pairs": [pair("big", "mid", cables), pair("mid", "lap", cables),
                                              pair("big", "lap")]}


def reaches(links, all_nodes):
    """{(node, ip)}: an address a node can dial. Its own, and the other end of a route that carried traffic."""
    out = {(name, a["ip"]) for name, n in all_nodes.items() for i in n["facts"]["interfaces"] for a in i["ips"]}
    for p in (links or {}).get("pairs", []):
        for r in p["routes"]:
            if probe.measured_gbps(r) > 0:
                out |= {(r["a_node"], r["b_ip"]), (r["b_node"], r["a_ip"])}
    return out


def dials(world, transport):
    """[(dialling rank, rank whose hostfile address it dials)] for the backend that transport starts."""
    if transport == "mlx-ring":  # mlx/distributed/ring/ring.cpp: connect_to = (rank + 1) % size
        return [(r, (r + 1) % world) for r in range(world)]
    return [(r, r - 1) for r in range(1, world)]  # roce_distributed.connect_pipeline_group: hosts[rank - 1]


def make_model(tmp_path, layers=12):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": layers, "hidden_size": 64,
                                               "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}))
    (d / "model.safetensors").write_bytes(b"\0" * (layers * 1000))
    return str(d)


class Serve:
    """cmd_serve with the agents, the gateway and the stored table stubbed: what it asks to be started."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path, self.monkeypatch = tmp_path, monkeypatch
        self.nodes = nodes()
        self.started, self.state, self.stored = [], {}, None
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: self.nodes)
        monkeypatch.setattr(cli, "_launch_rank_via_agent", self._launch)
        monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, n: self.state.update(engine=engine))
        monkeypatch.setattr(llamacpp_engine, "wait_http", lambda *a, **k: None)
        monkeypatch.setattr(cli, "_answers", lambda ip, port: True)
        monkeypatch.setattr(cli, "cmd_stop", lambda args: None)  # a second serve in one test: nothing real to stop
        real = probe.load_links
        monkeypatch.setattr(probe, "load_links", lambda path=None: self.stored if path is None else real(path))
        self.here("far")
        self.model = make_model(tmp_path)

    def _launch(self, n, rank, model, layers, hostfile, args, facts_os):
        self.started.append({"node": n["name"], "rank": rank, "hostfile": json.loads(hostfile),
                             "engine": args.engine_url})
        return {"pid": 1000 + rank}

    def here(self, name):
        self.monkeypatch.setattr(cli.platform, "node", lambda: name)

    def file(self, links):
        path = self.tmp_path / "links-by-hand.json"
        path.write_text(json.dumps(links))
        return str(path)

    def run(self, order, transport=None, **kw):
        del self.started[:]
        env = ["OMARCHY_RANK_TRANSPORT=%s" % transport] if transport else []
        base = dict(model=self.model, engine="mlx", port=18020, max_concurrent=4, engine_port=18031,
                    python_mac="/usr/bin/true", python_linux="/usr/bin/true", rank_pythonpath=None, gpu_turn=0,
                    ctx=2048, links=None, no_decode=[], stages=None, nodes=",".join(order),
                    split=",".join([str(12 // len(order))] * len(order)), ring_ip=[], rank_env=env)
        base.update(kw)
        cli.cmd_serve(argparse.Namespace(**base))
        return [entry[0].split(":")[0] for entry in self.started[0]["hostfile"]]

    def engines(self):
        return [s["engine"].split("//")[1].split(":")[0] for s in self.started]

    def gateway(self):
        return self.state["engine"].split("//")[1].split(":")[0]

    def check(self, order, ring, links, transport):
        """Every dial the backend makes, every engine poll and the gateway's call land where they can be made."""
        can = reaches(links, self.nodes)
        own = {(name, ip) for name, ip in can if any(a["ip"] == ip for i in self.nodes[name]["facts"]["interfaces"]
                                                     for a in i["ips"])}
        assert all((order[r], ring[r]) in own for r in range(len(order))), "a rank listens at an address of its node"
        for frm, to in dials(len(order), transport or "mlx-ring"):
            assert (order[frm], ring[to]) in can, "rank %d (%s) cannot dial rank %d at %s" % (
                frm, order[frm], to, ring[to])
        for r in range(1, len(order)):
            assert (order[r], self.engines()[r]) in can, "rank %d cannot poll the engine at %s" % (r, self.engines()[r])
            assert (order[0], self.engines()[r]) in own


@pytest.fixture
def serve(tmp_path, monkeypatch):
    return Serve(tmp_path, monkeypatch)


# -- which rank dials which --

def test_the_two_backends_dial_in_opposite_directions():
    assert [cli._ring_diallers(3, r, "mlx-ring") for r in range(3)] == [[2, 1], [0, 2], [1, 0]]
    assert [cli._ring_diallers(3, r, "tcp") for r in range(3)] == [[1], [2, 0], [1]]
    assert cli._ring_diallers(3, 2, "roce") == [1] and cli._ring_diallers(3, 1, "auto") == [2, 0]
    for transport in ("mlx-ring", "tcp"):  # two ranks: each is the other's only neighbour
        assert [set(cli._ring_diallers(2, r, transport)) for r in range(2)] == [{1}, {0}]
    assert cli._ring_diallers(1, 0, "mlx-ring") == [] and cli._ring_diallers(1, 0, "tcp") == []
    for world in range(2, 7):  # the first choice is the rank the backend has dial this one
        for transport in ("mlx-ring", "tcp"):
            dialled_by = {to: frm for frm, to in dials(world, transport)}
            for rank in range(world):
                if rank in dialled_by:
                    assert cli._ring_diallers(world, rank, transport)[0] == dialled_by[rank]


# -- three machines in a row --

def test_a_row_of_three_rides_its_cables_with_no_address_given(serve):
    """PipelineGroup, ranks along the row: both hops on a cable, and nothing between the ends."""
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap"], "tcp")
    assert ring == ["10.78.0.2", "169.254.200.1", "169.254.30.1"]
    serve.check(["big", "mid", "lap"], ring, serve.stored, "tcp")
    assert serve.engines()[1:] == ["10.78.0.2", LAN["big"]]  # lap has no cable to big: it polls over the network


def test_the_mlx_ring_closes_the_row_over_the_network(serve):
    """The default backend. mid is dialled by big and lap by mid, on the cables; big is dialled by lap, the last
    rank, and the two ends share no cable."""
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap"])
    assert ring == [LAN["big"], "10.78.0.1", "169.254.30.1"]
    serve.check(["big", "mid", "lap"], ring, serve.stored, None)
    assert serve.engines()[1:] == ["10.78.0.2", LAN["big"]]


def test_before_the_table_was_used_three_ranks_were_all_on_the_network(serve):
    """What each node's first address gives, and still gives with no probe: it works, on 2.5 GbE."""
    ring = serve.run(["big", "mid", "lap"], "tcp")
    assert ring == [LAN["big"], LAN["mid"], LAN["lap"]]
    assert serve.engines()[1:] == [LAN["big"], LAN["big"]] and serve.gateway() == LAN["big"]


@pytest.mark.parametrize("transport", [None, "tcp", "auto", "roce"])
@pytest.mark.parametrize("order", [["big", "mid", "lap"], ["lap", "mid", "big"], ["mid", "big", "lap"],
                                   ["mid", "lap", "big"], ["big", "lap", "mid"], ["lap", "big", "mid"]])
def test_in_any_rank_order_every_dial_lands_on_an_address_its_rank_can_reach(serve, order, transport):
    serve.stored = table()
    serve.check(order, serve.run(order, transport), serve.stored, transport)


@pytest.mark.parametrize("transport", [None, "tcp"])
def test_with_the_cables_carrying_nothing_the_table_puts_the_ring_on_the_network(serve, transport):
    serve.stored = table(cables=False)
    ring = serve.run(["big", "mid", "lap"], transport)
    assert ring == [LAN["big"], LAN["mid"], LAN["lap"]]
    serve.check(["big", "mid", "lap"], ring, serve.stored, transport)


def test_a_cable_address_alone_would_not_do_for_the_engine(serve):
    """The reason every rank gets its own engine address: big's ring address is its end of the cable to mid, and
    lap, two machines along, has no route to that."""
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap"], "tcp")
    assert ("lap", ring[0]) not in reaches(serve.stored, serve.nodes)
    assert ("lap", serve.engines()[2]) in reaches(serve.stored, serve.nodes)


def test_the_gateway_calls_rank_zero_where_this_machine_reaches_it(serve):
    serve.stored = table()
    serve.here("lap")
    serve.run(["big", "mid", "lap"], "tcp")
    assert serve.gateway() == LAN["big"]  # not 10.78.0.2, the cable lap is not on
    serve.here("mid")
    serve.run(["big", "mid", "lap"], "tcp")
    assert serve.gateway() == "10.78.0.2"
    serve.here("big")
    serve.run(["big", "mid", "lap"], "tcp")
    assert serve.gateway() == "127.0.0.1"
    serve.here("far")  # a machine the table does not hold: big's first address that answers from here
    serve.run(["big", "mid", "lap"], "tcp")
    assert serve.gateway() == LAN["big"]


# -- more ranks, shared nodes --

def test_two_ranks_on_one_node_take_the_address_towards_the_next_machine(serve):
    serve.stored = table()
    order = ["big", "mid", "mid", "lap"]
    ring = serve.run(order, "tcp")
    # rank 1 (mid) is dialled by rank 2 on mid itself, so its other neighbour, big, decides
    assert ring == ["10.78.0.2", "10.78.0.1", "169.254.200.1", "169.254.30.1"]
    assert [s["hostfile"][i][0].split(":")[1] for s in serve.started[:1] for i in range(4)] == [
        "52100", "52100", "52101", "52100"]
    assert serve.engines()[1:] == ["10.78.0.2", "10.78.0.2", LAN["big"]]


def test_all_ranks_on_one_node_have_no_route_to_ask(serve):
    serve.stored = table()
    assert serve.run(["mid", "mid", "mid"], "tcp") == [LAN["mid"]] * 3


def test_four_ranks_with_one_node_the_table_does_not_hold(serve):
    """far joined after the probe: its hops use first addresses, the probed hops their routes."""
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap", "far"], "tcp")
    assert ring == ["10.78.0.2", "169.254.200.1", LAN["lap"], LAN["far"]]
    # far has no measured route to big: it is given big's first answering address, not the end of a cable
    assert serve.engines()[1:] == ["10.78.0.2", LAN["big"], LAN["big"]]


# -- a table named by hand, an address given by hand --

def test_a_links_file_named_by_hand_serves_three_ranks(serve):
    ring = serve.run(["big", "mid", "lap"], "tcp", links=serve.file(table()))
    assert ring == ["10.78.0.2", "169.254.200.1", "169.254.30.1"]
    assert serve.engines()[1:] == ["10.78.0.2", LAN["big"]]


def test_a_named_file_without_a_ring_pair_stops_before_any_rank_starts(serve):
    links = table()
    links["pairs"] = [p for p in links["pairs"] if {p["a"], p["b"]} != {"mid", "lap"}]
    with pytest.raises(SystemExit, match="has no probe for mid <-> lap"):
        serve.run(["big", "mid", "lap"], "tcp", links=serve.file(links))
    assert serve.started == []


def test_a_pair_with_no_route_that_carried_traffic_stops_before_any_rank_starts(serve):
    serve.stored = table()
    for r in serve.stored["pairs"][1]["routes"]:
        r["gbps_b2a"] = None
    serve.stored["pairs"][1]["pinned"] = None
    with pytest.raises(SystemExit, match="no route between .* carried traffic in both directions"):
        serve.run(["big", "mid", "lap"], "tcp")
    assert serve.started == []


def test_an_address_given_by_hand_wins_and_is_where_the_engine_is_reached(serve):
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap"], "tcp", ring_ip=["big=%s" % LAN["big"], "lap=10.9.9.9"])
    assert ring == [LAN["big"], "169.254.200.1", "10.9.9.9"]
    assert serve.engines()[1:] == [LAN["big"], LAN["big"]] and serve.gateway() == LAN["big"]


def test_one_ranks_own_transport_decides_its_address(serve):
    """--rank-env RANK:NAME=VALUE: a rank started on another transport is addressed by that transport's rule."""
    serve.stored = table()
    ring = serve.run(["big", "mid", "lap"],
                     rank_env=["OMARCHY_RANK_TRANSPORT=tcp", "0:OMARCHY_RANK_TRANSPORT=mlx-ring"])
    assert ring == [LAN["big"], "169.254.200.1", "169.254.30.1"]


# -- two ranks: as before --

@pytest.mark.parametrize("transport", [None, "tcp"])
def test_two_ranks_take_the_two_ends_of_their_pinned_route(serve, transport):
    serve.stored = table()
    assert serve.run(["big", "mid"], transport) == ["10.78.0.2", "10.78.0.1"]
    assert serve.engines()[1] == "10.78.0.2"
    assert serve.run(["lap", "mid"], transport) == ["169.254.30.1", "169.254.200.1"]
    assert serve.run(["lap", "big"], transport) == [LAN["lap"], LAN["big"]]
