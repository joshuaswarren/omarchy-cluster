"""The Studio to Spark 100GbE cable, by who has the Mac's card: what the probe finds, what a hop lands on, and what
is left when the card changes hands or the cable or the network goes.

On the Mac the card has one owner at a time (docs/m1-rdma.md). With Apple's Ethernet driver there is ``en24``
with an address, and no RDMA. With the MelonDMA dext there is RDMA and no interface: "the Mac-side RoCE endpoint
exists as a GID only". And there was a day it had neither, on a port where the Ethernet driver started and exited.
``hetero.py`` gives its Mac an RDMA interface with an address, which is Apple's own RDMA and not this card, so the
cluster below replaces that Mac's interfaces for each owner, read by the agent's own parser from what ``ifconfig``
prints.

Real here: that parser, discovery, the probe, the links table, check-links and the hop negotiation. Pretend: the
card (``faultnet.Port``), the hosts, and the network (loopback sockets).
"""
import itertools
import threading
from unittest import mock

import pytest

import faultnet
from hetero import LAN, ROCE, TB_BRIDGE, Cluster, status
from omarchy_cluster import cli, facts, link_discovery, planner, probe
from omarchy_cluster import roce_distributed as rd
from omarchy_cluster import roce_transport as rt

OWNERS = ("ethernet", "dext", "nobody")
IFCONFIG = """lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet %s netmask 0xffffff00 broadcast 192.168.2.255
\tmedia: autoselect (10Gbase-T <full-duplex,flow-control>)
en5: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tinet %s netmask 0xfffffffc broadcast 10.78.0.3
""" % (LAN["studio"], TB_BRIDGE["studio"])
EN24 = """en24: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet %s netmask 0xfffffffc broadcast 10.77.0.3
\tmedia: autoselect (100GBase-CR4 <full-duplex,flow-control>)
""" % ROCE["studio"]
PORTS = "Hardware Port: Ethernet\nDevice: en0\n\nHardware Port: Thunderbolt 1\nDevice: en5\n"


def mac_reports(owner):
    """(interfaces, mcdma) as the agent on the Mac reads them while ``owner`` has the card."""
    printed = {"ifconfig": IFCONFIG + (EN24 if owner == "ethernet" else ""), "networksetup": PORTS}
    with mock.patch.object(facts, "_run", lambda cmd, timeout=6: printed[cmd[0]]), \
            mock.patch.object(facts.platform, "system", lambda: "Darwin"), \
            mock.patch.object(facts.shutil, "which", lambda name: None):
        return facts.interfaces(), facts.mcdma()


class Pair(Cluster):
    """The four-node cluster with the Studio's card in one owner's hands."""
    card = "ethernet"

    def _refresh(self):
        super()._refresh()
        studio = self.facts["studio"]
        studio["interfaces"], studio["transports"]["mcdma"] = mac_reports(self.card)

    def give(self, owner):
        self.card = owner
        self._changed()

    def table(self):
        return self.probe()[1]

    def pinned(self, links=None):
        return planner.pinned_route(links or self.table(), "studio", "spark")

    def carried_by(self, route):
        """The link this route's addresses are on now, or None."""
        seg = route and self.segment(route["a_ip"], route["b_ip"])
        return seg.name if seg else None


@pytest.fixture
def pair(tmp_path, monkeypatch):
    return Pair(tmp_path).install(monkeypatch)


def hop(owner, cable_in=True, transport="auto", spark_shim=True):
    """The two ends bring one hop up. Returns (what each end got, its two sockets, its two ports, the cable)."""
    cable = faultnet.Cable()
    cable.up = cable_in
    ports = [faultnet.Port(cable, side, qp=100 + side, local_ip="169.254.0.%d" % (1 + side)) for side in (0, 1)]
    ports[0].peer, ports[1].peer = ports[1], ports[0]
    for port in ports:
        port.open()
    has = (owner == "dext", spark_shim)  # the Mac has verbs only through the dext
    dial, listen = faultnet.tcp_pair()
    got = [None, None]

    def end(side, sock):
        try:
            got[side] = rd._negotiate_hop(
                sock, side, transport=transport, parallel="pipeline", max_bytes=256, path_mtu=1024, gid_index=None,
                local_ip=None, timeout_s=30.0, shim_loader=lambda: ports[side] if has[side] else None,
                pipelined=True, wire_bf16=False, bcast=False, hello_wait_s=30.0)
        except Exception as e:  # noqa: BLE001 - looked at by the test
            got[side] = e

    threads = [threading.Thread(target=end, args=args, daemon=True) for args in ((0, listen), (1, dial))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "the hop never came up"
    return got, (listen, dial), [p for p, h in zip(ports, has) if h], cable


def exchange(ends):
    """One payload each way, of several chunks, checked at the other end."""
    for src, data in ((0, bytes(range(256)) * 4 + b"end"), (1, b"back" * 300)):
        out = {}
        t = threading.Thread(target=lambda: out.update(got=bytes(ends[1 - src].recv_like(bytearray(len(data)), src))),
                             daemon=True)
        t.start()
        ends[src].send(data, 1 - src)
        t.join(60)
        assert out.get("got") == data


# -- what the Mac's agent and the probe make of it --

def test_the_agent_reports_the_cards_interface_and_speed_only_while_the_ethernet_driver_has_it():
    speeds = {owner: {i["name"]: i["speed_mbps"] for i in mac_reports(owner)[0]} for owner in OWNERS}
    assert speeds["ethernet"] == {"en0": 10000, "en5": None, "en24": 100000}
    assert speeds["dext"] == speeds["nobody"] == {"en0": 10000, "en5": None}
    assert not any(i["rdma"] for owner in OWNERS for i in mac_reports(owner)[0])


# (who has the card, the cable, the network) -> (the link the pair is pinned to, what an "auto" hop over it lands on)
SELECTED = {
    ("ethernet", "in", "up"): ("100g", "tcp"),
    ("ethernet", "in", "down"): ("100g", "tcp"),
    ("ethernet", "out", "up"): ("lan", "tcp"),
    ("ethernet", "out", "down"): (None, None),
    ("dext", "in", "up"): ("lan", "rocev2"),  # the hop is arranged over the network and runs on the cable
    ("dext", "in", "down"): (None, None),     # the cable carries RDMA and there is nothing to arrange it over
    ("dext", "out", "up"): ("lan", "tcp"),
    ("dext", "out", "down"): (None, None),
    ("nobody", "in", "up"): ("lan", "tcp"),
    ("nobody", "in", "down"): (None, None),
    ("nobody", "out", "up"): ("lan", "tcp"),
    ("nobody", "out", "down"): (None, None),
}


def test_the_states_listed_are_all_there_are():
    assert set(SELECTED) == set(itertools.product(OWNERS, ("in", "out"), ("up", "down")))


@pytest.mark.parametrize("state", list(SELECTED), ids="-".join)
def test_each_state_is_pinned_to_the_link_that_carries_tcp_and_an_auto_hop_takes_rdma_when_both_ends_have_it(
        pair, state):
    owner, cable, network = state
    link, lands_on = SELECTED[state]
    pair.give(owner)
    if cable == "out":
        pair.unplug("100g")
    if network == "down":
        pair.unplug("lan")
    route = pair.pinned()
    assert pair.carried_by(route) == link
    if link is None:
        assert route is None
        return
    ends, socks, ports, wire = hop(owner, cable == "in")
    assert [e.transport_name for e in ends] == [lands_on] * 2
    exchange(ends)
    assert all(wire.writes) if lands_on == "rocev2" else wire.writes == [0, 0]
    for e in ends:
        e.close()
    assert all(s.fileno() == -1 for s in socks) and all(p.closed for p in ports)


@pytest.mark.parametrize("owner,cable_in,spark_shim", list(itertools.product(OWNERS, (True, False), (True, False))))
def test_a_hop_told_what_to_use_does_that_or_fails_on_both_ends_and_leaves_nothing_open(owner, cable_in, spark_shim):
    rdma = owner == "dext" and cable_in and spark_shim
    for transport, want in (("tcp", "tcp"), ("roce", "rocev2" if rdma else None),
                            ("auto", "rocev2" if rdma else "tcp")):
        ends, socks, ports, wire = hop(owner, cable_in, transport, spark_shim)
        if want is None:
            assert all(isinstance(e, rt.RoceUnavailable) for e in ends), ends
        else:
            assert [e.transport_name for e in ends] == [want] * 2, transport
            exchange(ends)
            for e in ends:
                e.close()
        assert all(s.fileno() == -1 for s in socks), transport
        # a hop told to use TCP never asks for the shim, so it has none to close
        assert transport == "tcp" or all(p.closed for p in ports), transport


# -- the card changing hands --

def test_when_the_dext_takes_the_card_the_stored_route_is_called_out_and_a_probe_moves_the_pair(pair):
    before = pair.table()
    assert pair.carried_by(pair.pinned(before)) == "100g"
    pair.give("dext")
    assert pair.carried_by(pair.pinned(before)) is None
    report = link_discovery.check(pair.discover(), before)
    assert status(report, "drift", ("studio", "spark")) == [link_discovery.FAIL]
    during = pair.table()
    assert pair.carried_by(pair.pinned(during)) == "lan"
    assert status(link_discovery.check(pair.discover(), during), "drift", ("studio", "spark")) == []
    # back to the Ethernet driver: the table from meanwhile still works, on the network, until the next probe
    pair.give("ethernet")
    assert pair.carried_by(pair.pinned(during)) == "lan"
    after = pair.table()
    assert pair.pinned(after) == pair.pinned(before)


def test_the_other_pairs_do_not_notice_who_has_the_card(pair):
    def others(links):
        return {(p["a"], p["b"]): p["pinned"] for p in links["pairs"] if {p["a"], p["b"]} != {"studio", "spark"}}

    built = others(pair.table())
    for owner in ("dext", "nobody", "ethernet"):
        pair.give(owner)
        assert others(pair.table()) == built


@pytest.mark.parametrize("owner", OWNERS)
def test_no_table_ever_names_an_rdma_route_for_this_card_so_the_joint_engine_stays_on_http(pair, monkeypatch, owner):
    """A limit, held here so that a change to it is seen. The probe finds routes by the addresses of interfaces and
    the dext leaves the Mac none, so ``--rdma-route`` is not passed though the hop above gets RDMA."""
    pair.give(owner)
    links = pair.table()
    entry = next(p for p in links["pairs"] if {p["a"], p["b"]} == {"studio", "spark"})
    assert not any(r["rdma_capable"] for r in entry["routes"])
    assert link_discovery.carriers(entry)["hop"] == "tcp"
    probe.save_links(links)
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "studio")
    for ip in (LAN["spark"], ROCE["spark"]):
        assert cli._rdma_route_argv("%s:8025" % ip) == []
