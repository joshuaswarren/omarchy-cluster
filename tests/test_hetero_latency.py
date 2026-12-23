"""The four-node cluster when one machine is slow to answer, filters a network, or comes back as another OS.

Studio (macOS) and Spark on 100GbE, an M5 and an M2 Max on one BoltLink cable, everything on a LAN: the pretend
cluster of ``hetero.py``, probed by the real ``probe`` and judged by the real ``check-links``. These are states
seen or expected on the lab machines that are not faults of a cable:

- a firewall that lets the agent's port through on the cable's network and drops the rest one way (seen on the
  M2 Max on 2026-12-23: its ufw allowed 8025/tcp on thunderbolt0 and nothing else inbound);
- a node whose agent answers later than a probe will wait;
- the M5 booted into macOS, where tb_xdma does not exist.

Every fault is put in at ``probe.post``, the one call a probe makes to an agent, or through ``Cluster.edit``.
"""
import os
import urllib.error

import pytest

from hetero import TB_BOLT, Cluster, Relay, detail, status
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import probe

CABLED = ("m5", "m2max")


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def pair_of(links, a, b):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == {a, b})


def on_cable_network(route):
    return {route["a_ip"], route["b_ip"]} == set(TB_BOLT.values())


# -- a firewall on the cable's network --

def firewall_into(cluster, monkeypatch, blocked_ip):
    """`blocked_ip` drops inbound connections to everything but its agent: a bandwidth test toward it finds no
    listener it can reach, while the liveness check (the agent's own port) still passes."""
    def post(ip, port, path, payload, timeout=60):
        if path == "/v1/iperf-client" and payload.get("ip") == blocked_ip:
            return {"ok": False}
        return cluster.post(ip, port, path, payload, timeout)

    monkeypatch.setattr(probe, "post", post)


def test_a_firewall_on_the_cables_network_costs_the_pair_its_ip_route_and_not_the_cable(cluster, monkeypatch):
    firewall_into(cluster, monkeypatch, TB_BOLT["m2max"])
    nodes, links = cluster.probe()
    pair = pair_of(links, *CABLED)
    over_cable = next(r for r in pair["routes"] if on_cable_network(r))
    assert over_cable["rtt_tcp_ms"] is not None  # alive: the agent's port answers there
    assert sorted(v is None for v in (over_cable["gbps_a2b"], over_cable["gbps_b2a"])) == [False, True]
    assert pair["pinned"] is not None and not on_cable_network(pair["pinned"])  # the LAN carries the pair
    report = ld.check(nodes, links)
    assert status(report, "direct-link", pair=CABLED) == ["fail"]
    assert "did not carry traffic both ways" in detail(report, "direct-link", pair=CABLED)[0]
    # tb_xdma does not use that network: the module's device is still there and the bulk can still ride it
    assert pair["tb_xdma"]["eligible"] is True and ld.carriers(pair)["bulk"] == "tb_xdma"
    relay = Relay(cluster, links)
    try:
        body = os.urandom(300000)
        got, record = relay.hop("m5", "m2max", body)
        assert got == body and record["path"] == "tb_xdma"
    finally:
        relay.close()
    # nobody else's links changed
    assert status(report, "rdma", pair=("studio", "spark")) == ["ok"] and status(report, "connected") == ["ok"]


# -- an agent slower than the probe's patience --

def slow_agent(cluster, monkeypatch, node, seconds):
    """`node`'s agent takes `seconds` to answer anything; a call that would wait less gets a timeout."""
    def post(ip, port, path, payload, timeout=60):
        if cluster.owner(ip) == node and seconds > timeout:
            raise urllib.error.URLError("timed out")
        return cluster.post(ip, port, path, payload, timeout)

    monkeypatch.setattr(probe, "post", post)


@pytest.mark.parametrize("late", ["m2max", "spark"])
def test_a_node_whose_agent_answers_too_late_is_left_out_and_the_rest_keep_their_links(cluster, monkeypatch, late):
    """A pair's liveness is timed from its first node (by name). The M2 Max is first in every pair it is in, so
    none of its routes is found alive. The Spark is second in its pairs with the two laptops: those routes are
    alive (the laptop's agent reached it) and then cannot be filled. Either way no route of the late node's is
    pinned, and nothing else moves."""
    nodes, calm = cluster.probe()
    slow_agent(cluster, monkeypatch, late, seconds=50.0)  # longer than any wait a probe has for an agent
    nodes, links = cluster.probe()
    for pair in links["pairs"]:
        if late in (pair["a"], pair["b"]):
            assert pair["pinned"] is None, (pair["a"], pair["b"])
            assert all(r["rtt_tcp_ms"] is None for r in pair["routes"]) == (pair["a"] == late)
        else:
            was = pair_of(calm, pair["a"], pair["b"])
            assert (pair["pinned"]["a_ip"], pair["pinned"]["b_ip"]) == (was["pinned"]["a_ip"], was["pinned"]["b_ip"])
            assert ld.carriers(pair) == ld.carriers(was)
    report = ld.check(nodes, links)
    for pair in links["pairs"]:
        if late in (pair["a"], pair["b"]):
            assert status(report, "route", pair=(pair["a"], pair["b"])) == ["fail"]
    assert status(report, "connected") == ["fail"]
    assert ld.format_report(report).splitlines()[-1].startswith("NOT AS DISCOVERED")


def test_an_agent_that_is_slow_but_inside_the_probes_patience_changes_nothing(cluster, monkeypatch):
    nodes, links = cluster.probe()
    before = {(p["a"], p["b"]): (p["pinned"]["a_ip"], p["pinned"]["b_ip"]) for p in links["pairs"]}
    slow_agent(cluster, monkeypatch, "m2max", seconds=9.0)  # under every wait a probe has for an agent
    nodes, again = cluster.probe()
    assert {(p["a"], p["b"]): (p["pinned"]["a_ip"], p["pinned"]["b_ip"]) for p in again["pairs"]} == before
    assert ld.format_report(ld.check(nodes, again, baseline=links)).splitlines()[-1] == "LINKS AS DISCOVERED"


# -- the M5 comes back as macOS --

def boot_m5_into_macos(cluster):
    def as_macos(facts):
        m5 = facts["m5"]
        m5["os"] = "macOS 26.6.2"
        m5["tools"] = {"iperf3": False}
        m5["transports"]["tb_xdma"] = {"available": False, "devices": [], "reason": "tb_xdma is a Linux kernel module"}
        m5["thunderbolt"] = {"local_uuids": [], "peers": [], "device_peers": {}}  # a macOS agent reports no bus
    cluster.edit(as_macos)


def test_the_m5_booted_into_macos_keeps_its_place_in_the_cluster_on_tcp(cluster):
    nodes, as_linux = cluster.probe()
    assert ld.carriers(pair_of(as_linux, *CABLED))["bulk"] == "tb_xdma"
    boot_m5_into_macos(cluster)
    nodes, links = cluster.probe()
    pair = pair_of(links, *CABLED)
    assert pair["tb_xdma"]["eligible"] is False and pair["tb_xdma"]["cabled"] is None  # cannot be told from here
    assert ld.carriers(pair) == {"hop": "tcp", "bulk": "tcp"}
    assert pair["pinned"] is not None and pair["pinned"]["method"] == "builtin-tcp"  # no iperf3 against a Mac
    report = ld.check(nodes, links)
    assert status(report, "connected") == ["ok"] and "fail" not in status(report, "route")
    relay = Relay(cluster, links)
    try:
        body = os.urandom(300000)
        got, record = relay.hop("m5", "m2max", body)
        assert got == body and record["path"] == "tcp"
    finally:
        relay.close()
    # held against the table from when it ran Linux, the change is named
    against = ld.check(nodes, links, baseline=as_linux)
    assert "fail" in status(against, "baseline", pair=CABLED)
    assert ld.format_report(against).splitlines()[-1].startswith("NOT AS DISCOVERED")
