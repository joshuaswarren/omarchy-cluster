"""End to end on the four-node cluster of tests/hetero.py, with every link
up: discovery, the probe, the route table, the link check, the ring the
planner forms, a payload round that ring on each hop's own transport (the
tb_xdma cable, RDMA, TCP), a file over the cable, and a joint request whose
KV hop rides the RDMA route the probe pinned. What is real and what is
pretend is listed at the top of tests/hetero.py: no hardware is involved."""
import hashlib
import json
import os

import pytest

from conftest import cfg_for
from hetero import LAN, ROCE, TB_BOLT, TB_BRIDGE, WIFI_M5, Cluster, Relay, lap, ring_edges
from omarchy_cluster import cli, hub, joint_engine as je, link_discovery as ld, planner, probe, roce_transport
from omarchy_cluster import tbxdma_transport as tbx
from test_tbxdma_transport import Bg

BOLT, FAST, BRIDGE = ("m2max", "m5"), ("spark", "studio"), ("m5", "studio")
NAMES = ["m2max", "m5", "spark", "studio"]


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def pair_of(links, names):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == set(names))


def test_discovery_finds_the_four_nodes_and_talks_to_each_on_its_fastest_address_that_answers(cluster):
    nodes = cluster.discover()
    assert sorted(nodes) == NAMES and all(d["facts"] for d in nodes.values())
    assert {n: d["source"] for n, d in nodes.items()} == {"studio": "local", "spark": "mdns", "m5": "mdns",
                                                          "m2max": "mdns"}
    # from studio: spark over the 100GbE cable, the two laptops over the LAN (their Thunderbolt ports name no speed)
    assert {n: d["ip"] for n, d in nodes.items()} == {"studio": ROCE["studio"], "spark": ROCE["spark"],
                                                      "m5": LAN["m5"], "m2max": LAN["m2max"]}
    assert all(d["port"] == 8025 for d in nodes.values())
    assert nodes["m5"]["facts"]["thunderbolt"]["device_peers"] == {"/dev/tb_xdma0": nodes["m2max"]["facts"][
        "thunderbolt"]["local_uuids"][0]}
    assert nodes["studio"]["facts"]["thunderbolt"] == {"local_uuids": [], "peers": [], "device_peers": {}}


def test_the_probe_measures_every_route_and_pins_each_pair_to_its_best_link(cluster, tmp_path):
    nodes, links = cluster.probe()
    assert [(p["a"], p["b"]) for p in links["pairs"]] == [
        BOLT, ("m2max", "spark"), ("m2max", "studio"), ("m5", "spark"), BRIDGE, FAST]
    assert [len(p["routes"]) for p in links["pairs"]] == [8, 4, 6, 8, 12, 6]  # every interface against every other
    pins = {(p["a"], p["b"]): p["pinned"] for p in links["pairs"]}
    assert {k: (r["a_ip"], r["b_ip"], probe.measured_gbps(r)) for k, r in pins.items()} == {
        BOLT: (TB_BOLT["m2max"], TB_BOLT["m5"], 18.0),
        ("m2max", "spark"): (LAN["m2max"], LAN["spark"], 2.5),
        ("m2max", "studio"): (LAN["m2max"], LAN["studio"], 2.5),
        ("m5", "spark"): (LAN["m5"], LAN["spark"], 2.5),
        BRIDGE: (TB_BRIDGE["m5"], TB_BRIDGE["studio"], 14.0),
        FAST: (ROCE["spark"], ROCE["studio"], 12.3)}
    assert {k: (r["thunderbolt"], r["rdma_capable"], r["link_class"]) for k, r in pins.items()} == {
        BOLT: (True, False, "cable"), ("m2max", "spark"): (False, False, "network"),
        ("m2max", "studio"): (False, False, "network"), ("m5", "spark"): (False, False, "network"),
        BRIDGE: (True, False, "cable"), FAST: (False, True, "network")}
    assert {k: probe.link_label(r) for k, r in pins.items()} == {
        BOLT: "cable — fastest", ("m2max", "spark"): "network — fast", ("m2max", "studio"): "network — fast",
        ("m5", "spark"): "network — fast", BRIDGE: "cable — fastest", FAST: "network — fastest"}
    # each direction was measured on its own: the 100GbE link is not the same speed both ways
    assert (pins[FAST]["gbps_a2b"], pins[FAST]["gbps_b2a"]) == (15.27, 12.3)
    # iperf3 between two Linux nodes that have it, the built-in sender and sink when a Mac on macOS is one end
    assert {k: r["method"] for k, r in pins.items()} == {
        BOLT: "iperf3", ("m2max", "spark"): "iperf3", ("m2max", "studio"): "builtin-tcp", ("m5", "spark"): "iperf3",
        BRIDGE: "builtin-tcp", FAST: "builtin-tcp"}
    # RDMA: one route in the cluster has both ends on an active port, and it earned its numbers by a transfer each way
    verified = [r for p in links["pairs"] for r in p["routes"] if r.get("roce_verify")]
    assert [(r["a_ip"], r["b_ip"], r["roce_verify"], r["latency_us"], r["path_mtu"]) for r in verified] == [
        (ROCE["spark"], ROCE["studio"], "verified", 6.96, 1024)]
    assert roce_transport.prefer_roce(pins[FAST]) and not any(roce_transport.prefer_roce(r) for k, r in pins.items()
                                                              if k != FAST)
    calls = [path for _, path in cluster.calls]
    assert [calls.count("/v1/roce-" + step) for step in ("listen", "arm", "recv", "go")] == [2, 2, 2, 2]
    assert not any(os.listdir(cluster.kv_dir(n)) for n in ("spark", "studio"))  # the verify files are gone again
    # Wi-Fi answered and was left unmeasured: the pair has a wired route
    wifi = [r for r in pair_of(links, ("m5", "spark"))["routes"] if r["a_ip"] == WIFI_M5 and r["b_ip"] == LAN["spark"]]
    assert [(r["media"], r["eligible_for_decode"], r["rtt_tcp_ms"], r["gbps_a2b"]) for r in wifi] == [
        ("wifi", False, 2.35, None)]
    # tb_xdma: one pair holds a device on each end, with matching parameters, and a cable between the two
    assert {(p["a"], p["b"]): (p["tb_xdma"]["eligible"], p["tb_xdma"]["cabled"]) for p in links["pairs"]} == {
        BOLT: (True, True), ("m2max", "spark"): (False, None), ("m2max", "studio"): (False, None),
        ("m5", "spark"): (False, None), BRIDGE: (False, None), FAST: (False, None)}
    # the table survives its file, prints, and draws
    path = probe.save_links(links, str(tmp_path / "links.json"))
    assert probe.load_links(path) == json.loads(json.dumps(links))
    table = cli.links_table(links)
    assert " * wired  enp1s0f0np0:10.77.0.2       -> en24:10.77.0.1        15.27/12.30 Gb/s  rtt 0.12/0.12 ms  " \
           "decode-ok  RDMA-verified  PINNED  network — fastest" in table
    assert " * wired  thunderbolt0:169.254.10.2    -> thunderbolt0:169.254.10.1     18.00/18.00 Gb/s  " \
           "rtt 0.20/0.20 ms  decode-ok  TB  PINNED  cable — fastest" in table
    assert "  tb_xdma: eligible (both ends have a tb_xdma link); cabled to each other (/dev/tb_xdma0, /dev/tb_xdma0)" \
        in table
    assert sorted((e["a"], e["b"], e["media"], e["gbps_a2b"]) for e in hub.topology_links(links)) == [
        ("m2max", "m5", "wired", 18.0), ("m2max", "spark", "wired", 2.5), ("m2max", "studio", "wired", 2.5),
        ("m5", "spark", "wired", 2.5), ("m5", "studio", "wired", 14.0), ("spark", "studio", "wired", 15.27)]
    assert ld.check(nodes, links)["ready"]


def test_a_token_goes_round_the_ring_on_each_hops_own_transport(cluster):
    nodes, links = cluster.probe()
    order = planner.order_ring_by_links(sorted(nodes), links)
    # the one ring that uses all three fast links: the cable, the bridge to studio, the 100GbE link, and the LAN home
    assert ring_edges(order) == {frozenset(p) for p in (BOLT, BRIDGE, FAST, ("m2max", "spark"))}
    assert sorted(planner.ring_hops(links, order)) == [2.5, 12.3, 14.0, 18.0]
    assert planner.ring_bottleneck(links, order) == 2.5
    relay = Relay(cluster, links)
    try:
        for ring in (order, order[::-1]):  # both ways round: every link carries each kind in each direction
            token = os.urandom(300000)
            back, hops = relay.ring(ring, token, "bulk")
            assert back == lap(ring, token)
            assert {frozenset((h["src"], h["dst"])): h["path"] for h in hops} == {
                frozenset(BOLT): "tb_xdma", frozenset(BRIDGE): "tcp", frozenset(FAST): "tcp",
                frozenset(("m2max", "spark")): "tcp"}
            token = os.urandom(6000)  # an activation's worth: it pays for latency, not for bandwidth
            back, hops = relay.ring(ring, token, "hop")
            assert back == lap(ring, token)
            assert {frozenset((h["src"], h["dst"])): h["path"] for h in hops} == {
                frozenset(BOLT): "tcp", frozenset(BRIDGE): "tcp", frozenset(FAST): "rocev2",
                frozenset(("m2max", "spark")): "tcp"}
            assert not any(h["fell_from"] for h in relay.log)
        bolt = relay.pair(*BOLT)
        # each end chose the device sysfs places at the other's id, and the nonce probe confirmed the cable
        assert bolt.notes == {n: "/dev/tb_xdma0: sysfs says this cable ends at the peer" for n in BOLT}
        assert all(link.tb_ok and link.tb_reason == "in use" for link in bolt.links.values())
        assert bolt.control["a_ip"] == LAN["m2max"]  # the link's TCP channel rides the LAN, not the cable
        stats = [bolt.links[n].stats for n in BOLT]
        assert [(s["tb_messages"], s["tb_failures"], s["resyncs"]) for s in stats] == [(1, 0, 0), (1, 0, 0)]
        assert all(s["tb_bytes"] > 300000 for s in stats)
        # a burst is 16 frames and its sentinel, with at most one sentinel still unread: far inside the 128 posted
        assert all(d.overrun_errors == d.crc_errors == 0 and 16 <= d.high_water <= 18
                   for d in cluster.devices.values())
        # every other pair has a link too and it never asked for a device
        assert all(link.device is None and link.tb_reason == "no local tb_xdma device"
                   for key, pair in relay.pairs.items() if key != frozenset(BOLT) for link in pair.links.values())
        # an RDMA hop larger than the registered buffer goes as several framed chunks
        big = os.urandom((3 << 20) // 2)
        got, rec = relay.hop("studio", "spark", big, "hop")
        assert got == big and rec["path"] == "rocev2"
        assert not any(os.listdir(cluster.kv_dir(n)) for n in NAMES)
    finally:
        relay.close()


def test_a_file_crosses_the_cable_with_its_digest_confirmed(cluster, tmp_path, monkeypatch):
    monkeypatch.setattr(tbx, "FILE_PART", 400000)
    relay = Relay(cluster, cluster.probe()[1])
    try:
        src, dst = tmp_path / "slot.bin", tmp_path / "got" / "slot.bin"
        dst.parent.mkdir()
        src.write_bytes(os.urandom(1000003))
        pair = relay.pair(*BOLT)
        receiving = Bg(tbx.recv_file, pair.links["m5"], str(dst))
        sent = tbx.send_file(pair.links["m2max"], str(src))
        got = receiving.result(120)
        assert dst.read_bytes() == src.read_bytes() and os.listdir(dst.parent) == ["slot.bin"]
        assert sent["sha256"] == got["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
        assert (sent["bytes"], sent["sha_verified"], sent["path"], got["path"]) == (1000003, True, "tb_xdma", "tb_xdma")
    finally:
        relay.close()


def test_a_joint_request_moves_its_kv_over_the_rdma_route_the_probe_pinned(cluster, llama_pair, monkeypatch, capsys):
    """Prefill on spark, decode on studio: the engine is handed the pinned route by the same code serve uses, and
    the slot file crosses by RDMA WRITE. The two llama-servers are conftest's fakes, with real HTTP."""
    prefill, decode = llama_pair
    cli.main(["probe", "--seconds", "0.01"])  # writes the table where serve reads it
    assert "wrote " + probe.links_path() in capsys.readouterr().out
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "studio")
    argv = cli._rdma_route_argv("%s:8025" % ROCE["spark"])
    assert argv[0] == "--rdma-route"
    route = json.loads(argv[1])
    assert (route["a_ip"], route["b_ip"], route["local_ip"]) == (ROCE["spark"], ROCE["studio"], ROCE["studio"])
    assert (route["latency_us"], route["path_mtu"], route["roce_verify"]) == (6.96, 1024, "verified")
    assert cli._rdma_route_argv("%s:8025" % LAN["m5"]) == []  # no RDMA route to a node that has no such port
    calls = cluster.wire_joint(monkeypatch, route, prefill.slot_dir)
    prefill.kv_bytes = os.urandom(700000)  # more than one ring slot: the hop streams it in chunks
    cfg = cfg_for(prefill, decode, prefill_kv=je.AgentKv(ROCE["spark"], 8025), rdma_route=route)

    def http(name, src, dst, timeout=600.0):  # the agent's HTTP path, which a healthy RDMA hop never takes
        raise AssertionError("the hop left RDMA")

    out = je.joint_generate(cfg, {"prompt": "hi", "max_tokens": 4}, transport=http)
    assert "error" not in out and out["telemetry"]["transport"] == "rocev2"
    assert out["telemetry"]["kv_bytes"] == 700000
    with open(os.path.join(decode.slot_dir, "joint-kv.bin"), "rb") as f:
        assert f.read() == prefill.kv_bytes
    assert prefill.events[:2] == ["completion", "save"] and "restore" in decode.events
    # the second request reuses the armed link: no new arm, one more go
    prefill.kv_bytes = os.urandom(123457)
    out = je.joint_generate(cfg, {"prompt": "again", "max_tokens": 4}, transport=http)
    assert out["telemetry"]["transport"] == "rocev2" and calls == ["arm", "go", "go"]
    with open(os.path.join(decode.slot_dir, "joint-kv.bin"), "rb") as f:
        assert f.read() == prefill.kv_bytes
