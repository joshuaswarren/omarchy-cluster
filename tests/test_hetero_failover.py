"""Faults put on the four-node cluster of tests/hetero.py while payloads
move, and what it takes to carry on. A fault on a fast link (the tb_xdma
cable, the RDMA path) must cost that link and nothing else: the payload
arrives once and intact on TCP, in bounded time. A route or a node that goes
must end in an error, not a hang, and the next probe must leave a table the
remaining links can serve. What is pretend is listed at the top of
tests/hetero.py: no hardware is involved."""
import json
import os
import random
import shutil
import time

import pytest

from conftest import cfg_for
from hetero import LAN, ROCE, Cluster, HopFailed, Relay, detail, lap, ring_edges, status
from omarchy_cluster import cli, hub, joint_engine as je, link_discovery as ld, planner, probe, roce_transport
from test_tbxdma_faults import chaos, once

BOLT, FAST, BRIDGE = ("m2max", "m5"), ("spark", "studio"), ("m5", "studio")
RING = ["m2max", "m5", "studio", "spark"]  # the ring the planner forms on the cluster as built (test_hetero_e2e)
PROMPT = 60  # seconds. The longest wait a fault costs here is a 2 s device wait; this bound tells an error that
#              came from a hang, with room for a loaded machine.


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def pair_of(links, names):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == set(names))


def over(hops, names):
    """The record of the hop between two nodes in one lap's records."""
    return next(h for h in hops if {h["src"], h["dst"]} == set(names))


def in_step(relay):
    """Nothing was lost or handed out twice on any link: each end received exactly what the other sent."""
    return all(a.tx_seq == b.rx_seq and b.tx_seq == a.rx_seq
               for pair in relay.pairs.values() for a, b in [tuple(pair.links.values())])


def go_round(relay, kind, size=200000, ring=RING):
    token = os.urandom(size)
    t0 = time.monotonic()
    back, hops = relay.ring(ring, token, kind)
    assert back == lap(ring, token)
    return hops, time.monotonic() - t0


# ---- the tb_xdma cable ----

def test_a_glitch_on_the_cable_costs_one_fallback_and_the_same_link_takes_the_cable_back(cluster):
    relay = Relay(cluster, cluster.probe()[1])
    try:
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        sender, receiver = (relay.pair(*BOLT).links[n] for n in BOLT)  # RING sends m2max -> m5
        cluster.devices["m2max"].mangle = once(lambda frames: [])  # one whole transfer never arrives
        hops, took = go_round(relay, "bulk")
        hit = over(hops, BOLT)
        assert hit["path"] == "tcp" and hit["fell_from"] == "tb_xdma: failed: send: ETIMEDOUT" and took < PROMPT
        assert [h["path"] for h in hops if h is not hit] == ["tcp"] * 3 and not any(
            h["fell_from"] for h in hops if h is not hit)
        assert (sender.stats["tb_failures"], receiver.stats["tb_failures"]) == (1, 1)
        sent = cluster.devices["m2max"].sent
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tcp"  # cooling off: the cable is left alone
        assert cluster.devices["m2max"].sent == sent and sender.stats["resyncs"] == 0
        sender._retry_at = 0.0  # the cool-off has passed
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        assert sender.tb_ok and receiver.tb_ok and sender.stats["resyncs"] == 1 and in_step(relay)
    finally:
        relay.close()


def test_a_pulled_cable_moves_the_pair_to_tcp_and_the_same_link_takes_the_new_device_when_it_is_back(cluster):
    nodes, built = cluster.probe()
    relay = Relay(cluster, built)
    try:
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        cluster.unplug("tb-m5-m2max")
        hops, took = go_round(relay, "bulk")
        hit = over(hops, BOLT)
        assert hit["path"] == "tcp" and took < PROMPT and in_step(relay)
        assert hit["fell_from"] == "tb_xdma: failed: send: ENODEV"
        sender, receiver = (relay.pair(*BOLT).links[n] for n in BOLT)
        for _ in range(5):  # each time the cool-off passes the link looks for its device, and finds none
            sender._retry_at = 0.0
            hops, took = go_round(relay, "bulk")
            assert over(hops, BOLT)["path"] == "tcp" and took < PROMPT
        # looking cost no retry and asked the peer for nothing: a cable that stays out a long time is not given up on
        assert sender.stats["resyncs"] == 0 and sender.stats["reopens"] == 0 and receiver.stats["tb_failures"] == 1
        assert not sender.tb_ok and in_step(relay)

        # the table still pins the cable's own network: the check says to probe again, and the probe moves the pair
        assert status(ld.check(cluster.discover(), built), "drift", BOLT) == ["fail", "warn"]
        nodes, degraded = cluster.probe()
        entry = pair_of(degraded, BOLT)
        assert (entry["pinned"]["a_ip"], entry["pinned"]["b_ip"]) == (LAN["m2max"], LAN["m5"])
        assert not entry["tb_xdma"]["eligible"] and ld.carriers(entry) == {"hop": "tcp", "bulk": "tcp"}
        order = planner.order_ring_by_links(sorted(nodes), degraded)
        assert planner.ring_bottleneck(degraded, order) == 2.5 and len(order) == 4
        on_lan = Relay(cluster, degraded)
        try:
            hops, _ = go_round(on_lan, "bulk", ring=order)
            assert [h["path"] for h in hops] == ["tcp"] * 4 and not any(h["fell_from"] for h in hops)
        finally:
            on_lan.close()

        # The cable is back, as a new device under another number. The descriptors both ends held are dead for
        # good; each end opens the new device, the sender before it asks for a SYNC and the receiver on being
        # asked, and the link that was there all along carries the next body on the cable.
        cluster.replug("tb-m5-m2max", renumber="/dev/tb_xdma1")
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tcp"  # still cooling off
        sender._retry_at = 0.0
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        assert [(link.stats["reopens"], link.device.path, link.tb_ok) for link in (sender, receiver)] == [
            (1, "/dev/tb_xdma1", True)] * 2
        assert sender.stats["resyncs"] == 1 and in_step(relay)
        assert over(go_round(relay, "bulk", ring=RING[::-1])[0], BOLT)["path"] == "tb_xdma"  # and the other way
        nodes, again = cluster.probe()
        assert pair_of(again, BOLT)["pinned"]["thunderbolt"] and pair_of(again, BOLT)["tb_xdma"]["cabled"] is True
        assert pair_of(again, BOLT)["tb_xdma"]["a_device"] == "/dev/tb_xdma1" and ld.check(nodes, again, built)["ready"]
    finally:
        relay.close()


def test_a_cable_that_goes_quiet_costs_waits_and_bounded_retries_and_is_taken_back_when_it_answers(cluster):
    """The device stays and nothing fails at once: frames vanish and SYNC goes unanswered. That is a far end that
    stopped serving its rings, not a pulled cable, and there is no new device to open."""
    relay = Relay(cluster, cluster.probe()[1])
    try:
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        sender = relay.pair(*BOLT).links["m2max"]
        cluster.quiet()
        hops, took = go_round(relay, "bulk")
        hit = over(hops, BOLT)
        assert (hit["path"], hit["fell_from"]) == ("tcp", "tb_xdma: failed: send: ETIMEDOUT") and took < PROMPT
        for _ in range(2):  # the cool-off passes twice: two SYNCs go unanswered
            sender._retry_at = 0.0
            assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tcp"
        assert sender.stats["resyncs"] == 2 and sender.stats["reopens"] == 0 and in_step(relay)
        cluster.quiet(False)
        sender._retry_at = 0.0
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"  # the third try, on the same device
        assert sender.stats["resyncs"] == 3 and sender.tb_ok and in_step(relay)
        # and a cable that stays quiet past the link's bound of retries is left alone from then on
        cluster.quiet()
        for _ in range(3):
            sender._retry_at = 0.0
            assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tcp"
        assert sender.stats["resyncs"] == sender.max_resyncs == 3 and in_step(relay)
    finally:
        relay.close()


def test_with_its_tcp_channel_on_the_cables_own_network_a_pulled_cable_ends_the_link(cluster):
    """Why link_discovery.control_route keeps a cabled pair's TCP channel off the cable: on the pinned route,
    which is thunderbolt-net on the same cable, the fallback goes when the cable does."""
    built = cluster.probe()[1]
    relay = Relay(cluster, built, control_off_cable=False)
    try:
        assert relay.pair(*BOLT).control["thunderbolt"]
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        cluster.unplug("tb-m5-m2max")
        t0 = time.monotonic()
        with pytest.raises(HopFailed, match="m2max -> m5: "):
            relay.ring(RING, os.urandom(200000), "bulk")
        assert time.monotonic() - t0 < PROMPT
        with pytest.raises(HopFailed, match="nothing answers on 169.254.10.2 -> 169.254.10.1"):
            relay.pair(*BOLT)  # nor can the pair be joined again on the route the stale table pins
    finally:
        relay.close()
    recovered = Relay(cluster, cluster.probe()[1], control_off_cable=False)
    try:
        assert [h["path"] for h in go_round(recovered, "bulk")[0]] == ["tcp"] * 4
    finally:
        recovered.close()


# ---- the RDMA path ----

def test_an_rdma_fault_sends_the_hop_by_tcp_and_the_probe_keeps_it_there_until_the_path_verifies_again(cluster):
    nodes, built = cluster.probe()
    relay = Relay(cluster, built)
    try:
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2"
        cluster.segments["100g"].rdma_status = 12  # Ethernet still carries traffic; RDMA WRITEs end retry-exceeded
        hops, took = go_round(relay, "hop", 6000)
        hit = over(hops, FAST)
        assert (hit["path"], hit["fell_from"]) == ("tcp", "rocev2: completion status 12") and took < PROMPT
        assert not any(h["fell_from"] for h in hops if h is not hit) and in_step(relay)
    finally:
        relay.close()
    nodes, degraded = cluster.probe()
    pinned = pair_of(degraded, FAST)["pinned"]
    assert pinned["a_ip"] == ROCE["spark"] and pinned["latency_us"] is None  # still the fastest route, for TCP
    assert pinned["roce_verify"].startswith("failed: ") and not roce_transport.prefer_roce(pinned)
    held = ld.check(nodes, degraded, built)
    assert status(held, "rdma", FAST) == ["warn"] and status(held, "baseline", FAST) == ["warn"] and held["ready"]
    relay = Relay(cluster, degraded)
    try:  # the table no longer offers RDMA, so the hop is not tried on it: TCP, and nothing fell
        hit = over(go_round(relay, "hop", 6000)[0], FAST)
        assert (hit["path"], hit["fell_from"]) == ("tcp", None)
    finally:
        relay.close()
    cluster.segments["100g"].rdma_status = 0
    nodes, again = cluster.probe()
    assert roce_transport.prefer_roce(pair_of(again, FAST)["pinned"]) and ld.check(nodes, again, built)["ready"]
    relay = Relay(cluster, again)
    try:
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2"
    finally:
        relay.close()


def test_an_rdma_hop_that_dies_part_way_through_a_payload_is_sent_again_whole_by_tcp(cluster):
    relay = Relay(cluster, cluster.probe()[1])
    try:
        # the first chunk, its commit flag and the receiver's ack for it land; the second chunk does not
        cluster.segments["100g"].rdma_fail_after = 3
        big = os.urandom((3 << 20) // 2)
        got, rec = relay.hop("studio", "spark", big, "hop")
        assert got == big and rec["path"] == "tcp" and rec["fell_from"] == "rocev2: completion status 12"
        assert not any(os.listdir(cluster.kv_dir(n)) for n in FAST)  # the half that arrived was not kept
        cluster.segments["100g"].rdma_fail_after = None
        got, rec = relay.hop("studio", "spark", big, "hop")
        assert got == big and (rec["path"], rec["fell_from"]) == ("rocev2", None) and in_step(relay)
    finally:
        relay.close()


def test_the_joint_engine_takes_http_while_the_rdma_hop_fails_and_rdma_again_once_it_clears(cluster, llama_pair,
                                                                                         monkeypatch, capsys):
    prefill, decode = llama_pair
    cli.main(["probe", "--seconds", "0.01"])
    capsys.readouterr()
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "studio")
    route = json.loads(cli._rdma_route_argv("%s:8025" % ROCE["spark"])[1])
    calls = cluster.wire_joint(monkeypatch, route, prefill.slot_dir)
    cfg = cfg_for(prefill, decode, prefill_kv=je.AgentKv(ROCE["spark"], 8025), rdma_route=route)
    by_http = []

    def http(name, src, dst, timeout=600.0):
        """Stands for the agent's HTTP path, the engine's fallback: the slot file is fetched whole."""
        by_http.append(name)
        shutil.copyfile(os.path.join(prefill.slot_dir, name), os.path.join(dst.path, name))
        return {"bytes": os.path.getsize(os.path.join(dst.path, name)), "seconds": 0.01, "path": "http"}

    def request(size):
        prefill.kv_bytes = os.urandom(size)
        t0 = time.monotonic()
        out = je.joint_generate(cfg, {"prompt": "hi", "max_tokens": 4}, transport=http)
        assert "error" not in out and time.monotonic() - t0 < PROMPT
        with open(os.path.join(decode.slot_dir, "joint-kv.bin"), "rb") as f:
            assert f.read() == prefill.kv_bytes  # whichever way it came, the decode side restores the whole file
        return out["telemetry"]["transport"]

    assert request(700000) == "rocev2" and by_http == []
    assert list(roce_transport._HOP_STATE) == [(ROCE["spark"], ROCE["studio"])]  # the engine keeps the armed hop
    cluster.segments["100g"].rdma_status = 12
    assert request(700000) == "http" and len(by_http) == 1
    assert roce_transport._HOP_STATE == {}  # and drops a dead one, not leaving it for the next request to time out on
    assert request(50000) == "http" and len(by_http) == 2
    cluster.segments["100g"].rdma_status = 0
    assert request(700000) == "rocev2" and len(by_http) == 2
    cluster.segments["100g"].rdma_fail_after = 2  # the armed link is reused, and the path dies inside the file
    assert request(2500000) == "http" and len(by_http) == 3
    cluster.segments["100g"].rdma_fail_after = None
    assert request(2500000) == "rocev2" and len(by_http) == 3
    # armed at the first request, again for the request that found the path still dead, and after each recovery
    assert calls.count("arm") == 4 and calls.count("go") == 6


# ---- a route, and a node ----

def test_an_unplugged_100gbe_cable_fails_the_hop_and_the_next_probe_moves_the_pair_to_the_lan(cluster):
    nodes, built = cluster.probe()
    relay = Relay(cluster, built)
    try:
        go_round(relay, "hop", 6000)
        cluster.unplug("100g")
        for kind in ("hop", "bulk"):  # RDMA and the TCP connection on that cable both go: an error, promptly
            t0 = time.monotonic()
            with pytest.raises(HopFailed, match="studio -> spark: |nothing answers on 10.77.0.2 -> 10.77.0.1"):
                relay.ring(RING, os.urandom(6000), kind)
            assert time.monotonic() - t0 < PROMPT
    finally:
        relay.close()
    nodes, degraded = cluster.probe()
    assert nodes["spark"]["ip"] == LAN["spark"] and not any(d.get("facts") is None for d in nodes.values())
    pinned = pair_of(degraded, FAST)["pinned"]
    assert (pinned["a_ip"], pinned["b_ip"], probe.measured_gbps(pinned)) == (LAN["spark"], LAN["studio"], 10.0)
    order = planner.order_ring_by_links(sorted(nodes), degraded)
    assert ring_edges(order) == ring_edges(RING) and sorted(planner.ring_hops(degraded, order)) == [2.5, 10.0, 14.0,
                                                                                                  18.0]
    relay = Relay(cluster, degraded)
    try:
        for kind in ("hop", "bulk"):
            hops, _ = go_round(relay, kind, ring=order)
            assert over(hops, FAST)["path"] == "tcp" and not any(h["fell_from"] for h in hops)
        assert over(hops, BOLT)["path"] == "tb_xdma"  # the other fast link is untouched
    finally:
        relay.close()
    held = ld.check(nodes, degraded, built)
    assert not held["ready"] and status(held, "direct-link", FAST) == ["fail"]
    assert status(held, "baseline", FAST) == ["fail"] and status(held, "connected") == status(held, "ring") == ["ok"]
    cluster.replug("100g")
    nodes, again = cluster.probe()
    assert ld.check(nodes, again, built)["ready"] and nodes["spark"]["ip"] == ROCE["spark"]
    relay = Relay(cluster, again)
    try:
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2"
    finally:
        relay.close()


def test_a_node_that_dies_is_ejected_and_the_ring_closes_without_it_until_it_returns(cluster):
    clock = [1000.0]
    registry = hub.Registry(clock=lambda: clock[0])

    def beat(seq):
        for name in cluster.facts:
            if name not in cluster.dead:
                registry.beat(name, seq)

    beat(1)
    nodes, built = cluster.probe()
    relay = Relay(cluster, built)
    try:
        go_round(relay, "bulk")
        boot = nodes["spark"]["facts"]["boot_id"]
        cluster.kill("spark")
        t0 = time.monotonic()
        with pytest.raises(HopFailed, match="studio -> spark: "):
            relay.ring(RING, os.urandom(200000), "bulk")
        assert time.monotonic() - t0 < PROMPT
        # the links among the three that remain are as they were: the same relay still carries between them
        got, rec = relay.hop("m2max", "m5", b"x" * 100000, "bulk")
        assert got == b"x" * 100000 and rec["path"] == "tb_xdma"
    finally:
        relay.close()
    clock[0] += hub.UP_AFTER_S + 1
    beat(2)
    assert registry.nodes()["spark"]["up"] is False and registry.up_names() == {"m2max", "m5", "studio"}
    clock[0] += hub.EJECT_AFTER_S
    beat(3)
    assert registry.sweep() == ["spark"] and sorted(registry.nodes()) == ["m2max", "m5", "studio"]

    nodes, three = cluster.probe()
    assert sorted(nodes) == sorted(registry.up_names()) and len(three["pairs"]) == 3
    order = planner.order_ring_by_links(sorted(nodes), three)
    assert ring_edges(order) == {frozenset(p) for p in (BOLT, BRIDGE, ("m2max", "studio"))}
    assert sorted(planner.ring_hops(three, order)) == [2.5, 14.0, 18.0]
    relay = Relay(cluster, three)
    try:
        hops, _ = go_round(relay, "bulk", ring=order)
        assert over(hops, BOLT)["path"] == "tb_xdma" and len(hops) == 3
    finally:
        relay.close()
    report = ld.check(nodes, three, built)
    assert status(report, "ring") == ["ok"] and not report["ready"]
    assert [tuple(c["pair"]) for c in report["checks"] if c["status"] == "fail"] == [
        ("m2max", "spark"), ("m5", "spark"), FAST]
    assert detail(ld.check(nodes, built), "stale") == [
        "links.json names spark, not found now: probe again once the nodes are settled"]

    cluster.revive("spark")
    beat(4)
    assert registry.up_names() == {"m2max", "m5", "spark", "studio"}
    nodes, again = cluster.probe()
    assert nodes["spark"]["facts"]["boot_id"] != boot and ld.check(nodes, again, built)["ready"]
    relay = Relay(cluster, again)
    try:
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2"
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
    finally:
        relay.close()


def test_the_probe_carries_on_when_a_node_dies_under_it(cluster):
    nodes = cluster.discover()
    cluster.kill("spark")  # after discovery found it, before the probe reaches it
    t0 = time.monotonic()
    links = cluster.probe(nodes)[1]
    assert time.monotonic() - t0 < PROMPT and len(links["pairs"]) == 6
    assert [p["pinned"] is None for p in links["pairs"]] == [False, True, False, True, False, True]
    assert all(r.get("errors") for p in links["pairs"] if "spark" in (p["a"], p["b"]) for r in p["routes"])
    report = ld.check(nodes, links)
    assert status(report, "route").count("fail") == 3 and not report["ready"]
    assert detail(report, "connected") == ["no pinned route joins these groups: m2max, m5, studio | spark"]


# ---- several at once ----

def test_both_fast_links_failing_at_once_leave_every_hop_on_tcp_and_nothing_is_lost(cluster):
    relay = Relay(cluster, cluster.probe()[1])
    try:
        go_round(relay, "bulk")
        go_round(relay, "hop", 6000)
        cluster.segments["100g"].rdma_status = 12
        for dev in cluster.devices.values():
            dev.mangle = lambda frames, n: []  # nothing sent on the cable arrives, in either direction
        for ring in (RING, RING[::-1]):
            for kind, size in (("bulk", 200000), ("hop", 6000)):
                hops, took = go_round(relay, kind, size, ring)
                assert [h["path"] for h in hops] == ["tcp"] * 4 and took < PROMPT
        fell = [h["fell_from"].split(":")[0] for h in relay.log if h["fell_from"]]
        assert fell.count("rocev2") == 2 and fell.count("tb_xdma") == 2 and in_step(relay)
        # both clear: RDMA is tried again at once, the cable after its cool-off and a SYNC
        cluster.segments["100g"].rdma_status = 0
        for dev in cluster.devices.values():
            dev.mangle = None
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2"
        relay.pair(*BOLT).links["m2max"]._retry_at = 0.0
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma" and in_step(relay)
    finally:
        relay.close()


@pytest.mark.parametrize("seed", range(4))
def test_under_random_faults_on_both_fast_links_every_token_comes_home_intact(cluster, seed):
    rng, on = random.Random(seed), [True]
    relay = Relay(cluster, cluster.probe()[1], cooloff_s=0, max_resyncs=10 ** 6, io_timeout_s=0.3)
    seg = cluster.segments["100g"]
    cluster.send_wait_s = 0.5  # how long an RDMA sender waits for an ack that a fault swallowed
    try:
        for i, dev in enumerate(cluster.devices.values()):
            dev.mangle = chaos(random.Random(seed * 2 + i), on)
        t0 = time.monotonic()
        for lap_no in range(16):
            seg.rdma_status = 12 if rng.random() < 0.3 else 0
            seg.rdma_fail_after = rng.choice((None, None, 0, 1, 2, 5))
            kind = "hop" if lap_no % 2 else "bulk"
            size = rng.choice((6000, 70000, 300000, 1200000) if kind == "hop" else (5000, 70000, 200000, 600000))
            go_round(relay, kind, size, RING if rng.random() < 0.5 else RING[::-1])
        assert time.monotonic() - t0 < 120 and in_step(relay)
        fell = [h["fell_from"].split(":")[0] for h in relay.log if h["fell_from"]]
        assert "rocev2" in fell and "tb_xdma" in fell  # faults struck both links
        took_fast = [h["path"] for h in relay.log]
        assert "rocev2" in took_fast and "tb_xdma" in took_fast  # and both carried payloads between faults
        on[0], seg.rdma_status, seg.rdma_fail_after = False, 0, None  # the faults stop
        cluster.send_wait_s = 10.0  # and the short waits that kept them cheap go, so that only a fault is a fault
        for link in relay.pair(*BOLT).links.values():
            link.io_timeout_s, link.sync_timeout_s = 2.0, 5.0
        go_round(relay, "bulk")
        assert over(go_round(relay, "bulk")[0], BOLT)["path"] == "tb_xdma"
        assert over(go_round(relay, "hop", 6000)[0], FAST)["path"] == "rocev2" and in_step(relay)
    finally:
        relay.close()
