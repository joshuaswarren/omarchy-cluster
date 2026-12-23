"""The four-node cluster of tests/hetero.py through faults that come and go,
held at every step against an account of the model that is worked out from
the faults alone (``World``), not read back from the code that plays the
model. Where tests/test_hetero_failover.py takes one fault and follows it
through, this takes every fault with every other and asks the same things
each time:

- discovery finds the machines that have power, and gets facts from those the
  machine the CLI runs on has a link to, at an address that answers;
- the probe pins each pair to the best link that is left, and to nothing
  where none is;
- the planner's ring is the best ring those links allow, and a token goes
  round it once and intact on each hop's own transport, or the ring that
  cannot close says so at once;
- check-links, held against the table of the cluster as built, fails exactly
  the pairs whose as-built link is gone, and is ready only when nothing is
  wrong;
- when the last fault clears, the cluster is as built again, whatever came
  and went before and in whatever order.

A machine that loses power is a fault here beside a cable that is pulled: its
agent goes and so does the far end of each of its cables. What is pretend is
listed at the top of tests/hetero.py: no hardware is involved, and nothing
here says how long a real cluster takes to notice a fault."""
import itertools
import os
import time

import pytest

from hetero import CABLES, ID, LAN, ROCE, Cluster, HopFailed, Relay, lap, ring_edges, status
from omarchy_cluster import discover, link_discovery as ld, planner, probe

NODES = ("m2max", "m5", "spark", "studio")
RING = ["m2max", "m5", "studio", "spark"]  # the ring the planner forms on the cluster as built (test_hetero_e2e)
CABLE_GBPS = {"100g": 12.3, "tb-m5-m2max": 18.0, "tb-studio-m5": 14.0}  # the slower direction of each, as modelled
FAST_PATH = {"bulk": ("tb-m5-m2max", "tb_xdma"), "hop": ("100g", "rocev2")}  # the link each kind leaves TCP for
PROMPT = 60  # seconds; see tests/test_hetero_failover.py


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def faults_for(host):
    """Every fault the model has that takes a link away: the LAN's switch, each of the three cables, and each
    machine but the one the CLI runs on losing power. Seven in all."""
    return ("lan", "100g", "tb-m5-m2max", "tb-studio-m5") + tuple("off:" + n for n in NODES if n != host)


class World:
    """What a set of faults leaves of the cluster, as seen from the machine the CLI runs on."""

    def __init__(self, faults=(), host="studio"):
        self.faults, self.host = tuple(faults), host
        self.off = {f[4:] for f in faults if f.startswith("off:")}
        pulled = {f for f in faults if not f.startswith("off:")}
        self.out = pulled | {name for name, ends in CABLES.items() if self.off & set(ends)}

    def link(self, a, b):
        """(Gb/s, name) of the best link two machines share now, or None."""
        if self.off & {a, b}:
            return None
        found = [(CABLE_GBPS[name], name) for name, ends in CABLES.items() if set(ends) == {a, b}
                 and name not in self.out]
        if "lan" not in self.out:  # the two laptops' adapters are 2.5 Gb/s; the other two machines have 10
            found.append((10.0 if {a, b} == {"spark", "studio"} else 2.5, "lan"))
        return max(found) if found else None

    def reached(self):
        """The machines whose agents the CLI can talk to: its own, and each it shares a link with. A machine
        reached only through another (m2max behind m5 once the LAN is gone) is not one."""
        return {self.host} | {n for n in NODES if n != self.host and self.link(self.host, n)}

    def pairs(self):
        return {frozenset(p): self.link(*p) for p in itertools.combinations(sorted(self.reached()), 2)}

    def carrier(self, a, b, kind):
        link, (fast, name) = self.link(a, b), FAST_PATH[kind]
        return name if link and link[1] == fast else "tcp"

    def ring(self):
        """The weakest hop, in Gb/s, of the best closed ring over the reached machines: 0.0 when no order of
        them closes, None when there are fewer than two."""
        live = sorted(self.reached())
        if len(live) < 2:
            return None

        def weakest(order):
            return min((self.link(a, b) or (0.0,))[0] for a, b in zip(order, order[1:] + order[:1]))
        return max(weakest(list(order)) for order in itertools.permutations(live))

    def guests(self):
        """What check-links makes of the hosts on each reached machine's Thunderbolt bus that no reached
        machine's own ids account for: "ok" for the Mac Studio (macOS reports no ids, and the route to it that
        carried traffic stands in for them), "warn" for a machine that is on the bus and does not answer, and
        one "warn" for the two together: the Studio can be one of two unknown hosts, not both. A machine
        without power is on no bus."""
        reached, out = self.reached(), []
        for here in sorted(reached - {"studio"}):  # the Studio reports no bus of its own
            there = [next(n for n in CABLES[name] if n != here) for name in ("tb-m5-m2max", "tb-studio-m5")
                     if here in CABLES[name] and name not in self.out]
            silent = [n for n in there if n == "studio" and n in reached]
            unknown = silent + [n for n in there if n not in reached]
            out += ["warn"] if 0 < len(silent) < len(unknown) else ["ok" if silent else "warn"] * len(unknown)
        return sorted(out)

    def broken(self):
        """The pairs whose link in the cluster as built carries nothing now, or cannot be asked about."""
        built, reached = World(), self.reached()
        return {frozenset(p) for p in itertools.combinations(NODES, 2)
                if not set(p) <= reached or self.link(*p) is None or self.link(*p)[1] != built.link(*p)[1]}


def seen(cluster, table):
    """What a links table pins each pair to, in the World's terms: (Gb/s, the link's name), or None."""
    out = {}
    for pair in table["pairs"]:
        pin = pair.get("pinned")
        out[frozenset((pair["a"], pair["b"]))] = pin and (
            probe.measured_gbps(pin), cluster.segment(pin["a_ip"], pin["b_ip"]).name)
    return out


def in_step(relay):
    return all(a.tx_seq == b.rx_seq and b.tx_seq == a.rx_seq
               for pair in relay.pairs.values() for a, b in [tuple(pair.links.values())])


def hold(cluster, world, built):
    """Probe the cluster as it is now, and hold what discovery, the probe, the planner, the links themselves
    and check-links make of it against ``world``. Returns the table."""
    where = "with %s" % (" and ".join(world.faults) or "no fault")
    t0 = time.monotonic()
    nodes, table = cluster.probe()
    assert time.monotonic() - t0 < PROMPT, where
    reached = world.reached()
    assert set(nodes) == set(NODES) - world.off, where  # a machine without power advertises nothing
    assert {n for n, d in nodes.items() if d.get("facts")} == reached, where
    assert all(cluster.reachable(nodes[n]["ip"]) for n in reached), where
    if "spark" in reached - {world.host}:  # the control plane rides the fastest interface that answers
        assert nodes["spark"]["ip"] == (ROCE if world.link(world.host, "spark")[1] == "100g" else LAN)["spark"], where
    assert seen(cluster, table) == world.pairs(), where

    report = ld.check(nodes, table, built)
    assert report["ready"] == (not world.faults), where
    failed = {frozenset(c["pair"]) for c in report["checks"] if c["check"] == "baseline" and c["status"] == "fail"}
    assert failed == world.broken(), where
    assert sorted(status(report, "thunderbolt-guest")) == world.guests(), where
    live, weakest = sorted(reached), world.ring()
    assert status(report, "connected") == (["ok"] if len(live) > 1 else ["skip"]), where
    assert status(report, "ring") == ([] if len(live) < 3 else ["ok"] if weakest else ["warn"]), where
    if len(live) < 2:
        return table

    order = planner.order_ring_by_links(live, table)
    assert planner.ring_bottleneck(table, order) == weakest, where
    relay = Relay(cluster, table)
    try:
        if not weakest:  # no order closes: the hop without a route is an error at once, not a wait
            t0 = time.monotonic()
            with pytest.raises(HopFailed, match="no route between"):
                relay.ring(order, os.urandom(6000), "bulk")
            assert time.monotonic() - t0 < PROMPT, where
            return table
        for kind, size in (("bulk", 200000), ("hop", 6000)):
            token = os.urandom(size)
            t0 = time.monotonic()
            back, hops = relay.ring(order, token, kind)
            assert back == lap(order, token) and time.monotonic() - t0 < PROMPT, where
            assert [(h["path"], h["fell_from"]) for h in hops] == [
                (world.carrier(h["src"], h["dst"], kind), None) for h in hops], where
        assert in_step(relay), where
    finally:
        relay.close()
    return table


def strike(cluster, fault):
    if fault.startswith("off:"):
        cluster.power_off(fault[4:])
    else:
        cluster.unplug(fault)


def clear(cluster, fault, n, readdress=True):
    """Undo a fault. When that brings the tb_xdma cable back, it comes back one of the three ways it can, by
    turns: as it was, under other self-assigned addresses (unless ``readdress`` is False), or as a device with
    another number."""
    new = ({}, {"readdress": {"m5": "169.254.%d.1" % (20 + n), "m2max": "169.254.%d.2" % (20 + n)}} if readdress
           else {}, {"renumber": "/dev/tb_xdma%d" % (n + 1)})[n % 3]
    if fault.startswith("off:"):
        cluster.power_on(fault[4:], **new)
    else:
        cluster.replug(fault, **new)


# ---- every fault with every other ----

def test_the_account_of_the_model_agrees_with_the_cluster_as_built(cluster):
    world = World()
    assert world.reached() == set(NODES) and world.ring() == 2.5 and world.broken() == set()
    assert {tuple(sorted(p)): link for p, link in world.pairs().items()} == {
        ("m2max", "m5"): (18.0, "tb-m5-m2max"), ("m2max", "spark"): (2.5, "lan"), ("m2max", "studio"): (2.5, "lan"),
        ("m5", "spark"): (2.5, "lan"), ("m5", "studio"): (14.0, "tb-studio-m5"), ("spark", "studio"): (12.3, "100g")}
    table = hold(cluster, world, cluster.probe()[1])
    assert ring_edges(planner.order_ring_by_links(sorted(NODES), table)) == ring_edges(RING)
    # and with what the worst of two faults leave: the switch and the cable to m5 gone, the CLI reaches spark alone
    cut = World(["lan", "tb-studio-m5"])
    assert cut.reached() == {"spark", "studio"} and cut.ring() == 12.3 and len(cut.broken()) == 5
    assert World(["lan", "100g"]).ring() == 14.0 and World(["lan"]).ring() == 0.0  # m5 and spark share no link
    assert World(["off:m5"]).out == {"tb-m5-m2max", "tb-studio-m5"} and World(["off:m5", "lan"]).ring() == 12.3
    assert World(["100g", "off:m5"]).ring() == 2.5 and World(["off:spark", "lan"]).reached() == {"m5", "studio"}


def as_built_again(table, built):
    """The cluster is back: the ring it was built for, and each pair on the transports it had."""
    def transports(links):
        return {frozenset((p["a"], p["b"])): (p["tb_xdma"]["eligible"], p["tb_xdma"]["cabled"], ld.carriers(p))
                for p in links["pairs"]}
    assert ring_edges(planner.order_ring_by_links(sorted(NODES), table)) == ring_edges(RING)
    assert transports(table) == transports(built)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5, 6])
def test_through_every_two_faults_at_once_the_cluster_runs_on_what_is_left_and_ends_as_built(cluster, step):
    """Seven faults, and every two of them in force together once in each order they can arrive in. A tour
    that takes every ``step``-th fault of the seven passes through all of them and returns to the first; the
    three tours of steps 1, 2 and 3 between them hold every pair of faults once, and those of steps 6, 5 and 4
    are the same tours backwards. On a tour each fault arrives while the one before it is in force, then that
    one clears: the cluster is held when one fault is in force, when two are, and when all have cleared."""
    built, faults = cluster.probe()[1], faults_for("studio")
    tour = [faults[(i * step) % len(faults)] for i in range(len(faults) + 1)]
    assert len({frozenset(pair) for pair in zip(tour, tour[1:])}) == len(faults) and tour[0] == tour[-1]
    strike(cluster, tour[0])
    hold(cluster, World([tour[0]]), built)
    for n, (old, new) in enumerate(zip(tour, tour[1:])):
        strike(cluster, new)
        hold(cluster, World([old, new]), built)
        clear(cluster, old, n)
        hold(cluster, World([new]), built)
    clear(cluster, tour[-1], len(faults))
    as_built_again(hold(cluster, World(), built), built)


@pytest.mark.parametrize("host", ["studio", "m5"])
@pytest.mark.parametrize("held", [0, 1, 2, 3])
def test_whatever_is_broken_in_any_combination_the_cluster_runs_on_what_is_left_and_ends_as_built(
        tmp_path, monkeypatch, host, held):
    """Every set of the seven faults, 128 in all, seen from the Mac Studio and again from the M5 laptop (whose
    own links are the two Thunderbolt cables). Two of the faults are put on or left off for the whole run
    (``held``); the other five go through all 32 of their combinations in an order that changes one fault at
    a time, so each state is reached from a neighbour of it and never from a clean start."""
    cluster = Cluster(tmp_path, cli_host=host).install(monkeypatch)
    built, faults = cluster.probe()[1], faults_for(host)
    fixed = [f for bit, f in enumerate(faults[5:]) if held >> bit & 1]
    for fault in fixed:
        strike(cluster, fault)
    now = set()
    for i in range(32):
        want = {faults[bit] for bit in range(5) if (i ^ i >> 1) >> bit & 1}  # the i-th word of a Gray code
        assert i == 0 or len(want ^ now) == 1
        for fault in want - now:
            strike(cluster, fault)
        for fault in now - want:
            # A cable back under other link-local addresses is not an endpoint the CLI has a record of, and
            # the token goes to no other: from the M5 that would cut m2max off whenever the LAN is out too.
            # test_a_cable_back_under_other_addresses_... holds that case.
            clear(cluster, fault, i, readdress=host == "studio")
        now = want
        hold(cluster, World(fixed + sorted(now), host), built)
    for n, fault in enumerate(sorted(now) + fixed):
        clear(cluster, fault, n, readdress=host == "studio")
    as_built_again(hold(cluster, World((), host), built), built)


def test_a_cable_back_under_other_addresses_is_not_an_endpoint_the_cli_sends_its_token_to(tmp_path, monkeypatch):
    """From the M5 with the LAN out, m2max is reached over the Thunderbolt cable alone, at the link-local
    address recorded when it was joined. A cable that comes back under other self-assigned addresses offers
    an address that is in no record, and the token goes only to recorded ones: m2max is found, is not asked,
    and the error names the way out. Once the LAN is back it answers there, and the probe pins the pair to
    the cable under its new addresses."""
    cluster = Cluster(tmp_path, cli_host="m5").install(monkeypatch)
    built = cluster.probe()[1]
    cluster.unplug("lan")
    hold(cluster, World(["lan"], "m5"), built)  # m2max over the cable, studio over the other, spark not at all
    cluster.unplug("tb-m5-m2max")
    cluster.replug("tb-m5-m2max", readdress={"m5": "169.254.77.1", "m2max": "169.254.77.2"})
    asked, fetch = [], cluster.fetch_facts
    monkeypatch.setattr(discover, "fetch_facts", lambda ip, port, **kw: (asked.append(ip), fetch(ip, port, **kw))[1])
    nodes = cluster.discover()
    assert "169.254.77.2" in nodes["m2max"]["ips"] and "169.254.77.2" not in asked
    assert nodes["m2max"]["facts"] is None and nodes["m2max"]["error"].startswith("not joined: run ")
    assert nodes["studio"]["facts"] and sorted(n for n, d in nodes.items() if d["facts"]) == ["m5", "studio"]
    cluster.replug("lan")
    table = hold(cluster, World((), "m5"), built)
    pin = next(p for p in table["pairs"] if {p["a"], p["b"]} == {"m2max", "m5"})["pinned"]
    assert {pin["a_ip"], pin["b_ip"]} == {"169.254.77.1", "169.254.77.2"}


def test_check_links_tells_a_machine_that_is_gone_from_one_whose_agent_is_down(cluster):
    """Either way the probe finds no m2max and the baseline fails its pairs. What differs is the cable: an
    m2max whose agent died is still a host on m5's Thunderbolt bus that nothing accounts for, and check-links
    says so; one without power is on no bus, and m5 reports no cable and no tb_xdma device."""
    built = cluster.probe()[1]
    pairs = {frozenset(("m2max", n)) for n in ("m5", "spark", "studio")}

    def report():
        nodes, table = cluster.probe()
        got = ld.check(nodes, table, built)
        assert "m2max" not in nodes and not got["ready"]
        assert {frozenset(c["pair"]) for c in got["checks"]
                if c["check"] == "baseline" and c["status"] == "fail"} == pairs
        return nodes, [c for c in got["checks"] if c["check"] == "thunderbolt-guest" and c["status"] == "warn"]

    cluster.kill("m2max")
    nodes, guest = report()
    assert [c["node"] for c in guest] == ["m5"] and ID["m2max"] in guest[0]["detail"]
    assert guest[0]["detail"].endswith("the other 1 has not joined or its agent is down")
    assert nodes["m5"]["facts"]["transports"]["tb_xdma"]["available"]
    cluster.revive("m2max")
    cluster.power_off("m2max")
    nodes, guest = report()
    assert guest == [] and not nodes["m5"]["facts"]["transports"]["tb_xdma"]["available"]
    assert [p["unique_id"] for p in nodes["m5"]["facts"]["thunderbolt"]["peers"]] == [ID["studio"]]
    cluster.power_on("m2max")
    hold(cluster, World(), built)


# ---- one set of links through cables that come and go ----

def test_links_made_once_ride_out_every_cable_coming_and_going_with_no_new_table(cluster):
    """The three cables through all eight of their combinations, one changing at a time, under one relay made
    from the table of the cluster as built and never given another. A hop whose TCP channel rides a cable
    that is out is an error at once, and is carried again when the cable is back. The tb_xdma pair's channel
    rides the LAN, so that pair keeps one link all the way through: it carries every payload, by TCP while
    its cable is out, and takes the cable back each time as the new device it is, once under other addresses
    and once under another device number."""
    relay = Relay(cluster, cluster.probe()[1], cooloff_s=0, max_resyncs=10 ** 6)
    cables, bolt = ("tb-m5-m2max", "tb-studio-m5", "100g"), "tb-m5-m2max"
    out, returns, link = set(), 0, None
    try:
        for i in list(range(8)) + [0]:
            want = {cables[bit] for bit in range(3) if (i ^ i >> 1) >> bit & 1}
            for name in want - out:
                cluster.unplug(name)
            for name in out - want:
                returns += name == bolt
                clear(cluster, name, returns)  # the tb_xdma cable's first return re-addresses it, its second renumbers
            out, world = want, World(sorted(want))
            for kind, size in (("bulk", 200000), ("hop", 6000)):
                for src, dst in zip(RING, RING[1:] + RING[:1]):
                    payload, t0 = os.urandom(size), time.monotonic()
                    cable = next((name for name, ends in CABLES.items() if set(ends) == {src, dst}), None)
                    if cable in out and cable != bolt:
                        with pytest.raises(HopFailed):
                            relay.hop(src, dst, payload, kind)
                    else:
                        got, rec = relay.hop(src, dst, payload, kind)
                        assert got == payload, "%s -> %s with %s out" % (src, dst, sorted(out))
                        assert rec["path"] == world.carrier(src, dst, kind), "%s -> %s with %s out" % (
                            src, dst, sorted(out))
                    assert time.monotonic() - t0 < PROMPT
            assert in_step(relay)
            link, before = relay.pair("m2max", "m5").links["m2max"], link
            assert before in (None, link)  # the same link, whatever its cable did
        assert returns == 2 and [end.stats["reopens"] for end in relay.pair("m2max", "m5").links.values()] == [2, 2]
        assert cluster.devices["m5"].path == "/dev/tb_xdma3" and link.tb_ok
    finally:
        relay.close()


# ---- a machine lost in the middle of a lap ----

@pytest.mark.parametrize("kind", ["bulk", "hop"])
@pytest.mark.parametrize("node", ["m2max", "m5", "spark"])
def test_a_machine_lost_before_any_hop_of_a_lap_costs_its_own_hops_only_and_the_ring_runs_again_once_it_is_back(
        cluster, node, kind):
    """The machine loses power just before hop 0, 1, 2 or 3 of a lap. The hops that end at it are errors at
    once; every other hop of that lap still delivers, on the transport it had. When the machine is back the
    table made before the fault still describes the cluster, and new links made from it carry a lap on every
    hop's own transport with no probe in between."""
    built = cluster.probe()[1]
    world, size = World(), 200000 if kind == "bulk" else 6000
    for at in range(len(RING)):
        relay = Relay(cluster, built)
        try:
            assert relay.ring(RING, b"warm", kind)[0] == lap(RING, b"warm")
            for i, src in enumerate(RING):
                dst, payload = RING[(i + 1) % len(RING)], os.urandom(size)
                if i == at:
                    cluster.power_off(node)
                t0 = time.monotonic()
                if i >= at and node in (src, dst):
                    with pytest.raises(HopFailed):
                        relay.hop(src, dst, payload, kind)
                else:
                    got, rec = relay.hop(src, dst, payload, kind)
                    assert got == payload, "hop %d with %s lost before hop %d" % (i, node, at)
                    assert (rec["path"], rec["fell_from"]) == (world.carrier(src, dst, kind), None)
                assert time.monotonic() - t0 < PROMPT
            assert in_step(relay)
        finally:
            relay.close()
        cluster.power_on(node)
        relay = Relay(cluster, built)
        try:
            token = os.urandom(size)
            back, hops = relay.ring(RING, token, kind)
            assert back == lap(RING, token)
            assert [(h["path"], h["fell_from"]) for h in hops] == [
                (world.carrier(h["src"], h["dst"], kind), None) for h in hops], "after %s came back" % node
        finally:
            relay.close()
