"""Cables pulled and plugged back under a pipeline of five machines, and the placement that follows them.

``tests/test_multinode_faults.py`` takes one fault at a time and follows it through. Here three cables come and
go in every combination between runs, and two of them are set to go inside one run; and in the second half
the order the pipeline is brought up in is the planner's own, made afresh each time from a links table that
says what the pretend cables are doing at that moment:

- a hop is on its cable (RoCE) exactly when the cable is in at bring-up, and on TCP otherwise, whatever the
  other cables are doing and whatever came before;
- a cable that is out carries no WRITE; one that is in carries them from both ends;
- a run with two cables set to go ends cleanly at whichever goes first (a rank that meets a dead cable ends,
  and its neighbours with it, so the other cable is usually still in when the run is over): no rank hangs,
  none is handed a wrong byte, nobody is more than one step ahead, every socket and queue pair is given back;
- each cable comes back by itself: plugged in again, the next bring-up puts its hop on RoCE and leaves a hop
  whose cable is still out on TCP;
- the plan made from the table of the moment is a ring the machines left can run, the pipeline comes up in
  that order on the transports the plan's routes promise, and with everything back the plan and the
  transports are the ones as built.

All of it is ``faultnet``: FakeShim for a cable, loopback TCP for the network, the real hop negotiation and
``PipelineGroup`` on top. No cable, no ConnectX card, no second machine. A fault is placed by what a rank has
done (its nth WRITE, its kth step), never by a clock. The links tables are written by ``table()`` below from
the state of the pretend cables; no probe ran, and the figures in them are made up.
"""
import itertools

import pytest

from omarchy_cluster import planner, probe
from omarchy_cluster import roce_transport as rt

from faultnet import Cable, Net, run, summary

STEPS = 5
CABLED = ((0, 1), (2, 3), (3, 4))  # the pair 1-2 has the network only
GB = 10 ** 9


def five():
    """Five machines in a line, three neighbouring pairs on a cable. The two ends of a cable ask for transfer
    sizes 0 or 16 bytes apart (a RoCE hop needs both buffers laid out alike); path MTU and the TCP wire
    preference differ from machine to machine, as they do on a mixed cluster."""
    return Net(5, {pair: Cable() for pair in CABLED}, max_bytes=[256, 256, 240, 240, 224],
               mtu=[4096, 1024, 1024, 4096, 4096], pipelined=[True, False, True, True, False])


def set_cables(net, out):
    """Pull the cables of the pairs in ``out`` and plug every other one in, between runs."""
    for pair in CABLED:
        cable = net.cable(*pair)
        cable.mend()
        if pair in out:
            cable.up = False


def expected(order, out):
    """The transport each hop of a pipeline over ``order`` comes up on with the cables in ``out`` pulled."""
    return ["rocev2" if tuple(sorted(hop)) in CABLED and tuple(sorted(hop)) not in out else "tcp"
            for hop in zip(order, order[1:])]


def writes(net):
    return {pair: tuple(net.cable(*pair).writes) for pair in CABLED}


def one_epoch(net, out, seed, order=range(5)):
    """Bring the pipeline up with these cables out, run it, and check each hop and each cable. Returns what
    must repeat: the transports and how every rank ended."""
    set_cables(net, out)
    before = writes(net)
    chain = net.chain(order)
    assert chain.transports == expected(list(order), out), out
    records = run(chain, STEPS, seed)
    assert summary(records) == [(STEPS, "done")] * len(chain.order), (out, records)
    hops = {tuple(sorted(hop)) for hop in zip(chain.order, chain.order[1:])}
    for pair, after in writes(net).items():
        if pair in out or pair not in hops:
            assert after == before[pair], "%r is out or carries no hop, and WRITEs went over it" % (pair,)
        else:
            assert after[0] > before[pair][0] and after[1] > before[pair][1], pair
    assert net.leaks() == ([], [])
    return chain.transports, summary(records)


def gray(bits):
    """Every combination of ``bits`` cables, each one cable away from the one before, and back to none."""
    codes = [i ^ (i >> 1) for i in range(1 << bits)] + [0]
    return [tuple(pair for i, pair in enumerate(CABLED) if code >> i & 1) for code in codes]


# -- between runs: every combination, one cable changing at a time --

def test_through_every_combination_of_the_three_cables_each_hop_is_on_its_cable_exactly_when_it_is_in():
    net, seen = five(), {}
    walk = gray(3)
    assert len(set(walk)) == 8 and walk[0] == walk[-1] == ()
    for out in walk:
        result = one_epoch(net, out, seed=len(out))
        assert seen.setdefault(out, result) == result  # as built at the end is as built at the start
    assert seen[()][0] == ["rocev2", "tcp", "rocev2", "rocev2"]
    assert seen[CABLED][0] == ["tcp"] * 4


def test_the_order_the_cables_came_and_went_in_leaves_nothing_behind():
    """The same combinations walked forwards on one cluster and backwards on another: a combination gives the
    same transports and the same run whichever way it was reached."""
    forwards, backwards = {}, {}
    for seen, walk in ((forwards, gray(3)), (backwards, gray(3)[::-1])):
        net = five()
        for out in walk:
            seen[out] = one_epoch(net, out, seed=7)
    assert forwards == backwards and len(forwards) == 8


@pytest.mark.parametrize("pair", CABLED)
@pytest.mark.parametrize("side", [0, 1])
def test_a_cable_that_flaps_as_its_hop_comes_up_costs_that_hop_only_and_only_that_once(pair, side):
    net = five()
    net.cable(*pair).refuse.add(side)  # this end's queue pair cannot connect just now
    chain = net.chain(range(5))
    assert chain.transports == expected(list(range(5)), (pair,))
    assert summary(run(chain, STEPS, 2)) == [(STEPS, "done")] * 5
    net.cable(*pair).mend()
    assert one_epoch(net, (), seed=2)[0] == ["rocev2", "tcp", "rocev2", "rocev2"]


def test_a_cable_plugged_back_under_a_pipeline_that_is_up_is_left_alone_until_the_next_bring_up():
    """A hop's transport is settled when the hop comes up. A cable that returns later carries nothing for
    this pipeline; the one brought up next takes it."""
    net = five()
    set_cables(net, ((2, 3),))
    chain = net.chain(range(5))
    assert chain.transports == ["rocev2", "tcp", "tcp", "rocev2"]
    before = writes(net)
    net.cable(2, 3).mend()  # back in, with the pipeline up and that hop on the network
    assert summary(run(chain, STEPS, 8)) == [(STEPS, "done")] * 5
    assert writes(net)[(2, 3)] == before[(2, 3)] and net.leaks() == ([], [])
    assert one_epoch(net, (), seed=8)[0] == ["rocev2", "tcp", "rocev2", "rocev2"]


def test_a_pipeline_over_some_of_the_machines_uses_only_the_cables_between_neighbours_of_its_own():
    net = five()
    for order in ([4, 3, 2], [0, 2, 3], [1, 0, 3, 4], [3, 1, 4, 0, 2]):
        one_epoch(net, (), seed=1, order=order)
        one_epoch(net, ((3, 4),), seed=1, order=order)
    assert expected([1, 0, 3, 4], ()) == ["rocev2", "tcp", "rocev2"] and expected([3, 1, 4, 0, 2], ()) == ["tcp"] * 4


# -- inside a run: two cables at once --

def cut_points(count):
    return sorted({0, count // 2, count - 1})


@pytest.mark.parametrize("first, second", list(itertools.combinations(CABLED, 2)))
def test_a_run_with_two_cables_set_to_go_ends_cleanly_at_whichever_goes_first_and_each_comes_back_by_itself(
        first, second):
    """Each cable is set to go at its first, middle or last WRITE from one end, in every pairing. The run ends
    at the one whose WRITE comes first; set at its first WRITE against the other's last, each of the two is
    that one in turn."""
    net = five()
    one_epoch(net, (), seed=3)
    carried = writes(net)  # what a clean run of this seed posts on each cable, from each end
    assert all(min(carried[pair]) >= 4 for pair in (first, second))
    went_first = set()
    for side_a, side_b in ((0, 1), (1, 0)):
        for at_a in cut_points(carried[first][side_a]):
            for at_b in cut_points(carried[second][side_b]):
                net = five()
                chain = net.chain(range(5))
                net.cable(*first).cut(side_a, at_a)
                net.cable(*second).cut(side_b, at_b)
                records = run(chain, STEPS, 3)
                ends, done = [r["end"] for r in records], [r["done"] for r in records]
                where = (first, side_a, at_a, second, side_b, at_b, records)
                assert set(ends) <= {"done", "error"} and "error" in ends, where
                assert max(done) - min(done) <= 1 and net.leaks() == ([], []), where
                gone = [pair for pair in (first, second) if not net.cable(*pair).up]
                assert gone, where
                last_a, last_b = carried[first][side_a] - 1, carried[second][side_b] - 1
                if (at_a, at_b) == (0, last_b):
                    assert gone == [first], where
                if (at_a, at_b) == (last_a, 0):
                    assert gone == [second], where
                went_first.update(gone)
    assert went_first == {first, second}
    # both out now, whatever the last run left: the pipeline runs on the network alone,
    # and each cable plugged back in takes its own hop back and no other
    assert one_epoch(net, (first, second), seed=4)[0] == expected(list(range(5)), (first, second))
    assert one_epoch(net, (second,), seed=4)[0] == expected(list(range(5)), (second,))
    assert one_epoch(net, (), seed=4)[0] == ["rocev2", "tcp", "rocev2", "rocev2"]


# -- the placement follows the cables --

NAMES = ["n%d" % i for i in range(5)]
MEMORY_GB = {"n0": 96, "n1": 96, "n2": 48, "n3": 48, "n4": 32}
MODEL = {"ref": "replug/190g-48l", "layers": 48, "hidden": 4096, "kv_heads": 8, "head_dim": 128,
         "weights_bytes": 190 * GB}


def facts(off=()):
    return {name: {"unified_memory": True, "memory_total_bytes": gb * GB, "memory_free_bytes": int(gb * GB * 0.85)}
            for name, gb in MEMORY_GB.items() if NAMES.index(name) not in off}


def table(net, off=()):
    """The links table a probe of the pretend cluster would write at this moment. Every pair of machines
    that answer has the network. A cabled pair has a verified RDMA route as well, which answers nothing
    while its cable is out. A pair with a machine that is off is not in the table at all."""
    pairs = []
    for i, (a, b) in enumerate(itertools.combinations(range(net.n), 2)):
        if a in off or b in off:
            continue
        routes = [{"a_node": NAMES[a], "b_node": NAMES[b], "a_iface": "lan0", "a_ip": "192.168.2.%d" % (10 + a),
                   "b_iface": "lan0", "b_ip": "192.168.2.%d" % (10 + b), "media": "wired",
                   "eligible_for_decode": True, "thunderbolt": False, "rdma_capable": False, "rtt_tcp_ms": 0.3,
                   "rtt_udp_ms": 0.3, "gbps_a2b": 2.35, "gbps_b2a": 2.3, "latency_us": None, "path_mtu": None}]
        cable = net.cable(a, b)
        if cable is not None:
            up = cable.up
            routes.append({"a_node": NAMES[a], "b_node": NAMES[b], "a_iface": "roce%d" % i, "a_ip": "10.77.%d.1" % i,
                           "b_iface": "roce%d" % i, "b_ip": "10.77.%d.2" % i, "media": "wired",
                           "eligible_for_decode": True, "thunderbolt": False, "rdma_capable": True,
                           "rtt_tcp_ms": 0.12 if up else None, "rtt_udp_ms": 0.12 if up else None,
                           "gbps_a2b": 23.0 if up else None, "gbps_b2a": 22.5 if up else None,
                           "latency_us": 7.0 if up else None,
                           "path_mtu": min(net.mtu[a], net.mtu[b]) if up else None})
        for route in routes:
            route["link_class"] = probe.link_class(route)
        pairs.append({"a": NAMES[a], "b": NAMES[b], "routes": routes, "pinned": probe.pin_pair(routes)})
    return {"pairs": pairs}


def placed(net, off=(), seed=0):
    """Probe, plan, bring the pipeline up in the plan's order and run it. Returns (ring, transports), or
    (None, reason) when the planner finds no ring."""
    links = table(net, off)
    plan = planner.plan_placement(facts(off), links, MODEL)
    if plan["mode"] == "none":
        return None, plan["reason"]
    ring = [stage["node"] for stage in plan["stages"]]
    assert not {NAMES[i] for i in off} & set(ring)
    promised = ["rocev2" if rt.prefer_roce(planner.pinned_route(links, b["from"], b["to"])) else "tcp"
                for b in plan["boundaries"]]
    before = writes(net)
    chain = net.chain([NAMES.index(name) for name in ring])
    # three things that must agree: what the plan's routes promise, what the cables themselves are doing
    # (read from the cables, not from the table), and what the hops negotiated
    out = tuple(pair for pair in CABLED if not net.cable(*pair).up)
    assert promised == expected(chain.order, out) == chain.transports, (ring, plan["boundaries"])
    assert [b["path_mtu"] for b in plan["boundaries"]] == [
        min(net.mtu[a], net.mtu[b]) if kind == "rocev2" else None
        for kind, (a, b) in zip(promised, zip(chain.order, chain.order[1:]))]
    assert summary(run(chain, STEPS, seed)) == [(STEPS, "done")] * len(ring)
    for pair, after in writes(net).items():
        assert (after != before[pair]) == (pair in {tuple(sorted(h)) for h in zip(chain.order, chain.order[1:])}
                                           and net.cable(*pair).up), pair
    assert net.leaks() == ([], [])
    return ring, chain.transports


def on_cables(ring, transports):
    """The cabled pairs that carry a hop of this pipeline on RoCE."""
    order = [NAMES.index(name) for name in ring]
    return {tuple(sorted(hop)) for hop, kind in zip(zip(order, order[1:]), transports) if kind == "rocev2"}


def test_the_plan_as_built_puts_both_cables_of_its_four_machines_under_hops_of_the_pipeline():
    """Several rings through the four machines ride the same hops in another order, and so are equal. The
    planner takes the first of them in its list order, on every Python (it once fell to how a float sum
    rounds: see test_placement_failover.py). That ring has the network under the hop home."""
    net = five()
    ring, transports = placed(net)
    assert ring == ["n2", "n3", "n0", "n1"] and transports == ["rocev2", "tcp", "rocev2"]  # a large machine decodes
    home = planner.pinned_route(table(net), ring[-1], ring[0])  # the last stage's tokens back to the first
    assert home["a_iface"] == "lan0" and not rt.prefer_roce(home)
    assert min(writes(net)[(0, 1)] + writes(net)[(2, 3)]) > 0 and writes(net)[(3, 4)] == (0, 0)  # n4 holds no stage


def test_a_cable_pulled_moves_its_hop_to_the_network_in_the_plan_and_in_the_pipeline_and_back_again():
    net = five()
    built = placed(net)
    for pair, other in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
        set_cables(net, (pair,))
        ring, transports = placed(net, seed=1)
        assert sorted(ring) == sorted(built[0]) and on_cables(ring, transports) == {other}
        assert planner.pinned_route(table(net), ring[-1], ring[0])["a_iface"] == "lan0"  # the hop home, too
        set_cables(net, ())
        assert placed(net, seed=2) == built
    set_cables(net, ((3, 4),))  # no stage is on n4: its cable going changes nothing
    assert placed(net, seed=1) == built


def test_both_cables_of_the_ring_pulled_leaves_the_ring_on_the_network_and_one_back_takes_one_hop_back():
    net = five()
    built = placed(net)
    set_cables(net, ((0, 1), (2, 3)))
    ring, transports = placed(net, seed=1)
    assert sorted(ring) == sorted(built[0]) and transports == ["tcp"] * 3
    set_cables(net, ((2, 3),))
    assert on_cables(*placed(net, seed=2)) == {(0, 1)}
    set_cables(net, ())
    assert placed(net, seed=3) == built


@pytest.mark.parametrize("gone", [0, 1, 2, 3])
def test_a_machine_that_leaves_mid_run_is_replaced_by_the_one_spare_and_taken_back_when_it_returns(gone):
    """The rank leaves before its third step. Every other rank ends in an error inside that step, wherever in
    the chain it is: each step ends with a gather that walks the whole chain, through the rank that left."""
    net = five()
    built = placed(net)
    order = [NAMES.index(name) for name in built[0]]
    rank = order.index(gone)
    chain = net.chain(order)
    records = run(chain, STEPS, 5, ("exit", rank, 2))
    assert summary(records) == [(2, "exit" if r == rank else "error") for r in range(4)], records
    assert net.leaks() == ([], [])
    ring, transports = placed(net, off=(gone,), seed=6)
    if gone in (0, 1):  # a large machine gone: the four that are left cannot hold the model
        assert ring is None and transports == "no feasible plan: the candidate stages cannot hold the model in free memory"
    else:
        assert sorted(ring) == sorted(set(NAMES) - {NAMES[gone]}) and "n4" in ring
        # n2 gone: the spare sits beside n3 on their cable. n3 gone: the spare has no cable left.
        # Either way the two large machines keep theirs.
        assert on_cables(ring, transports) == {2: {(0, 1), (3, 4)}, 3: {(0, 1)}}[gone]
    assert placed(net, seed=7) == built


def test_a_machine_off_and_a_cable_out_together_and_back_in_either_order():
    net = five()
    built = placed(net)
    for back_first in ("machine", "cable"):
        set_cables(net, ((0, 1),))
        ring, transports = placed(net, off=(2,), seed=1)
        assert sorted(ring) == ["n0", "n1", "n3", "n4"] and on_cables(ring, transports) == {(3, 4)}
        if back_first == "machine":
            ring, transports = placed(net, seed=2)  # n2 is back, the cable is still out
            assert sorted(ring) == sorted(built[0]) and on_cables(ring, transports) == {(2, 3)}
        else:
            set_cables(net, ())
            ring, transports = placed(net, off=(2,), seed=2)  # the cable is back, n2 is still off
            assert sorted(ring) == ["n0", "n1", "n3", "n4"] and on_cables(ring, transports) == {(0, 1), (3, 4)}
        set_cables(net, ())
        assert placed(net, seed=3) == built


def test_a_plan_made_before_a_cable_went_still_comes_up_with_that_hop_on_the_network():
    """Between two probes the plan is stale. The pipeline is brought up in its order all the same: the hop the
    plan promised to the cable negotiates TCP, and the run is clean."""
    net = five()
    links = table(net)
    plan = planner.plan_placement(facts(), links, MODEL)
    order = [NAMES.index(stage["node"]) for stage in plan["stages"]]
    promised = ["rocev2" if rt.prefer_roce(planner.pinned_route(links, b["from"], b["to"])) else "tcp"
                for b in plan["boundaries"]]
    hop = promised.index("rocev2")
    pair = tuple(sorted(order[hop:hop + 2]))
    set_cables(net, (pair,))
    chain = net.chain(order)
    assert chain.transports == promised[:hop] + ["tcp"] + promised[hop + 1:]
    assert summary(run(chain, STEPS, 9)) == [(STEPS, "done")] * 4 and net.leaks() == ([], [])


def test_the_same_faults_in_the_same_order_give_the_same_rings_and_the_same_transports_twice():
    def walk():
        net, log = five(), []
        for out, off in (((), ()), (((0, 1),), ()), (((0, 1),), (3,)), (((0, 1), (3, 4)), (3,)), (((3, 4),), ()),
                         ((), (2,)), ((), (0,)), ((), ())):
            set_cables(net, out)
            log.append(placed(net, off=off, seed=len(log)))
        return log

    first = walk()
    assert first == walk() and first[0] == first[-1] and first[6][0] is None
