"""Ring ordering for a pipeline: the last stage sends its tokens back to the first, so the
closed cycle's weakest hop sets the ring's rate. `order_by_links` chains each stage to its
best neighbour and never weighs the hop home; `order_ring_by_links` picks the order whose
closed cycle has the highest weakest hop.

Offline: synthetic node names and link-local addresses only. The link weights are the ones
`test_planner_stream_telemetry.LINKS` uses, under generic names, so the chain order and the
ring order can be compared on the same graph."""
import itertools
import math
import random

import pytest

from omarchy_cluster import planner


def route(gbps, latency_us):
    return {"a_iface": "cx0", "a_ip": "169.254.1.1", "b_iface": "cx0", "b_ip": "169.254.1.2",
            "media": "wired", "thunderbolt": False, "rdma_capable": True,
            "rtt_tcp_ms": None, "rtt_udp_ms": None,
            "gbps_a2b": gbps, "gbps_b2a": gbps, "latency_us": latency_us, "path_mtu": 1024}


# Six nodes of a ring: head holds the client, tail decodes. head<->a is the fastest link and
# b<->c the slowest (10 Gb/s); the closing hop c->head is 50.
LINKS = {"pairs": [
    {"a": "head", "b": "a", "pinned": route(100.0, 6.96)},
    {"a": "head", "b": "c", "pinned": route(50.0, 100.0)},
    {"a": "head", "b": "b", "pinned": route(30.0, 120.0)},
    {"a": "a", "b": "c", "pinned": route(20.0, 130.0)},
    {"a": "a", "b": "b", "pinned": route(40.0, 140.0)},
    {"a": "c", "b": "b", "pinned": route(10.0, 150.0)},
]}
NAMES = ["b", "c", "a", "head"]


def test_order_by_links_chain_leaves_the_worst_hop_inside_the_ring():
    """The defect, stated: chaining picks head->a (100), then a->b (40), then b->c (10), and the
    hop home c->head (50) is never weighed. The ring's weakest hop is the 10 Gb/s link."""
    out = planner.order_by_links(NAMES, LINKS, anchor="head")
    assert out == ["head", "a", "b", "c"]
    assert planner.ring_hops(LINKS, out) == [100.0, 40.0, 10.0, 50.0]
    assert planner.ring_bottleneck(LINKS, out) == 10.0


def test_order_ring_by_links_doubles_the_weakest_hop():
    """The best closed cycle keeps head first and never uses the 10 Gb/s link: its weakest hop
    is 20 Gb/s against the chain's 10."""
    out = planner.order_ring_by_links(NAMES, LINKS, anchor="head")
    assert out[0] == "head"
    assert sorted(out) == sorted(NAMES)
    assert planner.ring_bottleneck(LINKS, out) == 20.0
    assert planner.ring_hops(LINKS, out) == [30.0, 40.0, 20.0, 50.0]
    assert out == ["head", "b", "a", "c"]


def test_order_ring_by_links_is_the_best_cycle_by_enumeration():
    """Every one of the 3! orders of the free stages is scored; none has a higher weakest hop."""
    import itertools

    out = planner.order_ring_by_links(NAMES, LINKS, anchor="head")
    scores = [planner.ring_bottleneck(LINKS, ["head"] + list(p))
              for p in itertools.permutations(["a", "b", "c"])]
    assert planner.ring_bottleneck(LINKS, out) == max(scores)
    assert scores.count(max(scores)) == 2  # two orders tie at 20: both are returned as one of them


def test_order_ring_by_links_holds_the_anchor_last_as_the_pipeline_decode_tail():
    """`anchor_at_end` keeps the decode tail the final stage and orders its predecessors for the
    cycle that still closes back to the first stage."""
    out = planner.order_ring_by_links(NAMES, LINKS, anchor="head", anchor_at_end=True)
    assert out[-1] == "head"
    assert sorted(out) == sorted(NAMES)
    assert planner.ring_bottleneck(LINKS, out) == 20.0
    assert out == ["b", "a", "c", "head"]


def test_order_ring_by_links_keeps_the_embedding_rank_last():
    """A streamed plan pins rank 0 first and the embedding rank last; only the middle moves."""
    names = NAMES + ["embed"]
    links = {"pairs": LINKS["pairs"] + [
        {"a": "embed", "b": "head", "pinned": route(80.0, 60.0)},
        {"a": "embed", "b": "a", "pinned": route(70.0, 61.0)},
        {"a": "embed", "b": "b", "pinned": route(90.0, 62.0)},
        {"a": "embed", "b": "c", "pinned": route(60.0, 63.0)},
    ]}
    out = planner.order_ring_by_links(names, links, anchor="head", keep_last="embed")
    assert out[0] == "head" and out[-1] == "embed"
    assert sorted(out) == sorted(names)
    # the 10 Gb/s b<->c link is not used. The best cycle still needs c->a (20) or b->c (10),
    # so 20 is the optimum, and the higher-total order that reaches it is the one returned.
    assert planner.ring_bottleneck(links, out) == 20.0
    assert out == ["head", "c", "a", "b", "embed"]
    assert planner.ring_hops(links, out) == [50.0, 20.0, 40.0, 90.0, 80.0]


def test_order_ring_by_links_prefers_the_higher_total_when_the_bottleneck_ties():
    """Two orders with the same weakest hop differ in total: the higher total wins."""
    links = {"pairs": [
        {"a": "h", "b": "x", "pinned": route(40.0, 10.0)},
        {"a": "h", "b": "y", "pinned": route(40.0, 10.0)},
        {"a": "h", "b": "z", "pinned": route(10.0, 10.0)},
        {"a": "x", "b": "y", "pinned": route(40.0, 10.0)},
        {"a": "x", "b": "z", "pinned": route(40.0, 10.0)},
        {"a": "y", "b": "z", "pinned": route(10.0, 10.0)},
    ]}
    out = planner.order_ring_by_links(["x", "y", "z", "h"], links, anchor="h")
    hops = planner.ring_hops(links, out)
    # h-z (10) is a hop of every best cycle. Four orders tie at bottleneck 10 and total 130;
    # the two that leave z adjacent to x and y twice total only 100 and must lose.
    assert min(hops) == 10.0 and sum(hops) == 130.0
    assert hops.count(40.0) == 3
    # the tie is broken by list order: x comes before y in the given names
    assert out == ["h", "x", "z", "y"]


def test_order_ring_by_links_is_deterministic_and_keeps_list_order_on_ties():
    """No routes at all: every order ties, so the given order is the answer."""
    assert planner.order_ring_by_links(["c", "a", "b"], {"pairs": []}, anchor="c") == ["c", "a", "b"]


def test_order_ring_by_links_returns_the_given_order_when_too_many_free_stages():
    """Above the exact limit the order is not searched: the caller's order stands."""
    many = ["n" + str(i) for i in range(12)]
    assert planner.order_ring_by_links(many, {"pairs": []}, anchor="n0") == many


def test_order_ring_by_links_moves_nothing_when_the_chain_is_already_the_best_cycle():
    """A line of three links. Every order of a 3-node cycle has the same three hops, so the
    chain cannot be beaten and both orders tie on bottleneck and total: the ring order is the
    given one, so a plan that is already right does not move."""
    links = {"pairs": [
        {"a": "h", "b": "x", "pinned": route(100.0, 5.0)},
        {"a": "x", "b": "y", "pinned": route(90.0, 5.0)},
        {"a": "h", "b": "y", "pinned": route(80.0, 5.0)},
    ]}
    out = planner.order_ring_by_links(["y", "x", "h"], links, anchor="h")
    assert out == ["h", "y", "x"]  # tie: given list order keeps y before x
    assert planner.ring_hops(links, out) == [80.0, 90.0, 100.0]
    assert planner.ring_bottleneck(links, out) == 80.0
    # both orders are optimal, so the chain is never worse here
    assert planner.ring_bottleneck(links, planner.order_by_links(["y", "x", "h"], links, anchor="h")) == 80.0


def test_ring_search_resolves_each_bidirectional_pair_once(monkeypatch):
    names = ["head", "a", "b", "c"]
    weights = planner.pair_weight
    measured = []

    def count(links, first, second):
        measured.append(frozenset((first, second)))
        return weights(links, first, second)

    monkeypatch.setattr(planner, "pair_weight", count)
    expected = ["head", "b", "a", "c"]
    assert planner.order_ring_by_links(names, LINKS, anchor="head") == expected
    assert len(measured) == len(set(measured)) == 6
    assert planner.order_ring_by_links(names, LINKS, anchor="head") == expected
    assert measured[:6] == measured[6:]  # a later plan must re-resolve the current table


def _exhaustive_order(names, links, first, last):
    free = [n for n in names if n not in (first, last)]
    weights = {}
    for a, b in itertools.combinations(names, 2):
        weights[a, b] = weights[b, a] = planner.pair_weight(links, a, b)[0]

    def score(order):
        hops = [weights[a, b] for a, b in zip(order, order[1:] + order[:1])]
        return min(hops), math.fsum(hops)

    start = (first,) if first is not None else ()
    end = (last,) if last is not None else ()
    return list(max((start + rest + end for rest in itertools.permutations(free)), key=score))


@pytest.mark.parametrize(("size", "seed"), [(2, 1), (3, 2), (4, 4), (6, 18), (7, 64), (8, 93)])
@pytest.mark.parametrize("fabric", ["mixed", "sparse", "uniform"])
def test_pruned_search_preserves_exact_order_of_exhaustive_search(size, seed, fabric):
    rng = random.Random(seed)
    names = [f"n{i}" for i in range(size)]
    rng.shuffle(names)
    pairs = []
    for a, b in itertools.combinations(names, 2):
        if fabric == "sparse" and rng.random() < 0.35:
            continue
        gbps = 22.5 if fabric == "uniform" else rng.choice((2.3, 2.3, 10.1, 22.5, 22.5, 80.0))
        pin = route(gbps, 10.0)
        pin["gbps_a2b"] += 5.0  # use the bidirectional floor, not the faster direction
        pairs.append({"a": a, "b": b, "pinned": pin})
    links = {"pairs": pairs}
    first, last = names[-1], names[0]
    pin_modes = (
        ({}, None, None),
        ({"anchor": first}, first, None),
        ({"anchor": last, "anchor_at_end": True}, None, last),
        ({"keep_last": last}, None, last),
        ({"anchor": first, "keep_last": last}, first, last),
    )
    for options, left, right in pin_modes:
        expected = _exhaustive_order(names, links, left, right)
        assert planner.order_ring_by_links(names, links, **options) == expected


def test_ring_bottleneck_counts_an_unmeasured_hop_as_zero():
    """A pair with no pinned route is 0 Gb/s, so an order that needs one ranks below every
    measured order."""
    links = {"pairs": [
        {"a": "h", "b": "x", "pinned": route(100.0, 5.0)},
        {"a": "x", "b": "y", "pinned": route(90.0, 5.0)},
    ]}
    assert planner.ring_bottleneck(links, ["h", "x", "y"]) == 0.0  # y->h unmeasured
    # a 2-node ring is one pair ridden both ways, and the pair is measured
    assert planner.ring_bottleneck(links, ["h", "x"]) == 100.0
    assert planner.ring_bottleneck(links, ["x", "h"]) == 100.0
    assert planner.ring_hops(links, ["h", "x"]) == [100.0, 100.0]
    # an unmeasured pair anywhere makes the whole cycle's weakest hop 0
    assert planner.ring_bottleneck(links, ["h", "y"]) == 0.0


def test_ring_bottleneck_of_a_single_stage_is_zero():
    """A one-stage ring has only its self hop, which is never measured."""
    assert planner.ring_bottleneck({"pairs": []}, ["solo"]) == 0.0


@pytest.mark.parametrize("order", [[], ["a"], ["a", "b"], ["a", "b", "c"]])
def test_ring_hops_and_bottleneck_agree(order):
    """bottleneck is the min of hops for every length, empty included."""
    links = {"pairs": [{"a": "a", "b": "b", "pinned": route(50.0, 5.0)},
                       {"a": "b", "b": "c", "pinned": route(25.0, 5.0)}]}
    hops = planner.ring_hops(links, order)
    assert len(hops) == len(order)
    if hops:
        assert planner.ring_bottleneck(links, order) == min(hops)
    else:
        with pytest.raises(ValueError):
            planner.ring_bottleneck(links, order)


@pytest.mark.parametrize(("keep_last", "anchor_at_end", "reason"), [
    ("a", True, "different nodes last"),
    ("head", False, "same node first and last"),
])
def test_three_node_ring_rejects_conflicting_pins(keep_last, anchor_at_end, reason):
    with pytest.raises(ValueError, match=reason):
        planner.order_ring_by_links(["head", "a", "b"], LINKS,
                                    anchor="head", keep_last=keep_last, anchor_at_end=anchor_at_end)


def test_three_node_ring_can_pin_the_same_last_node_twice():
    order = planner.order_ring_by_links(["head", "a", "b"], LINKS,
                                       anchor="head", keep_last="head", anchor_at_end=True)
    assert order == ["a", "b", "head"]


def test_an_empty_node_list_is_returned_not_weighed():
    """No names is no ring: fail closed with the input, not a crash on the empty hop list."""
    assert planner.order_ring_by_links([], LINKS) == []
    assert planner.order_ring_by_links([], {"pairs": []}) == []
