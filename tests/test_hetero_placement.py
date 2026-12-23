"""Placement on the four-node cluster as cables are pulled and machines stop answering, and when they come
back, made each time from the table a probe writes and then walked.

``tests/test_placement_failover.py`` holds the planner against tables written by hand. Here the table is the
real probe's, of the pretend cluster of ``tests/hetero.py``: Studio and Spark on a 100GbE cable, an M5 and an
M2 Max on a BoltLink cable, the Studio and the M5 on a second Thunderbolt cable, everything on a LAN. After
every change the cluster is probed again, each of five models is placed (one that fits a single machine, ones
that need two, three and all four, and one that fits nowhere), and each plan's ring is walked: a token goes
once round it, the hop home included, as a bulk body and as a small hop. It must come back intact, with each
hop on the transport the table gives its pair (tb_xdma for bulk over the BoltLink cable, RoCE for a small hop
over the 100GbE one, TCP otherwise) and no hop falling back from a faster one.

What is held each time:

- the plan has the fewest machines any set of the machines that answer could run the model on, or there is
  none and the planner says which of memory and links is why;
- pulling a cable moves only what rode it, and never the model onto other machines while the same ones can
  still reach each other;
- a machine that stops answering (``Cluster.kill``: its agent is gone) takes its stage with it and the ring
  closes over the others;
- with the fault cleared and the cluster probed again, every plan and every hop is as built.

No hardware is involved; what is pretend is listed at the top of ``tests/hetero.py``. Every combination of
faults on this cluster, without the placement, is ``tests/test_hetero_recovery.py``'s ground where that file
exists; this one follows the plan.
"""
import os

import pytest

from hetero import Cluster, Relay, lap
from omarchy_cluster import link_discovery as ld
from omarchy_cluster import placement_bench as pb
from omarchy_cluster import planner

GB = 10 ** 9
MODELS = {"one": 90, "two": 150, "three": 200, "four": 280, "none": 290}  # GB of weights; the machines each needs
NO_ROOM = "no feasible plan: the candidate stages cannot hold the model in free memory"
NO_LINK = "no feasible plan: a boundary lacks a measured pinned route"
TCP2, TCP3, TCP4 = ["tcp"] * 2, ["tcp"] * 3, ["tcp"] * 4

# model -> (the ring, or why there is none; each hop's transport for a bulk lap; and for a lap of small hops)
# The ring orders are the planner's as it is: the largest machines hold the stages, the ring through them has
# the best weakest hop, and of equal rings the first in list order wins. A change to any of those moves these
# tables, and should move them on purpose.
BUILT = {
    "one": (["studio"], None, None),
    "two": (["studio", "spark"], TCP2, ["rocev2", "rocev2"]),
    "three": (["m2max", "studio", "spark"], TCP3, ["tcp", "rocev2", "tcp"]),
    "four": (["m2max", "m5", "studio", "spark"], ["tb_xdma", "tcp", "tcp", "tcp"], ["tcp", "tcp", "rocev2", "tcp"]),
    "none": (NO_ROOM, None, None),
}


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return Cluster(tmp_path).install(monkeypatch)


def model(weights_gb):
    return {"ref": "hetero/%dg-64l" % weights_gb, "layers": 64, "hidden": 5120, "kv_heads": 8, "head_dim": 128,
            "weights_bytes": weights_gb * GB}


def pair_of(links, a, b):
    return next(p for p in links["pairs"] if {p["a"], p["b"]} == {a, b})


def placed(cluster):
    """Probe the cluster as it is now, place every model and walk every ring. Returns what ``BUILT`` holds."""
    nodes, links = cluster.probe()
    facts = {name: node["facts"] for name, node in nodes.items() if node.get("facts")}
    out = {}
    for name, weights_gb in MODELS.items():
        info = model(weights_gb)
        plan = planner.plan_placement(facts, links, info)
        assert pb.judge_pipeline(facts, links, info)["verdict"] in ("best", "none"), name
        ring = [stage["node"] for stage in plan.get("stages", [])]
        assert set(ring) <= set(facts) and (not ring or plan["decode_tail"] == ring[-1])
        if len(ring) < 2:
            out[name] = (ring or plan["reason"], None, None)
            continue
        relay, paths = Relay(cluster, links), {}
        try:
            for kind, size in (("bulk", 200000), ("hop", 300)):
                token = os.urandom(size)
                got, records = relay.ring(ring, token, kind)
                assert got == lap(ring, token), (name, kind)
                assert not any(r["fell_from"] for r in records), (name, kind, records)
                paths[kind] = [r["path"] for r in records]
                assert paths[kind] == [ld.carriers(pair_of(links, ring[i], ring[(i + 1) % len(ring)]))[kind]
                                       for i in range(len(ring))], (name, kind)
        finally:
            relay.close()
        out[name] = (ring, paths["bulk"], paths["hop"])
    return out


def test_as_built_each_model_is_on_the_fewest_machines_and_each_cable_carries_what_it_is_for(cluster):
    assert placed(cluster) == BUILT


@pytest.mark.parametrize("cable, moved", [
    # the 100GbE cable: the same machines hold the same stages, and every small hop is on the network
    ("100g", {"two": (["studio", "spark"], TCP2, TCP2), "three": (["m2max", "studio", "spark"], TCP3, TCP3),
              "four": (["m2max", "m5", "studio", "spark"], ["tb_xdma", "tcp", "tcp", "tcp"], TCP4)}),
    # the BoltLink cable: only the four-machine ring rode it, and only with bulk
    ("tb-m5-m2max", {"four": (["m2max", "m5", "studio", "spark"], TCP4, ["tcp", "tcp", "rocev2", "tcp"])}),
    # the Studio's cable to the M5: the ring of four turns the laptops round so that no hop needs it
    ("tb-studio-m5", {"four": (["m5", "m2max", "studio", "spark"], ["tb_xdma", "tcp", "tcp", "tcp"],
                               ["tcp", "tcp", "rocev2", "tcp"])}),
])
def test_a_cable_pulled_moves_only_what_rode_it_and_plugged_back_everything_is_as_built(cluster, cable, moved):
    cluster.unplug(cable)
    assert placed(cluster) == dict(BUILT, **moved)
    cluster.replug(cable)
    assert placed(cluster) == BUILT


@pytest.mark.parametrize("node, moved", [
    # the Spark: the two-machine model moves onto the M2 Max and the Studio, over the LAN; nothing larger fits
    ("spark", {"two": (["m2max", "studio"], TCP2, TCP2), "three": (NO_ROOM, None, None), "four": (NO_ROOM, None, None)}),
    ("m5", {"four": (NO_ROOM, None, None)}),  # it held a stage of the largest model only
    # the M2 Max: the M5 takes its stage of the three-machine model
    ("m2max", {"three": (["m5", "studio", "spark"], TCP3, ["tcp", "rocev2", "tcp"]), "four": (NO_ROOM, None, None)}),
])
def test_a_machine_that_stops_answering_takes_its_stage_with_it_and_back_everything_is_as_built(cluster, node, moved):
    cluster.kill(node)
    now = placed(cluster)
    assert now == dict(BUILT, **moved)
    assert all(node not in ring for ring, _bulk, _hop in now.values() if isinstance(ring, list))
    cluster.revive(node)
    assert placed(cluster) == BUILT


def test_the_lans_switch_off_leaves_what_the_cables_alone_can_carry_and_the_planner_says_what_is_missing(cluster):
    """The Studio runs the CLI and reaches the M2 Max over the LAN only, so with the switch off the M2 Max is
    not found. The Studio and Spark still have their cable; the M5 has one to the Studio and none to the
    Spark, so a ring of those three cannot close, which is a different reason from not fitting."""
    cluster.unplug("lan")
    assert placed(cluster) == dict(BUILT, three=(NO_LINK, None, None), four=(NO_ROOM, None, None))
    cluster.replug("lan")
    assert placed(cluster) == BUILT


@pytest.mark.parametrize("back_first", ["the cable", "the machine"])
def test_a_cable_out_and_a_machine_not_answering_together_come_back_in_either_order(cluster, back_first):
    cluster.unplug("100g")
    cluster.kill("m2max")
    both = dict(BUILT, two=(["studio", "spark"], TCP2, TCP2), three=(["m5", "studio", "spark"], TCP3, TCP3),
                four=(NO_ROOM, None, None))
    assert placed(cluster) == both
    if back_first == "the cable":
        cluster.replug("100g")
        assert placed(cluster) == dict(BUILT, three=(["m5", "studio", "spark"], TCP3, ["tcp", "rocev2", "tcp"]),
                                       four=(NO_ROOM, None, None))
        cluster.revive("m2max")
    else:
        cluster.revive("m2max")
        assert placed(cluster) == dict(BUILT, two=both["two"], three=(["m2max", "studio", "spark"], TCP3, TCP3),
                                       four=(["m2max", "m5", "studio", "spark"], ["tb_xdma", "tcp", "tcp", "tcp"], TCP4))
        cluster.replug("100g")
    assert placed(cluster) == BUILT


def test_every_cable_out_at_once_and_back_one_at_a_time_ends_as_built(cluster):
    cables = ("100g", "tb-m5-m2max", "tb-studio-m5")
    for cable in cables:
        cluster.unplug(cable)
    on_the_lan = placed(cluster)
    for name, (ring, bulk, hop) in on_the_lan.items():
        if isinstance(ring, list) and len(ring) > 1:
            assert set(bulk) == set(hop) == {"tcp"}, name  # nothing but the network is left
            assert sorted(ring) == sorted(BUILT[name][0]), name  # and the same machines hold each model
        else:
            assert ring == BUILT[name][0], name
    for cable in cables:
        cluster.replug(cable)
    assert placed(cluster) == BUILT
