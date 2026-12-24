"""Where each rank reaches rank 0's engine when three laptops are cabled in a ring, and what the probe and `--links` do with a
cable that cannot tell. No machine is involved.

`probe` stores each pair with its names in alphabetical order. So the laptop whose name comes last is always side "b", and the
one whose name comes first always side "a". Rank 0 can be any of them."""

import itertools
import json

import pytest

from omarchy_cluster import cli, probe

LAPTOPS = ("big", "lap", "mid")
RING = "the ring address of rank 0"
FIRST = "the first address of rank 0 that answers"


def address(node, towards):
    """This laptop's end of its cable to the other one."""
    net = 10 + sum(map(LAPTOPS.index, (node, towards)))  # each pair has a cable, and each cable a network
    return "169.254.%d.%d" % (net, 1 + LAPTOPS.index(node))


def pair(a, b, carries=True):
    route = {"a_node": a, "a_ip": address(a, b), "b_node": b, "b_ip": address(b, a), "gbps_a2b": 9.0,
             "gbps_b2a": 9.0 if carries else None, "rtt_tcp_ms": 0.2, "eligible_for_decode": True}
    return {"a": a, "b": b, "routes": [route], "pinned": probe.pin_pair([route])}


def engine_ip(tmp_path, rank0, asks, pairs):
    path = tmp_path / "links.json"
    path.write_text(json.dumps({"pairs": pairs}))
    return cli._engine_ip(rank0, asks, str(path), RING, lambda: FIRST)


def ring():
    return [pair(a, b) for a, b in itertools.combinations(LAPTOPS, 2)]


@pytest.mark.parametrize("rank0, asks", list(itertools.permutations(LAPTOPS, 2)))
def test_each_laptop_is_sent_to_rank_0s_end_of_the_cable_between_them(tmp_path, rank0, asks):
    assert engine_ip(tmp_path, rank0, asks, ring()) == address(rank0, asks)


@pytest.mark.parametrize("rank0", LAPTOPS)
def test_a_second_rank_on_rank_0s_laptop_uses_the_ring_address(tmp_path, rank0):
    assert engine_ip(tmp_path, rank0, rank0, ring()) == RING


@pytest.mark.parametrize("rank0", LAPTOPS)
def test_a_machine_added_since_the_probe_is_not_sent_to_the_end_of_a_cable_it_is_not_on(tmp_path, rank0):
    """The table knows rank 0, on whichever side, and not the machine that asks."""
    assert engine_ip(tmp_path, rank0, "new", ring()) == FIRST


@pytest.mark.parametrize("rank0", LAPTOPS)
def test_a_table_without_rank_0_leaves_the_ring_address(tmp_path, rank0):
    others = [p for p in ring() if rank0 not in (p["a"], p["b"])]
    assert len(others) == 1
    assert engine_ip(tmp_path, rank0, others[0]["a"], others) == RING
    assert engine_ip(tmp_path, rank0, others[0]["a"], []) == RING


@pytest.mark.parametrize("rank0, asks", list(itertools.permutations(LAPTOPS, 2)))
def test_a_cable_that_carried_traffic_one_way_only_gives_no_address(tmp_path, rank0, asks):
    pairs = [pair(a, b, carries={a, b} != {rank0, asks}) for a, b in itertools.combinations(LAPTOPS, 2)]
    assert engine_ip(tmp_path, rank0, asks, pairs) == FIRST


# -- a cable that the probe cannot use, or cannot place ---------------------------------------------------------------------

@pytest.mark.parametrize("a2b, b2a", [(None, 9.0), (9.0, None), (0, 9.0), (9.0, 0), (None, None)])
def test_a_cable_measured_one_way_loses_to_a_slower_link_measured_both_ways(a2b, b2a):
    (cable,) = pair("big", "mid")["routes"]
    cable.update(gbps_a2b=a2b, gbps_b2a=b2a)
    lan = dict(cable, a_ip="192.0.2.1", b_ip="192.0.2.3", gbps_a2b=0.9, gbps_b2a=0.9)
    assert probe.measured_gbps(cable) == 0
    assert probe.pin_pair([cable, lan]) is lan and probe.pin_pair([cable]) is None


def test_a_port_on_a_bus_that_the_machine_does_not_report_cannot_be_placed():
    """None is "cannot tell", which keeps the route. False would drop it."""
    port, ids = {"name": "thunderbolt0", "thunderbolt": True, "tb_peer": "1-1"}, ["other"]
    assert probe._on_cable_to(port, None, ids) is None
    assert probe._on_cable_to(port, {"peers": []}, ids) is None
    assert probe._on_cable_to(port, {"peers": [{"name": "1-1", "unique_id": "other"}]}, ids) is True
    assert probe._on_cable_to(port, {"peers": [{"name": "1-1", "unique_id": "third"}]}, ids) is False


def machine(name, *interfaces):
    return {"name": name, "interfaces": [
        {"name": iface, "thunderbolt": iface.startswith("thunderbolt"), "ips": [{"ip": ip, "prefix": prefix} for ip, prefix in ips]}
        for iface, *ips in interfaces]}


@pytest.mark.parametrize("tunnel_end", ["big", "mid"])
def test_a_tunnel_address_at_one_end_is_no_wired_link(tunnel_end):
    """It can answer, and it is still the tunnel: it must not be pinned like a cable."""
    ends = {name: machine(name, ("utun4", ("100.64.0.7", 32)) if name == tunnel_end else ("en0", ("192.0.2.3", 24)))
            for name in ("big", "mid")}
    (route,) = probe.candidate_routes(ends["big"], ends["mid"])
    assert (route["media"], route["eligible_for_decode"]) == ("tailscale", False)


@pytest.mark.parametrize("cable_first", [True, False])
def test_an_address_that_cannot_be_read_does_not_take_a_link_away(cable_first):
    """An address pair is on two links when the other machine is in the cable's network too. One that cannot be read is in none."""
    cable = machine("big", ("thunderbolt0", ("169.254.7.1", 30)))
    for other, two_links in (("not an address", None), ("169.254.7.2", True)):
        lan = machine("mid", ("en0", ("192.0.2.3", 24), (other, 24)))
        routes = probe.candidate_routes(*((cable, lan) if cable_first else (lan, cable)))
        (route,) = [r for r in routes if "192.0.2.3" in (r["a_ip"], r["b_ip"])]
        assert route.get("two_links") is two_links and probe.usable(route) == (two_links is None)


# -- a table that the user named and that cannot give a ring address --------------------------------------------------------

def refusal(path, towards):
    with pytest.raises(SystemExit) as stopped:
        cli._pick_route_ip({"facts": {"interfaces": []}}, [], "mid", links_path=str(path), towards=towards)
    return stopped.value.code


def test_a_named_table_that_cannot_choose_says_which_file_and_which_two_machines(tmp_path):
    path = tmp_path / "links.json"
    assert refusal(path, ["lap", "big"]) == "--links %s: cannot read it as a links file" % path
    path.write_text("not JSON")
    assert refusal(path, ["lap", "big"]) == "--links %s: cannot read it as a links file" % path
    path.write_text(json.dumps({"pairs": [pair("big", "mid")]}))  # the first of `towards` decides, not any of them
    assert refusal(path, ["lap", "big"]) == "--links %s has no probe for mid <-> lap" % path
    path.write_text(json.dumps({"pairs": [pair("lap", "mid", carries=False), pair("big", "mid")]}))
    assert refusal(path, ["lap", "big"]) == (
        "no route between mid and lap carried traffic in both directions; run omarchy-cluster probe")
