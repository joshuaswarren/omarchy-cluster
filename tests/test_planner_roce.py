"""RoCEv2-aware boundary scoring: per-token hop cost uses the measured
latency when a route carries it, bulk stays gbps-driven. The live
Studio<->Spark ConnectX path measured 6.96 us typical latency at path
MTU 1024 (9.41 Gbit/s goodput, payload verified); Ethernet TCP on the
same cable runs ~0.35 ms RTT at 12-15 Gbit/s. These tests pin that the
planner's own math keeps both facts straight: low-latency activation
hops and bulk weight moves are scored on their own terms."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import planner


def _links(route):
    return {"pairs": [{"a": "studio", "b": "spark", "pinned": route}]}


def _roce_route(**kw):
    r = {
        "a_node": "studio", "b_node": "spark",
        "a_iface": "cx0", "a_ip": "169.254.162.115",
        "b_iface": "cx0", "b_ip": "169.254.162.106",
        "media": "wired", "thunderbolt": False, "rdma_capable": True,
        "rtt_tcp_ms": None, "rtt_udp_ms": None,
        "gbps_a2b": 9.41, "gbps_b2a": 9.08,
        "latency_us": 6.96, "path_mtu": 1024,
    }
    r.update(kw)
    return r


def _tcp_route():
    return {
        "a_node": "studio", "b_node": "spark",
        "a_iface": "en24", "a_ip": "10.9.0.1",
        "b_iface": "enp1s0f0np0", "b_ip": "10.9.0.2",
        "media": "wired", "thunderbolt": False, "rdma_capable": False,
        "rtt_tcp_ms": 0.35, "rtt_udp_ms": 0.3,
        "gbps_a2b": 12.3, "gbps_b2a": 12.1,
        "latency_us": None, "path_mtu": None,
    }


def _info(hidden=2048):
    return {"hidden": hidden, "layers": 80}


def _boundary(route, info=None):
    out = planner._boundaries(_links(route), ["studio", "spark"],
                              info or _info())
    return out[0]


def test_roce_boundary_hops_on_measured_latency():
    """A RoCE route's per-token hop cost is transfer time at its gbps plus
    its measured latency - not a zero TCP rtt (which would understate the
    hop by hiding the verbs round trip)."""
    b = _boundary(_roce_route())
    act_ms = 8192 * 8 / 1e9 / 9.08 * 1000  # bottleneck direction wins  # 1 token, bf16 hidden, at 9.41 Gbit/s
    assert b["latency_us"] == 6.96
    assert b["path_mtu"] == 1024
    assert b["per_token_ms"] == round(act_ms + 6.96 / 1000.0, 4)


@pytest.mark.parametrize("legacy", [False, True], ids=["named-endpoints", "legacy-pair-order"])
def test_reversed_studio_spark_boundary_names_the_source_endpoint_first(legacy):
    route = _roce_route(a_iface="studio-cx", b_iface="spark-cx", path_mtu=4096)
    if legacy:
        del route["a_node"], route["b_node"]
    forward, = planner._boundaries(_links(route), ["studio", "spark"], _info())
    reverse, = planner._boundaries(_links(route), ["spark", "studio"], _info())
    assert forward["route"] == "studio-cx:169.254.162.115 -> spark-cx:169.254.162.106"
    assert reverse["route"] == "spark-cx:169.254.162.106 -> studio-cx:169.254.162.115"
    assert reverse["gbps"] == forward["gbps"]
    assert reverse["per_token_ms"] == forward["per_token_ms"]
    assert reverse["path_mtu"] == forward["path_mtu"] == 4096


def test_roce_hop_beats_tcp_hop_in_planner_terms():
    """The 50x decode-hop story through the planner's own math: the RoCE
    boundary's per-token cost is far under the TCP boundary's."""
    roce = _boundary(_roce_route())
    tcp = _boundary(_tcp_route())
    assert tcp["per_token_ms"] > 0.35  # dominated by its 0.35 ms rtt
    assert roce["per_token_ms"] < 0.05  # dominated by its 6.96 us hop
    assert roce["per_token_ms"] < tcp["per_token_ms"] / 10


def test_tcp_boundary_math_unchanged():
    """Regression: a route without latency_us scores exactly as before
    (bulk gbps plus TCP rtt); nothing moved for non-RDMA links."""
    b = _boundary(_tcp_route())
    act_ms = 8192 * 8 / 1e9 / 12.1 * 1000  # bottleneck direction wins
    assert b["per_token_ms"] == round(act_ms + 0.35, 4)
    assert b["latency_us"] is None and b["path_mtu"] is None


def _plan(boundaries):
    return {"mode": "pipeline", "model": "test-model", "layers": 80,
            "kv_layers": 80, "kv_bytes_per_token": 0,
            "decode_tail": "spark", "stages": [{"node": "studio", "max_layers": 40}, {"node": "spark", "max_layers": 40}],
            "boundaries": boundaries}


def test_a_path_mtu_of_4096_reaches_the_boundary_and_costs_the_same_hop():
    """MelonDMA 0.606 is the first driver that passes a path MTU above 1024 (docs/m1-rdma.md), and a pair file may
    ask for 4096. The planner carries it into the plan and scores the hop as it does at 1024: on the measured
    latency, not on the MTU."""
    small, large = _boundary(_roce_route()), _boundary(_roce_route(path_mtu=4096))
    assert large["path_mtu"] == 4096
    assert large["latency_us"] == 6.96
    assert large["per_token_ms"] == small["per_token_ms"]


def test_plan_table_shows_hop_microseconds_for_roce():
    """The printed boundary names the measured hop in microseconds on a
    RoCE route and keeps the rtt wording on a TCP route."""
    info = _info()
    table = planner.plan_table(_plan(planner._boundaries(
        _links(_roce_route()), ["studio", "spark"], info)))
    assert "hop 6.96 us" in table
    table = planner.plan_table(_plan(planner._boundaries(
        _links(_tcp_route()), ["studio", "spark"], info)))
    assert "rtt 0.35 ms" in table
