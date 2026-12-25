"""RoCEv2 route facts: media class, latency/mtu slots, output parsers, and the
plain-words label. The live Studio<->Spark ConnectX path measured 6.96 us
typical latency at path MTU 1024 (9.41 Gbit/s goodput, payload verified);
these tests pin the pure logic so planner scoring can trust the numbers."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import probe


def _ifaces(rdma):
    return [
        {"name": "cx0", "ips": [{"ip": "169.254.162.115", "prefix": 16}],
         "wireless": False, "thunderbolt": False, "rdma": rdma},
        {"name": "en0", "ips": [{"ip": "192.168.10.20", "prefix": 24}],
         "wireless": False, "thunderbolt": False, "rdma": False},
    ]


def _node(name, rdma):
    return {"name": name, "ip": "127.0.0.1", "port": 8030,
            "interfaces": _ifaces(rdma)}


def test_rdma_pair_route_carries_roce_annotation_and_slots():
    """Two RDMA-capable interfaces annotate the route rdma_capable and get
    measurement slots; media stays physical ('wired') per the annotation
    contract, and one direct rdma-rdma pair exists for the cable subnet."""
    routes = probe.candidate_routes(_node("studio", True), _node("spark", True))
    roce = [r for r in routes if r["rdma_capable"]]
    assert len(roce) == 1
    assert roce[0]["media"] == "wired"
    assert roce[0]["latency_us"] is None and roce[0]["path_mtu"] is None


def test_non_rdma_pair_has_no_roce_slots_annotation():
    routes = probe.candidate_routes(_node("a", False), _node("b", False))
    assert all(not r["rdma_capable"] for r in routes)


DEVINFO = """hca_id: rocep1s0f0
    port: 1
        State: PORT_ACTIVE
        Physical State: LinkUp
        active_mtu: 1024
"""


def test_parse_ibv_port_reads_state_and_mtu():
    facts = probe.parse_ibv_port(DEVINFO)
    assert facts == {"active": True, "path_mtu": 1024}


def test_parse_ibv_port_down_port_has_no_facts():
    down = DEVINFO.replace("PORT_ACTIVE", "PORT_DOWN")
    assert probe.parse_ibv_port(down) is None


LAT_OUT = """latency 64 B n=500: min 6.62 typical 6.96 avg 6.97 p99 7.33 max 7.38 us
goodput 1 MiB depth 32: 9.41 Gbit/s, 1122 ops/s
"""


def test_parse_mlx_lat_reads_typical_and_goodput():
    facts = probe.parse_mlx_lat_out(LAT_OUT)
    assert facts["latency_us"] == 6.96
    assert facts["gbps"] == 9.41
    assert facts["ops_s"] == 1122


def test_parse_mlx_lat_reads_real_tool_format():
    """The real mlx_lat prints ops/s first, no comma (w7R's review of the
    receipt shape); the parser must not assume the prose order."""
    real = """mlx_lat goodput 1 MiB depth 32 3s mtu 1024:
1122 ops/s 9.41 Gbit/s payload verified
"""
    facts = probe.parse_mlx_lat_out(real)
    assert facts["gbps"] == 9.41
    assert facts["ops_s"] == 1122


def test_parse_mlx_lat_reads_label_first_ops():
    """mlx_lat can also print printf-style 'ops/s %.0f' (w7R round 2): the
    number may follow the label instead of preceding it."""
    facts = probe.parse_mlx_lat_out("goodput 1 MiB depth 32 3s:\n"
                                    "ops/s 1122 9.41 Gbit/s\n")
    assert facts["gbps"] == 9.41
    assert facts["ops_s"] == 1122


def test_roce_route_facts_combine_both_outputs():
    facts = probe.roce_route_facts(DEVINFO, LAT_OUT)
    assert facts == {"roce": True, "latency_us": 6.96, "gbps": 9.41,
                     "ops_s": 1122, "path_mtu": 1024}


def test_measure_route_populates_roce_numbers(monkeypatch):
    """End to end with the verbs probe mocked: measure_route on an
    rdma_capable route fills latency_us/path_mtu from roce_route_facts, and
    the label earns 'network - fastest' from the measured latency."""
    monkeypatch.setattr(probe, "check_live", lambda route, nodes: True)
    monkeypatch.setattr(probe, "measure_bandwidth", lambda *a, **k: None)
    route = _roce_route()
    nodes = {"studio": {"ip": "127.0.0.1", "port": 8030},
             "spark": {"ip": "127.0.0.1", "port": 8030}}
    probe.measure_route(route, nodes,
                        roce_probe=lambda r: (DEVINFO, LAT_OUT))
    assert route["latency_us"] == 6.96
    assert route["path_mtu"] == 1024
    assert probe.link_label(route) == "network — fastest"


def test_measure_route_falls_back_clean_without_tools(monkeypatch):
    """Absent or failing verbs binaries: the probe returns empty output, the
    route keeps None numbers and the plain label - RoCE numbers are optional,
    never a hard requirement."""
    monkeypatch.setattr(probe, "check_live", lambda route, nodes: True)
    monkeypatch.setattr(probe, "measure_bandwidth", lambda *a, **k: None)
    route = _roce_route()
    nodes = {"studio": {"ip": "127.0.0.1", "port": 8030},
             "spark": {"ip": "127.0.0.1", "port": 8030}}

    def dead_tools(route):
        raise OSError("ibv_devinfo: No such file")

    probe.measure_route(route, nodes, roce_probe=dead_tools)
    assert route["latency_us"] is None
    assert route["path_mtu"] is None
    assert probe.link_label(route) == "network"


def test_roce_route_facts_empty_when_port_down():
    down = DEVINFO.replace("PORT_ACTIVE", "PORT_DOWN")
    assert probe.roce_route_facts(down, LAT_OUT) == {}


def _roce_route(**kw):
    r = {
        "a_node": "studio", "b_node": "spark",
        "a_iface": "cx0", "a_ip": "169.254.162.115",
        "b_iface": "cx0", "b_ip": "169.254.162.106",
        "media": "wired", "thunderbolt": False, "rdma_capable": True,
        "rtt_tcp_ms": 0.4, "rtt_udp_ms": 0.3,
        "gbps_a2b": None, "gbps_b2a": None,
        "latency_us": None, "path_mtu": None,
    }
    r.update(kw)
    return r


def test_roce_label_needs_a_measurement():
    """No numbers measured: the label stays the bare class word."""
    assert probe.link_label(_roce_route()) == "network"


def test_roce_label_gbps_is_fast():
    r = _roce_route(gbps_a2b=9.41, gbps_b2a=9.08)
    assert probe.link_label(r) == "network — fast"


def test_roce_label_sub50us_latency_is_fastest():
    """The 6.96 us decode hop is a real measurement: it earns 'fastest' even
    at 9.41 Gbit/s, because per-token hops are latency-bound."""
    r = _roce_route(gbps_a2b=9.41, gbps_b2a=9.08, latency_us=6.96, path_mtu=1024)
    assert probe.link_label(r) == "network — fastest"


def test_wired_without_rdma_latency_stays_fast():
    """The latency rule must not leak into plain non-RDMA routes."""
    r = _roce_route()
    r["rdma_capable"] = False
    r["latency_us"] = 6.96
    r["gbps_a2b"] = r["gbps_b2a"] = 2.5
    assert probe.link_label(r) == "network — fast"


def test_parse_mlx_lat_malformed_numbers_degrade_to_none():
    """A malformed numeric field (a dotted run like '1.2.3' or '1..5') used
    to raise in float() - and _measure_roce calls the parser outside its
    graceful try, so one weird mlx_lat line crashed the whole route
    measurement, against the 'optional facts, never a failure' contract.
    The field now stays None; other fields still parse."""
    for bad in ("typical 1.2.3 us", "ops/s 1.2.3", "1..5 Gbit/s"):
        facts = probe.parse_mlx_lat_out(bad)
        assert facts == {"latency_us": None, "gbps": None, "ops_s": None}
    facts = probe.parse_mlx_lat_out("typical 6.96 us\nops/s 1.2.3")
    assert facts["latency_us"] == 6.96 and facts["ops_s"] is None


def test_measure_route_degrades_on_malformed_tool_output(monkeypatch):
    monkeypatch.setattr(probe, "check_live", lambda route, nodes: True)
    monkeypatch.setattr(probe, "measure_bandwidth", lambda *a, **k: None)
    route = _roce_route()
    nodes = {"studio": {"ip": "127.0.0.1", "port": 8030},
             "spark": {"ip": "127.0.0.1", "port": 8030}}
    probe.measure_route(route, nodes,
                        roce_probe=lambda r: (DEVINFO, "ops/s 1.2.3"))
    assert route["latency_us"] is None
    assert route["path_mtu"] == 1024


def test_parse_mlx_lat_huge_digit_run_degrades_to_none():
    # A 400-digit number parses to inf on every runner; on main that inf
    # reached int() (OverflowError) and the latency field verbatim, while
    # the finite gate here must answer None for both fields.
    lat = "ops/s " + "9" * 400 + " typical " + "8" * 400 + " us"
    out = probe.parse_mlx_lat_out(lat)
    assert out["ops_s"] is None
    assert out["latency_us"] is None
    assert out["gbps"] is None
    # and the non-degenerate neighbours around it still parse
    out = probe.parse_mlx_lat_out("ops/s 12 typical 8.5 us")
    assert out["ops_s"] == 12
    assert out["latency_us"] == 8.5
