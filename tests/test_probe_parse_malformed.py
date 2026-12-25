"""Malformed mlx_lat numbers degrade to None instead of crashing route
discovery: `[0-9.]+` also matches a dot-only or multi-dot span ("typical
...", "5.5.5"), which float() refuses with a raw ValueError -- the exact
crash #342 stopped for agent facts and #345's claim promises for these
numbers. Offline, pure parsers."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import probe


def test_a_dot_only_span_degrades_to_none():
    assert probe.parse_mlx_lat_out("typical ...") == {"latency_us": None, "gbps": None, "ops_s": None}
    assert probe.parse_mlx_lat_out("ops/s ..")["ops_s"] is None


def test_a_multi_dot_span_degrades_to_none():
    out = probe.parse_mlx_lat_out("typical 5.5.5 us and 12.34.56 Gbit/s")
    assert out == {"latency_us": None, "gbps": None, "ops_s": None}


def test_valid_numbers_still_parse():
    out = probe.parse_mlx_lat_out("typical 6.96 us\n9.41 Gbit/s\nops/s 1234")
    assert out == {"latency_us": 6.96, "gbps": 9.41, "ops_s": 1234}
    # the tool's print order is ops/s first, prose the other way
    reversed_out = probe.parse_mlx_lat_out("1234 ops/s")
    assert reversed_out["ops_s"] == 1234


def test_one_bad_span_does_not_poison_the_others():
    out = probe.parse_mlx_lat_out("typical 6.96 us\n.. Gbit/s")
    assert out["latency_us"] == 6.96
    assert out["gbps"] is None and out["ops_s"] is None


def test_empty_and_none_input_stay_all_none():
    assert probe.parse_mlx_lat_out("")["ops_s"] is None
    assert probe.parse_mlx_lat_out(None) == {"latency_us": None, "gbps": None, "ops_s": None}


def test_route_facts_survive_a_garbled_lat_out():
    devinfo = "active_mtu: 4\nPORT_ACTIVE"
    facts = probe.roce_route_facts(devinfo, "typical ...")
    assert facts.get("roce") is True
    assert facts["latency_us"] is None
    assert facts["path_mtu"] == probe._IB_MTU_BYTES.get(4)


def test_an_absurdly_long_number_degrades_to_none():
    # _NUM's strict shape still admits a digit run that overflows float():
    # 400 digits parse to inf -- ops_s then dies in int(inf), latency stores
    # a lie of inf microseconds. Both degrade instead of reporting it.
    too_long = "9" * 400
    assert probe.parse_mlx_lat_out(f"ops/s {too_long}")["ops_s"] is None
    assert probe.parse_mlx_lat_out(f"typical {too_long} us")["latency_us"] is None
