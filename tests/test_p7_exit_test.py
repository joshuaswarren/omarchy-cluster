"""DH-P7-09: the P7 exit test's pure checks, driven with stub data so the
pass/fail logic is proven without a pool. The HTTP-facing driver is exercised
against the live pool per the ticket; these tests pin the logic."""
import pytest

from omarchy_cluster import p7_exit_test as p7


def topology(nodes):
    return {"nodes": nodes}


def test_discover_needs_the_min_node_count():
    ok, detail = p7.check_discover_nodes(lambda: ["a", "b"], 2)
    assert ok and "2 peers" in detail
    ok, detail = p7.check_discover_nodes(lambda: ["a"], 2)
    assert not ok and "1 peers" in detail


def test_topology_passes_on_live_memory_numbers():
    ok, detail, nodes = p7.check_topology_data(topology([
            {"node": "mac", "mem_total": 68719476736},
            {"node": "jw", "mem_total": 34359738368},
        ]), 2)
    assert ok
    assert "2 nodes" in detail


def test_topology_fails_on_a_missing_or_bad_memory_number():
    bad = topology([{"node": "mac", "mem_total": 68719476736},
                    {"node": "jw", "mem_total": None}])
    ok, detail, _ = p7.check_topology_data(bad, 2)
    assert not ok and "no live memory" in detail


def test_link_labels_fail_without_plain_words():
    nodes = [{"node": "mac", "links": [{"label": "ib0"}]}]
    ok, detail = p7.check_link_labels(nodes)
    assert not ok and "ib0" in detail


def test_link_labels_pass_on_plain_words():
    nodes = [{"node": "mac", "links": [{"label": "cable \u2014 fastest"}]}]
    assert p7.check_link_labels(nodes)[0]


def test_concurrency_pass_needs_the_200_non_empty_verdict():
    report = {"all_200_non_empty": True, "errors": [],
              "tokens_per_s": 12.5, "p50_ms": 100, "p95_ms": 200}
    ok, detail, raw = p7.check_concurrency(lambda *a, **k: report, "gw", 2, 2)
    assert ok and "tokens_per_s=12.5" in detail

    report["all_200_non_empty"] = False
    ok, detail, _ = p7.check_concurrency(lambda *a, **k: report, "gw", 2, 2)
    assert not ok
