"""DH-P7-09: the P7 exit test's pure checks, driven with stub data shaped
like the real producers (hub.py's /v1/topology serializer, probe.py's edge
fields, discover.py's node dicts) so the pass/fail logic is proven without a
pool. The HTTP-facing driver is exercised against the live pool per the
ticket; these tests pin the logic."""
from __future__ import annotations

import pytest

from omarchy_cluster import p7_exit_test as p7


def hub_topology(nodes: dict, links: list) -> dict:
    """The /v1/topology shape: nodes keyed by name with registry fields and
    a facts dict; edges flat at "links" with probe's media/gbps fields."""
    return {"nodes": nodes, "links": links}


def node_entry(mem: int | None) -> dict:
    facts = {} if mem is None else {"memory_total_bytes": mem}
    return {"age_s": 3, "seq": 7, "up": True, "facts": facts}


def test_discover_needs_the_min_node_count():
    ok, detail = p7.check_discover_nodes(lambda: ["a", "b"], 2)
    assert ok and "2 peers" in detail
    ok, detail = p7.check_discover_nodes(lambda: ["a"], 2)
    assert not ok and "1 peers" in detail


def test_answer_discover_names_takes_error_none_only():
    found = {
        "mac": {"name": "mac", "ip": "1", "port": 8030, "source": "hostfile",
                "facts": {"memory_total_bytes": 1}, "error": None},
        "jw": {"name": "jw", "ip": "2", "port": 8030, "source": "mdns",
               "facts": None,
               "error": "not joined: run `omarchy-cluster bootstrap` for jw"},
        "stray": "not even a dict",
    }
    assert p7.answer_discover_names(found) == ["mac"]


def test_topology_passes_on_live_memory_numbers():
    topo = hub_topology(
        {"mac": node_entry(68719476736), "jw": node_entry(34359738368)}, [])
    ok, detail, edges = p7.check_topology_data(topo, 2)
    assert ok and "2 nodes" in detail and edges == []


def test_topology_fails_on_a_missing_or_bad_memory_number():
    topo = hub_topology({"mac": node_entry(68719476736),
                         "jw": node_entry(None)}, [])
    ok, detail, _ = p7.check_topology_data(topo, 2)
    assert not ok and "jw" in detail and "no live memory" in detail
    ok, detail, _ = p7.check_topology_data(
        hub_topology({"mac": node_entry(-5), "jw": node_entry(1)}, []), 2)
    assert not ok


def test_topology_takes_the_real_list_shape_too():
    ok, detail, _ = p7.check_topology_data(
        {"nodes": [node_entry(1), node_entry(2)], "links": []}, 2)
    assert ok and "2 nodes" in detail


def edge(media, a2b=None, b2a=None):
    return {"a": "mac", "b": "jw", "media": media,
            "gbps_a2b": a2b, "gbps_b2a": b2a}


def test_link_labels_fail_without_plain_words():
    ok, detail = p7.check_link_labels([edge("?")])
    assert not ok and "?" in detail


def test_link_labels_pass_on_probe_media_words():
    ok, detail = p7.check_link_labels([
        edge("wired", 10.0, 10.0),   # network — fast
        edge("wifi"),                # Wi-Fi — slower
        edge("tailscale", 0.5, 0.4), # network — fast
        edge("wired"),               # network
    ])
    assert ok and "plain-words" in detail


def test_concurrency_pass_needs_the_pass_verdict_and_zero_errors():
    # shaped exactly like bench_concurrency.run_batches' return statement
    report = {"gateway": "gw", "batches": 2, "width": 2, "requests": 4,
              "ok": 4, "errors": 0, "error_kinds": [],
              "aggregate_tokens": 16, "aggregate_tokens_per_s": 12.5,
              "wall_s": 1.3, "batch_wall_s": [0.6, 0.7],
              "p50_s": 0.1, "p95_s": 0.2,
              "baseline_sequential": {"requests": 2, "p50_s": 0.2,
                                      "p95_s": 0.3, "tokens": 8, "errors": 0},
              "verdict": "pass"}
    ok, detail, raw = p7.check_concurrency(lambda *a, **k: report, "gw", 2, 2)
    assert ok and "aggregate_tokens_per_s=12.5" in detail and raw is report

    report["verdict"] = "fail"
    ok, _, _ = p7.check_concurrency(lambda *a, **k: report, "gw", 2, 2)
    assert not ok

    report.update({"verdict": "pass", "errors": 2})
    ok, _, _ = p7.check_concurrency(lambda *a, **k: report, "gw", 2, 2)
    assert not ok


def test_link_labels_fail_when_the_topology_has_no_edges():
    ok, detail = p7.check_link_labels([])
    assert not ok and "no links" in detail


def _run_main(monkeypatch, capsys, topology, labels):
    """Drive main() the way the script runs: argv stubs, every network leg
    monkeypatched, bench skipped; returns (exit code, printed report lines)."""
    import sys
    monkeypatch.setattr(p7, "check_discover_nodes",
                        lambda run, min_nodes: (True, "stub peers"))
    monkeypatch.setattr(p7, "check_topology", topology)
    monkeypatch.setattr(p7, "check_link_labels", labels)
    monkeypatch.setattr(p7, "check_chat", lambda *a, **k: (True, "chat ok"))
    monkeypatch.setattr(sys, "argv",
                        ["p7", "--hub", "http://h", "--gateway",
                         "http://g", "--skip-bench"])
    code = p7.main()
    return code, capsys.readouterr().out.splitlines()


def test_labels_raise_reports_gap48_and_never_doubles_gap47(monkeypatch, capsys):
    """The w7z finding: check_link_labels raising must fail gap-48 by its own
    name - not emit a second gap-47 row claiming the topology fetch died."""

    def ok_topology(hub, timeout, min_nodes):
        return True, "2 nodes", [{"media": "wired"}]

    def raising_labels(nodes):
        raise RuntimeError("boom in labels")

    code, lines = _run_main(monkeypatch, capsys, ok_topology, raising_labels)
    gap47 = [line for line in lines if "gap-47" in line]
    gap48 = [line for line in lines if "gap-48" in line]
    assert len(gap47) == 1 and gap47[0].startswith("PASS")
    assert len(gap48) == 1 and gap48[0].startswith("FAIL")
    assert "boom in labels" in gap48[0]
    assert "boom in labels" not in " ".join(gap47)
    assert code == 1


def test_topology_fetch_fail_marks_gap48_not_run(monkeypatch, capsys):
    def dying_topology(hub, timeout, min_nodes):
        raise RuntimeError("fetch died")

    def unused_labels(nodes):  # must never be reached
        raise AssertionError("labels ran without a topology")

    code, lines = _run_main(monkeypatch, capsys, dying_topology, unused_labels)
    gap47 = [line for line in lines if "gap-47" in line]
    gap48 = [line for line in lines if "gap-48" in line]
    assert len(gap47) == 1 and gap47[0].startswith("FAIL")
    assert "fetch died" in gap47[0]
    assert len(gap48) == 1 and "not run: the topology fetch failed" in gap48[0]
    assert code == 1
