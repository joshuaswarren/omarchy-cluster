"""Calibrated placement and adapter execution without devices or network services."""
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from omarchy_cluster import cli, llamacpp_engine, speculative_split as split

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "spec-split-synthetic.json"
SMALL, LARGE = "synthetic/35b", "synthetic/560b"


@pytest.fixture
def profile():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_picks_fast_compatible_draft_and_keeps_verifier_on_roce_pipeline(profile):
    small, large = (split.select(profile, model, 128) for model in (SMALL, LARGE))
    assert small.draft["node"] == "m6" and small.draft["id"] == "2b"
    assert large.draft["node"] == "m5-max" and large.draft["id"] == "dspark"
    assert large.target["nodes"] == ["spark-a", "spark-b", "studio"]
    assert large.target["fabric"] == "rocev2"
    for plan in (small, large):
        assert plan.estimated_ms < plan.direct_ms
        assert plan.widths[0] == plan.widths[1] == 0
        assert all(0 <= width < left for left, width in enumerate(plan.widths) if left)


def test_returns_target_only_for_short_requests_and_rejects_incompatible_drafts(profile):
    assert split.select(profile, SMALL, 2).draft is None
    profile["drafts"][0]["tokenizer"] = "other-vocabulary"
    assert split.select(profile, SMALL, 128).draft["id"] == "9b"
    profile["budgets"]["m5-max"] = 1000
    assert split.select(profile, SMALL, 128).draft is None


def test_contract_requires_target_state_abi_and_a_measured_closed_roce_ring(profile):
    profile["drafts"][-1]["state_format"] = "incompatible-layout"
    assert split.select(profile, LARGE, 128).draft is None
    profile["links"]["pairs"] = [p for p in profile["links"]["pairs"] if (p["a"], p["b"]) != ("spark-b", "studio")]
    with pytest.raises(split.SplitError, match="no reachable, memory-feasible verifier"):
        split.select(profile, LARGE, 128)


def test_adapter_tcp_uses_matching_destination_and_direction_not_rdma_latency():
    slow = {"a_ip": "192.0.2.1", "b_ip": "192.0.2.2", "gbps_a2b": 10, "gbps_b2a": 1,
            "rtt_tcp_ms": 1, "latency_us": 5, "rdma_capable": True}
    other = {**slow, "b_ip": "192.0.2.9", "rtt_tcp_ms": 0.1}
    links = {"pairs": [{"a": "a", "b": "b", "routes": [slow, other]}]}
    assert split._rpc_ms(links, "a", "b", 125000, 250000, "192.0.2.2") == pytest.approx(3.1)
    reverse = {"pairs": [{"a": "a", "b": "b", "pinned": slow}]}
    assert split._rpc_ms(reverse, "b", "a", 125000, 250000, "192.0.2.1") == pytest.approx(2.2)
    assert split._rpc_ms(links, "a", "b", 125000, 250000, "192.0.2.99") is None


def test_large_target_state_payload_can_make_split_lose_to_direct(profile):
    profile["targets"][-1]["state_wire_bytes"] = 10**10
    assert split.select(profile, LARGE, 128).draft is None


def single_width_profile(profile):
    draft = profile["drafts"][0]
    draft["widths"] = [{"width": 2, "draft_ms": 1, "accepted_prefix_counts": [0, 0, 5]}]
    profile["drafts"] = [draft]
    profile["targets"][0]["decode_ms"] = 20
    profile["targets"][0]["verify_ms"]["2"] = 10
    return profile


class Engines:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def __call__(self, url, body):
        path = urlsplit(url).path
        self.calls.append((path, body))
        if path == "/generate":
            return {"text": "direct target", "completion_tokens": 1}
        if path == "/spec/start":
            return {"session": "target-kv", "prompt_ids": [1, 2], "state": "initial-state"}
        if path == "/spec/draft-start":
            return {"session": "draft-kv"}
        if path == "/spec/propose":
            return {"tokens": list(range(10, 10 + body["width"]))}
        if path == "/spec/verify":
            return next(self.replies)
        if path == "/spec/finish":
            return {"text": "target detokenized", "completion_tokens": 8}
        assert path == "/spec/close"
        return {}

    def received(self, path):
        return [body for p, body in self.calls if p == path]


def test_zero_acceptance_commits_correction_and_never_replays_rejected_proposals(profile):
    p = single_width_profile(profile)
    engines = Engines([{"accepted": 0, "next_token": 90}, {"accepted": 2, "next_token": 91},
                       {"accepted": 2, "next_token": 92}])
    inputs = {"messages": [{"role": "user", "content": "preserve template"}], "greedy": True,
              "max_tokens": 8, "stream": True}
    result = split.generate(p, SMALL, inputs, post=engines, clock=lambda: 0)
    start, = engines.received("/spec/start")
    assert start["request"]["messages"] == inputs["messages"] and start["request"]["stream"] is False
    assert [q["committed"] for q in engines.received("/spec/propose")] == [[], [90], [10, 11, 91]]
    assert engines.received("/spec/finish") == [{"session": "target-kv", "remaining": 1}]
    assert engines.received("/spec/close") == [{"session": "draft-kv"}, {"session": "target-kv"}]
    assert result["text"] == "target detokenized"
    assert result["telemetry"]["spec_split"]["accepted_tokens"] == 4


def test_live_slowdown_falls_back_on_same_target_session(profile):
    engines = Engines([{"accepted": 0, "next_token": 90}, {"accepted": 0, "next_token": 91}])
    clock = iter([0, 0.06, 0.06, 0.12])
    r = split.generate(single_width_profile(profile), SMALL, {"greedy": True, "max_tokens": 12},
                       post=engines, clock=lambda: next(clock))
    assert engines.received("/spec/finish") == [{"session": "target-kv", "remaining": 10}]
    assert not engines.received("/generate")
    assert r["telemetry"]["spec_split"]["fallback"] == "measured-rounds-slower-than-target"


def test_sampler_requests_bypass_greedy_speculation_unchanged(profile):
    engines = Engines([])
    split.generate(profile, SMALL, {"greedy": False, "max_tokens": 128, "sampling": {"temperature": 0.7}}, post=engines)
    assert engines.calls == [("/generate", {"greedy": False, "max_tokens": 128,
                                            "sampling": {"temperature": 0.7}, "stream": False})]


def test_dspark_state_comes_from_target_and_eos_stops_rounds(profile):
    engines = Engines([{"accepted": 0, "next_token": 90, "state": "second-state"}, {"accepted": 1, "stop": True}])
    split.generate(profile, LARGE, {"greedy": True, "max_tokens": 128}, post=engines, clock=lambda: 0)
    assert [x["state"] for x in engines.received("/spec/propose")] == ["initial-state", "second-state"]
    assert engines.received("/spec/finish") == [{"session": "target-kv", "remaining": 0}]


def test_failed_verifier_contract_closes_both_sessions_without_retry(profile):
    engines = Engines([{"accepted": 2}])
    with pytest.raises(split.SplitError, match="authoritative correction"):
        split.generate(single_width_profile(profile), SMALL, {"greedy": True, "max_tokens": 12},
                       post=engines, clock=lambda: 0)
    assert len(engines.received("/spec/verify")) == 1 and len(engines.received("/spec/close")) == 2
    assert not engines.received("/spec/finish")


def test_latency_simulation_replays_same_seed_and_beats_target_only_in_fixture(profile):
    for model in (SMALL, LARGE):
        report = split.simulate(profile, model, 128, trials=80, seed=902)
        assert report == split.simulate(profile, model, 128, trials=80, seed=902)
        assert report["simulated"] and report["mean_ms"] < report["target_only_ms"]
        assert report["p95_ms"] > 0


def test_simulation_cli_does_not_invoke_http(profile, monkeypatch, capsys):
    monkeypatch.setattr(split, "_post", lambda *a, **kw: pytest.fail("simulation called an adapter"))
    split.main([str(FIXTURE), LARGE, "--simulate", "--trials", "3"])
    assert json.loads(capsys.readouterr().out)["plan"]["draft"] == "dspark"


def test_serve_cli_launches_scheduler_and_wires_gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    launched = []
    monkeypatch.setattr(cli, "_spawn", lambda argv, log: (launched.append(argv) or SimpleNamespace(pid=42), log))
    monkeypatch.setattr(cli, "_write_state", lambda state: None)
    monkeypatch.setattr(llamacpp_engine, "wait_http", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, count: launched.append((state, engine)))
    cli.main(["serve", SMALL, "--engine", "spec-split", "--spec-profile", str(FIXTURE)])
    assert launched[0][1:4] == ["-m", "omarchy_cluster.speculative_split", str(FIXTURE)]
    assert launched[1][0]["local_pids"] == [42]
    assert launched[1][1] == "http://127.0.0.1:8031"
