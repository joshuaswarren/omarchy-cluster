"""omarchy-cluster bench: a stage's timings, and the pipeline's from its stages."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import bench  # noqa: E402


def stage(rank, prefill_s, decode_s, read_s, split=(32, 32)):
    return {"rank": rank, "split": list(split), "layers": 4, "prompt": 64, "decode": 8, "prefill_s": prefill_s,
            "decode_s_per_token": decode_s, "prefill_read_s": read_s, "decode_read_s_per_token": read_s / 8}


def test_combine_adds_every_stage_and_each_hop():
    got = bench.combine([stage(0, 2.0, 0.5, 0.8), stage(1, 6.0, 1.5, 4.0)], hop_ms=10.0)
    # one request crosses both stages in turn: 2 + 6 s plus the boundary's 3 exchanges; decode 0.5 + 1.5 s plus 3
    assert got["prefill_s"] == pytest.approx(8.03)
    assert got["prefill_tok_s"] == pytest.approx(64 / 8.03)
    assert got["decode_s_per_token"] == pytest.approx(2.03)
    assert got["decode_tok_s"] == pytest.approx(1 / 2.03)
    assert got["slowest_stage"] == 1
    assert got["decode_read_share"] == pytest.approx((0.1 + 0.5) / 2.03)


def test_combine_refuses_stages_of_different_runs_or_a_partial_pipeline():
    with pytest.raises(ValueError):
        bench.combine([stage(0, 1, 1, 0), dict(stage(1, 1, 1, 0), prompt=32)])
    with pytest.raises(ValueError):
        bench.combine([stage(0, 1, 1, 0), stage(0, 1, 1, 0)])
    with pytest.raises(ValueError):  # ranks 0 and 2 of a three-rank split are not a pipeline
        bench.combine([stage(0, 1, 1, 0, (20, 20, 24)), stage(2, 1, 1, 0, (20, 20, 24))])
    with pytest.raises(ValueError):
        bench.combine([stage(0, 1, 1, 0), stage(1, 1, 1, 0, (30, 34))])


def test_combine_refuses_a_corrupted_report_by_name():
    """JSON admits NaN, and a report field can be negative, zero or absent:
    all used to sum into a "measured" pipeline or crash a division."""
    base = [stage(0, 1.0, 0.5, 0.8), stage(1, 2.0, 1.0, 1.6)]
    for k, v in (("prefill_s", float("nan")), ("prefill_s", -1.0), ("prefill_s", "x"),
                 ("decode_s_per_token", float("inf")), ("decode_read_s_per_token", -0.1),
                 ("decode_s_per_token", True), ("prompt", 64.5), ("prompt", 0), ("layers", 0),
                 ("decode", -2), ("rank", 0.0), ("rank", "0")):
        bad = dict(base[0], **{k: v})
        with pytest.raises(ValueError, match="stage report 0"):
            bench.combine([bad, base[1]])
    for k in ("rank", "prefill_s", "decode_s_per_token"):
        bad = dict(base[0])
        del bad[k]
        with pytest.raises(ValueError, match="has no"):
            bench.combine([bad, base[1]])
    # every time may be zero, but a zero-time pipeline has no rate to report
    with pytest.raises(ValueError, match="zero-time"):
        bench.combine([stage(0, 0.0, 0.0, 0.0), stage(1, 0.0, 0.0, 0.0)])
    for hop in (float("nan"), -1.0):
        with pytest.raises(ValueError, match="hop_ms"):
            bench.combine(base, hop_ms=hop)


def test_dry_stage_times_prefill_decode_and_expert_reads(tmp_path):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    kw = dict(layers=2, experts=16, top_k=4, hidden=64, inter=96, capacity=6, prompt=8, decode=3, seed=1)
    got = bench.dry(str(tmp_path / "a"), **kw)
    assert got["decode"] == 3 and got["prefill_s"] > 0 and got["decode_s_per_token"] > 0
    # every streamed projection read at least the top_k experts of its first call, and the bytes are the reads'
    assert got["reads"] >= 2 * 2 * 4
    assert got["read_bytes"] == got["reads"] * got["expert_bytes"]
    assert 0 < got["prefill_read_s"] <= got["prefill_s"]
    json.dumps(got)
    # same seed, same weights and inputs: the same output, so an A/B of the read path can check it changed nothing
    again = bench.dry(str(tmp_path / "b"), **kw)
    assert again["checksum"] == got["checksum"]
