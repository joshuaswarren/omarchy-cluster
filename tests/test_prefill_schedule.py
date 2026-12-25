"""Chunked prefill schedule: split a prompt into chunks and overlap them across the pipeline's stages, so
stage s works on chunk c while stage s+1 works on chunk c-1. Offline and deterministic: no model, no GPU, no
network; every figure comes from synthetic stage times."""
import pytest

from omarchy_cluster import prefill_schedule as ps


def test_chunk_sizes_split_the_prompt_with_a_short_last_chunk():
    assert ps.chunk_sizes(70, 32) == [32, 32, 6]
    assert ps.chunk_sizes(64, 32) == [32, 32]
    assert ps.chunk_sizes(5, 32) == [5]


def test_chunk_sizes_default_is_32_tokens():
    assert ps.DEFAULT_CHUNK == 32
    assert ps.chunk_sizes(100) == [32, 32, 32, 4]


@pytest.mark.parametrize("prompt,chunk", [(0, 32), (-1, 32), (10, 0), (10, -4)])
def test_chunk_sizes_reject_non_positive_arguments(prompt, chunk):
    with pytest.raises(ValueError):
        ps.chunk_sizes(prompt, chunk)


def test_one_chunk_is_the_sequential_pipeline():
    """One chunk crosses every stage in turn: the sum of the stage times plus one hop per boundary."""
    r = ps.simulate([4.0, 2.0, 3.0], prompt=96, chunk=96, hop_s=0.5)
    assert r["makespan_s"] == pytest.approx(4.0 + 2.0 + 3.0 + 2 * 0.5)
    assert r["chunks"] == 1


def test_equal_stages_follow_the_closed_form_pipeline_fill():
    """N equal stages, K equal chunks, free hops and no overhead: (N + K - 1) chunk-times."""
    n, k, total = 4, 8, 8.0
    r = ps.simulate([total] * n, prompt=256, chunk=32)
    assert r["chunks"] == k
    assert r["makespan_s"] == pytest.approx((n + k - 1) * total / k)
    assert r["bubble"] == pytest.approx((n - 1) / (n + k - 1))


def test_makespan_is_one_chunk_through_every_stage_plus_the_slowest_stage_for_the_rest():
    """Unequal stages: the slowest stage paces every chunk after the first."""
    stages = [1.0, 5.0, 2.0]
    k = 4
    r = ps.simulate(stages, prompt=128, chunk=32)
    assert r["makespan_s"] == pytest.approx(sum(stages) / k + (k - 1) * max(stages) / k)


def test_a_short_last_chunk_costs_in_proportion_to_its_tokens():
    """40 tokens in chunks of 32 and 8 on two stages of 10 s: costs 8 s and 2 s, stage 1 runs 8-16 then 16-18."""
    r = ps.simulate([10.0, 10.0], prompt=40, chunk=32)
    assert r["makespan_s"] == pytest.approx(18.0)
    assert sum(e["end_s"] - e["start_s"] for e in r["events"]) == pytest.approx(20.0)


def test_hops_add_latency_once_per_boundary_not_per_chunk():
    base = ps.simulate([4.0, 4.0], prompt=128, chunk=32)["makespan_s"]
    hopped = ps.simulate([4.0, 4.0], prompt=128, chunk=32, hop_s=0.25)["makespan_s"]
    assert hopped == pytest.approx(base + 0.25)


def test_per_token_hop_cost_scales_with_the_chunk():
    """A chunk's activations take hop_token_s per token to move: the last, short chunk moves less."""
    r = ps.simulate([1.0, 1.0], prompt=40, chunk=32, hop_token_s=0.01)
    events = {(e["stage"], e["chunk"]): e for e in r["events"]}
    assert events[(1, 0)]["start_s"] == pytest.approx(events[(0, 0)]["end_s"] + 32 * 0.01)
    assert events[(1, 1)]["start_s"] >= events[(0, 1)]["end_s"] + 8 * 0.01 - 1e-12


def test_chunk_overhead_is_paid_per_chunk_and_makes_tiny_chunks_lose():
    """Without overhead a smaller chunk is never slower; with it the sweep has an interior optimum."""
    stages = [6.0, 6.0, 6.0, 6.0]
    free = [ps.simulate(stages, prompt=512, chunk=c)["makespan_s"] for c in (512, 128, 32, 8, 1)]
    assert free == sorted(free, reverse=True)
    costly = {c: ps.simulate(stages, prompt=512, chunk=c, chunk_overhead_s=0.05)["makespan_s"]
              for c in (512, 128, 32, 8, 1)}
    best = min(costly, key=lambda c: costly[c])
    assert best not in (512, 1)


def test_the_schedule_respects_both_dependencies():
    r = ps.simulate([2.0, 3.0, 1.0], prompt=96, chunk=32, hop_s=0.1)
    ev = {(e["stage"], e["chunk"]): e for e in r["events"]}
    for (s, c), e in ev.items():
        if s > 0:  # needs the previous stage's chunk, and a hop
            assert e["start_s"] >= ev[(s - 1, c)]["end_s"] + 0.1 - 1e-12
        if c > 0:  # a stage runs one chunk at a time, in order
            assert e["start_s"] >= ev[(s, c - 1)]["end_s"] - 1e-12


def test_closing_hop_adds_the_ring_return_to_the_first_token():
    plain = ps.simulate([2.0, 2.0], prompt=64, chunk=32)["makespan_s"]
    ring = ps.simulate([2.0, 2.0], prompt=64, chunk=32, closing_hop_s=0.4)["makespan_s"]
    assert ring == pytest.approx(plain + 0.4)


def test_busy_time_is_conserved_and_bubble_is_the_idle_share():
    stages = [3.0, 1.0, 2.0]
    r = ps.simulate(stages, prompt=96, chunk=32, chunk_overhead_s=0.1)
    busy = sum(e["end_s"] - e["start_s"] for e in r["events"])
    assert busy == pytest.approx(sum(stages) + 3 * 3 * 0.1)
    assert r["bubble"] == pytest.approx(1.0 - busy / (3 * r["makespan_s"]))


def test_compare_reports_the_bubble_and_time_the_chunking_removes():
    c = ps.compare([6.0] * 4, prompt=256, chunk=32, hop_s=0.01, chunk_overhead_s=0.02)
    assert c["sequential"]["chunks"] == 1
    assert c["chunked"]["chunks"] == 8
    assert c["chunked"]["bubble"] < c["sequential"]["bubble"]
    assert c["speedup"] == pytest.approx(c["sequential"]["makespan_s"] / c["chunked"]["makespan_s"])
    assert c["speedup"] > 1.0


def test_a_single_stage_has_no_bubble_to_remove():
    c = ps.compare([5.0], prompt=256, chunk=32)
    assert c["sequential"]["bubble"] == pytest.approx(0.0)
    assert c["chunked"]["bubble"] == pytest.approx(0.0)
    assert c["speedup"] == pytest.approx(1.0)


@pytest.mark.parametrize("kwargs", [{"stage_s": []}, {"stage_s": [1.0, -1.0]}, {"stage_s": [1.0], "hop_s": -1.0},
                                    {"stage_s": [1.0], "chunk_overhead_s": -0.1}])
def test_invalid_inputs_are_refused(kwargs):
    with pytest.raises(ValueError):
        ps.simulate(kwargs.pop("stage_s"), prompt=64, chunk=32, **kwargs)


def test_main_prints_the_sweep_and_the_best_chunk(capsys):
    ps.main()
    out = capsys.readouterr().out
    assert "prompt 1024 tokens" in out
    assert "best chunk: %d" % ps.benchmark()["best_chunk"] in out
    assert len([ln for ln in out.splitlines() if ln.split()[:1] == ["32"]]) == 1


def test_the_benchmark_table_is_deterministic_and_pins_the_default_chunk():
    a, b = ps.benchmark(), ps.benchmark()
    assert a == b
    rows = {r["chunk"]: r for r in a["rows"]}
    assert 32 in rows and a["prompt"] in rows
    assert rows[a["prompt"]]["chunks"] == 1
    assert rows[32]["bubble"] < rows[a["prompt"]]["bubble"]
    assert rows[32]["makespan_s"] < rows[a["prompt"]]["makespan_s"]


def test_nonfinite_stage_times_are_refused_not_skipped():
    # A NaN or inf stage time slips a min() < 0 check; NaN then disappears
    # inside max(free[s], ready), silently dropping the stage's cost from
    # the makespan - a corrupt bench report would pick a chunk on a
    # plausibly-low estimate. Refuse like any other bad time.
    for bad in (float("nan"), float("inf")):
        stages = [5.0, bad, 6.0]
        with pytest.raises(ValueError):
            ps.simulate(stages, 1024, 32)
        with pytest.raises(ValueError):
            ps.fit_chunk_overhead(stages, 1024, [(32, 1.0)])
    with pytest.raises(ValueError):
        ps.simulate([1.0], 100, 32, hop_s=float("nan"))


def test_fractional_token_counts_refuse_before_range():
    # prompt=10.5 used to reach range() and die on TypeError; the module
    # refuses malformed inputs with ValueError.
    for prompt, chunk in ((10.5, 4), (100, 2.5), (0.9, 1)):
        with pytest.raises(ValueError):
            ps.chunk_sizes(prompt, chunk)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_times_are_refused(bad):
    # A NaN or infinite stage/cost used to slip the negative-time check
    # (min() hides a NaN by position) and come out as a corrupt makespan,
    # speedup, or tuned chunk. JSON stage reports can carry NaN literals.
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([1.0, bad], prompt=64, chunk=32)
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([1.0], prompt=64, chunk=32, hop_s=bad)


def test_pipeline_helpers_refuse_an_empty_stage_report():
    # an empty report used to die at `ordered[0]` with a bare IndexError
    with pytest.raises(ValueError, match="at least one stage report row"):
        ps.pipeline_estimate([], 32)
    with pytest.raises(ValueError, match="at least one stage report row"):
        ps.pipeline_autotune([], [(32, 1.0)])


def test_pipeline_helpers_refuse_a_row_missing_its_keys():
    # a row without rank/prefill_s/prompt used to crash inside the sort or the field walk
    with pytest.raises(ValueError, match="needs at least rank, prefill_s and prompt"):
        ps.pipeline_estimate([{"rank": 0, "prefill_s": 1.0}], 32)


def test_pipeline_helpers_refuse_a_repeated_rank_instead_of_counting_the_stage_twice():
    # a duplicated rank row silently inflated the ring by one stage
    rows = [{"rank": 1, "prefill_s": 5.0, "prompt": 1024},
            {"rank": 0, "prefill_s": 5.0, "prompt": 1024},
            {"rank": 0, "prefill_s": 5.0, "prompt": 1024}]
    with pytest.raises(ValueError, match="repeats rank 0"):
        ps.pipeline_estimate(rows, 32)


def test_pipeline_helpers_still_read_rows_in_any_rank_order():
    rows = [{"rank": 1, "prefill_s": 5.0, "prompt": 1024},
            {"rank": 0, "prefill_s": 5.0, "prompt": 1024}]
    r = ps.pipeline_estimate(rows, 32)
    assert r["chunks"] == 32 and r["speedup"] > 1.0


def test_non_numeric_stage_time_is_a_clean_refusal():
    with pytest.raises(ValueError, match="finite"):
        ps.simulate([1.0, "fast"], prompt=64, chunk=32)


def test_all_zero_stage_times_are_a_refusal_not_a_zero_division():
    # zero is finite and non-negative, so simulate schedules all-zero stages
    # happily and both makespans come out 0.0: compare then divided 0/0 raw
    with pytest.raises(ValueError, match="zero makespan"):
        ps.compare((0.0, 0.0), 16)
