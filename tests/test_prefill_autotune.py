"""Chunk-size autotune: recover the per-chunk overhead of a live ring from measured prefill walls, then pick the
chunk size that minimises the modelled prefill. Offline and deterministic: the "measurements" are the schedule
model's own makespans (or the virtual-clock ring), so every figure can be checked against the overhead that made it."""
import json

import pytest

from omarchy_cluster import cli
from omarchy_cluster import prefill_schedule as ps

STAGES = (5.2, 6.1, 5.8, 6.4)
PROMPT = 1024
HOPS = {"hop_s": 0.003, "hop_token_s": 0.0002, "closing_hop_s": 0.003}


def wall(chunk, overhead, stages=STAGES, prompt=PROMPT, **costs):
    """A ring whose every forward pays `overhead` however many tokens it has: a stage report (`stages`) is one
    such forward, so a chunk of t tokens costs overhead + (stage - overhead) * t / prompt."""
    return ps.simulate([s - overhead for s in stages], prompt, chunk, chunk_overhead_s=overhead, **costs)["makespan_s"]


def tuned_for(overhead, **costs):
    """The best chunk for a ring with that overhead, the way autotune should see it."""
    return ps.best_chunk([s - overhead for s in STAGES], PROMPT, chunk_overhead_s=overhead, **costs)


# ---- candidates and observations ----

def test_candidate_chunks_are_powers_of_two_below_the_prompt_then_the_prompt():
    assert ps.candidate_chunks(100) == [8, 16, 32, 64, 100]
    assert ps.candidate_chunks(1024) == [8, 16, 32, 64, 128, 256, 512, 1024]
    assert ps.candidate_chunks(8) == [8]
    assert ps.candidate_chunks(5) == [5]


@pytest.mark.parametrize("text,want", [("32=1.5", (32, 1.5)), (" 64 = 0.25 ", (64, 0.25))])
def test_parse_observation_reads_chunk_equals_seconds(text, want):
    assert ps.parse_observation(text) == want


@pytest.mark.parametrize("text", ["32", "x=1", "0=1", "-8=1", "32=0", "32=-1", "32=nan", "32=inf", "=", "1=2=3"])
def test_parse_observation_refuses_anything_else(text):
    with pytest.raises(ValueError):
        ps.parse_observation(text)


# ---- fit_chunk_overhead ----

@pytest.mark.parametrize("stages,prompt,chunk", [
    ((5.2,), 7, 64),                    # one short chunk
    ((2.5, 0.1, 4.0), 2048, 32),        # evenly sized chunks
    ((0.25, 7.0, 0.1, 3.5), 2051, 128), # short tail and uneven stages
    ((0.0, 2.75, 0.125), 127, 1),       # every token is a chunk
])
def test_completion_only_loop_matches_trace_float_bits(stages, prompt, chunk):
    costs = {**HOPS, "chunk_overhead_s": 0.041}
    expected = ps.simulate(stages, prompt, chunk, **costs)["makespan_s"]
    actual = ps._makespan(stages, prompt, chunk, **costs)
    assert actual.hex() == expected.hex()


def test_full_autotune_report_matches_trace_based_fit(monkeypatch):
    prompt = 2051
    obs = [(32, wall(32, 0.05, prompt=prompt, **HOPS)),
           (128, wall(128, 0.06, prompt=prompt, **HOPS)),
           (512, 1000.0)]  # deliberately clamps one observation at the upper bound

    def trace_makespan(*args, **kwargs):
        return ps.simulate(*args, **kwargs)["makespan_s"]

    with monkeypatch.context() as ctx:
        ctx.setattr(ps, "_makespan", trace_makespan)
        expected = ps.autotune(STAGES, prompt, obs, **HOPS)
    actual = ps.autotune(STAGES, prompt, obs, **HOPS)
    assert actual["fit"]["clamped"] is True
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_overhead_fit_does_not_build_traces(monkeypatch):
    obs = [(32, wall(32, 0.05, **HOPS))]
    expected = ps.fit_chunk_overhead(STAGES, PROMPT, obs, **HOPS)

    def trace_not_needed(*args, **kwargs):
        pytest.fail("overhead fitting needs only the schedule's completion time")

    monkeypatch.setattr(ps, "simulate", trace_not_needed)
    assert ps.fit_chunk_overhead(STAGES, PROMPT, obs, **HOPS) == expected

@pytest.mark.parametrize("overhead", [0.01, 0.05, 0.4])
@pytest.mark.parametrize("chunk", [8, 32, 128, 512])
def test_fit_recovers_the_overhead_that_made_the_wall(chunk, overhead):
    fit = ps.fit_chunk_overhead(STAGES, PROMPT, [(chunk, wall(chunk, overhead, **HOPS))], **HOPS)
    assert fit["chunk_overhead_s"] == pytest.approx(overhead, rel=1e-6)
    assert fit["clamped"] is False and fit["n"] == 1 and fit["spread_s"] == pytest.approx(0.0, abs=1e-9)


def test_fit_with_the_wrong_hop_costs_absorbs_them_into_the_overhead():
    """A hop is a per-chunk fixed cost too: if it is not given, the fit books it as overhead and still reproduces the wall."""
    measured = wall(32, 0.05, **HOPS)
    fit = ps.fit_chunk_overhead(STAGES, PROMPT, [(32, measured)])
    assert fit["chunk_overhead_s"] > 0.05
    assert wall(32, fit["chunk_overhead_s"]) == pytest.approx(measured, rel=1e-6)


def test_a_wall_faster_than_the_zero_overhead_model_clamps_to_zero():
    fit = ps.fit_chunk_overhead(STAGES, PROMPT, [(32, wall(32, 0.0) * 0.9)])
    assert fit["chunk_overhead_s"] == 0.0 and fit["clamped"] is True


def test_several_observations_give_the_median_and_their_spread():
    obs = [(16, wall(16, 0.04)), (32, wall(32, 0.05)), (64, wall(64, 0.09))]
    fit = ps.fit_chunk_overhead(STAGES, PROMPT, obs)
    assert fit["n"] == 3
    assert fit["chunk_overhead_s"] == pytest.approx(0.05, rel=1e-6)  # the median
    assert fit["spread_s"] == pytest.approx(0.05, rel=1e-6)  # 0.09 - 0.04


def test_a_wall_beyond_what_the_model_can_express_clamps_to_the_smallest_stage():
    fit = ps.fit_chunk_overhead(STAGES, PROMPT, [(32, 1000.0)])
    assert fit["chunk_overhead_s"] == min(STAGES) and fit["clamped"] is True


def test_a_one_pass_wall_cannot_identify_a_per_chunk_cost():
    """The stage report already holds one forward's fixed cost, so chunk >= prompt says nothing about the rest."""
    for chunk in (PROMPT, PROMPT + 1):
        with pytest.raises(ValueError, match="one-pass"):
            ps.fit_chunk_overhead(STAGES, PROMPT, [(chunk, 30.0)])


@pytest.mark.parametrize("obs", [[], [(0, 1.0)], [(32, 0.0)], [(32, -1.0)], [(32, float("nan"))]])
def test_fit_refuses_empty_or_nonsense_observations(obs):
    with pytest.raises(ValueError):
        ps.fit_chunk_overhead(STAGES, PROMPT, obs)


def test_fit_refuses_no_stages_or_a_bad_prompt():
    with pytest.raises(ValueError):
        ps.fit_chunk_overhead([], PROMPT, [(32, 1.0)])
    with pytest.raises(ValueError):
        ps.fit_chunk_overhead(STAGES, 0, [(32, 1.0)])


# ---- best_chunk ----

def test_best_chunk_agrees_with_the_benchmark_sweep_on_the_same_costs():
    b = ps.benchmark()
    got = ps.best_chunk(b["stage_s"], b["prompt"], chunks=[r["chunk"] for r in b["rows"]], min_speedup=1.0, **b["costs"])
    assert got["chunk"] == b["best_chunk"]
    assert got["makespan_s"] == pytest.approx(min(r["makespan_s"] for r in b["rows"]))


def test_best_chunk_prefers_the_larger_chunk_when_chunking_buys_nothing():
    """One stage has nothing to overlap, so every chunk size costs the same: take the fewest syncs."""
    got = ps.best_chunk([1.0], 128, chunks=[8, 16, 32, 128], min_speedup=1.0)
    assert got["chunk"] == 128


def test_best_chunk_falls_back_to_one_pass_when_the_gain_is_below_the_floor():
    """A large per-chunk cost eats the overlap; the answer is then not to chunk, which also keeps greedy ids as they were."""
    got = ps.best_chunk(STAGES, PROMPT, chunk_overhead_s=30.0)
    assert got["chunk"] == PROMPT and got["chunked"] is False and got["speedup"] == pytest.approx(1.0)


def test_best_chunk_leaves_a_small_win_alone_unless_the_floor_is_lowered():
    """Chunk 32 is the fastest here, but only 3% ahead of one pass: not worth changing the accumulation order."""
    two, prompt, o = [1.0, 1.0], 64, 0.417
    chunked = ps.best_chunk(two, prompt, chunk_overhead_s=o, min_speedup=1.0)
    assert chunked["chunk"] == 32 and 1.0 < chunked["speedup"] < ps.MIN_SPEEDUP
    default = ps.best_chunk(two, prompt, chunk_overhead_s=o)
    assert default["chunk"] == prompt and default["chunked"] is False and default["speedup"] == pytest.approx(1.0)


def test_best_chunk_chunks_when_the_gain_clears_the_floor():
    got = ps.best_chunk(STAGES, PROMPT, chunk_overhead_s=0.05, **HOPS)
    assert got["chunked"] is True and got["chunk"] < PROMPT and got["speedup"] >= ps.MIN_SPEEDUP
    assert [r["chunk"] for r in got["rows"]] == ps.candidate_chunks(PROMPT)


def test_best_chunk_refuses_an_empty_candidate_list_or_a_floor_below_one():
    with pytest.raises(ValueError):
        ps.best_chunk(STAGES, PROMPT, chunks=[])
    with pytest.raises(ValueError):
        ps.best_chunk(STAGES, PROMPT, min_speedup=0.9)


# ---- autotune ----

@pytest.mark.parametrize("true_overhead", [0.02, 0.05, 0.2])
def test_autotune_picks_the_chunk_the_true_overhead_would(true_overhead):
    observed = [(32, wall(32, true_overhead, **HOPS))]
    got = ps.autotune(STAGES, PROMPT, observed, **HOPS)
    want = tuned_for(true_overhead, **HOPS)
    assert got["fit"]["chunk_overhead_s"] == pytest.approx(true_overhead, rel=1e-6)
    assert got["best"]["chunk"] == want["chunk"]
    assert got["best"]["makespan_s"] == pytest.approx(want["makespan_s"])


def test_autotune_is_a_lower_bound_on_what_it_was_given():
    """It never recommends something slower than the unchunked prefill it models."""
    got = ps.autotune(STAGES, PROMPT, [(32, wall(32, 0.5))])
    assert got["best"]["makespan_s"] <= got["best"]["sequential_s"] + 1e-9
    assert got["best"]["sequential_s"] == pytest.approx(sum(STAGES))  # the one-pass prefill is the stage sum


# ---- bench and CLI ----

def report(rank, prefill_s, prompt=PROMPT, split=(10, 10, 10, 10)):
    return {"rank": rank, "prompt": prompt, "decode": 8, "split": list(split), "layers": split[rank],
            "prefill_s": prefill_s, "decode_s_per_token": 0.01, "decode_read_s_per_token": 0.0}


def reports():
    # rank 0 runs the last layers, so the ring's stage order is rank 3, 2, 1, 0
    return [report(r, s) for r, s in zip((3, 2, 1, 0), STAGES)]


def test_combine_adds_autotune_only_when_observations_are_given():
    from omarchy_cluster import bench
    assert "autotune" not in bench.combine(reports())
    got = bench.combine(reports(), hop_ms=0.0, observed=[(32, wall(32, 0.05))])["autotune"]
    assert got["fit"]["chunk_overhead_s"] == pytest.approx(0.05, rel=1e-6)
    assert got["best"]["chunk"] == tuned_for(0.05)["chunk"]


def test_the_bench_command_takes_observe(tmp_path, capsys):
    paths = []
    for r in reports():
        p = tmp_path / f"r{r['rank']}.json"
        p.write_text(json.dumps(r) + "\n")
        paths.append(str(p))
    cli.main(["bench", "--combine", *paths, "--observe", f"32={wall(32, 0.05):.6f}"])
    got = json.loads(capsys.readouterr().out)["autotune"]
    assert got["fit"]["chunk_overhead_s"] == pytest.approx(0.05, rel=1e-4)
    cli.main(["bench", "--combine", *paths])
    assert "autotune" not in json.loads(capsys.readouterr().out)


def test_the_bench_command_refuses_a_bad_observation(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(report(0, 1.0, split=(10,))) + "\n")
    with pytest.raises(SystemExit):
        cli.main(["bench", "--combine", str(p), "--observe", "32"])


# ---- the real four-process ring, on the virtual clock ----

RING_CHUNKS = (8, 16, 32, 64)


@pytest.fixture(scope="module", params=[0.01, 0.08])
def live_ring(request):
    """Rank 0's prefill clock on the real ring (real pipes, real rank._stream) with every forward paying an injected
    overhead, at each chunk size: the ground truth the autotune has to find from one observation."""
    import os

    import test_prefill_chunk_ring_smoke as smoke
    overhead = request.param
    walls = {}
    saved = {k: os.environ.get(k) for k in ("RING_TEST_OVERHEAD_S", "RING_TEST_CHUNK")}
    try:
        os.environ["RING_TEST_OVERHEAD_S"] = str(overhead)
        for chunk in RING_CHUNKS:
            os.environ["RING_TEST_CHUNK"] = str(chunk)
            got = smoke._run_ring()
            assert all(not isinstance(o, str) for o in got.values()), got
            walls[chunk] = got[0]["chunked"]["virtual_s"]
            walls["one_pass"] = got[0]["off"]["virtual_s"]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    # what a bench stage report of one forward of the whole prompt holds: the proportional part plus one overhead
    return {"overhead": overhead, "walls": walls, "stage_s": [smoke.STAGE_S + overhead] * smoke.STAGES,
            "prompt": smoke.PROMPT}


def test_the_fit_recovers_the_overhead_injected_into_the_real_ring(live_ring):
    r = live_ring
    fit = ps.fit_chunk_overhead(r["stage_s"], r["prompt"], [(32, r["walls"][32])])
    assert fit["chunk_overhead_s"] == pytest.approx(r["overhead"], rel=1e-6) and fit["clamped"] is False


def test_one_observation_predicts_the_other_chunk_sizes_on_the_real_ring(live_ring):
    r = live_ring
    o = ps.fit_chunk_overhead(r["stage_s"], r["prompt"], [(32, r["walls"][32])])["chunk_overhead_s"]
    for chunk in RING_CHUNKS:
        predicted = ps.simulate([s - o for s in r["stage_s"]], r["prompt"], chunk, chunk_overhead_s=o)["makespan_s"]
        assert predicted == pytest.approx(r["walls"][chunk], rel=1e-6), chunk
    assert sum(r["stage_s"]) == pytest.approx(r["walls"]["one_pass"], rel=1e-6)


def test_the_autotune_picks_the_chunk_the_real_ring_runs_fastest_at(live_ring):
    r = live_ring
    got = ps.autotune(r["stage_s"], r["prompt"], [(32, r["walls"][32])], chunks=list(RING_CHUNKS) + [r["prompt"]])
    measured = {c: r["walls"][c] for c in RING_CHUNKS}
    measured[r["prompt"]] = r["walls"]["one_pass"]
    assert got["best"]["chunk"] == min(measured, key=measured.get)
    assert got["best"]["makespan_s"] == pytest.approx(measured[got["best"]["chunk"]], rel=1e-6)
