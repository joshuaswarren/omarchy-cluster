"""Opt-in chunked prefill for the pipeline ring: MLX_OMARCHY_PREFILL_CHUNK picks mlx-lm's prefill_step_size on every
rank, and bench.combine estimates what a chunk size would do from measured stage reports. Offline: fake mlx, no GPU."""
import sys
from types import SimpleNamespace

import pytest

from omarchy_cluster import bench, prefill_schedule as ps, rank


@pytest.mark.parametrize("raw", [None, "", "  ", "0", "off", "OFF"])
def test_chunk_is_off_by_default_and_for_the_off_spellings(raw):
    env = {} if raw is None else {ps.CHUNK_ENV: raw}
    assert ps.prefill_chunk(env) is None


def test_chunk_on_means_the_default_32_tokens_and_a_number_is_taken_as_is():
    assert ps.prefill_chunk({ps.CHUNK_ENV: "on"}) == ps.DEFAULT_CHUNK == 32
    assert ps.prefill_chunk({ps.CHUNK_ENV: " ON "}) == 32
    assert ps.prefill_chunk({ps.CHUNK_ENV: "64"}) == 64
    assert ps.prefill_chunk({ps.CHUNK_ENV: "1"}) == 1


@pytest.mark.parametrize("bad", ["-4", "1.5", "abc", "32k", "true"])
def test_chunk_refuses_a_value_ranks_could_read_differently(bad):
    """A rank that parsed '32k' as 32 while another refused it would split the collectives: refuse everywhere."""
    with pytest.raises(ValueError, match=ps.CHUNK_ENV):
        ps.prefill_chunk({ps.CHUNK_ENV: bad})


def _fake_mlx(monkeypatch, seen):
    dist = SimpleNamespace(recv_like=lambda x, *a, **k: x, send=lambda x, *a, **k: x,
                           all_gather=lambda x, *a, **k: x)
    mx = SimpleNamespace(distributed=dist, eval=lambda *a: None)

    def stream_generate(model, tokenizer, prompt, **kw):
        seen.append(kw)
        yield SimpleNamespace(text="a")

    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=stream_generate))


def test_stream_leaves_mlx_lms_default_alone_when_the_env_is_unset(monkeypatch):
    seen = []
    _fake_mlx(monkeypatch, seen)
    monkeypatch.delenv(ps.CHUNK_ENV, raising=False)
    assert [r.text for r in rank._stream(None, None, [1], 4)] == ["a"]
    assert "prefill_step_size" not in seen[0]


@pytest.mark.parametrize("raw,want", [("on", 32), ("64", 64), ("8", 8)])
def test_stream_hands_the_chunk_to_mlx_lm_as_prefill_step_size(monkeypatch, raw, want):
    seen = []
    _fake_mlx(monkeypatch, seen)
    monkeypatch.setenv(ps.CHUNK_ENV, raw)
    assert [r.text for r in rank._stream(None, None, [1], 4)] == ["a"]
    assert seen[0]["prefill_step_size"] == want
    assert seen[0]["max_tokens"] == 4  # the rest of the call is untouched


def test_stream_refuses_a_bad_chunk_before_any_forward_runs(monkeypatch):
    seen = []
    _fake_mlx(monkeypatch, seen)
    dist = sys.modules["mlx.core"].distributed
    before = (dist.recv_like, dist.send, dist.all_gather)
    monkeypatch.setenv(ps.CHUNK_ENV, "32k")
    with pytest.raises(ValueError, match=ps.CHUNK_ENV):
        list(rank._stream(None, None, [1], 4))
    assert seen == []
    assert (dist.recv_like, dist.send, dist.all_gather) == before  # no ring op is left wrapped by the refusal


class _Reached(Exception):
    """_pipeline_load was called: the rank got past its startup checks."""


def _load_with_fakes(monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_PIPELINE_PRUNE", "1")  # _sharded_load setdefaults it: restore on teardown
    monkeypatch.setitem(sys.modules, "mlx_lm.models.pipeline", SimpleNamespace(PipelineMixin=type("Mixin", (), {})))
    monkeypatch.setattr("omarchy_cluster.adapters.register_adapters", lambda: None)

    def reached(*a, **k):
        raise _Reached
    monkeypatch.setattr(rank, "_pipeline_load", reached)
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    return lambda: rank._sharded_load("model", group, counts=[1, 1])


def test_a_rank_refuses_a_bad_chunk_before_it_loads_its_layers(monkeypatch):
    load = _load_with_fakes(monkeypatch)
    monkeypatch.setenv(ps.CHUNK_ENV, "32k")
    with pytest.raises(ValueError, match=ps.CHUNK_ENV):
        load()


@pytest.mark.parametrize("raw", ["", "off", "on", "64"])
def test_a_rank_with_a_readable_chunk_goes_on_to_load(monkeypatch, raw):
    load = _load_with_fakes(monkeypatch)
    monkeypatch.setenv(ps.CHUNK_ENV, raw)
    with pytest.raises(_Reached):
        load()


def stage(rank_index, prefill_s, prompt=128, split=(10, 10, 10, 10)):
    return {"rank": rank_index, "prompt": prompt, "decode": 8, "split": list(split), "layers": split[rank_index],
            "prefill_s": prefill_s, "decode_s_per_token": 0.01, "decode_read_s_per_token": 0.0}


def test_combine_without_a_chunk_is_unchanged():
    got = bench.combine([stage(0, 2.0), stage(1, 2.0), stage(2, 2.0), stage(3, 2.0)], hop_ms=1.0)
    assert "chunked" not in got


def test_combine_estimates_the_chunked_prefill_from_the_stage_reports():
    stages = [stage(0, 2.0), stage(1, 2.0), stage(2, 2.0), stage(3, 2.0)]
    got = bench.combine(stages, hop_ms=0.0, chunk=32)["chunked"]
    assert got["chunk"] == 32 and got["chunks"] == 4
    assert got["sequential_prefill_s"] == pytest.approx(8.0)
    assert got["prefill_s"] == pytest.approx((4 + 4 - 1) * 2.0 / 4)  # N + K - 1 chunk-times, equal stages
    assert got["speedup"] == pytest.approx(8.0 / 3.5)
    assert got["bubble"] == pytest.approx(3 / 7)


def test_combine_orders_stages_as_the_ring_runs_them_and_charges_each_chunk_overhead():
    """Rank 0 runs the last layers, so the pipeline order is the highest rank first: the slowest stage's place does
    not change a pipelined makespan, but the per-chunk overhead is paid by every stage of every chunk."""
    stages = [stage(0, 1.0), stage(1, 5.0), stage(2, 2.0), stage(3, 1.0)]
    free = bench.combine(stages, chunk=32)["chunked"]["prefill_s"]
    assert free == pytest.approx(sum([1.0, 5.0, 2.0, 1.0]) / 4 + 3 * 5.0 / 4)
    paid = bench.combine(stages, chunk=32, chunk_overhead_ms=100.0)["chunked"]["prefill_s"]
    assert paid > free
    one_pass = bench.combine(stages, chunk=128, chunk_overhead_ms=100.0)["chunked"]
    assert one_pass["chunks"] == 1 and one_pass["speedup"] == pytest.approx(1.0)


def test_combine_runs_the_ring_from_the_highest_rank_down():
    """An uneven last chunk makes the order matter: rank 1 (9 s) runs the first layers, rank 0 (1 s) the last."""
    stages = [stage(0, 1.0, prompt=100, split=(10, 10)), stage(1, 9.0, prompt=100, split=(10, 10))]
    got = bench.combine(stages, chunk=32)["chunked"]["prefill_s"]
    assert got == pytest.approx(ps.simulate([9.0, 1.0], 100, 32)["makespan_s"])
    assert got != pytest.approx(ps.simulate([1.0, 9.0], 100, 32)["makespan_s"])


def test_combine_charges_a_hop_per_boundary_and_one_to_close_the_ring():
    stages = [stage(0, 2.0), stage(1, 2.0), stage(2, 2.0), stage(3, 2.0)]
    got = bench.combine(stages, hop_ms=10.0, chunk=32)["chunked"]["prefill_s"]
    assert got == pytest.approx((4 + 4 - 1) * 0.5 + 3 * 0.010 + 0.010)  # 3 boundaries once, then the way home


def test_the_bench_command_takes_chunk_and_chunk_overhead(tmp_path, capsys):
    import json
    from omarchy_cluster import cli
    paths = []
    for i, s in enumerate([stage(0, 2.0), stage(1, 2.0), stage(2, 2.0), stage(3, 2.0)]):
        p = tmp_path / ("r%d.json" % i)
        p.write_text(json.dumps(s) + "\n")
        paths.append(str(p))
    cli.main(["bench", "--combine", *paths, "--chunk", "32", "--chunk-overhead-ms", "100"])
    got = json.loads(capsys.readouterr().out)["chunked"]
    assert got["chunk"] == 32 and got["chunks"] == 4
    assert got["prefill_s"] == pytest.approx((4 + 4 - 1) * 0.5 + 7 * 0.1)  # critical path: 7 stage-chunks, 0.1 s each
    cli.main(["bench", "--combine", *paths])
    assert "chunked" not in json.loads(capsys.readouterr().out)


def test_combine_still_refuses_a_partial_pipeline_when_a_chunk_is_asked_for():
    with pytest.raises(ValueError):
        bench.combine([stage(0, 1.0), stage(2, 1.0)], chunk=32)
