"""A chunk size measured once and carried to serve: bench --combine --observe --save-chunk writes a tuning record, and
serve --prefill-chunk-from reads it and hands the same MLX_OMARCHY_PREFILL_CHUNK to every rank. The launcher resolves
it, not each rank, so two hosts can never read different values and split the ring's collectives."""
import argparse
import json

import pytest

from omarchy_cluster import cli, llamacpp_engine
from omarchy_cluster import prefill_schedule as ps

STAGES = (5.2, 6.1, 5.8, 6.4)
PROMPT = 1024
SPLIT = (10, 10, 10, 10)
OVERHEAD = 0.05
GB = 10 ** 9


def wall(chunk, overhead=OVERHEAD, stages=STAGES, prompt=PROMPT):
    return ps.simulate([s - overhead for s in stages], prompt, chunk, chunk_overhead_s=overhead)["makespan_s"]


def report(rank, prefill_s, split=SPLIT):
    return {"rank": rank, "prompt": PROMPT, "decode": 8, "split": list(split), "layers": split[rank],
            "prefill_s": prefill_s, "decode_s_per_token": 0.01, "decode_read_s_per_token": 0.0}


def write_reports(tmp_path, stages=STAGES, split=SPLIT):
    paths = []
    for rank, s in zip(reversed(range(len(stages))), stages):  # rank 0 runs the last layers
        p = tmp_path / f"r{rank}.json"
        p.write_text(json.dumps(report(rank, s, split)) + "\n")
        paths.append(str(p))
    return paths


def tuned(stages=STAGES, split=SPLIT, observed=None):
    reps = [report(r, s, split) for r, s in zip(reversed(range(len(stages))), stages)]
    return ps.pipeline_autotune(reps, observed or [(32, wall(32))]), list(split)


# ---- the record ----

def test_a_record_carries_the_split_the_prompt_and_the_chunk_the_fit_favours():
    auto, split = tuned()
    rec = ps.tuning_record(auto, split, PROMPT)
    assert rec["split"] == [10, 10, 10, 10] and rec["prompt"] == PROMPT
    assert rec["chunk"] == auto["best"]["chunk"] and rec["chunk"] < PROMPT
    assert rec["speedup"] == pytest.approx(auto["best"]["speedup"])


def test_a_record_says_do_not_chunk_when_chunking_does_not_pay():
    auto, split = tuned(stages=(6.0,), split=(40,), observed=[(32, 6.2)])  # one stage: nothing to overlap
    assert auto["best"]["chunked"] is False
    rec = ps.tuning_record(auto, split, PROMPT)
    assert rec["chunk"] is None and rec["speedup"] == pytest.approx(1.0)


def test_a_saved_record_reads_back_as_the_env_value_every_rank_will_get(tmp_path):
    auto, split = tuned()
    rec = ps.tuning_record(auto, split, PROMPT)
    path = str(tmp_path / "tune.json")
    ps.save_tuning(path, rec)
    assert ps.tuned_chunk_env(path, SPLIT) == str(rec["chunk"])
    assert ps.prefill_chunk({ps.CHUNK_ENV: ps.tuned_chunk_env(path, SPLIT)}) == rec["chunk"]  # the ranks parse it


def test_a_do_not_chunk_record_reads_back_as_off(tmp_path):
    path = str(tmp_path / "tune.json")
    ps.save_tuning(path, {"split": [4, 4], "prompt": 512, "chunk": None, "speedup": 1.0})
    assert ps.tuned_chunk_env(path, (4, 4)) == "off"
    assert ps.prefill_chunk({ps.CHUNK_ENV: "off"}) is None


def test_saving_twice_leaves_one_file_with_the_last_record(tmp_path):
    path = tmp_path / "tune.json"
    ps.save_tuning(str(path), {"split": [4, 4], "prompt": 512, "chunk": 64, "speedup": 1.5})
    ps.save_tuning(str(path), {"split": [4, 4], "prompt": 512, "chunk": 32, "speedup": 1.7})
    assert ps.tuned_chunk_env(str(path), (4, 4)) == "32"
    assert [p.name for p in tmp_path.iterdir()] == ["tune.json"]  # no temp file left behind


def test_a_record_measured_on_another_split_is_refused_not_applied(tmp_path):
    path = str(tmp_path / "tune.json")
    ps.save_tuning(path, {"split": [10, 10, 10, 10], "prompt": 1024, "chunk": 32, "speedup": 1.6})
    with pytest.raises(ValueError, match=r"\[10, 10, 10, 10\].*\[20, 20\]"):
        ps.tuned_chunk_env(path, (20, 20))
    with pytest.raises(ValueError):
        ps.tuned_chunk_env(path, (10, 10, 10))  # a different rank count is a different ring
    with pytest.raises(ValueError):
        ps.tuned_chunk_env(path, (10, 10, 10, 11))


@pytest.mark.parametrize("content", [
    "not json", "[]", "{}", '{"split": [4, 4]}',
    '{"split": [4, 4], "prompt": 512, "chunk": 0, "speedup": 1.0}',
    '{"split": [4, 4], "prompt": 512, "chunk": -8, "speedup": 1.0}',
    '{"split": [4, 4], "prompt": 512, "chunk": true, "speedup": 1.0}',
    '{"split": [4, 4], "prompt": 512, "chunk": "32", "speedup": 1.0}',
    '{"split": [4, 4], "prompt": 512, "chunk": 32.5, "speedup": 1.0}',
    '{"split": "4,4", "prompt": 512, "chunk": 32, "speedup": 1.0}',
    '{"split": [], "prompt": 512, "chunk": 32, "speedup": 1.0}',
])
def test_a_malformed_record_is_refused(tmp_path, content):
    path = tmp_path / "tune.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        ps.tuned_chunk_env(str(path), (4, 4))


def test_a_missing_record_raises_the_os_error(tmp_path):
    with pytest.raises(OSError):
        ps.tuned_chunk_env(str(tmp_path / "absent.json"), (4, 4))


# ---- bench --save-chunk ----

def bench_args(paths, *extra):
    return ["bench", "--combine", *paths, "--observe", f"32={wall(32):.6f}", *extra]


def test_bench_save_chunk_writes_the_record_and_prints_the_same_json(tmp_path, capsys):
    paths = write_reports(tmp_path)
    rec_path = tmp_path / "tune.json"
    cli.main(bench_args(paths))
    plain = json.loads(capsys.readouterr().out)
    cli.main(bench_args(paths, "--save-chunk", str(rec_path)))
    saved = json.loads(capsys.readouterr().out)
    assert saved == plain  # the flag adds a file, not output
    rec = json.loads(rec_path.read_text())
    assert rec["split"] == list(SPLIT) and rec["prompt"] == PROMPT
    assert rec["chunk"] == plain["autotune"]["best"]["chunk"]


def test_bench_save_chunk_needs_observations_and_refuses_before_reading_anything(tmp_path):
    rec_path = tmp_path / "tune.json"
    with pytest.raises(SystemExit, match="--observe"):
        cli.main(["bench", "--combine", str(tmp_path / "absent.json"), "--save-chunk", str(rec_path)])
    with pytest.raises(SystemExit, match="--combine"):
        cli.main(["bench", "--dry", str(tmp_path), "--observe", "32=1.0", "--save-chunk", str(rec_path)])
    assert not rec_path.exists()


# ---- serve --prefill-chunk-from ----

def make_model(tmp_path, layers=40):
    d = tmp_path / "model"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": layers, "hidden_size": 64,
                                               "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}))
    (d / "model.safetensors").write_bytes(b"\0" * (layers * 1000))
    return str(d)


def serve_args(model, **kw):
    base = dict(model=model, engine="mlx", port=18020, max_concurrent=4, engine_port=18031,
                python_mac="/usr/bin/true", python_linux="/usr/bin/true", rank_pythonpath=None, gpu_turn=0, ctx=2048,
                links=None, no_decode=[], stages=None, split=None, nodes=None, ring_ip=[], rank_env=[],
                prefill_chunk_from=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def ring(tmp_path, monkeypatch):
    """Four generic nodes; every rank launch records the env that rank would be started with."""
    monkeypatch.setenv("HOME", str(tmp_path))
    nodes = {f"n{i}": {"ip": f"10.0.0.{i + 1}", "port": 8025,
                       "facts": {"os": "Linux", "memory_free_bytes": 64 * GB, "memory_total_bytes": 64 * GB,
                                 "interfaces": [{"ips": [{"ip": f"10.0.0.{i + 1}"}]}]}} for i in range(4)}
    launched = []

    def launch(node, rank, model, layers, hostfile, args, facts_os):
        launched.append({"rank": rank, "env": cli._rank_env(args, rank)})
        return {"pid": 1000 + rank}

    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: nodes)
    monkeypatch.setattr(cli, "_launch_rank_via_agent", launch)
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, max_concurrent: state.update(engine=engine))
    monkeypatch.setattr(llamacpp_engine, "wait_http", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_answers", lambda ip, port: True)
    return launched


def serve(tmp_path, tune=None, **kw):
    kw.setdefault("nodes", "n0,n1,n2,n3")
    kw.setdefault("split", ",".join(str(n) for n in SPLIT))
    cli.cmd_serve(serve_args(make_model(tmp_path), prefill_chunk_from=tune, **kw))


def saved(tmp_path, chunk=32, split=SPLIT):
    path = str(tmp_path / "tune.json")
    ps.save_tuning(path, {"split": list(split), "prompt": PROMPT, "chunk": chunk, "speedup": 1.6})
    return path


def test_serve_hands_every_rank_the_same_chunk_from_the_record(tmp_path, ring):
    serve(tmp_path, saved(tmp_path, chunk=64))
    assert [r["rank"] for r in ring] == [0, 1, 2, 3]
    assert [r["env"] for r in ring] == [{ps.CHUNK_ENV: "64"}] * 4


def test_serve_passes_off_when_the_record_says_do_not_chunk(tmp_path, ring):
    serve(tmp_path, saved(tmp_path, chunk=None))
    assert [r["env"] for r in ring] == [{ps.CHUNK_ENV: "off"}] * 4


def test_serve_keeps_the_other_rank_env_beside_the_chunk(tmp_path, ring):
    serve(tmp_path, saved(tmp_path), rank_env=["OMARCHY_STREAM_MAX_PER_LAYER=32", "1:X=a"])
    assert ring[0]["env"] == {"OMARCHY_STREAM_MAX_PER_LAYER": "32", ps.CHUNK_ENV: "32"}
    assert ring[1]["env"] == {"OMARCHY_STREAM_MAX_PER_LAYER": "32", ps.CHUNK_ENV: "32", "X": "a"}


def test_serve_without_the_flag_adds_nothing_so_chunking_stays_opt_in(tmp_path, ring):
    serve(tmp_path)
    assert [r["env"] for r in ring] == [{}] * 4


def test_serve_refuses_a_record_for_another_split_and_starts_nothing(tmp_path, ring):
    with pytest.raises(SystemExit, match="split"):
        serve(tmp_path, saved(tmp_path, split=(20, 20)))
    assert ring == []


@pytest.mark.parametrize("rank_env", [[f"{ps.CHUNK_ENV}=16"], [f"2:{ps.CHUNK_ENV}=16"]])
def test_serve_refuses_a_chunk_named_twice_in_any_form(tmp_path, ring, rank_env):
    with pytest.raises(SystemExit, match=ps.CHUNK_ENV):
        serve(tmp_path, saved(tmp_path), rank_env=rank_env)
    assert ring == []


def test_serve_refuses_a_missing_or_unreadable_record_and_starts_nothing(tmp_path, ring):
    with pytest.raises(SystemExit, match="absent.json"):
        serve(tmp_path, str(tmp_path / "absent.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(SystemExit, match="bad.json"):
        serve(tmp_path, str(bad))
    assert ring == []


def test_serve_needs_the_split_to_check_the_record_against(tmp_path, ring):
    with pytest.raises(SystemExit, match="--split"):
        serve(tmp_path, saved(tmp_path), nodes=None, split=None)
    assert ring == []


@pytest.mark.parametrize("engine", ["llamacpp", "sushi", "joint"])
def test_serve_refuses_the_flag_on_an_engine_with_no_ring(tmp_path, ring, engine):
    with pytest.raises(SystemExit, match="mlx"):
        serve(tmp_path, saved(tmp_path), engine=engine)
    assert ring == []


def test_serve_refuses_a_bad_record_before_it_stops_the_previous_serve(tmp_path, ring, monkeypatch):
    state = tmp_path / ".local/state/omarchy-cluster/serve.json"
    state.parent.mkdir(parents=True)
    state.write_text("{}")
    stopped = []
    monkeypatch.setattr(cli, "cmd_stop", lambda a: stopped.append(1))
    with pytest.raises(SystemExit):
        serve(tmp_path, saved(tmp_path, split=(20, 20)))
    assert stopped == []  # the running serve is left alone when the new one cannot start


# ---- bench to serve ----

def test_the_chunk_bench_recommends_is_the_chunk_every_rank_is_started_with(tmp_path, ring, capsys):
    paths = write_reports(tmp_path)
    rec_path = str(tmp_path / "tune.json")
    cli.main(bench_args(paths, "--save-chunk", rec_path))
    want = json.loads(capsys.readouterr().out)["autotune"]["best"]["chunk"]
    serve(tmp_path, rec_path)
    got = {ps.prefill_chunk(r["env"]) for r in ring}
    assert got == {want} and want < PROMPT  # one value on all four ranks, and it is a real chunk
