"""serve with --nodes and --split: any number of ranks in the order given, here with no route table, so ring addresses are
each node's first address or its --ring-ip. Addresses from the table: test_serve_ring_links.py."""
import argparse
import json

import pytest

from omarchy_cluster import cli, llamacpp_engine

GB = 10 ** 9


def make_model(tmp_path, layers=8):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": layers, "hidden_size": 64, "num_attention_heads": 4,
                                               "num_key_value_heads": 2, "head_dim": 16}))
    (d / "model.safetensors").write_bytes(b"\0" * (layers * 1000))
    return str(d)


def make_nodes(free=64 * GB):
    return {name: {"ip": ip, "port": 8025, "facts": {"os": os_, "memory_free_bytes": free, "memory_total_bytes": free,
                                                    "interfaces": [{"ips": [{"ip": ip}]}]}}
            for name, ip, os_ in (("studio", "10.0.0.1", "macOS 26"), ("m2", "10.0.0.2", "Linux"),
                                  ("m1max", "10.0.0.3", "Linux"), ("m1", "10.0.0.4", "Linux"))}


def serve_args(model, **kw):
    base = dict(model=model, engine="mlx", port=18020, max_concurrent=4, engine_port=18031, python_mac="/usr/bin/true", python_linux="/usr/bin/true",
                rank_pythonpath=None, gpu_turn=0, ctx=2048, links=None, no_decode=[], stages=None, split=None, nodes=None, ring_ip=[])
    base.update(kw)
    return argparse.Namespace(**base)


def test_ling_placement_only_release_does_not_stop_existing_serve(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    prev = tmp_path / ".local" / "state" / "omarchy-cluster" / "serve.json"
    prev.parent.mkdir(parents=True)
    prev.write_text("{}")
    monkeypatch.setattr(cli, "cmd_stop", lambda args: pytest.fail("placement-only model tried to stop the current serve"))
    with pytest.raises(SystemExit, match="Ling-3.3-flash is placement-only"):
        cli.cmd_serve(serve_args("inclusionAI/Ling-3.3-flash"))
    assert prev.read_text() == "{}"


def test_preflight_requires_identical_q6_settings():
    args = serve_args("demo", rank_env=["MLX_OMARCHY_WIRE_DTYPE=q6"])
    cli._validate_rank_features(args, 2)
    args.rank_env.append("1:MLX_OMARCHY_WIRE_DTYPE=bf16")
    with pytest.raises(SystemExit, match="Q6 requires .* on every rank"):
        cli._validate_rank_features(args, 2)


def test_preflight_disallows_sliced_prefill_on_any_ring_rank():
    args = serve_args("demo", rank_env=["OMARCHY_MLX_PREFILL_LAYERS=16"])
    cli._validate_rank_features(args, 1)
    with pytest.raises(SystemExit, match="single-rank only"):
        cli._validate_rank_features(args, 2)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    nodes = make_nodes()
    launches = []

    def launch(node, rank, model, layers, hostfile, args, facts_os):
        launches.append({"ip": node["ip"], "rank": rank, "layers": layers, "hostfile": json.loads(hostfile)})
        return {"pid": 1000 + rank}

    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: nodes)
    monkeypatch.setattr(cli, "_launch_rank_via_agent", launch)
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, max_concurrent: state.update(engine=engine))
    monkeypatch.setattr(llamacpp_engine, "wait_http", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_answers", lambda ip, port: True)  # plumbing only: the fake nodes' addresses are not real hosts
    monkeypatch.setattr(cli.probe_mod, "load_links", lambda path=None: None)  # no table, whatever this machine holds
    return launches


def test_four_ranks_start_in_the_order_given_with_the_split_and_a_ring_address_override(tmp_path, cluster):
    model = make_model(tmp_path)
    cli.cmd_serve(serve_args(model, nodes="studio,m2,m1max,m1", split="1,2,2,3", ring_ip=["m1max=10.9.9.9"]))
    assert [(c["ip"], c["rank"], c["layers"]) for c in cluster] == [
        ("10.0.0.1", 0, "1,2,2,3"), ("10.0.0.2", 1, "1,2,2,3"), ("10.0.0.3", 2, "1,2,2,3"), ("10.0.0.4", 3, "1,2,2,3")]
    ring = [entry[0].split(":")[0] for entry in cluster[0]["hostfile"]]
    assert ring == ["10.0.0.1", "10.0.0.2", "10.9.9.9", "10.0.0.4"]  # the override replaces the third rank's first interface


def test_automatic_pair_launches_the_planners_decode_tail_as_rank_zero(tmp_path, monkeypatch, cluster):
    plan = {"mode": "pipeline", "stages": [{"node": "m2"}, {"node": "studio"}], "decode_tail": "studio"}
    monkeypatch.setattr(cli, "cmd_place", lambda args: plan)

    cli.cmd_serve(serve_args(make_model(tmp_path)))

    assert [(c["ip"], c["rank"]) for c in cluster] == [("10.0.0.1", 0), ("10.0.0.2", 1)]
    assert cluster[0]["hostfile"] == [["10.0.0.1:52100"], ["10.0.0.2:52100"]]
    assert [stage["node"] for stage in plan["stages"]] == ["m2", "studio"]


def test_more_than_two_ranks_from_the_planner_need_an_explicit_split(tmp_path, monkeypatch, cluster):
    three = {"mode": "pipeline", "stages": [{"node": "studio"}, {"node": "m2"}, {"node": "m1max"}]}
    monkeypatch.setattr(cli, "cmd_place", lambda args: three)
    with pytest.raises(SystemExit, match="--split"):
        cli.cmd_serve(serve_args(make_model(tmp_path)))
    assert cluster == []


def test_a_split_that_does_not_cover_the_model_is_refused(tmp_path, cluster):
    with pytest.raises(SystemExit, match="does not cover"):
        cli.cmd_serve(serve_args(make_model(tmp_path), nodes="studio,m2", split="3,3"))
    assert cluster == []


def test_a_node_without_room_for_its_layers_is_refused_before_any_rank_starts(tmp_path, monkeypatch, cluster):
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: make_nodes(free=10))
    with pytest.raises(SystemExit, match="do not fit"):
        cli.cmd_serve(serve_args(make_model(tmp_path), nodes="studio,m2", split="4,4"))
    assert cluster == []


def test_a_malformed_ring_address_is_refused(tmp_path, cluster):
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        cli.cmd_serve(serve_args(make_model(tmp_path), nodes="studio,m2", split="4,4", ring_ip=["m2"]))


def test_rank_zero_is_the_decode_tail(tmp_path, cluster):
    plan = cli._explicit_plan(serve_args(make_model(tmp_path), nodes="studio,m2,m1max", split="2,3,3"))
    assert plan["decode_tail"] == "studio"


def test_a_ring_address_for_a_node_not_in_the_serve_is_refused(tmp_path, cluster):
    with pytest.raises(SystemExit, match="m1max"):
        cli.cmd_serve(serve_args(make_model(tmp_path), nodes="studio,m2", split="4,4", ring_ip=["m1max=10.9.9.9"]))
    assert cluster == []


def test_rank_env_and_the_adapter_path_reach_a_macos_rank_too(monkeypatch):
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    monkeypatch.setattr(cli, "_read_local_token", lambda: "t")
    monkeypatch.setattr(cli.client, "urlopen", lambda req, timeout: sent.append(json.loads(req.data)) or Reply())
    args = serve_args("m", rank_pythonpath="~/adapters", rank_env=["MLX_DISABLE_COMPILE=1"], engine_url="http://10.0.0.1:18031")
    cli._launch_rank_via_agent({"ip": "10.0.0.1"}, 1, "m", "4,4", "[]", args, "macOS 26")
    assert sent[0]["env"] == {"MLX_DISABLE_COMPILE": "1"}
    assert sent[0]["pythonpath"] == "~/.local/share/omarchy-cluster/src:~/adapters"


def test_no_fit_check_prints_an_override_instead_of_refusing(tmp_path, monkeypatch, cluster, capsys):
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: make_nodes(free=1_200_000))
    cli.cmd_serve(serve_args(make_model(tmp_path), nodes="studio,m2,m2", split="2,3,3", no_fit_check=True))
    assert "OVERRIDE: m2 holds 6 layers" in capsys.readouterr().out
    assert len(cluster) == 3


def test_a_whole_model_on_another_machine_is_reached_at_that_machine_not_at_loopback(tmp_path, monkeypatch, cluster):
    """The one rank's ring is loopback on its own node, but the gateway runs here and must call the engine on that node."""
    monkeypatch.setattr(cli.platform, "node", lambda: "gateway-box")
    monkeypatch.setattr(cli, "cmd_place", lambda args: {"mode": "replica", "stages": [{"node": "m2"}]})
    states = []
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, max_concurrent: states.append(engine))
    cli.cmd_serve(serve_args(make_model(tmp_path)))
    assert states == ["http://10.0.0.2:18031"]


def test_a_whole_model_on_this_machine_is_reached_at_loopback(tmp_path, monkeypatch, cluster):
    monkeypatch.setattr(cli.platform, "node", lambda: "m2")
    monkeypatch.setattr(cli, "cmd_place", lambda args: {"mode": "replica", "stages": [{"node": "m2"}]})
    states = []
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, max_concurrent: states.append(engine))
    cli.cmd_serve(serve_args(make_model(tmp_path)))
    assert states == ["http://127.0.0.1:18031"]


def test_an_explicit_plan_sizes_a_model_this_host_does_not_hold_from_the_hub(tmp_path, monkeypatch, cluster):
    from omarchy_cluster import planner
    held = planner.model_info(make_model(tmp_path))
    held = {**held, "ref": "org/not-here"}
    monkeypatch.setattr(planner, "model_info", lambda ref: None)  # nothing in this host's HF cache
    monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: held)
    plan = cli._explicit_plan(serve_args("org/not-here", nodes="studio,m2", split="4,4"))
    assert plan["model"] == "org/not-here" and plan["layers"] == held["layers"]


def served_engine(cluster_state):
    return cluster_state["engine"]


def test_a_whole_model_placed_on_a_remote_node_is_reached_at_that_nodes_address(tmp_path, monkeypatch, cluster):
    monkeypatch.setattr(cli.platform, "node", lambda: "gateway-box")
    monkeypatch.setattr(cli, "cmd_place", lambda args: {"mode": "replica", "stages": [{"node": "m2"}]})  # no saved links.json needed
    states = []
    monkeypatch.setattr(cli, "_start_gateway", lambda state, port, engine, max_concurrent: states.append(engine))
    cli.cmd_serve(serve_args(make_model(tmp_path), nodes="m2"))
    assert states == ["http://10.0.0.2:18031"]  # never loopback: the gateway is not on that node
    assert [(c["ip"], c["rank"]) for c in cluster] == [("10.0.0.2", 0)]


def test_a_remote_node_that_advertises_no_address_is_refused_before_any_rank_starts(tmp_path, monkeypatch, cluster):
    nodes = make_nodes()
    nodes["m2"]["ip"] = None
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: nodes)
    monkeypatch.setattr(cli.platform, "node", lambda: "gateway-box")
    monkeypatch.setattr(cli, "cmd_place", lambda args: {"mode": "replica", "stages": [{"node": "m2"}]})
    with pytest.raises(SystemExit, match="m2.*address"):
        cli.cmd_serve(serve_args(make_model(tmp_path), nodes="m2"))
    assert cluster == []


def test_a_stream_plan_is_served_only_with_its_split(tmp_path, monkeypatch, cluster):
    plan = {"mode": "stream", "split": [5, 3], "stages": [{"node": "studio"}, {"node": "m2"}]}
    monkeypatch.setattr(cli, "cmd_place", lambda args: plan)
    with pytest.raises(SystemExit, match="MLX_OMARCHY_PIPELINE_PRUNE=1 --nodes studio,m2 --split 5,3"):
        cli.cmd_serve(serve_args(make_model(tmp_path)))
    assert cluster == []


def _streaming_info(**kw):
    """A quantized MoE of 8 layers: 1 MB dense a layer, 16 experts of 1 MB, the last rank's float32 embedding 6 MB."""
    info = {"ref": "m", "path": None, "layers": 8, "hidden": 64, "kv_heads": 1, "head_dim": 8, "kv_layers": 8,
            "kv_pattern": [True] * 8, "kv_window_layers": [False] * 8, "kv_window": 0, "experts": 16, "top_k": 2,
            "expert_bytes": 1_000_000, "moe_layers": 7, "dense_bytes_per_layer": 1_000_000, "stream": True,
            "embed_bytes": 6_000_000, "head_bytes": 0, "prunes_tables": True, "weights_bytes": 8 * 17_000_000}
    return dict(info, **kw)


def test_an_explicit_streamed_split_is_checked_against_the_tables_each_rank_holds(monkeypatch, cluster):
    from omarchy_cluster import planner
    monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: _streaming_info())
    # 12 MB free: 10.8 MB usable; 3 x 2 MB in flight leaves 4 layers of 1 MB, but beside the 6 MB embedding none
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: make_nodes(free=12_000_000))
    with pytest.raises(SystemExit, match="m2: 4 layers do not fit"):
        cli._explicit_plan(serve_args("m", nodes="studio,m2", split="4,4"))
    plan = cli._explicit_plan(serve_args("m", nodes="m2,studio", split="4,4", no_fit_check=True))
    assert [s["max_layers"] for s in plan["stages"]] == [4, 0]
    # the ranks keep both tables when the run turns pruning off, as the rank's own charge does
    off = cli._explicit_plan(serve_args("m", nodes="m2,studio", split="4,4", no_fit_check=True,
                                        rank_env=["MLX_OMARCHY_PIPELINE_PRUNE=0"]))
    assert [s["max_layers"] for s in off["stages"]] == [0, 0]


def test_one_rank_is_held_to_resident_memory(monkeypatch, cluster):
    from omarchy_cluster import planner
    monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: _streaming_info())
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: make_nodes(free=12_000_000))
    with pytest.raises(SystemExit, match="studio: 8 layers do not fit"):
        cli._explicit_plan(serve_args("m", nodes="studio", split="8"))


def test_two_streaming_ranks_on_one_node_need_the_override(monkeypatch, cluster, capsys):
    from omarchy_cluster import planner
    monkeypatch.setattr(planner, "model_info_or_hub", lambda ref: _streaming_info())
    monkeypatch.setattr(cli.discover, "discover_nodes", lambda *a, **k: make_nodes(free=40_000_000))
    with pytest.raises(SystemExit, match="m2: 6 layers on 2 ranks exceed what it holds resident"):
        cli._explicit_plan(serve_args("m", nodes="m2,studio,m2", split="3,2,3"))
    plan = cli._explicit_plan(serve_args("m", nodes="m2,studio,m2", split="3,2,3", no_fit_check=True))
    assert len(plan["stages"]) == 3
    assert "OVERRIDE: m2 streams experts on 2 ranks" in capsys.readouterr().out


def test_rank_env_takes_one_rank_s_own_values(monkeypatch):
    """--rank-env RANK:NAME=VALUE reaches that rank only, over the NAME=VALUE every rank gets: the M5 keeps 64
    experts per layer resident while each of the two Spark ranks keeps 32."""
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    monkeypatch.setattr(cli, "_read_local_token", lambda: "t")
    monkeypatch.setattr(cli.client, "urlopen", lambda req, timeout: sent.append(json.loads(req.data)) or Reply())
    env = ["OMARCHY_STREAM_MAX_PER_LAYER=32", "1:OMARCHY_STREAM_MAX_PER_LAYER=64", "0:X=a"]
    args = serve_args("m", rank_env=env, engine_url="http://10.0.0.1:18031")
    for r in (0, 1, 2):
        cli._launch_rank_via_agent({"ip": "10.0.0.1"}, r, "m", "4,4,4", "[]", args, "Linux")
    assert [s["env"] for s in sent] == [{"OMARCHY_STREAM_MAX_PER_LAYER": "32", "X": "a"},
                                        {"OMARCHY_STREAM_MAX_PER_LAYER": "64"},
                                        {"OMARCHY_STREAM_MAX_PER_LAYER": "32"}]
    with pytest.raises(SystemExit, match="rank:NAME=VALUE"):
        cli._launch_rank_via_agent({"ip": "10.0.0.1"}, 0, "m", "4", "[]", serve_args("m", rank_env=["x:Y=1"]), "Linux")
