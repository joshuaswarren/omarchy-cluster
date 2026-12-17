"""Rank launch-state visibility: /v1/rank/status reports what each running
rank was started with, so a receipt's --rank-env claim (chunk size, expert
counts) is checkable on the node instead of being a label the caller
asserts. The record lives under the agent's state dir and rank_stop
removes it."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import agent
from omarchy_cluster import token as cluster_token

TOKEN = "rs-token"


def _launch_file(tmp_path, rank):
    return tmp_path / ".local" / "state" / "omarchy-cluster" / ("rank%d.launch.json" % rank)


def _fake_popen(monkeypatch, agent, pid=4242):
    class FakePopen:
        def __init__(self, cmd, **kw):
            self.pid = pid
    monkeypatch.setattr(agent.subprocess, "Popen", FakePopen)


def _req(url, method, path, body=None, token=TOKEN):
    headers = {}
    if token is not None:
        headers["X-Cluster-Token"] = token
    req = urllib.request.Request(url + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def rs_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cluster_token, "read", lambda: TOKEN)
    hb = SimpleNamespace(seq=0, age=lambda: 0.0)
    monkeypatch.setattr(agent.Handler, "agent", SimpleNamespace(hb=hb, facts=lambda: {}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), agent.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield "http://127.0.0.1:%d" % server.server_port, tmp_path
    finally:
        server.shutdown()
        server.server_close()


def test_rank_start_writes_the_launch_record(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    _fake_popen(monkeypatch, agent)
    req = {"rank": 0, "model": "m", "layers": "0-30", "hostfile_content": "[]",
           "python": "/bin/true", "env": {"MLX_OMARCHY_PREFILL_CHUNK": "32"}}
    assert agent.rank_start(req)["pid"] == 4242
    rec = json.loads(_launch_file(tmp_path, 0).read_text())
    assert rec["rank"] == 0
    assert rec["pid"] == 4242
    assert rec["model"] == "m"
    assert rec["layers"] == "0-30"
    assert rec["env"]["MLX_OMARCHY_PREFILL_CHUNK"] == "32"
    assert rec["started_at"] > 0
    # atomic write: no temp left beside the record
    state_dir = _launch_file(tmp_path, 0).parent
    assert [p.name for p in state_dir.iterdir() if p.name != "ring-hostfile.json"] == ["rank0.launch.json"]


def test_rank_start_records_the_env_the_rank_got(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    # inherited knobs are part of the process env; credentials never are
    monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "4")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    _fake_popen(monkeypatch, agent)
    req = {"rank": 0, "model": "m", "layers": "0-30", "hostfile_content": "[]",
           "python": "/bin/true",
           "env": {"MLX_RANK": "9", "HF_HUB_OFFLINE": "0",
                   "MLX_OMARCHY_PREFILL_CHUNK": "32", "MY_KNOB": "1"}}
    agent.rank_start(req)
    env = json.loads(_launch_file(tmp_path, 0).read_text())["env"]
    # rank_start's overrides win over the request: the record shows the
    # process values, not the request's
    assert env["MLX_RANK"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["MLX_OMARCHY_PREFILL_CHUNK"] == "32"
    # an inherited knob is visible; a declared non-prefixed key is kept
    assert env["MLX_OMARCHY_DEFER_TOKENS"] == "4"
    assert env["MY_KNOB"] == "1"
    # a credential in either env is never recorded
    assert "HF_TOKEN" not in env


def test_rank_start_survives_a_record_write_failure(tmp_path, monkeypatch, capsys):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    _fake_popen(monkeypatch, agent)
    monkeypatch.setattr(agent.tempfile, "mkstemp",
                        lambda *a, **k: (_ for _ in ()).throw(OSError(28, "ENOSPC")))
    req = {"rank": 0, "model": "m", "layers": "", "hostfile_content": "[]",
           "python": "/bin/true"}
    # the rank is already running: a failed record write must not fail the launch
    assert agent.rank_start(req)["pid"] == 4242
    assert not _launch_file(tmp_path, 0).exists()
    assert "launch record not written" in capsys.readouterr().err


def test_rank_status_lists_records_with_liveness(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    d = _launch_file(tmp_path, 1).parent
    d.mkdir(parents=True)
    _launch_file(tmp_path, 1).write_text(json.dumps(
        {"rank": 1, "model": "m", "layers": "31-61", "pid": 777, "env": {}}))
    monkeypatch.setattr(agent, "_session_pids", lambda sid: [777] if sid == 777 else [])
    out = agent.rank_status()
    assert len(out["launches"]) == 1
    assert out["launches"][0]["pid"] == 777
    assert out["launches"][0]["alive"] is True


def test_rank_status_marks_a_dead_rank_not_alive(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    d = _launch_file(tmp_path, 0).parent
    d.mkdir(parents=True)
    _launch_file(tmp_path, 0).write_text(json.dumps(
        {"rank": 0, "model": "m", "layers": "", "pid": 999, "env": {}}))
    monkeypatch.setattr(agent, "_session_pids", lambda sid: [])
    assert agent.rank_status()["launches"][0]["alive"] is False


def test_rank_status_skips_foreign_and_corrupt_files(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    d = _launch_file(tmp_path, 0).parent
    d.mkdir(parents=True)
    (d / "ring-hostfile.json").write_text("[]")
    (d / "rankx.launch.json").write_text("{}")
    (d / "rank3.launch.json").write_text("{not json")
    (d / "rank4.launch.json").write_text("[]")            # right name, not a record
    (d / "rank5.launch.json").write_text('{"rank": 5}')  # a record needs a pid
    (d / "rank6.launch.json").write_text('{"rank": "x", "pid": 6}')  # ints only
    _launch_file(tmp_path, 2).write_text(json.dumps({"rank": 2, "pid": 1, "env": {}}))
    monkeypatch.setattr(agent, "_session_pids", lambda sid: [])
    out = agent.rank_status()
    assert [r["rank"] for r in out["launches"]] == [2]


def test_rank_status_on_a_missing_dir_is_empty(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    assert agent.rank_status() == {"launches": []}


def test_rank_stop_removes_the_launch_record(tmp_path, monkeypatch):
    from omarchy_cluster import agent
    monkeypatch.setenv("HOME", str(tmp_path))
    _fake_popen(monkeypatch, agent, pid=4242)
    req = {"rank": 0, "model": "m", "layers": "", "hostfile_content": "[]", "python": "/bin/true"}
    agent.rank_start(req)
    monkeypatch.setattr(agent, "_session_pids", lambda sid: [])
    monkeypatch.setattr(agent, "listener_pids", lambda port: [])
    agent.rank_stop({"pid": 4242, "ports": []})
    assert not _launch_file(tmp_path, 0).exists()


def test_rank_status_endpoint_reports_launches(rs_agent):
    url, tmp_path = rs_agent
    d = _launch_file(tmp_path, 0).parent
    d.mkdir(parents=True)
    _launch_file(tmp_path, 0).write_text(json.dumps(
        {"rank": 0, "model": "m", "layers": "0-30", "pid": 4194300,
         "env": {"MLX_OMARCHY_PREFILL_CHUNK": "32"}}))
    code, body = _req(url, "GET", "/v1/rank/status")
    assert code == 200
    rows = json.loads(body)["launches"]
    assert rows[0]["env"]["MLX_OMARCHY_PREFILL_CHUNK"] == "32"
    assert rows[0]["alive"] is False  # no live pid heads that session


def test_rank_status_needs_the_cluster_token(rs_agent):
    code, _ = _req(rs_agent[0], "GET", "/v1/rank/status", token=None)
    assert code == 403
