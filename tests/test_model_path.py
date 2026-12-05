import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import planner


@pytest.mark.parametrize("state", ["absent", "no-snapshots", "snapshots-file", "empty"])
def test_incomplete_cache_is_a_model_miss(tmp_path, monkeypatch, state):
    monkeypatch.setenv("HOME", str(tmp_path))
    cache = tmp_path / ".cache/huggingface/hub/models--example--model"
    if state != "absent":
        cache.mkdir(parents=True)
    if state == "snapshots-file":
        (cache / "snapshots").write_text("incomplete cache")
    elif state == "empty":
        (cache / "snapshots").mkdir()

    assert planner.find_model_path("example/model") is None
    assert planner.model_info("example/model") is None


def test_no_main_ref_chooses_the_newest_complete_snapshot_not_the_first_by_name(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    snapshots = tmp_path / ".cache/huggingface/hub/models--example--model/snapshots"
    for revision, mtime in (("zzz", 200), ("aaa", 100), ("000-incomplete", 300)):
        snapshot = snapshots / revision
        snapshot.mkdir(parents=True)
        if revision != "000-incomplete":
            (snapshot / "config.json").write_text("{}")
            (snapshot / "model.safetensors").write_bytes(b"x")
        os.utime(snapshot, (mtime, mtime))
    # an updated repo loads the newer weights; a partial newer download is not chosen; names decide nothing
    assert planner.find_model_path("example/model") == str(snapshots / "zzz")


def test_explicit_local_directory_takes_precedence_over_cached_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "example/model"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    cached = tmp_path / ".cache/huggingface/hub/models--example--model/snapshots/rev"
    cached.mkdir(parents=True)
    (cached / "config.json").write_text("{}")

    assert planner.find_model_path("example/model") == "example/model"
    assert planner.model_info("example/model")["path"] == "example/model"


def test_tilde_home_paths_expand_before_the_isdir_check(tmp_path, monkeypatch):
    """~/models/foo must resolve on macOS and Linux alike without an
    /opt symlink: expanduser before isdir, and return the expanded path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    local = tmp_path / "models/foo"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")

    assert planner.find_model_path("~/models/foo") == str(local)
    assert planner.model_info("~/models/foo")["path"] == str(local)
    # a ~ path that does not exist falls through to a clean miss, not a
    # mangled models--~--... cache lookup hit
    assert planner.find_model_path("~/models/nope") is None
