"""--layers bounds in omarchy_cluster.paging: refuse by name, before --out opens.

``paging.main --model SHARD --layers A-B`` validated A and B only as digits. A range
whose top exceeded the model's layer count crashed with ``IndexError`` inside the
observe loop — after ``--out`` had been opened in append mode, so the run left file
litter and died mid-observation instead of refusing. An inverted range (A > B)
``range(A, B+1)`` came back empty and every row reported ``"layers": {}`` — an
observation that silently measures nothing. Both now refuse at startup with the
model's real layer count named (the bench_roce_stage #359 fail-closed class).
"""
import json
from pathlib import Path

import pytest

from omarchy_cluster import paging

LAYERS = 32


@pytest.fixture
def fake_model(monkeypatch):
    """layer_extents() would parse a real GGUF; the bounds checks run right after it."""
    monkeypatch.setattr(
        "omarchy_cluster.llamacpp_engine.layer_extents",
        lambda path: [[] for _ in range(LAYERS)],
    )


def test_layers_above_the_model_refuse_before_the_out_file_opens(fake_model, tmp_path):
    out = tmp_path / "p.jsonl"
    with pytest.raises(SystemExit) as e:
        paging.main(["--out", str(out), "--model", "m.gguf", "--layers", "0-40"])
    assert "32 layers" in str(e.value)
    assert not out.exists()


def test_an_inverted_range_refuses(fake_model, tmp_path):
    out = tmp_path / "p.jsonl"
    with pytest.raises(SystemExit) as e:
        paging.main(["--out", str(out), "--model", "m.gguf", "--layers", "20-10"])
    assert "A <= B" in str(e.value)
    assert not out.exists()


def test_the_last_layer_is_still_valid(fake_model, tmp_path, monkeypatch):
    out = tmp_path / "p.jsonl"
    _patched_time(monkeypatch, [2])  # the exhausting sleep raises before one row lands

    paging.main(["--out", str(out), "--model", "m.gguf", "--layers", "31-31", "--interval", "0.01"])

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and set(rows[0]["layers"]) == {"31"}


def _patched_time(monkeypatch, ticks):
    """time shim whose sleep() ends the observe loop after the given number of rows."""
    import time as real_time

    class _Time:
        def sleep(self, _s):
            ticks[0] -= 1
            if ticks[0] <= 0:
                raise KeyboardInterrupt  # main() catches this and breaks cleanly

        @staticmethod
        def time():
            return real_time.time()

    monkeypatch.setattr(paging, "time", _Time())


def test_a_valid_range_writes_layer_rows_and_stops_cleanly(fake_model, tmp_path, monkeypatch):
    shard = tmp_path / "m.gguf"
    shard.write_bytes(b"\0" * 16384)
    monkeypatch.setattr(
        "omarchy_cluster.llamacpp_engine.layer_extents",
        lambda path: [[(str(shard), 0, 16384)] for _ in range(LAYERS)],
    )
    out = tmp_path / "p.jsonl"
    _patched_time(monkeypatch, [2])  # one row, then stop

    paging.main(["--out", str(out), "--model", "m.gguf", "--layers", "0-31", "--interval", "0.01"])

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    assert set(rows[0]["layers"]) == {str(i) for i in range(LAYERS)}
    assert all(0.0 <= v <= 1.0 for v in rows[0]["layers"].values())


@pytest.mark.skipif(not Path("/proc/vmstat").exists(), reason="Linux paging counters")
def test_the_real_module_still_refuses_non_digit_ranges(tmp_path, monkeypatch):
    out = tmp_path / "p.jsonl"
    with pytest.raises(SystemExit) as e:
        paging.main(["--out", str(out), "--model", "m.gguf", "--layers=-5-10"])
    assert "A-B" in str(e.value)
    assert not out.exists()
