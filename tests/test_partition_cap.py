"""OMARCHY_PARTITION_* capacity env parsing; pure os.environ — needs no MLX."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import partition


@pytest.mark.parametrize("raw", ["abc", "1e99", "64x"])
def test_a_garbage_cold_cap_falls_back_to_the_default(monkeypatch, raw):
    """A non-integer OMARCHY_PARTITION_COLD_CAP used to traceback (raw ValueError on 'abc') at patch
    time; an env typo now falls back to the default."""
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", raw)
    assert partition._cap("OMARCHY_PARTITION_COLD_CAP", 64) == 64


@pytest.mark.parametrize("raw, expected", [("  8 ", 8), ("0", 1), ("-3", 1), ("", 64)])
def test_cold_cap_parses_strips_and_clamps(monkeypatch, raw, expected):
    """Whitespace parses, non-positive values clamp to one cache slot, and an unset or empty env
    yields the default."""
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CAP", raw)
    assert partition._cap("OMARCHY_PARTITION_COLD_CAP", 64) == expected


def test_a_garbage_cold_chunk_also_falls_back(monkeypatch):
    """The twin env var takes the same door."""
    monkeypatch.setenv("OMARCHY_PARTITION_COLD_CHUNK", "junk")
    assert partition._cap("OMARCHY_PARTITION_COLD_CHUNK", 16) == 16
