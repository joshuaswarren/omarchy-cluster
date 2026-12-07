"""Mirrored shards: reads spread across every copy of a shard, favour the copy with the least still loading, and return
what the shard itself holds."""
import json
import os
import random
import struct

import pytest

from omarchy_cluster import experts, iobatch

pytestmark = pytest.mark.skipif(not iobatch.available(), reason="liburing-ffi is not installed")


def _shard(path, payload):
    header = json.dumps({"layers.0.mlp.switch_mlp.fc1.weight": {"dtype": "U8", "shape": [16, 3, 5000],
                                                                 "data_offsets": [0, len(payload)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header + payload)


def test_reads_spread_across_mirrors_and_return_the_shards_bytes(monkeypatch):
    here = os.path.dirname(__file__)  # O_DIRECT needs a real filesystem, not tmpfs
    roots = [os.path.join(here, "_stripe_%d" % i) for i in range(3)]
    payload = random.Random(5).randbytes(16 * 3 * 5000)
    try:
        for r in roots:
            os.makedirs(r, exist_ok=True)
            _shard(os.path.join(r, "model-00001-of-00002.safetensors"), payload)
        primary = os.path.join(roots[0], "model-00001-of-00002.safetensors")
        monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
        monkeypatch.setenv("OMARCHY_EXPERT_MIRRORS", os.pathsep.join(roots[1:] + ["/nonexistent"]))
        src = experts.ExpertSource(primary, "layers.0.mlp.switch_mlp.fc1.weight")
        ring = experts._ring()
        seen = []
        read = ring.read
        monkeypatch.setattr(ring, "read", lambda path, o, n: seen.append(path) or read(path, o, n))
        cache = experts.ExpertCache({"weight": src}, capacity=16)
        picks = list(range(9))
        cache.submit(picks)
        for e in picks:
            r = cache._inflight.pop((e, "weight"))
            assert bytes(r.result()) == src.read_bytes(e)
            r.release()
        assert {os.path.dirname(p) for p in seen} == set(roots)  # every copy served reads
        assert max(seen.count(p) for p in set(seen)) - min(seen.count(p) for p in set(seen)) <= 1
    finally:
        for r in roots:
            for f in os.listdir(r):
                os.remove(os.path.join(r, f))
            os.rmdir(r)


def test_no_mirrors_reads_the_shard_itself(monkeypatch):
    monkeypatch.delenv("OMARCHY_EXPERT_MIRRORS", raising=False)
    assert experts._copies("/models/a/model.safetensors") == ["/models/a/model.safetensors"]


class _Slow:
    def __init__(self, length, done):
        self.length, self._done = length, done

    def done(self):
        return self._done


def test_the_copy_with_the_least_still_loading_takes_the_next_read(monkeypatch):
    monkeypatch.setattr(experts, "_live", [("/fast/m", _Slow(100, True)), ("/slow/m", _Slow(100, False)),
                                           ("/slow/m", _Slow(100, False)), ("/mid/m", _Slow(100, False))])
    assert experts._least_loaded(["/slow/m", "/mid/m", "/fast/m"]) == "/fast/m"  # its read finished
    assert [p for p, _ in experts._live] == ["/slow/m", "/slow/m", "/mid/m"]
    assert experts._least_loaded(["/slow/m", "/mid/m"]) == "/mid/m"
