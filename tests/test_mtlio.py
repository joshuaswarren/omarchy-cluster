"""MTLIO reads on macOS: every range comes back byte-exact, a range outside the file fails by name, released buffers are
reused, and the expert cache reads through MTLIO what pread reads."""
import json
import random
import struct
import sys

import pytest

from omarchy_cluster import experts, mtlio

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or not mtlio.available(), reason="MTLIO needs macOS + clang")


@pytest.fixture(scope="module")
def blob(tmp_path_factory):
    path = tmp_path_factory.mktemp("mtlio") / "blob.bin"
    data = random.Random(7).randbytes(3 * (1 << 20) + 12345)
    path.write_bytes(data)
    return str(path), data


def test_ranges_come_back_byte_exact(blob):
    path, data = blob
    q = mtlio.MtlQueue()
    rng = random.Random(3)
    spans = [(rng.randrange(0, len(data) - 70000), rng.randrange(1, 70000)) for _ in range(24)]
    spans.append((len(data) - 777, 777))
    reads = [q.read(path, o, n) for o, n in spans]  # all in flight before the first wait
    for (o, n), r in zip(reversed(spans), reversed(reads)):
        assert bytes(r.result()) == data[o:o + n]
        assert r.done()
    q.close()


def test_a_range_outside_the_file_fails_by_name(blob):
    path, data = blob
    q = mtlio.MtlQueue()
    with pytest.raises(OSError):
        q.read(path, len(data) - 10, 100)
    assert bytes(q.read(path, 5000, 9000).result()) == data[5000:14000]
    q.close()


def test_a_load_with_no_command_buffer_fails_and_returns_its_buffer(blob, monkeypatch):
    path, _ = blob
    q = mtlio.MtlQueue(pool_bytes=1 << 20)
    monkeypatch.setattr(q, "_lib", type("NoBuffers", (), {"__getattr__": lambda self, n: getattr(mtlio._lib(), n),
                                                          "mtlio_load": staticmethod(lambda *a: None)})())
    r = q.read(path, 0, 8192)
    with pytest.raises(OSError):
        r.result()
    assert q._free_bytes == 8192
    monkeypatch.undo()
    q.close()


def test_a_released_buffer_serves_the_next_read_of_its_size(blob):
    path, data = blob
    q = mtlio.MtlQueue(pool_bytes=1 << 20)
    first = q.read(path, 4096, 20000)
    assert bytes(first.result()) == data[4096:24096]
    buf = first._buffer
    first.release()
    with pytest.raises(TypeError):
        first.result()
    second = q.read(path, 8192, 20000)
    assert second._buffer == buf
    assert bytes(second.result()) == data[8192:28192]
    other = q.read(path, 0, 5000)
    assert other._buffer != buf
    assert bytes(other.result()) == data[:5000]
    q.close()


def test_the_expert_cache_reads_through_mtlio_what_pread_reads(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    payload = random.Random(9).randbytes(16 * 3 * 5000)
    header = json.dumps({"layers.0.mlp.switch_mlp.fc1.weight": {"dtype": "U8", "shape": [16, 3, 5000],
                                                                 "data_offsets": [0, len(payload)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    monkeypatch.delenv("OMARCHY_EXPERT_HTTP_URL", raising=False)
    monkeypatch.setattr(experts, "_rings", [])
    monkeypatch.setenv("OMARCHY_EXPERT_MTLIO", "1")
    src = experts.ExpertSource(str(path), "layers.0.mlp.switch_mlp.fc1.weight")
    cache = experts.ExpertCache({"weight": src}, capacity=2)
    picks = [3, 15, 0, 7]
    cache.submit(picks)
    assert isinstance(experts._ring(), mtlio.MtlQueue)
    for e in picks:
        read = cache._inflight.pop((e, "weight"))
        assert isinstance(read, mtlio.MtlRead)
        assert bytes(read.result()) == src.read_bytes(e)
        read.release()
