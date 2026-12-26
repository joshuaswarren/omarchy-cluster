import ctypes
import random
import struct
from types import SimpleNamespace

import pytest

from omarchy_cluster import roce_bench, roce_transport


def _scalar(fn, dst, src):
    """Run the transport pair-sum helper with NumPy forced off."""
    saved = roce_transport._np_cache[:]
    try:
        roce_transport._np_cache[:] = [None]
        return fn(dst, src)
    finally:
        roce_transport._np_cache[:] = saved


def _u16_pairs(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(0x10000) for _ in range(n)]


def _f16_codes(n, seed):
    # Stay out of the f16 NaN range so sums are deterministic bits.
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        c = rng.randrange(0x10000)
        if (c & 0x7FFF) <= 0x7C00:
            out.append(c)
    return out


def _nan_pair(a, b, top):
    va, vb = struct.unpack("<H", a)[0], struct.unpack("<H", b)[0]
    return (va & 0x7FFF) > top and (vb & 0x7FFF) > top


def test_bf16_numpy_matches_scalar():
    np = pytest.importorskip("numpy")
    dst = struct.pack("<%dH" % 8192, *_u16_pairs(8192, 7))
    src = struct.pack("<%dH" % 8192, *_u16_pairs(8192, 8))

    expected = _scalar(roce_transport._add_bf16_bytes_py, dst, src)
    out = roce_transport._add_bf16_bytes_np(dst, src, np)

    assert len(out) == len(expected)
    # NaN operand payloads propagate per the host FPU; non-NaN sums are exact.
    mismatched = [i for i in range(0, len(out), 2)
                  if out[i:i + 2] != expected[i:i + 2]
                  and not _nan_pair(out[i:i + 2], expected[i:i + 2], 0x7F80)]
    assert mismatched == []


def test_f16_numpy_matches_scalar():
    np = pytest.importorskip("numpy")
    dst = struct.pack("<%dH" % 8192, *_f16_codes(8192, 9))
    src = struct.pack("<%dH" % 8192, *_f16_codes(8192, 10))

    expected = _scalar(roce_transport._add_f16_bytes_py, dst, src)
    out = roce_transport._add_f16_bytes_np(dst, src, np)

    assert len(out) == len(expected)
    for i in range(0, len(out), 2):
        a, b = out[i:i + 2], expected[i:i + 2]
        if a == b:
            continue
        # inf + -inf or a NaN code gives a NaN whose payload is
        # implementation-defined; the result must still be NaN.
        assert _nan_pair(a, b, 0x7C00), (i, a.hex(), b.hex())


def test_x16_numpy_paths_match_on_buffer_slices():
    np = pytest.importorskip("numpy")
    codes = _f16_codes(2048, 11)
    packed = struct.pack("<%dH" % len(codes), *codes)
    dst = bytearray(b"pre" + packed + b"post")
    for fn_np in (roce_transport._add_bf16_bytes_np,
                  roce_transport._add_f16_bytes_np):
        sliced = bytes(memoryview(dst)[3:-4])
        assert fn_np(sliced, packed, np) == fn_np(packed, packed, np)


def test_tiny_x16_skips_numpy(monkeypatch):
    def unexpected_import():
        pytest.fail("a scalar-sized collective should not load NumPy")

    monkeypatch.setattr(roce_transport, "_numpy", unexpected_import)
    dst = struct.pack("<HH", 0x3F80, 0xBF80)  # bf16 1.0, -1.0
    src = struct.pack("<HH", 0x3F80, 0x3F80)  # bf16 1.0, 1.0
    assert roce_transport._add_bf16_bytes_py(dst, src) == struct.pack("<HH", 0x4000, 0x0000)
    dst = struct.pack("<ee", 1.5, -1.5)
    src = struct.pack("<ee", 2.0, 2.0)
    assert roce_transport._add_f16_bytes_py(dst, src) == struct.pack("<ee", 3.5, 0.5)


def test_x16_reduction_prefers_the_shim(monkeypatch):
    def unexpected_numpy():
        pytest.fail("the native shim should take precedence over NumPy")

    monkeypatch.setattr(roce_transport, "_numpy", unexpected_numpy)
    count = 256
    dst = bytearray(struct.pack("<%de" % count, *([1.5] * count)))
    src = bytearray(struct.pack("<%de" % count, *([2.0] * count)))

    def native_add(dst_addr, src_addr, n):
        # Copy src into dst: proves the shim ran instead of the add paths.
        assert n == count
        ctypes.memmove(dst_addr, src_addr, n * 2)

    lib = SimpleNamespace(roce_shim_add_f16_buf=native_add)
    roce_bench._add_typed_inplace(dst, src, roce_transport.DTYPE_F16, shim_or_lib=lib)
    assert struct.unpack("<%de" % count, dst) == tuple([2.0] * count)
