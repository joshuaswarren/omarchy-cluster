import array
import ctypes
import random
from types import SimpleNamespace

import pytest

from omarchy_cluster import roce_bench, roce_transport


def test_fp32_numpy_reduction_matches_scalar_on_buffer_slice(monkeypatch):
    np = pytest.importorskip("numpy")
    rng = random.Random(23)
    # Sample different exponents so the test exercises FP32 rounding, not
    # only sums which are already exactly representable in FP32.
    a, b = (array.array("f", (rng.uniform(-1, 1) * 2.0 ** rng.randint(-126, 126)
                            for _ in range(4096))) for _ in range(2))
    src = bytearray(b.tobytes())
    reference = bytearray(a.tobytes())
    with monkeypatch.context() as scalar:
        scalar.setattr(roce_bench, "_numpy", lambda: None)
        roce_bench._add_f32_inplace(reference, src)

    calls = []
    add = np.add

    def traced_add(dst, src, *, out):
        calls.append(out is dst)
        return add(dst, src, out=out)

    monkeypatch.setattr(np, "add", traced_add)
    buf = bytearray(b"before" + a.tobytes() + b"after")
    roce_bench._add_f32_inplace(memoryview(buf)[6:-5], src)

    assert calls == [True]
    assert buf == b"before" + reference + b"after"
    assert src == b.tobytes()


@pytest.mark.parametrize("nonfinite", [False, True])
def test_bf16_numpy_reduction_preserves_scalar_bits_on_buffer_slice(nonfinite):
    np = pytest.importorskip("numpy")
    rng = random.Random(31)
    left = [0x3F80, 0x3F81, 0x7F7F, 0x0080, 0x8000, 0x7F80]
    right = [0x3B80, 0x3B80, 0x7F7F, 0x807F, 0x8000, 0x3F80]
    if nonfinite:
        left += [0x7F81, 0xFFC3, 0x7F80]
        right += [0xFFC2, 0x7FC4, 0xFF80]
    for _ in range(4096):
        left.append(rng.randrange(0x7F80) | rng.getrandbits(1) << 15)
        right.append(rng.randrange(0x7F80) | rng.getrandbits(1) << 15)
    lhs, rhs = (array.array("H", vals).tobytes() for vals in (left, right))
    src = bytearray(rhs)
    dst = bytearray(b"[" + lhs + b"]")
    expected = roce_transport._add_bf16_bytes_py(lhs, rhs)
    with np.errstate(all="raise"):
        roce_bench._add_typed_inplace(memoryview(dst)[1:-1], src, roce_transport.DTYPE_BF16)
    assert dst == b"[" + expected + b"]"
    assert src == rhs


def test_tiny_fp32_reduction_skips_numpy(monkeypatch):
    def unexpected_import():
        pytest.fail("a scalar-sized collective should not load NumPy")

    monkeypatch.setattr(roce_bench, "_numpy", unexpected_import)
    dst = bytearray(array.array("f", [1.5, -3.0]).tobytes())
    src = bytearray(array.array("f", [2.0, 4.0]).tobytes())
    roce_bench._add_f32_inplace(dst, src)
    assert dst == array.array("f", [3.5, 1.0]).tobytes()


def test_fp32_reduction_prefers_the_shim(monkeypatch):
    def unexpected_numpy():
        pytest.fail("the native shim should take precedence over NumPy")

    monkeypatch.setattr(roce_bench, "_numpy", unexpected_numpy)
    count = 256
    dst = bytearray(array.array("f", [1.5] * count).tobytes())
    src = bytearray(array.array("f", [2.0] * count).tobytes())

    def native_add(dst_addr, src_addr, n):
        assert n == count
        left = (ctypes.c_float * n).from_address(dst_addr)
        right = (ctypes.c_float * n).from_address(src_addr)
        for i in range(n):
            left[i] += right[i]

    roce_bench._add_f32_inplace(
        dst, src, shim=SimpleNamespace(roce_shim_add_f32_buf=native_add))
    assert dst == array.array("f", [3.5] * count).tobytes()