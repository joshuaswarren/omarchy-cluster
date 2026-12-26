"""The typed MLX receive path preserves wire bits and owns its storage."""
import array
import math
import struct

import pytest

from omarchy_cluster import roce_distributed as dist

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("shape", [(), (6,), (2, 3), (1, 2, 3)])
def test_fp32_receive_copies_exact_bits_before_reuse(shape):
    # Include signed zero, a signaling and quiet NaN with payload, infinities,
    # and a subnormal. Compare the buffer bits, not float equality.
    bits = (0x80000000, 0x7F800012, 0x7FC01234, 0x7F800000, 0xFF800000, 1)
    n = math.prod(shape)
    payload = struct.pack(f"={n}I", *bits[:n])
    storage = bytearray(payload)
    template = mx.zeros(shape, dtype=mx.float32)
    result = dist._from_raw_mv(memoryview(storage), shape, template.dtype, template)
    storage[:] = bytes(len(storage))  # TCP scratch / RDMA MR can be reused before mx.eval
    assert result.dtype == mx.float32 and result.shape == shape
    assert bytes(memoryview(result).cast("B")) == payload


@pytest.mark.parametrize("dtype,bits", [
    ("float16", "0080127e007c0100"),
    ("bfloat16", "0080c27f807f0100"),
    ("int32", "0000008034120000ffffffff01000000"),
    ("uint8", "001f80ff"),
])
def test_other_dtypes_keep_raw_wire_bits(dtype, bits):
    template = mx.zeros((2, 2), dtype=getattr(mx, dtype))
    payload = bytes.fromhex(bits)
    result = dist._from_raw_mv(memoryview(payload), template.shape, template.dtype, template)
    assert (result.dtype, result.shape) == (template.dtype, template.shape)
    assert bytes(memoryview(result.reshape(-1).view(mx.uint8))) == payload


def test_empty_tensor_retains_shape_and_dtype():
    template = mx.zeros((1, 0, 3), dtype=mx.float32)
    result = dist._from_raw_mv(memoryview(b""), template.shape, template.dtype, template)
    assert (result.dtype, result.shape, result.nbytes) == (mx.float32, (1, 0, 3), 0)


def test_non_mlx_receiver_still_copies_into_bytearray():
    payload = array.array("f", [1.0, -2.0])
    out = dist._from_raw_mv(memoryview(payload).cast("B"), (2,), None, payload)
    assert isinstance(out, bytearray)
    expected = payload.tobytes()
    payload[0] = 3.0
    assert out == expected
