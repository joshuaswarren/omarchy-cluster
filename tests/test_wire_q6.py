import numpy as np
import pytest

from omarchy_cluster import roce_transport, wire


class MX:
    """Only the tensor primitives used by Q6; tests need no NIC or GPU."""

    floating = np.floating
    float16 = np.float16
    float32 = np.float32
    uint8 = np.uint8
    int8 = np.int8
    issubdtype = staticmethod(np.issubdtype)
    concatenate = staticmethod(np.concatenate)
    zeros = staticmethod(np.zeros)
    abs = staticmethod(np.abs)
    where = staticmethod(np.where)
    isfinite = staticmethod(np.isfinite)
    clip = staticmethod(np.clip)
    round = staticmethod(np.round)
    left_shift = staticmethod(np.left_shift)
    right_shift = staticmethod(np.right_shift)
    bitwise_and = staticmethod(np.bitwise_and)
    flatten = staticmethod(np.ravel)
    view = staticmethod(lambda a, dtype: a.view(dtype))
    depends = staticmethod(lambda x, _: x)


def test_block32_has_canonical_bytes():
    x = np.resize(np.array([-31, 0, 1, 31], dtype=np.float32), (1, 32))
    packed = wire.pack(x, "q6", MX)
    assert packed.dtype == np.uint8
    assert packed.tolist() == [[0, 60] + [192, 7, 250] * 8]
    assert wire.template(x, "q6", MX).shape == packed.shape
    assert wire.wire_nbytes(x.shape, "q6") == packed.nbytes == 26
    np.testing.assert_array_equal(wire.unpack(packed, x, "q6", MX), x)


@pytest.mark.parametrize("width", [2, 31, 32, 33, 64, 65])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_tail_blocks_round_trip_with_exact_budget(width, dtype):
    x = np.random.default_rng(42).normal(size=(2, 3, width)).astype(dtype)
    packed = wire.pack(x, "q6", MX)
    assert packed.nbytes == 6 * ((width + 31) // 32) * 26
    assert packed.nbytes == wire.wire_nbytes(x.shape, "q6")
    result = wire.unpack(packed, x, "q6", MX)
    assert result.shape == x.shape and result.dtype == x.dtype
    np.testing.assert_allclose(result, x, atol=np.max(np.abs(x)) / 62 + 0.002, rtol=0)


def test_zero_saturation_and_nonfinite_codes():
    zeros = np.zeros((2, 33), dtype=np.float32)
    np.testing.assert_array_equal(wire.unpack(wire.pack(zeros, "q6", MX), zeros, "q6", MX), zeros)
    x = np.array([[1e25, -1e25, np.nan, np.inf, -np.inf]], dtype=np.float32)
    out = wire.unpack(wire.pack(x, "q6", MX), x, "q6", MX)
    np.testing.assert_array_equal(out[0, :2], [65504 * 31, -65504 * 31])
    assert np.isnan(out[0, 2:]).all()
    x16 = np.array([[65504.0, -65504.0]], dtype=np.float16)
    assert np.isfinite(wire.unpack(wire.pack(x16, "q6", MX), x16, "q6", MX)).all()


@pytest.mark.parametrize("x", [np.array([123456], dtype=np.float32),
                               np.array([[123456]], dtype=np.float32),
                               np.array([[1, 2**24 + 1]], dtype=np.int32),
                               np.array([[True, False]], dtype=bool)])
def test_control_tensors_preserve_dtype_bits_and_budget(x):
    assert wire.pack(x, "q6", MX) is x
    template = wire.template(x, "q6", MX)
    assert template.shape == x.shape and template.dtype == x.dtype
    assert wire.unpack(x, x, "q6", MX) is x
    assert wire.wire_nbytes(x.shape, "q6", floating=np.issubdtype(x.dtype, np.floating),
                            itemsize=x.itemsize) == x.nbytes
    gather = wire.wrap("all_gather", lambda x: np.concatenate([x, x], axis=0), "q6", MX)
    np.testing.assert_array_equal(gather(x), np.concatenate([x, x], axis=0))


def test_q6_ring_ops_and_bad_template():
    x = np.resize(np.arange(-31, 32, dtype=np.float32), (2, 63))
    frames = []
    send = wire.wrap("send", lambda w: frames.append(w) or w, "q6", MX)
    recv = wire.wrap("recv_like", lambda t: frames[0].reshape(t.shape), "q6", MX)
    assert send(x) is x and frames[0].dtype == np.uint8
    np.testing.assert_allclose(recv(x), x, atol=0.51, rtol=0)
    gather = wire.wrap("all_gather", lambda w: np.concatenate([w, w]), "q6", MX)
    np.testing.assert_allclose(gather(x), np.concatenate([x, x]), atol=0.51, rtol=0)
    with pytest.raises(ValueError, match="Q6 buffer"):
        wire.unpack(frames[0][:-1], x, "q6", MX)
    with pytest.raises(ValueError, match="whole number"):
        wire.wrap("all_gather", lambda w: w[:-1], "q6", MX)(x)


def test_budget_uses_tensor_slot_stride_alignment_and_chunking():
    budget = wire.rdma_budget((2, 33), "q6", 53)
    assert budget == {"payload_bytes": 104, "chunks": 2, "peak_slot_payload_bytes": 53,
                      "registered_bytes": 4 * 128 + 64}
    assert roce_transport.tensor_mr_layout(53) == (64, 128, budget["registered_bytes"])
    assert wire.rdma_budget((2, 33), "q6", 104)["chunks"] == 1
    assert wire.rdma_budget((0, 33), "q6", 53)["chunks"] == 1  # empty tensor still signals completion
    assert wire.rdma_budget((2048, 4096), "q6", 2 << 20)["chunks"] == 4
    with pytest.raises(ValueError, match="max_bytes"):
        wire.rdma_budget((2, 33), "q6", 0)
    with pytest.raises(ValueError, match="shape"):
        wire.rdma_budget((2, -1), "q6", 53)
