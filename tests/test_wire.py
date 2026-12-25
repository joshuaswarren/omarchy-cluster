"""The negotiated ring wire codec (omarchy_cluster/wire.py).

The env negotiation and the wire sizes are pure Python. The pack/unpack
round-trip runs against a numpy stand-in for mlx.core (the functions the
codec calls share their call shape and dtype names), so the codec math is
covered on machines without mlx; fleet checks run it inside the rank venv.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster import wire

np = pytest.importorskip("numpy")


class _Mx:
    """The mlx.core call surface wire.py touches, on numpy. bfloat16 maps to
    float16: the bf16 leg only exercises the cast path, not the mantissa."""

    float32, float16, int8, uint8 = np.float32, np.float16, np.int8, np.uint8
    bfloat16 = np.float16
    abs, maximum, round, clip = map(staticmethod, (np.abs, np.maximum, np.round, np.clip))
    concatenate, zeros = map(staticmethod, (np.concatenate, np.zeros))

    @staticmethod
    def view(a, dtype):
        return np.ascontiguousarray(a).view(dtype)

    @staticmethod
    def flatten(a):
        return np.ascontiguousarray(a).reshape(-1)

    @staticmethod
    def depends(x, *_):
        return x


mx = _Mx()


def test_dtype_default_and_env():
    assert wire.wire_dtype({}) == "fp32"
    assert wire.wire_dtype({wire.WIRE_ENV: ""}) == "fp32"
    for mode in wire.WIRE_MODES:
        assert wire.wire_dtype({wire.WIRE_ENV: mode}) == mode
        assert wire.wire_dtype({wire.WIRE_ENV: mode.upper()}) == mode


def test_dtype_explicit_env_ignores_process_env(monkeypatch):
    # an explicit env mapping is the whole negotiation input: a caller
    # passing {} must not silently read the process env (a rank shell that
    # exports WIRE_DTYPE would split the "empty env" contract).
    monkeypatch.setenv(wire.WIRE_ENV, "bf16")
    assert wire.wire_dtype({}) == "fp32"
    assert wire.wire_dtype({wire.WIRE_ENV: "int8"}) == "int8"
    assert wire.wire_dtype() == "bf16"  # env=None still reads the process env


def test_dtype_refuses_unknown():
    for bad in ("fp16", "int4", " fp8x"):
        with pytest.raises(ValueError, match=wire.WIRE_ENV):
            wire.wire_dtype({wire.WIRE_ENV: bad})


def test_wire_nbytes():
    h = (1, 8192)  # one decode-step Ergo hidden state
    assert wire.wire_nbytes(h, "fp32") == 8192 * 4
    assert wire.wire_nbytes(h, "bf16") == 8192 * 2
    assert wire.wire_nbytes(h, "int8") == (8192 // 32) * 34  # 8704: 34 B per 32-element group
    # hidden not a multiple of the group width pads the last cell
    assert wire.wire_nbytes((2, 100), "int8") == 2 * (4 * 34)
    assert wire.wire_nbytes((3, 8192), "int8") == 3 * 256 * 34


def test_bf16_roundtrip_dtype_and_shape():
    x = np.linspace(-2, 2, 64, dtype=np.float32).reshape(2, 32)
    w = wire.pack(x, "bf16", mx)
    assert w.dtype == np.float16 and w.shape == x.shape
    t = wire.template(x, "bf16", mx)
    assert t.shape == w.shape and t.dtype == w.dtype
    out = wire.unpack(w, x, "bf16", mx)
    assert out.shape == x.shape and out.dtype == np.float32


def test_int8_layout_and_error_bound():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 3, (7, 8192)).astype(np.float32)
    w = wire.pack(x, "int8", mx)
    assert w.dtype == np.uint8 and w.shape == (7, 256 * 34)
    t = wire.template(x, "int8", mx)
    assert t.shape == w.shape and t.dtype == np.uint8
    out = wire.unpack(w, x, "int8", mx)
    assert out.shape == x.shape and out.dtype == np.float32
    groups = x.reshape(7, 256, 32)
    step = np.abs(groups).max(axis=-1) / 127.0
    # half a quantization step, plus fp16 rounding of the scale: 127 * step * 2**-11
    err = np.abs(out.reshape(7, 256, 32) - groups).max(axis=-1)
    assert (err <= step * (0.5 + 127 * 2 ** -11)).all()


def test_int8_pads_short_hidden():
    x = np.arange(70, dtype=np.float32).reshape(2, 35) - 35
    w = wire.pack(x, "int8", mx)
    assert w.shape == (2, 2 * 34)  # 2 groups of 32 for hidden 35
    out = wire.unpack(w, x, "int8", mx)
    assert out.shape == x.shape
    assert np.abs(out - x).max() < np.abs(x).max() / 127.0


def test_int8_zero_rows_survive():
    x = np.zeros((3, 64), np.float32)
    out = wire.unpack(wire.pack(x, "int8", mx), x, "int8", mx)
    assert (out == 0).all()


def test_wrap_send_recv_persists_codec(monkeypatch):
    sent = {}

    class Dist:
        @staticmethod
        def send(x, dst):
            sent["wire"] = x

        @staticmethod
        def recv_like(t, src):
            return sent["wire"]

    dtype = "int8"
    x = np.linspace(-1, 1, 8192, dtype=np.float32).reshape(1, 8192)
    returned = wire.wrap("send", Dist.send, dtype, mx)(x, 1)
    assert sent["wire"].shape == (1, 256 * 34)
    # send() returns its input: callers hand it to the next op (the all_gather),
    # so the wrapper must hand back the uncompressed activation
    assert returned is x
    out = wire.wrap("recv_like", Dist.recv_like, dtype, mx)(x, 0)
    assert out.shape == x.shape
    assert np.abs(out - x).max() < np.abs(x).max() / 100


def test_wrap_all_gather_slices_per_rank():
    def gather(w, *a, **k):
        return np.concatenate([w, w + 100], axis=0)  # rank 1 sees rank0's bytes +100

    x = np.linspace(-0.5, 0.5, 64, dtype=np.float32).reshape(2, 32)
    out = wire.wrap("all_gather", gather, "int8", mx)(x)
    assert out.shape == (4, 32)
    np.testing.assert_allclose(out[:2], x, atol=np.abs(x).max() / 60)


def test_wrap_fp32_is_passthrough():
    op = lambda x, *a, **k: x  # noqa: E731
    assert wire.wrap("send", op, "fp32", mx) is op
    assert wire.wrap("all_gather", op, "fp32", mx) is op


def test_all_gather_refuses_a_row_count_that_is_not_whole_ranks():
    x = np.linspace(-1.0, 1.0, 2 * 4, dtype=np.float32).reshape(2, 4)
    w = wire.pack(x, "int8", mx)

    def op(buf, *_a, **_k):
        # a peer that spoke a different format: rows are not a multiple of
        # one rank's packed buffer, and the old wrapper dropped the remainder
        extra = np.concatenate([buf, buf[: buf.shape[0] - 1]], axis=0)
        return mx.concatenate([buf, extra], axis=0)

    with pytest.raises(ValueError, match="not a whole number of 2-row packed buffers"):
        wire.wrap("all_gather", op, "int8", mx)(x, 0)


def test_all_gather_refuses_an_empty_gather():
    x = np.zeros((2, 4), np.float32)

    def op(_buf, *_a, **_k):
        return mx.zeros((0, 18), mx.uint8)

    with pytest.raises(ValueError, match="gathered 0 rows"):
        wire.wrap("all_gather", op, "int8", mx)(x, 0)


def test_all_gather_refuses_a_zero_row_own_buffer(monkeypatch):
    # an empty batch would pack to zero rows (the real pack refuses it even
    # earlier on a zero-size max), so inject the packed buffer to reach the
    # wrapper's own guard: it cannot slice ranks out of a gather at all,
    # and g_rows // 0 used to be a ZeroDivisionError instead of a word
    monkeypatch.setattr(wire, "pack", lambda *_a, **_k: mx.zeros((0, 18), mx.uint8))
    x = np.zeros((0, 4), np.float32)

    def op(_buf, *_a, **_k):
        return mx.zeros((4, 18), mx.uint8)

    with pytest.raises(ValueError, match="not a whole number of 0-row"):
        wire.wrap("all_gather", op, "int8", mx)(x, 0)


def test_all_gather_happy_path_round_trips_each_rank_slice():
    x = np.linspace(-1.0, 1.0, 2 * 4, dtype=np.float32).reshape(2, 4)

    def op(buf, *_a, **_k):
        # stand-in for two ranks: this rank's buffer then a shifted one
        return mx.concatenate([buf, np.roll(buf, 1, axis=0)], axis=0)

    out = wire.wrap("all_gather", op, "int8", mx)(x, 0)
    assert out.shape == (4, 4)
    # int8 codec loses a little precision: -1.0 round-trips as -0.99993896
    np.testing.assert_allclose(np.asarray(out[:2]), x, atol=np.abs(x).max() / 60)
    np.testing.assert_allclose(
        np.asarray(out[2:]), np.roll(x, 1, axis=0), atol=np.abs(x).max() / 60)
