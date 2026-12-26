"""Negotiated wire codec for the pipeline ring's activation exchange.

Every rank of a pipeline send()s one hidden-state activation per forward to
the rank before it (and recv_like()s one from the rank after); the released
checkpoints ship it as float32. On the measured links a token's ring exchange
is already sub-millisecond at 16 KB fp32 a hop, but the slowest rank - not the
wire - sets decode speed today, and the same hop repeats per boundary as soon
as a layer's experts or its attention shard across nodes. This codec cuts the
bytes on that hop 2-5x, negotiated once by serve's --rank-env so every rank
speaks the same format. The ops stay MLX distributed collectives: send() and
recv_like() move raw bytes, so a sender that packs and a receiver that unpacks
on the same template shape need no protocol change.

Modes, from MLX_OMARCHY_WIRE_DTYPE on every rank (serve's --rank-env carries
it to all of them):

- fp32 (default): pass-through; the wire is today's unmodified exchange.
- bf16: a single astype in each direction. Rounding matches the bfloat16
  activation the MTP tap path already puts on the wire
  (mx.distributed._omarchy_wire_bf16), so cross-rank numerics stay in the
  same one-ulp class the Determinism section documents between backends.
- int8: per-32-element affine (round-to-nearest, shared scale), the same
  family the model's own MXFP4/MXFP8 experts use. Wire layout per row is
  [fp16 scales, ceil(hidden/32) of them][int8 data, padded to
  ceil(hidden/32)*32] as one uint8 buffer. Labelled lossy: a group's max
  absolute error is half a scale step (abs_max/127); pass it only with an
  explicit --rank-env opt-in.
- q6: block-32 signed 6-bit, 26 bytes per block vs 128 in fp32. Each block
  has an fp16 scale and 24 payload bytes of little-endian six-bit codes
  (bias 31, with code 63 reserved for non-finite input). A short final
  block is zero padded. Quantization is lossy and saturates outside the
  fp16 scale range. It only applies to float activations (rank >= 2, width
  > 1), leaving integer/bool tensors and 1-D float token IDs bit-exact.
  `rdma_budget()` computes the exact tensor staging budget from the shape.

The shape functions are pure Python so the negotiation and the wire size are
testable without mlx; pack/unpack/template take the mx module so the
round-trip test can run in the rank venv on a fleet node.
"""

import os

WIRE_ENV = "MLX_OMARCHY_WIRE_DTYPE"
WIRE_MODES = ("fp32", "bf16", "int8", "q6")
GROUP = 32  # elements per affine group, matching the MXFP scale granularity

# block-32 signed Q6. 32 elements at 6 bits each is exactly 24 payload bytes;
# the explicit scale is one fp16 (2 bytes), so a block costs 26 bytes on the
# wire regardless of its values - the budget is shape-only.
Q6_PAYLOAD = 24     # packed payload bytes per 32-element block
Q6_SCALE_BYTES = 2  # one fp16 scale per block
Q6_LEVELS = 31      # symmetric signed code range [-31, 31]: 63 usable levels
Q6_BIAS = 31        # the 6-bit field is bias-31: field = code + 31 in [0, 62]
Q6_SCALE_MIN = 2.0 ** -14  # smallest normal fp16, including on flush-to-zero devices
Q6_SCALE_MAX = 65504.0     # largest finite fp16


def wire_dtype(env=None):
    """The negotiated codec, from the env every rank shares via --rank-env.
    Refuses a value no rank could honour the same way rather than silently
    splitting the wire format."""
    val = (env if env is not None else os.environ).get(WIRE_ENV, "fp32").strip().lower()
    if val == "":
        return "fp32"
    if val not in WIRE_MODES:
        raise ValueError("%s=%r is not one of %s (set it identically on every rank)"
                         % (WIRE_ENV, val, list(WIRE_MODES)))
    return val


def wire_nbytes(shape, dtype, *, floating=True, itemsize=4):
    """Packed bytes for an activation, or a passthrough control tensor in Q6."""
    if any(type(d) is not int or d < 0 for d in shape) or type(itemsize) is not int or itemsize < 1:
        raise ValueError("invalid wire tensor shape or element size")
    rows = 1
    for d in shape[:-1]:
        rows *= d
    elems = rows * (shape[-1] if shape else 1)
    if dtype == "bf16":
        return 2 * elems
    if dtype == "int8":
        return rows * _groups(shape[-1]) * (GROUP + 2) if shape else 0
    if dtype == "q6":
        if floating and len(shape) >= 2 and shape[-1] > 1:
            return rows * _groups(shape[-1]) * (Q6_PAYLOAD + Q6_SCALE_BYTES)
        return itemsize * elems
    if dtype == "fp32":
        return 4 * elems
    raise ValueError("wire dtype %r" % dtype)


def _groups(hidden):
    return (hidden + GROUP - 1) // GROUP


def _q6_quantizes(x, mx):
    """The tensors Q6 quantizes: float activations - rank >= 2 with hidden
    width > 1. Everything else on the ring passes through bit-exact: the
    len-1 float32 token id the lazy _share_token path gathers (rank.py binds
    omarchy_share / the follower lm_head to the raw collective at load), the
    int32 token the negotiated-broadcast path sends, integer/bool control
    tensors, 1-D vectors. The gate is the codec's contract with those
    exact-token paths - so a control payload stays safe even if a future
    binding change routes it through the wrapped ops, and "no lossy integer
    path" is structural rather than incidental."""
    return bool(mx.issubdtype(x.dtype, mx.floating)) and x.ndim >= 2 and x.shape[-1] > 1


def pack(x, dtype, mx):
    """The wire tensor for activation `x` under `dtype`. A single buffer:
    the receiver's template is the same shape by construction. q6 hands a
    non-activation payload back unchanged (_q6_quantizes) instead of
    quantizing it."""
    if dtype == "bf16":
        return x.astype(mx.bfloat16)
    if dtype == "fp32":
        return x.astype(mx.float32)
    if dtype == "q6":
        if not _q6_quantizes(x, mx):
            return x
        return _q6_pack(x, mx)
    if dtype != "int8":
        raise ValueError("wire dtype %r" % dtype)
    f = x.astype(mx.float32)
    g = _groups(f.shape[-1])
    pad = g * GROUP - f.shape[-1]
    rows = f.reshape(-1, f.shape[-1])
    if pad:
        rows = mx.concatenate([rows, mx.zeros((rows.shape[0], pad), mx.float32)], axis=-1)
    cells = rows.reshape(-1, g, GROUP)
    scale = mx.maximum(mx.abs(cells).max(axis=-1) / 127.0, 1e-30)
    q = mx.clip(mx.round(cells / scale[..., None]), -127, 127).astype(mx.int8)
    scales_u8 = mx.view(scale.astype(mx.float16), mx.uint8)           # (rows, g) fp16 -> (rows, g*2) u8
    data_u8 = mx.view(q.reshape(-1, g * GROUP), mx.uint8)            # int8 bits carried as u8
    return mx.concatenate([scales_u8, data_u8], axis=-1)             # (rows, g*(GROUP+2)) u8


def _q6_pack(x, mx):
    """Pack float activations into one uint8 row per activation row:
    [g fp16 scales][g * 24 payload bytes], g = ceil(hidden/32). Each
    block carries the clipped scale used for quantization on both sides.
    Finite values use codes 0..62; NaN/Inf uses 63, decoded as NaN so a
    non-finite activation cannot silently turn into a normal finite value."""
    f = x.astype(mx.float32)
    g = _groups(f.shape[-1])
    pad = g * GROUP - f.shape[-1]
    rows = f.reshape(-1, f.shape[-1])
    if pad:
        rows = mx.concatenate([rows, mx.zeros((rows.shape[0], pad), mx.float32)], axis=-1)
    cells = rows.reshape(-1, g, GROUP)
    finite = mx.isfinite(cells)
    values = mx.where(finite, cells, 0.0)
    scale = mx.clip(mx.abs(values).max(axis=-1) / float(Q6_LEVELS),
                    Q6_SCALE_MIN, Q6_SCALE_MAX).astype(mx.float16)
    s32 = scale.astype(mx.float32)
    q = mx.clip(mx.round(values / s32[..., None]), -Q6_LEVELS, Q6_LEVELS)
    # 32 codes -> 24 bytes, 4 codes per quart -> 3 bytes: b0 holds u0's 6 bits
    # and u1's low 2, b1 u1's high 4 and u2's low 4, b2 u2's high 2 and u3's 6.
    u = mx.where(finite, q + Q6_BIAS, 63).astype(mx.uint8).reshape(-1, g, 8, 4)
    u0, u1, u2, u3 = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
    b0 = u0 + mx.left_shift(mx.bitwise_and(u1, 3), 6)
    b1 = mx.right_shift(u1, 2) + mx.left_shift(mx.bitwise_and(u2, 15), 4)
    b2 = mx.right_shift(u2, 4) + mx.left_shift(u3, 2)
    payload = mx.concatenate([b0[..., None], b1[..., None], b2[..., None]], axis=-1)
    scales_u8 = mx.view(scale, mx.uint8)
    return mx.concatenate([scales_u8, payload.reshape(-1, g * Q6_PAYLOAD).astype(mx.uint8)], axis=-1)


def template(like, dtype, mx):
    """The recv_like() template for a peer's activation shaped like `like`:
    the packed wire tensor's dtype and shape, so the raw bytes land whole.
    q6 hands back a same-shape/dtype template for a non-activation `like` -
    the passthrough payload lands whole too."""
    if dtype == "bf16":
        return mx.zeros(like.shape, mx.bfloat16)
    if dtype == "fp32":
        return mx.zeros(like.shape, mx.float32)
    if dtype == "q6":
        if not _q6_quantizes(like, mx):
            return mx.zeros(like.shape, like.dtype)
        rows = 1
        for d in like.shape[:-1]:
            rows *= d
        return mx.zeros((rows, _groups(like.shape[-1]) * (Q6_PAYLOAD + Q6_SCALE_BYTES)),
                        mx.uint8)
    if dtype != "int8":
        raise ValueError("wire dtype %r" % dtype)
    rows = 1
    for d in like.shape[:-1]:
        rows *= d
    return mx.zeros((rows, _groups(like.shape[-1]) * (GROUP + 2)), mx.uint8)


def unpack(wire, like, dtype, mx):
    """Restore a wire tensor to `like`'s shape and dtype. q6 returns a
    non-activation wire tensor as-is - an integer/control payload is never
    astype()d, so the passthrough path cannot lose a bit."""
    if dtype in ("bf16", "fp32"):
        return wire.astype(like.dtype)
    if dtype == "q6":
        if not _q6_quantizes(like, mx):
            return wire
        return _q6_unpack(wire, like.shape, like.dtype, mx)
    if dtype != "int8":
        raise ValueError("wire dtype %r" % dtype)
    g = _groups(like.shape[-1])
    flat = wire.reshape(-1, g * (GROUP + 2))
    scale = mx.view(mx.flatten(flat[:, : g * 2]), mx.float16).reshape(-1, g).astype(mx.float32)
    q = mx.view(mx.flatten(flat[:, g * 2:]), mx.int8).astype(mx.float32).reshape(-1, g, GROUP)
    cells = q * scale[..., None]
    out = cells.reshape(-1, g * GROUP)[:, : like.shape[-1]]
    return out.reshape(like.shape).astype(like.dtype)


def _q6_unpack(wire, shape, dtype, mx):
    """Inverse of _q6_pack; check the agreed byte layout before decoding."""
    g = _groups(shape[-1])
    stride = g * (Q6_PAYLOAD + Q6_SCALE_BYTES)
    if wire.dtype != mx.uint8 or wire.ndim != 2 or wire.shape[-1] != stride or (
            wire.shape[0] * stride != wire_nbytes(shape, "q6")):
        raise ValueError("Q6 buffer does not match activation shape")
    # Keep the row axis. Flattening either slice would first pack all rows
    # into a contiguous temporary, even though groups never cross rows.
    scale = mx.view(wire[:, :g * Q6_SCALE_BYTES], mx.float16).astype(mx.float32)
    payload = wire[:, g * Q6_SCALE_BYTES:].reshape(-1, g, 8, 3)
    b0, b1, b2 = payload[..., 0], payload[..., 1], payload[..., 2]
    u0 = mx.bitwise_and(b0, 63)
    u1 = mx.right_shift(b0, 6) + mx.left_shift(mx.bitwise_and(b1, 15), 2)
    u2 = mx.right_shift(b1, 4) + mx.left_shift(mx.bitwise_and(b2, 3), 4)
    u3 = mx.right_shift(b2, 2)
    u = mx.concatenate([u0[..., None], u1[..., None], u2[..., None], u3[..., None]], axis=-1)
    q = (u.astype(mx.int8) - Q6_BIAS).astype(mx.float32)
    cells = mx.where(u.reshape(-1, g, GROUP) == 63, float("nan"),
                     q.reshape(-1, g, GROUP) * scale[..., None])
    out = cells.reshape(-1, g * GROUP)[:, : shape[-1]]
    if dtype == mx.float16:
        out = mx.clip(out, -Q6_SCALE_MAX, Q6_SCALE_MAX)
    return out.reshape(shape).astype(dtype)


def wrap(name, op, dtype, mx):
    """Wrap one ring op with the codec. send() packs; recv_like() receives
    into a packed template and unpacks. all_gather requires a whole number of
    rank buffers. It decodes Q6 activations in one batch; other payloads
    retain per-rank slicing. fp32 returns the op untouched."""
    if dtype == "fp32":
        return op

    if name == "send":
        def send(x, *a, **k):
            sent = op(pack(x, dtype, mx), *a, **k)
            # send() returns its input and callers forward it (ministral3:
            # h = send(h, dst) feeds the all_gather), so hand back the
            # original tensor ordered after the packed send.
            return mx.depends(x, sent)
        return send

    if name == "recv_like":
        def recv_like(x, *a, **k):
            return unpack(op(template(x, dtype, mx), *a, **k), x, dtype, mx)
        return recv_like

    if name == "all_gather":
        def gather(x, *a, **k):
            w = pack(x, dtype, mx)
            g = op(w, *a, **k)
            per = w.shape[0]
            if per == 0 or not g.shape[0] or g.shape[0] % per:
                # every rank contributes exactly one packed buffer (or, for a
                # q6 passthrough payload, one raw one): a gather whose rows
                # are not a whole number of them (or empty) means a peer
                # spoke a different format, and slicing off the remainder
                # would hand the ring a silently short batch of activations
                raise ValueError(
                    f"gathered {g.shape[0]} rows is not a whole number of "
                    f"{per}-row packed buffers")
            nranks = g.shape[0] // per
            if dtype == "q6" and _q6_quantizes(x, mx):
                # Each packed row has its own scales and codes, so the
                # rank-major gather is already a valid larger Q6 buffer.
                # Decode it once instead of building a graph per rank and
                # concatenating full-size float activations afterward.
                shape = (nranks * x.shape[0],) + tuple(x.shape[1:])
                return _q6_unpack(g, shape, x.dtype, mx)
            slices = [unpack(g[i * per:(i + 1) * per], x, dtype, mx)
                      for i in range(nranks)]
            return mx.concatenate(slices, axis=0)
        return gather

    return op


def rdma_budget(shape, dtype, max_bytes, *, floating=True, itemsize=4):
    """Exact per-direction RoCE tensor payload and MR staging budget.

    This describes RoceTensorChannel's MR, not the framed file-transfer ring.
    The transport splits on the slot payload cap, then reassembles the
    packed tensor before Q6 decoding, so a split can cross a Q6 block.
    """
    from .roce_transport import tensor_mr_layout

    _, _, registered = tensor_mr_layout(max_bytes)
    payload = wire_nbytes(shape, dtype, floating=floating, itemsize=itemsize)
    return {"payload_bytes": payload, "chunks": max(1, (payload + max_bytes - 1) // max_bytes),
            "peak_slot_payload_bytes": min(payload, max_bytes), "registered_bytes": registered}
