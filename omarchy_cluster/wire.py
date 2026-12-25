"""Negotiated wire codec for the pipeline ring's activation exchange.

Every rank of a pipeline send()s one hidden-state activation per forward to
the rank before it (and recv_like()s one from the rank after); the released
checkpoints ship it as float32. On the measured links a token's ring exchange
is already sub-millisecond at 16 KB fp32 a hop, but the slowest rank - not the
wire - sets decode speed today, and the same hop repeats per boundary as soon
as a layer's experts or its attention shard across nodes. This codec cuts the
bytes on that hop 2-4x, negotiated once by serve's --rank-env so every rank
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

The shape functions are pure Python so the negotiation and the wire size are
testable without mlx; pack/unpack/template take the mx module so the
round-trip test can run in the rank venv on a fleet node.
"""

import os

WIRE_ENV = "MLX_OMARCHY_WIRE_DTYPE"
WIRE_MODES = ("fp32", "bf16", "int8")
GROUP = 32  # elements per affine group, matching the MXFP scale granularity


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


def wire_nbytes(shape, dtype):
    """Bytes on the wire for one activation of `shape` (a len(shape)>=1 tuple)
    under `dtype`. fp32 passes through; bf16 halves; int8 is per-32 affine."""
    elems = 1
    for d in shape:
        elems *= d
    if dtype == "bf16":
        return 2 * elems
    if dtype == "int8":
        groups = (shape[-1] + GROUP - 1) // GROUP
        rows = elems // shape[-1]
        return rows * (groups * (GROUP + 2))
    return 4 * elems


def _groups(hidden):
    return (hidden + GROUP - 1) // GROUP


def pack(x, dtype, mx):
    """The wire tensor for activation `x` under `dtype`. A single buffer:
    the receiver's template is the same shape by construction."""
    if dtype == "bf16":
        return x.astype(mx.bfloat16)
    if dtype == "fp32":
        return x.astype(mx.float32)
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


def template(like, dtype, mx):
    """The recv_like() template for a peer's activation shaped like `like`:
    the packed wire tensor's dtype and shape, so the raw bytes land whole."""
    if dtype == "bf16":
        return mx.zeros(like.shape, mx.bfloat16)
    if dtype == "fp32":
        return mx.zeros(like.shape, mx.float32)
    if dtype != "int8":
        raise ValueError("wire dtype %r" % dtype)
    rows = 1
    for d in like.shape[:-1]:
        rows *= d
    return mx.zeros((rows, _groups(like.shape[-1]) * (GROUP + 2)), mx.uint8)


def unpack(wire, like, dtype, mx):
    """Restore a wire tensor to `like`'s shape and dtype."""
    if dtype in ("bf16", "fp32"):
        return wire.astype(like.dtype)
    if dtype != "int8":
        raise ValueError("wire dtype %r" % dtype)
    g = _groups(like.shape[-1])
    flat = wire.reshape(-1, g * (GROUP + 2))
    scale = mx.view(mx.flatten(flat[:, : g * 2]), mx.float16).reshape(-1, g).astype(mx.float32)
    q = mx.view(mx.flatten(flat[:, g * 2:]), mx.int8).astype(mx.float32).reshape(-1, g, GROUP)
    cells = q * scale[..., None]
    out = cells.reshape(-1, g * GROUP)[:, : like.shape[-1]]
    return out.reshape(like.shape).astype(like.dtype)


def wrap(name, op, dtype, mx):
    """Wrap one ring op with the codec. send() packs; recv_like() receives
    into a packed template and unpacks; all_gather gathers packed tensors and
    unpacks each rank's slice (uniform packed shape across ranks by
    construction). fp32 returns the op untouched."""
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
                # every rank contributes exactly one packed buffer: a gather
                # whose rows are not a whole number of them (or empty) means a
                # peer spoke a different format, and slicing off the remainder
                # would hand the ring a silently short batch of activations
                raise ValueError(
                    f"gathered {g.shape[0]} rows is not a whole number of "
                    f"{per}-row packed buffers")
            slices = [unpack(g[i * per:(i + 1) * per], x, dtype, mx)
                      for i in range(g.shape[0] // per)]
            return mx.concatenate(slices, axis=0)
        return gather

    return op
