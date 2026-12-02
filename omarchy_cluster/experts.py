"""Routed experts read from the checkpoint file when the router picks them.

A mixture-of-experts stage whose routed experts do not fit its memory (Amazon Ergo: 573 GB of MXFP4 experts) keeps the
dense part of its layers resident and replaces each quantized expert projection with `StreamedSwitchLinear`: the
experts stay in the safetensors file, the router's picks are read with pread (the page cache keeps what the node has
room for) and the most recently used ones stay as arrays, up to the layer's share of the planner's resident budget
(`planner.resident_experts`). The projection computes what `QuantizedSwitchLinear` computes, through the same
`gather_qmm`, reading at most `chunk` experts of a call at a time (`planner.in_flight_bytes` reserves them).
"""
import json
import os
import struct
from collections import OrderedDict

# Expert projections of mlx-lm's SwitchMLP (fc1, fc2) and SwitchGLU (gate_proj, up_proj, down_proj).
PROJECTIONS = ("fc1", "fc2", "gate_proj", "up_proj", "down_proj")
# Checkpoint names of a layer's expert projections, by format: the released Ergo shards, then mlx_lm.convert output.
# The Ergo names are those its class (omarchy-mlx serve/mlx_omarchy_ergo) sanitizes; a rename there must follow here.
EXPERT_NAMES = (
    {"fc1": {"weight": "layers.{i}.feed_forward.up_proj", "scales": "layers.{i}.feed_forward.up_proj_scale"},
     "fc2": {"weight": "layers.{i}.feed_forward.down_proj", "scales": "layers.{i}.feed_forward.down_proj_scale"}},
    {p: {part: "model.layers.{i}.mlp.switch_mlp.%s.%s" % (p, part) for part in ("weight", "scales", "biases")}
     for p in PROJECTIONS},
)

_NP_DTYPES = {"U8": "uint8", "I8": "int8", "F8_E4M3": "uint8", "F8_E5M2": "uint8", "F8_E8M0": "uint8",
              "U32": "uint32", "F16": "float16", "BF16": "uint16", "F32": "float32"}


def tensor_extents(path):
    """{name: (dtype, shape, absolute byte offset)} of one safetensors file, from its header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0])
            for k, v in header.items() if k != "__metadata__"}


class ExpertSource:
    """One expert tensor ([experts, ...], expert axis first) in a safetensors file; reads one expert's slice."""

    def __init__(self, path, name, as_uint32=False):
        self.path, self.name, self.as_uint32 = path, name, as_uint32
        self._fd = None
        self._meta = None

    def _open(self):
        if self._fd is None:
            dtype, shape, offset = tensor_extents(self.path)[self.name]
            itemsize = {"uint8": 1, "int8": 1, "uint16": 2, "float16": 2, "uint32": 4, "float32": 4}[_NP_DTYPES[dtype]]
            per = itemsize
            for d in shape[1:]:
                per *= d
            self._meta = (dtype, shape, offset, per)
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._meta

    def read(self, e):
        import mlx.core as mx
        import numpy as np
        dtype, shape, offset, per = self._open()
        if not 0 <= e < shape[0]:
            raise IndexError("expert %d of %d in %s" % (e, shape[0], self.name))
        raw = os.pread(self._fd, per, offset + e * per)
        if len(raw) != per:
            raise OSError("short read of expert %d of %s in %s" % (e, self.name, self.path))
        if self.as_uint32:  # packed codes: the bytes as mlx lays them out, [out, in * bits / 32]
            return mx.array(np.frombuffer(raw, np.uint32).reshape(shape[1], -1))
        a = mx.array(np.frombuffer(raw, _NP_DTYPES[dtype]).reshape(shape[1:]))
        return a.view(mx.bfloat16) if dtype == "BF16" else a


class ExpertCache:
    """The experts of one projection: the `capacity` most recently used as arrays, the rest read on demand."""

    def __init__(self, sources, capacity):
        self.sources = sources  # {"weight": ExpertSource, "scales": ..., optional "biases": ...}
        self.capacity = capacity
        self.held = OrderedDict()
        self.reads = 0

    def get(self, e):
        if e in self.held:
            self.held.move_to_end(e)
            return self.held[e]
        parts = tuple(self.sources[k].read(e) for k in ("weight", "scales", "biases") if k in self.sources)
        self.reads += 1
        self.held[e] = parts
        while len(self.held) > self.capacity:
            self.held.popitem(last=False)
        return parts


def _streamed_linear_class():
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    class StreamedSwitchLinear(nn.Module):
        """QuantizedSwitchLinear over experts that live in the checkpoint file (see the module docstring)."""

        def __init__(self, like, cache, chunk):
            super().__init__()
            self.group_size, self.bits, self.mode = like.group_size, like.bits, like.mode
            self.cache = cache  # a plain object, so not a parameter: nothing here is evaluated at load
            self.chunk = chunk

        def __call__(self, x, indices, sorted_indices=False):
            # The router's picks decide what to read, so they are evaluated here.
            # shortcut: one host sync per projection; prefetch the next layer's picks if the sync shows in decode.
            picks = np.array(indices)
            flat = picks.reshape(-1)
            # One row per (token, pick): SwitchMLP passes x as [..., 1, 1, D] against [..., k] picks, or sorted [M, 1, D]
            rows = mx.broadcast_to(x, picks.shape + tuple(x.shape[-2:])).reshape(flat.size, *x.shape[-2:])
            order = np.argsort(flat, kind="stable")
            by_expert = flat[order]
            uniq, starts = np.unique(by_expert, return_index=True)
            outs = []
            for c in range(0, len(uniq), self.chunk):
                experts = uniq[c:c + self.chunk]
                lo, hi = starts[c], (starts[c + self.chunk] if c + self.chunk < len(uniq) else flat.size)
                parts = [self.cache.get(int(e)) for e in experts]
                stacked = [mx.stack(list(p)) for p in zip(*parts)]
                local = np.searchsorted(experts, by_expert[lo:hi]).astype(np.uint32)
                outs.append(mx.gather_qmm(rows[mx.array(order[lo:hi])], stacked[0], stacked[1],
                                          stacked[2] if len(stacked) > 2 else None, rhs_indices=mx.array(local),
                                          transpose=True, group_size=self.group_size, bits=self.bits, mode=self.mode,
                                          sorted_indices=True))
                if len(uniq) > self.chunk:
                    mx.eval(outs[-1])  # a prefill: free this chunk's experts before the next is read
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.size)
            y = mx.concatenate(outs)[mx.array(inverse)]
            return y.reshape(*picks.shape, *y.shape[-2:])

    return StreamedSwitchLinear


def _names(weight_map, i, projections):
    for table in EXPERT_NAMES:
        got = {p: {part: name.format(i=i) for part, name in table[p].items() if name.format(i=i) in weight_map}
               for p in projections if p in table}
        if len(got) == len(projections) and all("weight" in p and "scales" in p for p in got.values()):
            return got
    return None


def stream_experts(layers, model_dir, weight_map, capacity, chunk):
    """Replace the quantized expert projections of every held layer (None marks a layer another rank holds) by streamed
    ones reading from model_dir, each keeping `capacity` experts and reading at most `chunk` at a time. Layers without
    quantized routed experts are left as they are. Returns how many layers stream. Their resident expert arrays are
    dropped unread, so a lazy load never reads them."""
    cls = _streamed_linear_class()
    count = 0
    for i, layer in enumerate(layers):
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        projections = [p for p in PROJECTIONS if hasattr(getattr(switch, p, None), "scales")]
        if not projections:
            continue
        for p in projections:
            q = getattr(switch, p)
            if "bias" in q or getattr(q, "global_scale", None) is not None:
                raise ValueError("layer %d %s: expert bias or global scale is not streamed" % (i, p))
        names = _names(weight_map, i, projections)
        if names is None:
            raise KeyError("layer %d: no quantized expert tensors under a known name in the index" % i)
        for p, parts in names.items():
            sources = {part: ExpertSource(os.path.join(model_dir, weight_map[name]), name, as_uint32=part == "weight")
                       for part, name in parts.items()}
            setattr(switch, p, cls(getattr(switch, p), ExpertCache(sources, capacity), chunk))
        count += 1
    return count
