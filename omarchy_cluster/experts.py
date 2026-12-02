"""Routed experts read from the checkpoint file when the router picks them.

A mixture-of-experts stage whose routed experts do not fit its memory (Amazon Ergo: 573 GB of MXFP4 experts) keeps the
dense part of its layers resident and replaces each quantized expert projection with `StreamedSwitchLinear`: the
experts stay in the safetensors file, the router's picks are read with pread (the page cache keeps what the node has
room for) and the most recently used ones stay as arrays, up to the layer's share of the planner's resident budget
(`planner.resident_experts`). The projection computes what `QuantizedSwitchLinear` computes, with one
`quantized_matmul` per picked expert, reading at most `chunk` experts of a call at a time (`planner.in_flight_bytes`
reserves them).
"""
import json
import os
import re
import struct
import time
from collections import OrderedDict

# Expert projections of mlx-lm's SwitchMLP (fc1, fc2) and SwitchGLU (gate_proj, up_proj, down_proj).
PROJECTIONS = ("fc1", "fc2", "gate_proj", "up_proj", "down_proj")
# Checkpoint names of the expert projections, at any prefix (as mlx-lm matches layers): the released Ergo shards, whose
# names its class (omarchy-mlx serve/mlx_omarchy_ergo) sanitizes, so a rename there must follow here; and the
# mlx_lm.convert names of SwitchMLP and SwitchGLU.
_ERGO = re.compile(r"(?:^|\.)layers\.(\d+)\.feed_forward\.(up|down)_proj(_scale)?$")
_CONVERTED = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(%s)\.(weight|scales|biases)$" % "|".join(PROJECTIONS))


def expert_index(weight_map):
    """{(layer, projection, part): checkpoint name} of every expert tensor the streamer knows how to read."""
    out = {}
    for name in weight_map:
        m = _ERGO.search(name)
        if m:
            out[(int(m.group(1)), "fc1" if m.group(2) == "up" else "fc2", "scales" if m.group(3) else "weight")] = name
            continue
        m = _CONVERTED.search(name)
        if m:
            out[(int(m.group(1)), m.group(2), m.group(3))] = name
    return out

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
    """One expert tensor ([experts, ...], expert axis first) in a safetensors file; reads one expert's slice. The
    sources of one file share one descriptor: a rank streaming 63 Ergo layers would otherwise hold 252 of them."""

    _fds = {}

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
            if self.path not in ExpertSource._fds:
                ExpertSource._fds[self.path] = os.open(self.path, os.O_RDONLY)
            self._fd = ExpertSource._fds[self.path]
        return self._meta

    def read_bytes(self, e):
        """One expert's bytes; safe from any thread (pread on a shared descriptor)."""
        _, shape, offset, per = self._open()
        if not 0 <= e < shape[0]:
            raise IndexError("expert %d of %d in %s" % (e, shape[0], self.name))
        raw = os.pread(self._fd, per, offset + e * per)
        if len(raw) != per:
            raise OSError("short read of expert %d of %s in %s" % (e, self.name, self.path))
        return raw

    def to_array(self, raw):
        import mlx.core as mx
        import numpy as np
        dtype, shape, _, _ = self._open()
        if self.as_uint32:  # packed codes: the bytes as mlx lays them out, [out, in * bits / 32]
            return mx.array(np.frombuffer(raw, np.uint32).reshape(shape[1], -1))
        a = mx.array(np.frombuffer(raw, _NP_DTYPES[dtype]).reshape(shape[1:]))
        return a.view(mx.bfloat16) if dtype == "BF16" else a

    def read(self, e):
        return self.to_array(self.read_bytes(e))


# Parallel preads of one call's experts: 4 readers moved 477 -> 561 MB/s on the Spark's USB SSD and 1988 -> 2672 MB/s
# on the 13-inch's NVMe; 8 gained nothing more (pread_threads_bench.py, 17.8 MB random reads, page cache dropped).
READERS = 4
_pool = []


def _readers():
    if not _pool:
        from concurrent.futures import ThreadPoolExecutor
        _pool.append(ThreadPoolExecutor(READERS, thread_name_prefix="experts"))
    return _pool[0]


class ExpertCache:
    """The experts of one projection: the `capacity` most recently used as arrays, the rest read on demand."""

    def __init__(self, sources, capacity):
        self.sources = sources  # {"weight": ExpertSource, "scales": ..., optional "biases": ...}
        self.capacity = capacity
        self.held = OrderedDict()
        self.reads = 0
        self.read_bytes = 0
        self.read_s = 0.0  # wall time the caller waited on reads and copies (omarchy-cluster bench reports it)

    def get(self, e):
        return self.get_many([e])[0]

    def get_many(self, experts):
        """The parts of each expert, reading the ones not held in parallel; then the most recent `capacity` stay."""
        keys = [k for k in ("weight", "scales", "biases") if k in self.sources]
        for k in keys:
            self.sources[k]._open()  # on this thread: the readers only pread
        jobs = [(e, k) for e in dict.fromkeys(experts) if e not in self.held for k in keys]
        t = time.perf_counter()
        raws = list(_readers().map(lambda job: self.sources[job[1]].read_bytes(job[0]), jobs))
        fresh = {}
        for (e, k), raw in zip(jobs, raws):  # arrays are made on the calling thread
            fresh.setdefault(e, {})[k] = self.sources[k].to_array(raw)
            self.read_bytes += len(raw)
        self.read_s += time.perf_counter() - t
        parts = {e: tuple(fresh[e][k] for k in keys) if e in fresh else self.held[e] for e in experts}
        self.reads += len(fresh)
        for e in experts:
            self.held[e] = parts[e]
            self.held.move_to_end(e)
        while len(self.held) > self.capacity:
            self.held.popitem(last=False)
        return [parts[e] for e in experts]


def _streamed_linear_class():
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    class RoutePlan:
        """The pick tables of one routing call, shared by a switch's projections.

        A SwitchGLU feeds the same `indices` array to its three projections: the host sync, the sort and the
        host-to-device copies are done once per layer instead of three times. The key is the array object:
        the caller holds it through the call, so a held key cannot alias a new array."""

        __slots__ = ("key", "value")

        def __init__(self):
            self.key = None
            self.value = None

        def of(self, indices, chunk):
            if indices is self.key:
                return self.value
            picks = np.array(indices)
            flat = picks.reshape(-1)
            order = np.argsort(flat, kind="stable")
            by_expert = flat[order]
            uniq, starts = np.unique(by_expert, return_index=True)
            chunks = []
            for c in range(0, len(uniq), chunk):
                experts = uniq[c:c + chunk]
                lo, hi = starts[c], (starts[c + chunk] if c + chunk < len(uniq) else flat.size)
                chunks.append((experts, list(starts[c:c + len(experts)]) + [hi], mx.array(order[lo:hi])))
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.size)
            self.key = indices
            self.value = (picks, chunks, mx.array(inverse), len(uniq))
            return self.value

    class StreamedSwitchLinear(nn.Module):
        """QuantizedSwitchLinear over experts that live in the checkpoint file (see the module docstring)."""

        def __init__(self, like, cache, chunk, plan):
            super().__init__()
            self.group_size, self.bits, self.mode = like.group_size, like.bits, like.mode
            self.cache = cache  # a plain object, so not a parameter: nothing here is evaluated at load
            self.chunk = chunk
            self.plan = plan  # one RoutePlan per switch, shared by its projections

        def __call__(self, x, indices, sorted_indices=False):
            # The router's picks decide what to read, so they are evaluated here.
            picks, chunks, inverse, n_uniq = self.plan.of(indices, self.chunk)
            # With one token row and distinct picks the broadcast copies are the same row: feed x to every
            # expert instead of building and re-gathering them.
            single = x.size == x.shape[-1] * x.shape[-2] and picks.size == n_uniq
            if not single:
                # One row per (token, pick): SwitchMLP passes x as [..., 1, 1, D] against [..., k] picks,
                # or sorted [M, 1, D]
                rows = mx.broadcast_to(x, picks.shape + tuple(x.shape[-2:])).reshape(picks.size, *x.shape[-2:])
            outs = []
            for experts, ends, order_mx in chunks:
                parts = self.cache.get_many([int(e) for e in experts])
                # one matmul per expert over its rows (contiguous once sorted): stacking the experts for gather_qmm
                # would copy every one of them, held or not, on each call
                sel = rows[order_mx] if not single else x.reshape(1, *x.shape[-2:])
                outs.extend(mx.quantized_matmul(sel[s - ends[0]:t - ends[0]] if not single else sel,
                                                *p, transpose=True, group_size=self.group_size,
                                                bits=self.bits, mode=self.mode)
                            for p, s, t in zip(parts, ends[:len(experts)], ends[1:]))
                if n_uniq > self.chunk:
                    mx.eval(outs[-len(experts):])  # a prefill: free this chunk's experts before the next is read
            y = mx.concatenate(outs)[inverse]
            return y.reshape(*picks.shape, *y.shape[-2:])

    return StreamedSwitchLinear, RoutePlan


def _names(index, i, projections):
    got = {p: {part: index[(i, p, part)] for part in ("weight", "scales", "biases") if (i, p, part) in index}
           for p in projections}
    return got if all("weight" in parts and "scales" in parts for parts in got.values()) else None


def stream_experts(layers, model_dir, weight_map, capacity, chunk):
    """Replace the quantized expert projections of every held layer (None marks a layer another rank holds) by streamed
    ones reading from model_dir, each keeping `capacity` experts and reading at most `chunk` at a time. Layers without
    quantized routed experts are left as they are. Returns how many layers stream. Their resident expert arrays are
    dropped unread, so a lazy load never reads them."""
    cls, plan_cls = _streamed_linear_class()
    index = expert_index(weight_map)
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
        names = _names(index, i, projections)
        if names is None:
            raise KeyError("layer %d: no quantized expert tensors under a known name in the index" % i)
        plan = plan_cls()  # the projections of this switch route the same picks: build the tables once
        for p, parts in names.items():
            sources = {part: ExpertSource(os.path.join(model_dir, weight_map[name]), name, as_uint32=part == "weight")
                       for part, name in parts.items()}
            setattr(switch, p, cls(getattr(switch, p), ExpertCache(sources, capacity), chunk, plan))
        count += 1
    return count
