"""Routing-partitioned expert weights: a hot subset at higher bits, the rest at lower.

The Ergo-Mixed checkpoint stores each routed projection `fcX` as two stacks: `fcX.weight`/`scales`/`biases`
hold only the cold experts at the cold bit-width, `fcX.hot.*` holds the hot experts at the hot bit-width,
and `fcX.hot_idx`/`fcX.cold_idx` (uint32) map each stack position back to the original expert id
(`hot_idx[i] + cold_idx[j]` is a partition of 0..num_experts). `load_model` attaches the cold stack to the
projection's QuantizedSwitchLinear (it just sees fewer rows); the hot tensors and index maps have no module
attribute and are dropped by the lazy load.

`patch` replaces each such projection with a `PartitionedSwitchLinear` that remaps the router's picks into
each stack and runs one `gather_qmm` per stack: routing mass lands mostly on the hot stack's 3-bit
weights; cold 2-bit picks still compute, just from the other stack.
"""
import os
import re

import numpy as np

PROJECTIONS = ("fc1", "fc2", "gate_proj", "up_proj", "down_proj")
_HOT = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(%s)\.hot\.(weight|scales|biases)$"
                  % "|".join(PROJECTIONS))
_IDX = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(%s)\.((?:hot|cold)_idx)$"
                  % "|".join(PROJECTIONS))


def is_partitioned(weight_map):
    return any(_HOT.search(name) for name in weight_map)


def partition_index(weight_map):
    """{(layer, projection): {"hot": {part: name}, "hot_idx": name, "cold_idx": name}}."""
    out = {}
    for name in weight_map:
        m = _HOT.search(name)
        if m:
            out.setdefault((int(m.group(1)), m.group(2)), {}).setdefault("hot", {})[m.group(3)] = name
            continue
        m = _IDX.search(name)
        if m:
            out.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = name
    return {k: v for k, v in out.items() if "hot" in v and "hot_idx" in v and "cold_idx" in v}


class _Shards:
    """Lazily `mx.load`ed safetensors files, one per weight_map entry's shard."""

    def __init__(self, model_dir, weight_map):
        self.model_dir, self.weight_map = model_dir, weight_map
        self.cache = {}

    def tensor(self, name):
        import mlx.core as mx
        shard = self.weight_map[name]
        if shard not in self.cache:
            self.cache[shard] = mx.load(os.path.join(self.model_dir, shard))
        return self.cache[shard][name]


def _partitioned_linear_class():
    import mlx.core as mx
    import mlx.nn as nn

    class PartitionedSwitchLinear(nn.Module):
        """QuantizedSwitchLinear over experts split into a cold stack (the `cold` submodule) and a hot
        stack (hot_weight/scales/biases at their own group_size/bits). `_hot_lut[e]` is e's row in the
        hot stack or -1; `_cold_lut[e]` likewise for cold. The router's global expert ids index the LUTs.
        """

        def __init__(self, cold, hot, hot_group_size, hot_bits, hot_mode, hot_lut, cold_lut):
            super().__init__()
            self.cold = cold  # QuantizedSwitchLinear holding the cold stack (bits/group_size/mode on it)
            self.hot_weight, self.hot_scales = hot["weight"], hot["scales"]
            self.hot_biases = hot.get("biases")
            self.hot_group_size, self.hot_bits, self.hot_mode = hot_group_size, hot_bits, hot_mode
            self._hot_lut, self._cold_lut = hot_lut, cold_lut  # np int32 [num_experts], -1 = not here

        @property
        def weight(self):  # _switch_mlp_exceeds peeks at nbytes; the cold stack is the representative one
            return self.cold.weight

        def __call__(self, x, indices, sorted_indices=False):
            picks = np.array(indices)
            flat = picks.reshape(-1)
            # One row per (token, pick), as the stock path's broadcast produces.
            rows = mx.broadcast_to(x, picks.shape + tuple(x.shape[-2:])).reshape(flat.size, *x.shape[-2:])
            outs, order = [], []
            for lut, parts, q in (
                (self._hot_lut, (self.hot_weight, self.hot_scales, self.hot_biases),
                 (self.hot_group_size, self.hot_bits, self.hot_mode)),
                (self._cold_lut, (self.cold["weight"], self.cold["scales"], self.cold.get("biases")),
                 (self.cold.group_size, self.cold.bits, self.cold.mode)),
            ):
                local = lut[flat]
                sel = np.nonzero(local >= 0)[0]
                if not sel.size:
                    continue
                o = sel[np.argsort(local[sel], kind="stable")]  # gather_qmm wants sorted rhs_indices
                outs.append(mx.gather_qmm(rows[mx.array(o)], parts[0], parts[1], parts[2],
                                          rhs_indices=mx.array(local[o].astype(np.uint32)),
                                          transpose=True, group_size=q[0], bits=q[1], mode=q[2],
                                          sorted_indices=True))
                order.append(o)
            loc = np.concatenate(order)
            inverse = np.empty_like(loc)
            inverse[loc] = np.arange(loc.size)
            y = mx.concatenate(outs)[mx.array(inverse)]
            return y.reshape(*picks.shape, *y.shape[-2:])

    return PartitionedSwitchLinear


def patch(layers, model_dir, weight_map, quantization=None):
    """Wrap every partitioned projection of the held layers (None marks a layer another rank holds).
    `quantization` is the config's quantization map; each `<module>.hot` entry carries the hot stack's
    group_size/bits/mode. Returns the number of projections patched."""
    index = partition_index(weight_map)
    if not index:
        return 0
    cls = _partitioned_linear_class()
    shards = _Shards(model_dir, weight_map)
    qmap = quantization or {}
    count = 0
    for i, layer in enumerate(layers):
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if switch is None:
            continue
        for p in PROJECTIONS:
            entry = index.get((i, p))
            cold = getattr(switch, p, None)
            if entry is None or cold is None or "scales" not in cold:
                continue
            tensors = {part: shards.tensor(name) for part, name in entry["hot"].items()}
            hot_idx = np.array(shards.tensor(entry["hot_idx"]))
            cold_idx = np.array(shards.tensor(entry["cold_idx"]))
            if set(hot_idx.tolist()) & set(cold_idx.tolist()):
                raise ValueError("layer %d %s: hot and cold indices overlap" % (i, p))
            num_experts = int(hot_idx.size + cold_idx.size)
            hot_lut = np.full(num_experts, -1, np.int32)
            cold_lut = np.full(num_experts, -1, np.int32)
            hot_lut[hot_idx] = np.arange(hot_idx.size)
            cold_lut[cold_idx] = np.arange(cold_idx.size)
            if cold["weight"].shape[0] != cold_idx.size or tensors["weight"].shape[0] != hot_idx.size:
                raise ValueError("layer %d %s: index maps disagree with stack sizes" % (i, p))
            q = qmap.get(entry["hot"]["weight"][: -len(".weight")], {})
            setattr(switch, p, cls(cold, tensors, int(q.get("group_size", 128)), int(q.get("bits", 3)),
                                   q.get("mode", "affine"), hot_lut, cold_lut))
            count += 1
    return count
