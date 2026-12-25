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

PROJECTIONS = ("fc1", "fc2", "gate_proj", "up_proj", "down_proj")
_HOT = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(%s)\.hot\.(weight|scales|biases|global_scale)$"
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
    import numpy as np

    class PartitionedSwitchLinear(nn.Module):
        """QuantizedSwitchLinear over experts split into a cold stack and a hot stack
        (hot_weight/scales/biases at their own group_size/bits). `_hot_lut[e]` is e's row in the
        hot stack or -1; `_cold_lut[e]` likewise for cold. The router's global expert ids index the LUTs.
        The cold stack is either resident (`cold`, a QuantizedSwitchLinear) or streamed per-pick from the
        checkpoint (`_cold_cache`, an experts.ExpertCache over the cold tensors' local rows).
        """

        def __init__(self, cold, hot, hot_group_size, hot_bits, hot_mode, hot_lut, cold_lut,
                     cold_cache=None, cold_chunk=16):
            super().__init__()
            self.cold = cold  # QuantizedSwitchLinear when the cold stack is resident, else None
            self.hot_weight, self.hot_scales = hot["weight"], hot["scales"]
            self.hot_biases = hot.get("biases")
            self.hot_group_size, self.hot_bits, self.hot_mode = hot_group_size, hot_bits, hot_mode
            self._hot_lut, self._cold_lut = hot_lut, cold_lut  # np int32 [num_experts], -1 = not here
            self._cold_cache = cold_cache  # plain object, so not a parameter: never evaluated at load
            self._cold_chunk = cold_chunk

        @property
        def weight(self):  # _switch_mlp_exceeds peeks at nbytes; the cold stack is the representative one
            return self.cold.weight if self.cold is not None else self.hot_weight

        def _cold_rows(self, rows, o, local):
            if self._cold_cache is None:
                return [mx.gather_qmm(rows[mx.array(o)], self.cold["weight"], self.cold["scales"],
                                      self.cold.get("biases"),
                                      rhs_indices=mx.array(local[o].astype(np.uint32)),
                                      transpose=True, group_size=self.cold.group_size,
                                      bits=self.cold.bits, mode=self.cold.mode, sorted_indices=True)]
            sorted_local = local[o]
            uniq, starts = np.unique(sorted_local, return_index=True)
            ends = list(starts) + [len(sorted_local)]
            eids = [int(e) for e in uniq]
            outs = []
            for c in range(0, len(eids), self._cold_chunk):
                take = eids[c:c + self._cold_chunk]
                parts = self._cold_cache.get_many(take)
                for s, t, p in zip(ends[c:c + len(take)], ends[c + 1:c + 1 + len(take)], parts):
                    outs.append(mx.quantized_matmul(rows[mx.array(o[s:t])], *p, transpose=True,
                                                    group_size=self._cold_group_size,
                                                    bits=self._cold_bits, mode=self._cold_mode))
            return outs

        def __call__(self, x, indices, sorted_indices=False):
            picks = np.array(indices)
            flat = picks.reshape(-1)
            # One row per (token, pick), as the stock path's broadcast produces.
            rows = mx.broadcast_to(x, picks.shape + tuple(x.shape[-2:])).reshape(flat.size, *x.shape[-2:])
            outs, order = [], []
            for lut, stacked in (
                (self._hot_lut, True),
                (self._cold_lut, False),
            ):
                local = lut[flat]
                sel = np.nonzero(local >= 0)[0]
                if not sel.size:
                    continue
                o = sel[np.argsort(local[sel], kind="stable")]  # gather_qmm wants sorted rhs_indices
                if stacked:
                    outs.append(mx.gather_qmm(rows[mx.array(o)], self.hot_weight, self.hot_scales,
                                              self.hot_biases,
                                              rhs_indices=mx.array(local[o].astype(np.uint32)),
                                              transpose=True, group_size=self.hot_group_size,
                                              bits=self.hot_bits, mode=self.hot_mode,
                                              sorted_indices=True))
                else:
                    outs.extend(self._cold_rows(rows, o, local))
                order.append(o)
            loc = np.concatenate(order)
            inverse = np.empty_like(loc)
            inverse[loc] = np.arange(loc.size)
            y = mx.concatenate(outs)[mx.array(inverse)]
            return y.reshape(*picks.shape, *y.shape[-2:])

    return PartitionedSwitchLinear


def _cap(name, default):
    """Read an OMARCHY_PARTITION_* capacity env var. A non-positive value clamps to 1: a
    zero-capacity ExpertCache degenerates to re-reading every cold expert on every pick. A typo
    falls back to the default: a bad env value must not traceback at patch time."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def patch(layers, model_dir, weight_map, quantization=None, stream_cold=None):
    """Wrap every partitioned projection of the held layers (None marks a layer another rank holds).
    `quantization` is the config's quantization map; each `<module>.hot` entry carries the hot stack's
    group_size/bits/mode. Returns the number of projections patched.

    `stream_cold` (default: OMARCHY_PARTITION_STREAM_COLD env) keeps the cold stack in the checkpoint
    and reads each picked expert's rows on demand through an experts.ExpertCache, for fleets that hold
    the hot+dense weights but not the whole model. OMARCHY_PARTITION_COLD_CAP (default 64) is each
    projection's LRU capacity in cold experts; OMARCHY_PARTITION_COLD_CHUNK (default 16) bounds the
    experts read per call chunk."""
    index = partition_index(weight_map)
    if not index:
        return 0
    import numpy as np
    if stream_cold is None:
        stream_cold = bool(os.environ.get("OMARCHY_PARTITION_STREAM_COLD", "").strip())
    cold_cap = _cap("OMARCHY_PARTITION_COLD_CAP", 64)
    cold_chunk = _cap("OMARCHY_PARTITION_COLD_CHUNK", 16)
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
            if int(hot_idx.min(initial=0)) < 0 or int(cold_idx.min(initial=0)) < 0 \
                    or ((hot_lut < 0) & (cold_lut < 0)).any():
                raise ValueError("layer %d %s: index maps do not cover every expert" % (i, p))
            if "global_scale" in entry["hot"]:
                raise ValueError("layer %d %s: hot global_scale is not supported" % (i, p))
            if cold["weight"].shape[0] != cold_idx.size or tensors["weight"].shape[0] != hot_idx.size:
                raise ValueError("layer %d %s: index maps disagree with stack sizes" % (i, p))
            q = qmap.get(entry["hot"]["weight"][: -len(".weight")], {})
            cold_cache = None
            if stream_cold:
                from . import experts
                eindex = experts.expert_index(weight_map)
                names = {part: eindex.get((i, p, part)) for part in ("weight", "scales", "biases")}
                if names.get("weight") is None or names.get("scales") is None:
                    raise KeyError("layer %d %s: cold tensors not in the index" % (i, p))
                if "bias" in cold or getattr(cold, "global_scale", None) is not None:
                    raise ValueError("layer %d %s: expert bias or global scale is not streamed" % (i, p))
                sources = {part: experts.ExpertSource(os.path.join(model_dir, weight_map[name]), name,
                                                      as_uint32=part == "weight")
                           for part, name in names.items() if name is not None}
                cold_cache = experts.ExpertCache(sources, cold_cap)
            setattr(switch, p, cls(None if stream_cold else cold, tensors,
                                   int(q.get("group_size", 128)), int(q.get("bits", 3)),
                                   q.get("mode", "affine"), hot_lut, cold_lut,
                                   cold_cache=cold_cache, cold_chunk=cold_chunk))
            if stream_cold:
                new = getattr(switch, p)
                new._cold_group_size, new._cold_bits, new._cold_mode = cold.group_size, cold.bits, cold.mode
            count += 1
    return count
