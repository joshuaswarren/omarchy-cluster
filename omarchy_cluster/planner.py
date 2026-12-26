"""Placement planner: which nodes form the pipeline, and the layer split.

`place` orders ranks so the decode tail runs on the biggest node, checks that
every stage can hold at least one layer and that together they hold the model
(weights + KV) in free memory, and weighs each boundary by the pinned route's
measured bandwidth and RTT. The split itself is chosen at rank start
(`choose_split`) from each rank's measured ms per layer.

A mixture-of-experts model larger than the nodes' free memory is placed with
streamed experts: each stage keeps the dense part of its layers (attention,
router, shared expert) and as many routed experts as fit in memory, and reads
the rest from its own model volume when the router picks them
(`choose_stream_split`, `resident_experts`).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import struct

from . import ling33, models, probe

BYTES_PER_KV_ELEMENT = 2  # KV stays fp16/bf16 even for 4-bit weights
DEFAULT_CTX_TOKENS = 2048
PREFILL_STEP = 2048  # mlx-lm stream_generate's default prefill_step_size; rank._stream leaves it unset


def find_model_path(model_ref):
    """Local dir, or cached HF main; inspect snapshots only when main has no ref."""
    expanded = os.path.expanduser(model_ref)
    if os.path.isdir(expanded):
        return expanded
    base = os.path.join(models.cache_dir(), "models--" + model_ref.replace("/", "--"))
    return models.pick_snapshot(base) if os.path.isdir(base) else None


def ling_placement_only(model_ref):
    """Identify the known release or a cached export before `serve` can stop an existing run."""
    if model_ref.casefold() == ling33.RELEASE.casefold():
        return True
    path = find_model_path(model_ref)
    if path:
        try:
            with open(os.path.join(path, "config.json")) as f:
                return ling33.recognizes(json.load(f))
        except (OSError, ValueError):
            pass  # normal model resolution diagnoses missing config or an unknown remote ref
    return False


def attention_pattern(tc):
    """One flag per decoder layer: True when the layer grows a per-token KV cache.

    Hybrid checkpoints (qwen3_next, qwen3_5) mix them with linear-attention layers, which keep a
    fixed-size recurrent state instead. `layer_types` names every layer; without it mlx-lm makes every
    `full_attention_interval`-th layer a full-attention layer. Anything unclear flags every layer, which
    over-reserves rather than under-reserves."""
    total = int(tc.get("num_hidden_layers", 0))
    types = tc.get("layer_types")
    if isinstance(types, list) and len(types) == total and all(isinstance(t, str) for t in types):
        pattern = [t != "linear_attention" for t in types]
    else:
        interval = int(tc.get("full_attention_interval") or 0)
        pattern = [(i + 1) % interval == 0 for i in range(total)] if interval > 1 else [True] * total
    return pattern if any(pattern) else [True] * total


def attention_layers(tc):
    """Decoder layers that grow a per-token KV cache."""
    return sum(attention_pattern(tc))


def window_pattern(tc):
    """(flags, window): flags[i] is True when layer i is a sliding-window layer, whose cache mlx-lm caps at `window`
    tokens (RotatingKVCache). Needs `layer_types` and `sliding_window`, or Ergo's `global_attention_every_n_layers` and
    `local_attention_window` (every n-th layer global, the rest windowed); otherwise no layer is a window layer."""
    total = int(tc.get("num_hidden_layers", 0))
    types = tc.get("layer_types")
    window = int(tc.get("sliding_window") or 0)
    if window and isinstance(types, list) and len(types) == total:
        return [t == "sliding_attention" for t in types], window
    every, local = int(tc.get("global_attention_every_n_layers") or 0), int(tc.get("local_attention_window") or 0)
    if every > 1 and local:
        return [(i + 1) % every != 0 for i in range(total)], local
    return [False] * total, 0


# Routed-expert matrices: ReLU^2 experts (Ergo) have up and down only; SwiGLU experts add a gate.
_EXPERT_MATRICES = {"ergo": 2}
# Models whose embedding is float32 (Ergo: in its checkpoint and, by its cast_predicate, in memory).
_FP32_EMBED = {"ergo"}
# Classes that drop the tables a pipeline rank never reads (ErgoModel.pipeline with MLX_OMARCHY_PIPELINE_PRUNE=1).
_PRUNES_TABLES = {"ergo"}
# MLA model types whose loader caches the compressed kv_cmpr+k_pe latent per token instead of
# per-head K/V planes. deepseek_v2 has the same config fields but expands to per-head K/V in
# mlx-lm, so field presence alone must not flip pricing (w14: 10,240 vs 1,152 B/token/layer).
_LATENT_KV_MODEL_TYPES = {"hy_v4_flash", "deepseek_v3"}
# Experts in flight per projection, as top_k multiples: the bytes read for a call, the arrays made from them, and
# (measured on a SwitchGLU prefill, when experts.py still stacked them) the per-chunk outputs and their reassembly.
IN_FLIGHT = 3
# Microscaling formats: (bits, group) with one 8-bit scale per group.
_MX_FORMATS = {"mxfp4": (4, 32), "mxfp8": (8, 32), "nvfp4": (4, 16)}
DEFAULT_READ_BPS = 2e9  # a node's model-volume read rate when its facts do not report one


def _nonneg(value):
    """Remote telemetry as a non-negative number; missing or bogus reads 0.0,
    the value these callers already use for a node that never reported."""
    return (value if isinstance(value, (int, float)) and math.isfinite(value)
            and value >= 0 else 0.0)


def _pos_rate(value):
    """A reported read rate as a usable positive number; a missing or bogus
    report is the unmeasured default, never a negative or infinite speed."""
    return (value if isinstance(value, (int, float)) and math.isfinite(value)
            and value > 0 else DEFAULT_READ_BPS)


def _read_bps(facts):
    """A node's reported model-volume read rate. It is remote telemetry, so a
    report that is missing or not a usable positive number (negative,
    non-numeric, non-finite) counts as unmeasured, not as a speed."""
    return _pos_rate(facts.get("model_volume_read_bps"))


def _pos_num(q, key, default):
    """``q[key]`` as a positive number, else raise naming the field.

    A config-supplied ``group_size`` of 0 reached the divisors below as a
    ZeroDivisionError through the whole plan; a non-positive ``bits`` priced
    routed experts at zero bytes and let placement pick plans that cannot
    hold the weights."""
    v = q.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(v) or v <= 0:
        raise ValueError(
            "quantization %s must be a positive finite number, got %r"
            % (key, v))
    return v


def bits_per_weight(cfg):
    """Stored bits per routed-expert weight, scales included, from the checkpoint's quantization config."""
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    mode = q.get("mode") or q.get("quant_method")
    if mode in _MX_FORMATS:
        bits, group = _MX_FORMATS[mode]
        return _pos_num(q, "bits", bits) + 8 / _pos_num(q, "group_size", group)
    if "bits" in q:
        return _pos_num(q, "bits", None) + 32 / _pos_num(q, "group_size", 64)  # mlx affine: a 16-bit scale and bias per group
    return 16


def expert_shape(cfg):
    """(experts, top_k, bytes of one routed expert, MoE layers), or None for a dense model."""
    tc = cfg.get("text_config", cfg)
    experts = int(tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts") or 0)
    top_k = int(tc.get("num_experts_per_tok") or 0)
    if experts < 2 or top_k < 1:
        return None
    inter = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size") or 0)
    hidden = int(tc.get("hidden_size") or 0)
    # A model with routed experts has a real FFN: a size of 0 or less is a broken config, not
    # a free expert - refuse it by name instead of letting every expert read as resident
    if inter <= 0:
        raise ValueError(
            "moe_intermediate_size/intermediate_size must be a positive integer, got %r"
            % (tc.get("moe_intermediate_size") or tc.get("intermediate_size")))
    if hidden <= 0:
        raise ValueError("hidden_size must be a positive integer, got %r" % tc.get("hidden_size"))
    params = _EXPERT_MATRICES.get(tc.get("model_type", cfg.get("model_type")), 3) * hidden * inter
    dense = int(tc.get("num_dense_blocks") or tc.get("first_k_dense_replace") or 0)
    mlp_types = tc.get("mlp_layer_types")
    if not dense and isinstance(mlp_types, list):
        dense = sum(1 for t in mlp_types if t == "dense")  # hy_v4_flash tags every layer's FFN
    return experts, top_k, int(params * bits_per_weight(cfg) / 8), int(tc.get("num_hidden_layers", 0)) - dense


def _info(ref, path, cfg, weights):
    tc = cfg.get("text_config", cfg)  # qwen3_5-style multimodal wrappers nest the LM
    info = {
        "ref": ref,
        "path": path,
        "layers": int(tc.get("num_hidden_layers", 0)),
        "hidden": int(tc.get("hidden_size", 0)),
        "kv_heads": int(tc.get("num_key_value_heads", tc.get("num_attention_heads", 0))),
        "head_dim": int(tc.get("head_dim", 0) or
                        (tc.get("hidden_size", 0) // max(tc.get("num_attention_heads", 1), 1))),
        "kv_layers": attention_layers(tc),
        "kv_pattern": attention_pattern(tc),
        "kv_window_layers": window_pattern(tc)[0],
        "kv_window": window_pattern(tc)[1],
        "weights_bytes": weights,
    }
    hybrid = ling33.metadata(cfg, weights)
    if hybrid is not None:
        # Ling's binary schedule is not a Qwen-style attention interval. The CUDA FP8 release
        # is not an MLX stream-experts checkpoint: never route it into the generic streamer.
        info.update(ling33=hybrid, kv_pattern=hybrid["csa_pattern"],
                    kv_layers=sum(hybrid["csa_pattern"]), stream=False)
        return info
    mla_rank, rope_dim = int(tc.get("kv_lora_rank") or 0), int(tc.get("qk_rope_head_dim") or 0)
    model_type = tc.get("model_type", cfg.get("model_type"))
    if mla_rank and rope_dim and model_type in _LATENT_KV_MODEL_TYPES:
        # MLA latent caching: one kv_cmpr + k_pe latent vector per cached token on every
        # attention layer, not per-head K/V planes. Only model types whose loader actually
        # caches the latent qualify — deepseek_v2 in mlx-lm expands to per-head K/V, so a
        # bare kv_lora_rank match would undercharge it ~9x. The sparse-attention indexer
        # keeps ONE shared key vector per token on the deepseek_sparse_attention layers
        # (compressed_indexer_head_dim wide, shared by the indexer heads).
        info["latent_kv"] = mla_rank + rope_dim
        idx_dim = int(tc.get("compressed_indexer_head_dim") or 0)
        types = tc.get("layer_types")
        if idx_dim and isinstance(types, list) and len(types) == info["layers"]:
            info["indexer_kv"] = idx_dim
            info["kv_indexer_pattern"] = [t == "deepseek_sparse_attention" for t in types]
    shape = expert_shape(cfg)
    if shape:
        experts, top_k, expert_bytes, moe_layers = shape
        table = int(tc.get("vocab_size", 0)) * info["hidden"]  # embedding and head entries
        q = cfg.get("quantization") or {}
        # mlx affine quantizes the tables with the rest; MX checkpoints keep them bfloat16 (Ergo's embedding float32)
        head = table * bits_per_weight(cfg) / 8 if "bits" in q else table * 2
        embed = head if "bits" in q else table * (4 if model_type in _FP32_EMBED else 2)
        info.update(experts=experts, top_k=top_k, expert_bytes=expert_bytes, moe_layers=moe_layers,
                    embed_bytes=int(embed), head_bytes=int(head), prunes_tables=model_type in _PRUNES_TABLES,
                    stream=bits_per_weight(cfg) < 16,  # experts.py streams quantized experts only
                    dense_bytes_per_layer=max(weights - moe_layers * experts * expert_bytes - embed - head, 0)
                    / max(info["layers"], 1))
    return info


def model_info(model_ref):
    path = find_model_path(model_ref)
    if not path:
        return None
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    weights = sum(
        os.path.getsize(os.path.join(path, f))
        for f in os.listdir(path)
        if f.endswith(".safetensors"))
    index = None
    try:
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            index = json.load(f)
    except (OSError, ValueError):
        pass
    if ling33.recognizes(cfg):
        # A local cache with only some shards must not make the full model appear smaller.
        indexed_total = (index or {}).get("metadata", {}).get("total_size")
        if isinstance(indexed_total, int):
            weights = max(weights, indexed_total)
        if not weights:
            return None
    return _with_map(_info(model_ref, path, cfg, weights), index)


def model_info_from_index(path, ref):
    """The model's numbers from a directory that may hold only its json files (a rank that has not downloaded its
    shards yet, or holds only its own): weights_bytes is the index's total_size, else the weight files present."""
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    total = None
    try:
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            index = json.load(f)
        total = index.get("metadata", {}).get("total_size")
    except (OSError, ValueError, AttributeError):
        index = None
    if not isinstance(total, int) or total <= 0:
        total = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors"))
    return _with_map(_info(ref, path, cfg, total), index)


def _measured_expert_bytes(path, weight_map, experts_per_layer):
    """Mean on-disk bytes of one routed expert (all projections, all parts) read from the checkpoint's
    safetensors headers. Mixed-quant checkpoints (Ergo-Hybrid: 3-bit, 4-bit and bespoke packings across
    layers) make the bits_per_weight formula wrong per layer and ~30 % off on average; an overestimate
    undersizes every resident cache. (mean_bytes, n_moe_layers) or None when a header cannot be read —
    the caller keeps the formula value."""
    from . import experts as ex
    index = ex.expert_index(weight_map)
    if not index:
        return None
    pending = set(index.values())
    total = 0
    for f in set(weight_map[n] for n in pending):
        try:
            with open(os.path.join(path, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
        except (OSError, ValueError, struct.error, KeyError, IndexError, TypeError):
            return None  # truncated or malformed header: fall back to the quant estimate
        try:
            for name in list(pending):
                v = hdr.get(name)
                if v is not None:
                    total += v["data_offsets"][1] - v["data_offsets"][0]
                    pending.discard(name)
        except (KeyError, IndexError, TypeError, AttributeError):
            return None  # header parsed but is a non-object JSON or a tensor entry is malformed
    if pending:
        return None
    n_layers = len({l for (l, _p, _part) in index})
    if not n_layers or not experts_per_layer:
        return None
    return total / (n_layers * experts_per_layer), n_layers


def _with_map(info, index):
    """info with the index's weight_map, which names each stage's checkpoint files, when the index has one."""
    wm = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(wm, dict):
        return info
    from . import experts, partition
    # stream only experts the streamer can find in the checkpoint; a hot/cold partitioned checkpoint's
    # cold stack is not the full expert set, so it must load whole instead of streaming the wrong rows
    out = dict(info, weight_map=wm,
               stream=bool(info.get("stream") and not partition.is_partitioned(wm)
                           and experts.expert_index(wm)))
    if out["stream"] and info.get("path") and info.get("experts") and info.get("expert_bytes"):
        measured = _measured_expert_bytes(info["path"], wm, info["experts"])
        # a zero mean (expert tensors indexed but carrying no bytes) is no
        # per-expert size: keep the quant estimate or resident_experts divides by it
        if measured and measured[0] > 0:
            mean_bytes, n_layers = measured
            if n_layers == info["moe_layers"]:
                out["expert_bytes"] = mean_bytes
                out["dense_bytes_per_layer"] = max(
                    info["weights_bytes"] - info["moe_layers"] * info["experts"] * mean_bytes
                    - info.get("embed_bytes", 0) - info.get("head_bytes", 0), 0)                     / max(info["layers"], 1)
    return out


HUB = "https://huggingface.co"


def _hub_fetch(url):
    import urllib.request
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read()


def model_info_or_hub(model_ref, fetch=_hub_fetch):
    """`model_info`, or for a model this host does not hold, its config and weight sizes from the hub: placing needs
    only the numbers, so a host that runs no rank stores nothing. None when the hub cannot say (offline, not a model)."""
    info = model_info(model_ref)
    if info:
        return info
    try:
        cfg = json.loads(fetch("%s/%s/resolve/main/config.json" % (HUB, model_ref)))
        listing = json.loads(fetch("%s/api/models/%s?blobs=true" % (HUB, model_ref)))
        if not isinstance(cfg, dict) or not isinstance(listing, dict) or not isinstance(listing.get("siblings"), list):
            return None
        # root files only, as the local scan: a nested checkpoint is not part of the model that loads
        weights = sum(int(f["size"]) for f in listing["siblings"]
                      if f["rfilename"].endswith(".safetensors") and "/" not in f["rfilename"])
        info = _info(model_ref, None, cfg, weights)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not weights or min(info["layers"], info["hidden"], info["kv_heads"], info["head_dim"]) <= 0:
        return None
    if info.get("ling33"):
        return info  # placement-only: the shard-name index isn't used to allocate or download files
    try:  # only names the shards: a model with one file has no index, and placing does not need it
        return _with_map(info, json.loads(fetch("%s/%s/resolve/main/model.safetensors.index.json" % (HUB, model_ref))))
    except (OSError, ValueError, KeyError, TypeError):
        return info


def _kv_per_layer_bytes(info):
    """Per-cached-token bytes on each layer, or None for per-head K/V models. An MLA model
    (`latent_kv`) charges its latent vector on every cache layer plus the indexer keys
    (`indexer_kv`) on the layers `kv_indexer_pattern` flags."""
    latent = info.get("latent_kv")
    if not latent:
        return None
    layers = max(info["layers"], 1)
    idx = info.get("kv_indexer_pattern") or [False] * layers
    indexer = info.get("indexer_kv") or 0
    return [(latent + (indexer if i < len(idx) and idx[i] else 0)) * BYTES_PER_KV_ELEMENT
            for i in range(layers)]


def kv_bytes_per_token(info):
    """Per-token KV bytes of the whole model: only the attention layers grow a cache."""
    if info.get("ling33"):
        return info["kv_layers"] * ling33.reference_bytes_per_token(info["ling33"])
    per_layer = _kv_per_layer_bytes(info)
    if per_layer is not None:
        pattern = info.get("kv_pattern") or [True] * len(per_layer)
        return sum(per_layer[i] for i in range(len(per_layer)) if i < len(pattern) and pattern[i])
    return 2 * (info.get("kv_layers") or info["layers"]) * info["kv_heads"] * info["head_dim"] * BYTES_PER_KV_ELEMENT


def worst_attention_layers(pattern, n):
    """Most attention layers that any n contiguous layers of the model can hold."""
    best = cur = sum(pattern[:n])
    for i in range(n, len(pattern)):
        cur += pattern[i] - pattern[i - n]
        best = max(best, cur)
    return best


def _kv_bytes(info, n, ctx_tokens):
    """KV bytes of n contiguous layers for ctx_tokens.

    A pipeline stage owns contiguous layers, and in a hybrid model their attention layers are not spread evenly,
    so the KV of n layers is charged for the n contiguous layers that hold the most cached tokens. A sliding-window
    layer holds at most its window (mlx-lm's RotatingKVCache), a full-attention layer the whole context."""
    if info.get("ling33"):
        # Legacy capacity callers get the worst contiguous Ling slice, including fixed KDA residency.
        charges = (ling33.stage_memory(info, i, i + n, ctx_tokens) for i in range(info["layers"] - n + 1))
        return max(r["total_bytes"] - r["weights_bytes"] for r in charges)
    layers = max(info["layers"], 1)
    pattern = info.get("kv_pattern")
    if not (pattern and len(pattern) == info["layers"]):
        return n * kv_bytes_per_token(info) * ctx_tokens / layers
    flags = info.get("kv_window_layers") or [False] * layers
    window = info.get("kv_window") or 0
    peak = window + PREFILL_STEP - 1  # RotatingKVCache._update_concat keeps up to max_size + S - 1 entries during a prefill chunk
    tokens = [(min(ctx_tokens, peak) if flags[i] else ctx_tokens) if pattern[i] else 0 for i in range(layers)]
    per_layer = _kv_per_layer_bytes(info)
    if per_layer is not None:
        return worst_attention_layers([per_layer[i] * tokens[i] for i in range(layers)], n)
    return 2 * info["kv_heads"] * info["head_dim"] * BYTES_PER_KV_ELEMENT * worst_attention_layers(tokens, n)


_CONTEXT_ERROR = "context length must be a positive integer"


def _valid_context(ctx_tokens):
    return type(ctx_tokens) is int and ctx_tokens > 0


def max_layers(free_bytes, info, ctx_tokens=DEFAULT_CTX_TOKENS, weights_per_layer=None, reserve=0):
    """Decoder layers (weights_per_layer, by default weights_bytes / layers, plus KV for ctx_tokens) that fit in 90 %
    of free_bytes less `reserve`."""
    if not _valid_context(ctx_tokens):
        raise ValueError(_CONTEXT_ERROR)
    layers = max(info["layers"], 1)
    per_weights = info["weights_bytes"] / layers if weights_per_layer is None else weights_per_layer
    budget = free_bytes * 0.9 - reserve
    pattern = info.get("kv_pattern")
    if pattern and len(pattern) == info["layers"]:
        for n in range(layers, 0, -1):
            if n * per_weights + _kv_bytes(info, n, ctx_tokens) <= budget:
                return n
        return 0
    return max(int(budget // (per_weights + kv_bytes_per_token(info) * ctx_tokens / layers)), 0)


def table_bytes(info, rank, size, prune=True):
    """Bytes of the embedding and head that pipeline rank `rank` of `size` holds: rank 0 alone the head and the last
    rank alone the embedding when the class prunes them, else both on every rank."""
    if not (prune and info.get("prunes_tables")):
        return info.get("embed_bytes", 0) + info.get("head_bytes", 0)
    return (info.get("head_bytes", 0) if rank == 0 else 0) + (info.get("embed_bytes", 0) if rank == size - 1 else 0)


def in_flight_bytes(info):
    """Memory a streaming rank needs beyond its resident experts: experts.py reads at most top_k experts of a call at
    a time and stacks them."""
    return IN_FLIGHT * info["top_k"] * info["expert_bytes"]


def stream_layers(free_bytes, info, ctx_tokens=DEFAULT_CTX_TOKENS):
    """Layers a node can serve when it streams routed experts: their dense part and KV in memory, plus the experts in
    flight."""
    return max_layers(free_bytes, info, ctx_tokens, info["dense_bytes_per_layer"], in_flight_bytes(info))


def stage_cap(free_bytes, info, ctx_tokens=DEFAULT_CTX_TOKENS):
    """Layers a rank can serve: all resident, or for a MoE model with its routed experts streamed (rank.py streams
    them when its layers do not fit)."""
    cap = max_layers(free_bytes, info, ctx_tokens)
    return max(cap, stream_layers(free_bytes, info, ctx_tokens)) if info.get("stream") else cap


def resident_experts(free_bytes, n, info, ctx_tokens=DEFAULT_CTX_TOKENS):
    """Routed experts (summed over its MoE layers) a node holding n layers keeps in memory: what is left of 90 % of
    free_bytes after the dense part, the KV and the experts in flight.
    shortcut: n layers count as min(n, moe_layers) MoE layers, one too many on the stage that holds a dense layer;
    count the dense layers by index if a model with several of them is placed."""
    eb = info["expert_bytes"]
    left = free_bytes * 0.9 - n * info["dense_bytes_per_layer"] - _kv_bytes(info, n, ctx_tokens) - in_flight_bytes(info)
    total = min(n, info["moe_layers"]) * info["experts"]
    # a zero-byte expert (a degenerate moe_intermediate_size or bits) costs nothing to keep: all fit
    return max(0, min(total, int(left // eb) if eb > 0 else total))


def stream_bytes_per_token(free_bytes, n, info, ctx_tokens=DEFAULT_CTX_TOKENS):
    """Expert bytes a node holding n layers reads from disk per decoded token when routing is uniform: each MoE layer
    picks top_k experts and misses in the share it does not hold. Skewed routing and the page cache read less."""
    total = min(n, info["moe_layers"]) * info["experts"]
    missing = total - resident_experts(free_bytes, n, info, ctx_tokens)
    return info["top_k"] * missing / info["experts"] * info["expert_bytes"]


def choose_stream_split(layer_ms, free, caps, read_bps, info, ctx_tokens=DEFAULT_CTX_TOKENS, hit_rates=None):
    """Per-rank layer counts (rank order) for a model whose experts stream, minimising the decode step: the sum over
    ranks of layers x ms per layer plus the rank's expert reads at its read rate. Each layer goes to the rank whose
    step grows least. That is optimal when every layer adds the same KV; with mixed window and full-attention layers
    the worst-window KV charge is not convex and the greedy split can be a little off the best. None when the caps
    cannot hold the layers.

    Real telemetry replaces the uniform-routing assumption when the nodes carry it: layer_ms[r] is the rank's measured
    ms per streamed layer (bench receipts) and hit_rates[r] an ORTHOGONAL I/O-cache hit rate (0..1): the share of the
    rank's miss reads served by its page cache / device read cache, on TOP of the resident-expert math
    stream_bytes_per_token already models. It is not the residency hit rate - that would double-count residency.
    Missing or None entries keep the uniform 0 ms / full-miss defaults."""
    size, n_layers = len(layer_ms), info["layers"]
    if n_layers < size or min(caps) < 1 or sum(caps) < n_layers:
        return None
    # All three measurements are remote telemetry: a bogus report is
    # unmeasured, never a negative cost, an infinite speed or a NaN verdict.
    layer_ms = [_nonneg(v) for v in layer_ms]
    read_bps = [_pos_rate(b) for b in read_bps]

    def step_ms(r, n):
        hit = hit_rates[r] if hit_rates and r < len(hit_rates) else None
        hit = min(_nonneg(hit), 1.0)
        return (n * layer_ms[r]
                + 1000 * stream_bytes_per_token(free[r], n, info, ctx_tokens) * (1.0 - hit) / read_bps[r])

    split = [1] * size
    for _ in range(n_layers - size):
        r = min((r for r in range(size) if split[r] < caps[r]),
                key=lambda r: (step_ms(r, split[r] + 1) - step_ms(r, split[r]), r))
        split[r] += 1
    return split


def disk_layers(facts, info):
    """Layers this node can hold on its model volume (about weights_bytes / layers each). What the node already caches
    of this model needs no second copy, so it adds to the free space. Every layer when the node does not report the
    volume, so an older agent is not limited."""
    free = facts.get("model_volume_free_bytes")
    if free is None:
        return info["layers"]
    have = min((facts.get("cached_models") or {}).get(models.cache_key(info["ref"]), 0), info["weights_bytes"])
    return int((free + have) // (info["weights_bytes"] / max(info["layers"], 1)))


def credit_local_copy(nodes, local, info):
    """`nodes` with the model directory this machine holds credited to this machine's own node. An arbitrary
    directory is a path on the machine that plans; no other node's inventory can say it holds that path, so only
    `local` is credited (repo ids and cache snapshot paths are in every node's own inventory already)."""
    ref = info["ref"]
    if local not in nodes or not info.get("path") or not os.path.isdir(ref):
        return nodes
    held = {**nodes[local], "cached_models": {**(nodes[local].get("cached_models") or {}),
                                         models.cache_key(ref): info["weights_bytes"]}}
    return {**nodes, local: held}


def choose_split(layer_ms, caps, n_layers):
    """Per-rank layer counts (rank order) that minimise the decode step, the
    sum over ranks of layers x measured ms per layer: every rank keeps one
    layer and the rest go to the cheapest ranks first, up to each rank's
    layer cap. None when the caps cannot hold n_layers.

    Clamped so no rank holds fewer than a quarter of the layers unless its
    memory cap forbids more: config-only timing on quantized-random weights
    distorts the relative speeds and produced [1, 47] (issue #108)."""
    size = len(layer_ms)
    if n_layers < size or min(caps) < 1 or sum(caps) < n_layers:
        return None
    floor = max(1, -(-n_layers // 4))  # ceil(n_layers / 4)
    if floor * size > n_layers:
        floor = 1  # tiny model or many ranks: imbalance is inherent, not timing
    split, left = [min(floor, c) for c in caps], n_layers - sum(min(floor, c) for c in caps)
    for r in sorted(range(size), key=lambda r: (layer_ms[r], r)):
        extra = min(left, caps[r] - split[r])
        split[r] += extra
        left -= extra
    return split


def _link_pair(links, a, b):
    return next((p for p in links.get("pairs", []) if {p.get("a"), p.get("b")} == {a, b}), None)


def pinned_route(links, a, b):
    """The usable route between two nodes that carried traffic in both directions, else None.
    If an old pin lacks one direction or describes a route no longer eligible as a link
    of its own, drop it and rank the pair's stored routes again."""
    pair = _link_pair(links, a, b)
    return probe.current_pin(pair, allow_pin_only=True) if pair is not None else None


def pair_weight(links, a, b):
    """Sort weight for putting b directly after a: the pinned route's measured Gb/s first, the
    lower hop latency second. A pair with no pinned route weighs (0, 0) so it ranks below any
    measured route but still chains - the boundary check rejects the plan either way."""
    route = pinned_route(links, a, b)
    if not route:
        return (0.0, 0.0)
    hop = route.get("latency_us")
    hop_ms = (hop or 0.0) / 1000.0 if hop else (route.get("rtt_tcp_ms") or 0.0)
    return (probe.measured_gbps(route), -hop_ms)


def order_by_links(names, links, anchor=None, keep_last=None, anchor_at_end=False):
    """Reorder `names` so consecutive stages ride their best measured links: greedily extend the
    chain from `anchor` (held fixed at the start) through the neighbour with the highest measured
    Gb/s, ties by the lower hop latency then the list order; `anchor_at_end` holds the anchor as
    the final stage instead (the pipeline decode tail) and chains its predecessors; `keep_last`
    (the embedding rank of a streamed plan) stays the last element. The decode tail never moves:
    the serve command's rank order and the engine's slot both depend on it."""
    rest = [n for n in names if n not in (anchor, keep_last)]
    chain = [anchor] if anchor else []
    while rest:
        if not chain:
            chain.append(rest.pop(0))
            continue
        if anchor_at_end:
            best = max(rest, key=lambda n: pair_weight(links, n, chain[0]))
            chain.insert(0, best)
        else:
            best = max(rest, key=lambda n: pair_weight(links, chain[-1], n))
            chain.append(best)
        rest.remove(best)
    if keep_last:
        chain.append(keep_last)
    return chain

MAX_RING_ORDER_NAMES = 9


def ring_bottleneck(links, order):
    """The weakest link of the closed cycle `order` (last stage sends back to the first): the
    lowest measured Gb/s over every hop including the closing one, 0.0 for an unmeasured pair."""
    return min(pair_weight(links, order[i], order[(i + 1) % len(order)])[0] for i in range(len(order)))


def ring_hops(links, order):
    """Measured Gb/s of every hop of the closed cycle `order`, closing hop included, in order."""
    return [pair_weight(links, order[i], order[(i + 1) % len(order)])[0] for i in range(len(order))]


def _closing_route(links, order):
    """The pinned route from a ring's last stage back to its first, or None when the pair has
    none. `_boundaries` checks only the neighbouring pairs of the open chain, so a plan whose
    last stage cannot reach rank 0 passes it: this is the check the ring adds."""
    if len(order) < 2:
        return None
    return pinned_route(links, order[-1], order[0])


def order_ring_by_links(names, links, anchor=None, keep_last=None, anchor_at_end=False):
    """Reorder `names` for the ring a pipeline forms: the last stage sends its tokens back to
    the first, so the ring runs at its slowest hop and the closing hop costs as much as any
    other. Search the orders of the free stages and keep the one whose closed cycle has the
    highest weakest hop (ties: highest hop total, then list order), which `order_by_links`
    cannot do - it chains each stage to its best neighbour and never weighs the hop home.
    The hop total is an exact sum (`math.fsum`): two orders that ride the same hops have the
    same total. A plain `sum` adds them in ring order and rounds as it goes, so 22.5 + 2.3 +
    22.5 + 2.3 came out one bit under 2.3 + 22.5 + 2.3 + 22.5 and that bit picked the ring;
    since Python 3.12 `sum` rounds differently, so the same table gave one ring order on
    Python 3.11 and another on 3.13.
    The pinned ends never move, as in `order_by_links`: `anchor` first (the streamed plan's
    decode tail, rank 0) or last under `anchor_at_end` (the pipeline's decode tail), and
    `keep_last` (the embedding rank) last. Conflicting endpoint pins are refused. An order that
    needs an unmeasured hop ranks below every measured one, so a graph that cannot close the
    ring still yields its best order and the caller rejects it when
    `pinned_route(links, order[-1], order[0])` is None."""
    if anchor and keep_last:
        if anchor_at_end and anchor != keep_last:
            raise ValueError("anchor_at_end and keep_last pin different nodes last")
        if not anchor_at_end and anchor == keep_last:
            raise ValueError("anchor and keep_last pin the same node first and last")
    fixed_first = None if anchor_at_end else anchor
    fixed_last = keep_last or (anchor if anchor_at_end else None)
    ends = {n for n in (fixed_first, fixed_last) if n}
    middle = [n for n in names if n not in ends]
    if len(middle) > MAX_RING_ORDER_NAMES - len(ends):
        return list(names)
    nodes = ([fixed_first] if fixed_first else []) + middle + ([fixed_last] if fixed_last else [])
    size = len(nodes)
    if size <= 3:  # every order uses the same multiset of bidirectional hops
        return nodes

    # Resolve each bidirectional rate once. Integer indices keep link lookups out of the search.
    rates = [[0.0] * size for _ in nodes]
    ceiling = 0.0
    for i, j in itertools.combinations(range(size), 2):
        weight = pair_weight(links, nodes[i], nodes[j])[0]
        rates[i][j] = rates[j][i] = weight
        ceiling = max(ceiling, weight)

    # With only the tail pinned, start there so its outgoing (closing) hop can prune early.
    # With neither end pinned, every cycle has a rotation starting with the first supplied
    # node, and that rotation precedes all copies starting with another node in list order.
    tail_only = bool(fixed_last and not fixed_first)
    first = size - 1 if tail_only else 0
    end = size - 1 if fixed_first and fixed_last else first
    closing = rates[end][first] if end != first else None
    free = tuple(i for i in range(size) if i not in (first, end))
    path, hops = [first], []
    best, best_key = [], (-math.inf, -math.inf)

    def visit(previous, remaining, floor):
        nonlocal best, best_key
        if not remaining:
            final_hop = rates[previous][end]
            floor = min(floor, final_hop)
            if floor < best_key[0]:
                return False
            edges = (*hops, final_hop) if closing is None else (*hops, final_hop, closing)
            key = (floor, math.fsum(edges))
            if key > best_key:
                best_key = key
                best = path.copy()
            # Every hop is at the matrix maximum; neither score can get any higher.
            return floor == ceiling

        for offset, following in enumerate(remaining):
            hop = rates[previous][following]
            next_floor = min(floor, hop)
            # A later hop can only lower a prefix's bottleneck. Equality still has to
            # be explored: the candidate may win on total bandwidth.
            if next_floor < best_key[0]:
                continue
            path.append(following)
            hops.append(hop)
            done = visit(following, remaining[:offset] + remaining[offset + 1:], next_floor)
            hops.pop()
            path.pop()
            if done:
                return True
        return False

    visit(first, free, ceiling if closing is None else closing)
    if tail_only:
        best = best[1:] + best[:1]
    elif end != first:
        best.append(end)
    return [nodes[i] for i in best]


# How many node sets get their ring ordered for one stage count, budgeted by the unpruned order count
# (840 sets of four stages, 7 of seven) and never fewer than one. From eight stages up that is the one set
# the planner always tried: nine stages have up to 8! orders with a pinned tail, and beyond
# MAX_RING_ORDER_NAMES order_ring_by_links takes the order as given.
RING_ORDERS_PER_SIZE = 5040
STAGE_SETS_PER_SIZE = 20000  # node sets looked at for one stage count: every set of a cluster of up to 16 nodes


def stage_sets(ranks, caps, no_decode, n_stages):
    """Candidate node sets for a pipeline of n_stages, the preferred first. Each is n_stages nodes that can
    hold at least one layer, smallest first, with the set's largest decode-eligible node last (the decode
    tail). `ranks` is sorted by total memory, smallest first.

    The first candidate is the largest eligible node as the tail and the largest of the others before it. It
    used to be the only one: when its ring could not close (a pair with no measured route, a link that
    flapped) or one of its nodes was busy with something else, the planner moved on to more stages over the
    same nodes and never looked at a set without them, so three nodes any two of which could hold the model
    got no plan at all. The rest follow in the order that gives up the fewest large nodes: every set that
    keeps the largest node before any that drops it, and so on down."""
    usable = [n for n in reversed(ranks) if caps[n] >= 1]
    for combo in itertools.combinations(usable, n_stages):
        tail = next((n for n in combo if n not in no_decode), None)
        if tail is not None:
            yield [n for n in reversed(combo) if n != tail] + [tail]


def plan_placement(nodes, links, info, ctx_tokens=DEFAULT_CTX_TOKENS, no_decode=(), max_stages=None, _disk=True, *,
                   tp=1, sequences=1, prefix_snapshots=0, index_cache="reference"):
    """nodes: {name: facts}; links: links dict. Returns the plan dict. A node's layers are capped by its free memory and
    by the free space of its model volume (issue 81)."""
    if not _valid_context(ctx_tokens):
        return {"mode": "none", "reason": _CONTEXT_ERROR}
    if info.get("ling33"):
        return ling33.plan(nodes, links, info, ctx_tokens, no_decode=no_decode, max_stages=max_stages,
                          tp=tp, sequences=sequences, prefix_snapshots=prefix_snapshots,
                          index_cache=index_cache, check_disk=_disk)
    if (tp, sequences, prefix_snapshots, index_cache) != (1, 1, 0, "reference"):
        return {"mode": "none", "reason": "TP and per-sequence cache options require a Ling-3.3 placement profile"}

    def cap(n):
        memory = max_layers(nodes[n]["memory_free_bytes"], info, ctx_tokens)
        return min(memory, disk_layers(nodes[n], info)) if _disk else memory

    kv_tok = kv_bytes_per_token(info)

    # Keep every unified-memory node available for prefill; only the final rank
    # must be eligible for decode.
    ranks = [n for n, f in nodes.items() if f.get("unified_memory", True)]
    if max_stages is not None:
        if type(max_stages) is not int or max_stages < 1:
            return {"mode": "none", "reason": "stage count must be a positive integer"}
        if max_stages > len(ranks):
            return {"mode": "none", "reason": "no feasible plan: requested %d stages but only %d unified-memory nodes "
                    "are available" % (max_stages, len(ranks))}
    no_decode = set(no_decode)
    if not any(n not in no_decode for n in ranks):
        return {"mode": "none", "reason": "no decode-eligible nodes"}
    disk_ok = ranks
    if _disk:  # a node with no room on disk for even one layer cannot be a stage; it must not hide a plan on the others
        disk_ok = [n for n in ranks if disk_layers(nodes[n], info) >= 1]
    decode_possible = any(n not in no_decode for n in disk_ok)  # else only the disk can be why there is no plan
    ranks = disk_ok
    ranks.sort(key=lambda n: nodes[n]["memory_total_bytes"])

    L = info["layers"]
    if max_stages and max_stages > L:
        return {"mode": "none", "reason": f"no feasible plan: {max_stages} stages for {L} layers (one layer per stage minimum)"}
    plan = None
    route_missing = False  # a candidate had the memory but a boundary had no pinned route
    if not decode_possible:
        counts = []
    elif max_stages is not None:
        # Disk filtering can leave too few stages. Do not replace an exact
        # request with a smaller plan; the memory-only pass diagnoses disk.
        counts = [max_stages] if max_stages <= len(ranks) else []
    else:
        counts = range(1, min(len(ranks), L or len(ranks)) + 1)  # each rank needs a layer; try one first
    caps = {n: cap(n) for n in ranks}
    for n_stages in counts:
        if n_stages == 1:
            # whole model: the eligible node with the most free memory that can hold every layer
            candidates = [[n] for n in sorted((n for n in ranks if n not in no_decode),
                                              key=lambda n: -nodes[n]["memory_free_bytes"]) if caps[n] >= L][:1]
        else:
            candidates = stage_sets(ranks, caps, no_decode, n_stages)
        # of the sets that hold the model, the first `budget` get their ring ordered (see RING_ORDERS_PER_SIZE)
        ordered, budget = 0, max(1, RING_ORDERS_PER_SIZE // math.factorial(n_stages - 1))
        for chosen in itertools.islice(candidates, STAGE_SETS_PER_SIZE):
            if sum(caps[n] for n in chosen) < L:
                continue
            if ordered >= budget:
                break
            ordered += 1
            if n_stages > 1:
                # link-aware stage order for the ring: the decode tail stays last and the
                # free stages take the order whose closed cycle (last sends back to first)
                # has the highest weakest hop, by measured Gb/s over the pinned routes
                chosen = order_ring_by_links(chosen, links, anchor=chosen[-1], anchor_at_end=True)
                if _closing_route(links, chosen) is None:
                    route_missing = True
                    continue
            stages = [{"node": n, "max_layers": min(caps[n], L - n_stages + 1)} for n in chosen]
            boundaries = _boundaries(links, chosen, info)
            if boundaries is None:
                route_missing = True
                continue
            plan = {"mode": "pipeline" if n_stages > 1 else "replica",
                    "model": info["ref"], "layers": L, "ctx_tokens": ctx_tokens,
                    "kv_layers": info.get("kv_layers") or L,
                    "kv_bytes_per_token": kv_tok,
                    "decode_tail": stages[-1]["node"],
                    "stages": stages, "boundaries": boundaries}
            break
        if plan is not None:
            break
    if plan is None and _disk and info.get("stream"):
        plan = plan_stream(nodes, links, info, ctx_tokens, no_decode, max_stages)
        if plan["mode"] != "none":
            return plan
    if plan is None and _disk and plan_placement(nodes, links, info, ctx_tokens, no_decode, max_stages, _disk=False)["mode"] != "none":
        return {"mode": "none", "reason": "no feasible plan: not enough free disk for the model files on the candidate nodes"}
    if plan is None:
        plan = {"mode": "none",
                "reason": "no feasible plan: a boundary lacks a measured pinned route" if route_missing
                else "no feasible plan: the candidate stages cannot hold the model in free memory"}
    return plan


def _boundaries(links, names, info):
    """One boundary per neighbouring pair of `names` over its pinned route, or None when a pair has none.
    The per-token hop cost is transfer time at the measured gbps plus the hop's measured latency: a RoCE
    route carries latency_us (microseconds, e.g. 6.96 on the live Studio<->Spark ConnectX path), a TCP
    route falls back to its rtt_tcp_ms. Bulk stays gbps-driven - streaming reads never consume hop latency."""
    out = []
    for a, b in zip(names, names[1:]):
        pair = _link_pair(links, a, b)
        route = probe.current_pin(pair, allow_pin_only=True) if pair is not None else None
        if not route:
            return None
        gbps = probe.measured_gbps(route)
        act_bytes = 2 * info["hidden"] * 2  # 1 token, bf16 hidden states
        rtt = route.get("rtt_tcp_ms") or 0.0
        lat_us = route.get("latency_us")
        hop_ms = lat_us / 1000.0 if lat_us else rtt
        # Older rows can omit the endpoint node names; their pair gives the order.
        route_a, route_b = route.get("a_node"), route.get("b_node")
        stored_a = route_a if (route_a, route_b) in ((a, b), (b, a)) else pair["a"]
        src, dst = ("a", "b") if stored_a == a else ("b", "a")
        out.append({
            "from": a, "to": b,
            "route": "%s:%s -> %s:%s" % (route[src + "_iface"], route[src + "_ip"],
                                         route[dst + "_iface"], route[dst + "_ip"]),
            "gbps": gbps, "rtt_ms": round(rtt, 3),
            "latency_us": lat_us, "path_mtu": route.get("path_mtu"),
            "per_token_ms": round(act_bytes * 8 / 1e9 / gbps * 1000 + hop_ms, 4),
        })
    return out


def layer_shards(weight_map, first, last, n_layers):
    """The checkpoint files that hold layers first..last, from the index's weight_map (`layers.N.` or
    any `layers.N.` prefix), plus the files of the embedding, final norm and head on a stage at either end."""
    files = set()
    for name, f in weight_map.items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)  # mlx-lm sharded_load's match, at any depth
        if m is None:
            if first == 0 or last == n_layers - 1:
                files.add(f)
        elif first <= int(m.group(1)) <= last:
            files.add(f)
    return sorted(files)


def plan_stream(nodes, links, info, ctx_tokens=DEFAULT_CTX_TOKENS, no_decode=(), max_stages=None):
    """A pipeline over the unified-memory nodes for a MoE model that does not fit their memory: each stage keeps
    its layers' dense part and as many routed experts as fit, and reads the rest from disk. Ranks run in descending
    memory, rank 0 (the decode tail, the last layers) first, so the plan is the `serve --nodes --split` order.

    Each stage streams from its own copy of its checkpoint files, so its layers are also capped by its model volume
    (`disk_layers`). A node that cannot hold one streamed layer is left out; with `max_stages` the planner tries
    preferred sets of that exact size until one can serve, within its ring search budget."""
    if not _valid_context(ctx_tokens):
        return {"mode": "none", "reason": _CONTEXT_ERROR}
    if max_stages is not None and (type(max_stages) is not int or max_stages < 1):
        return {"mode": "none", "reason": "stage count must be a positive integer"}

    def usable(n):
        return min(stream_layers(nodes[n]["memory_free_bytes"], info, ctx_tokens), disk_layers(nodes[n], info)) >= 1
    names = sorted((n for n, f in nodes.items() if f.get("unified_memory", True) and usable(n)),
                   key=lambda n: (n in no_decode,
                                  -_read_bps(nodes[n]),
                                  -nodes[n]["memory_total_bytes"], n))
    if max_stages is not None and len(names) < max_stages:
        return {"mode": "none", "reason": "no feasible plan: fewer than %d nodes can hold a streamed layer" % max_stages}
    if not names or names[0] in no_decode:
        return {"mode": "none", "reason": "no decode-eligible nodes"}
    if len(names) < 2 or max_stages == 1:  # single-rank load reads every expert
        return {"mode": "none", "reason": "no feasible plan: streamed experts need at least two nodes"}
    if max_stages is None:
        return _plan_stream_ranks(nodes, links, info, ctx_tokens, no_decode, names, exact=False)

    budget = max(1, RING_ORDERS_PER_SIZE // math.factorial(max_stages - 1))
    preferred_failure = None
    for group in itertools.islice(itertools.combinations(names, max_stages), budget):
        if group[0] in no_decode:
            break
        candidate = _plan_stream_ranks(nodes, links, info, ctx_tokens, no_decode, list(group), exact=True)
        if candidate["mode"] != "none":
            return candidate
        if preferred_failure is None:
            preferred_failure = candidate
    assert preferred_failure is not None  # the first combination includes the eligible head
    return preferred_failure


def _plan_stream_ranks(nodes, links, info, ctx_tokens, no_decode, names, *, exact):
    if info.get("prunes_tables"):  # the last rank alone holds the embedding: the smallest node that holds it and a layer
        embed = info.get("embed_bytes", 0) / 0.9  # charged inside the 90 % budget
        last = next((n for n in reversed(names[1:])
                     if stream_layers(nodes[n]["memory_free_bytes"] - embed, info, ctx_tokens) >= 1), None)
        if last is None:
            return {"mode": "none", "reason": "no feasible plan: no node holds the embedding and a layer"}
        names = [n for n in names if n != last] + [last]
    # link-aware rank order for the ring: the decode tail (rank 0, fastest storage) stays
    # first, the embedding rank stays last, and the middle ranks take the order whose closed
    # cycle (last sends back to rank 0) has the highest weakest hop, by measured Gb/s over the
    # pinned routes. Everything below is indexed by position in `names`, so this runs before
    # the caps and the split.
    keep_last = names[-1] if info.get("prunes_tables") else None
    names = order_ring_by_links(names, links, anchor=names[0], keep_last=keep_last)
    if _closing_route(links, names) is None:
        return {"mode": "none", "reason": "no feasible plan: the ring's last rank has no route back to rank 0"}
    free = [nodes[n]["memory_free_bytes"] - table_bytes(info, r, len(names)) / 0.9 for r, n in enumerate(names)]
    memory = [stream_layers(f, info, ctx_tokens) for f in free]
    disk = [disk_layers(nodes[n], info) for n in names]
    caps = [min(m, d) for m, d in zip(memory, disk)]
    short = [n for n, c in zip(names, caps) if c < 1]  # the head or the embedding left it no room for a layer
    if short and not exact and len(names) - len(short) >= 2:
        return plan_stream({n: f for n, f in nodes.items() if n not in short}, links, info, ctx_tokens, no_decode)
    # `or DEFAULT` only covers a missing or zero rate. A node that reports a
    # negative, non-numeric or non-finite model_volume_read_bps fed it straight
    # into choose_stream_split's divide and the stage receipt's
    # stream_ms_per_token: a negative rate made the broken rank look infinitely
    # fast (the greedy split loaded it), a NaN made it unschedulable.
    read_bps = [_read_bps(nodes[n]) for n in names]
    # real telemetry replaces the uniform-routing assumption: measured ms per
    # streamed layer and the live expert hit rate, when the nodes carry them
    layer_ms = [_nonneg(nodes[n].get("stream_ms_per_layer")) for n in names]
    hit_rates = [nodes[n].get("expert_hit_rate") for n in names]
    # no ms/layer is measured yet: the split minimises the expert reads
    split = choose_stream_split(layer_ms, free, caps, read_bps, info, ctx_tokens,
                                hit_rates=hit_rates)
    if split is None:
        if len(names) <= info["layers"] and min(memory) >= 1 and sum(memory) >= info["layers"]:
            return {"mode": "none", "reason": "no feasible plan: memory holds the dense part of %d layers, but the model "
                    "volumes hold the files of %d of %d (%s)" % (sum(memory), sum(caps), info["layers"], ", ".join(
                        "%s %d" % (n, c) for n, c in zip(names, caps)))}
        return {"mode": "none", "reason": "no feasible plan: the nodes cannot hold even the dense part of the layers"}
    boundaries = _boundaries(links, names, info)
    if boundaries is None:
        return {"mode": "none", "reason": "no feasible plan: a boundary lacks a measured pinned route"}
    L, per_layer = info["layers"], info["weights_bytes"] / max(info["layers"], 1)
    stages = []
    for r, (n, count) in enumerate(zip(names, split)):
        first = sum(split[r + 1:])
        streamed = stream_bytes_per_token(free[r], count, info, ctx_tokens)
        stage = {"node": n, "max_layers": caps[r], "layers": [first, first + count - 1],
                 "resident_experts": resident_experts(free[r], count, info, ctx_tokens),
                 "experts_total": min(count, info["moe_layers"]) * info["experts"],
                 "stream_bytes_per_token": int(streamed),
                 "stream_ms_per_token": round(1000 * streamed / read_bps[r], 2),
                 "shard_bytes": int(count * per_layer),
                 "max_disk_layers": disk[r]}
        if nodes[n].get("stream_ms_per_layer") is not None:
            stage["stream_ms_per_layer"] = layer_ms[r]
        if nodes[n].get("expert_hit_rate") is not None:
            stage["expert_hit_rate"] = hit_rates[r]
        if info.get("weight_map"):
            stage["shards"] = layer_shards(info["weight_map"], first, first + count - 1, L)
        stages.append(stage)
    return {"mode": "stream", "model": info["ref"], "layers": L, "ctx_tokens": ctx_tokens,
            "kv_layers": info.get("kv_layers") or L, "kv_bytes_per_token": kv_bytes_per_token(info),
            "experts": info["experts"], "top_k": info["top_k"], "expert_bytes": info["expert_bytes"],
            "decode_tail": names[0], "split": split, "stages": stages, "boundaries": boundaries}


def plan_table(plan):
    if plan["mode"] == "none":
        return "NO PLAN: %s" % plan.get("reason")
    if plan["mode"] == "ling-placement":
        return ling33.table(plan)
    kv_layers = plan.get("kv_layers", plan["layers"])
    held = "" if kv_layers == plan["layers"] else ", %d with KV" % kv_layers
    lines = ["whole on %s" % plan["stages"][0]["node"] if len(plan["stages"]) == 1
             else "split across %d nodes" % len(plan["stages"]),
             "%s: %s (%d layers%s, KV %.1f KB/token)"
             % (plan["mode"].upper(), plan["model"], plan["layers"], held,
                plan["kv_bytes_per_token"] / 1024)]
    # Placement stores pipeline stages in model order; serve runs the decode tail as rank 0.
    ranks = reversed(plan["stages"]) if plan["mode"] == "pipeline" else plan["stages"]
    for i, s in enumerate(ranks):
        lines.append("  rank %d  %-16s fits up to %d layers%s"
                     % (i, s["node"], s["max_layers"],
                        "  (engine; samples, runs the last layers)" if i == 0 else ""))
        if plan["mode"] == "stream":
            lines.append("          layers %d-%d, %d of %d experts resident, reads %.2f GB/token (~%.0f ms), "
                         "%.1f GB of shards on its model volume"
                         % (s["layers"][0], s["layers"][1], s["resident_experts"],
                            s["experts_total"], s["stream_bytes_per_token"] / 1e9,
                            s["stream_ms_per_token"], s["shard_bytes"] / 1e9))
    if plan["mode"] == "pipeline":
        lines.append("  split: chosen at rank start from measured ms/layer (serve --split overrides)")
    if plan["mode"] == "stream":
        lines.append("  serve --rank-env MLX_OMARCHY_PIPELINE_PRUNE=1 --nodes %s --split %s" % (",".join(s["node"] for s in plan["stages"]),
                                                       ",".join(str(n) for n in plan["split"])))
    for b in plan["boundaries"]:
        hop = ("hop %.2f us" % b["latency_us"]) if b.get("latency_us") \
            else "rtt %.2f ms" % b["rtt_ms"]
        lines.append("  boundary %s -> %s via %s  %.1f Gb/s %s  ~%.3f ms/token"
                     % (b["from"], b["to"], b["route"], b["gbps"], hop,
                        b["per_token_ms"]))
    return "\n".join(lines)
