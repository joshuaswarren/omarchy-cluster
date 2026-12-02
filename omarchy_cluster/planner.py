"""Placement planner: which nodes form the pipeline, and the layer split.

`place` orders ranks so the decode tail runs on the biggest node, checks that
every stage can hold at least one layer and that together they hold the model
(weights + KV) in free memory, and weighs each boundary by the pinned route's
measured bandwidth and RTT. The split itself is chosen at rank start
(`choose_split`) from each rank's measured ms per layer.
"""
from __future__ import annotations

import json
import os

from . import models, probe

BYTES_PER_KV_ELEMENT = 2  # KV stays fp16/bf16 even for 4-bit weights
DEFAULT_CTX_TOKENS = 2048
PREFILL_STEP = 2048  # mlx-lm stream_generate's default prefill_step_size; rank._stream leaves it unset


def find_model_path(model_ref):
    """Local dir, or cached HF main; inspect snapshots only when main has no ref."""
    if os.path.isdir(model_ref):
        return model_ref
    base = os.path.join(models.cache_dir(), "models--" + model_ref.replace("/", "--"))
    return models.pick_snapshot(base) if os.path.isdir(base) else None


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


def _info(ref, path, cfg, weights):
    tc = cfg.get("text_config", cfg)  # qwen3_5-style multimodal wrappers nest the LM
    return {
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
        "expert_bytes": streamed_expert_bytes(cfg),
        "moe_layers": int(tc.get("num_hidden_layers", 0)) - int(tc.get("num_dense_blocks") or 0),
    }


def streamed_expert_bytes(cfg):
    """Bytes of one MoE layer's routed experts in a released MXFP4/MXFP8 checkpoint (Amazon Ergo): what a rank that
    streams experts leaves on disk. 0 for any other checkpoint, which cannot stream."""
    tc = cfg.get("text_config", cfg)
    method = (cfg.get("quantization_config") or {}).get("quant_method")
    bits = {"mxfp4": 4, "mxfp8": 8}.get(method)
    if not bits or tc.get("model_type", cfg.get("model_type")) != "ergo":
        return 0
    codes = 2 * int(tc["num_experts"]) * int(tc["moe_intermediate_size"]) * int(tc["hidden_size"])
    return codes * bits // 8 + codes // 32  # packed codes plus one E8M0 scale byte per 32


def resident_info(info):
    """The model as a streaming rank holds it: every MoE layer without its routed experts."""
    return dict(info, weights_bytes=info["weights_bytes"] - info.get("moe_layers", 0) * info.get("expert_bytes", 0))


def streamed_layers(moe_held, free_bytes, cache_bytes, info):
    """Which of a rank's MoE layers stream their experts: the rank keeps as many whole as fit in 90 % of its free
    memory after the expert cache and the resident part of every layer it holds; the rest (its last ones) stream.
    shortcut: KV is not charged here (the split's cap already charged it), upgrade if a stage runs at its KV edge."""
    x = info.get("expert_bytes", 0)
    if not x or not moe_held:
        return []
    per_layer = info["weights_bytes"] / max(info["layers"], 1)
    whole = int(max(0.0, 0.9 * (free_bytes - cache_bytes) - len(moe_held) * (per_layer - x)) // x)
    return sorted(moe_held)[whole:]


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
    return _info(model_ref, path, cfg, weights)


def model_info_from_index(path, ref):
    """The model's numbers from a directory that may hold only its json files (a rank that has not downloaded its
    shards yet, or holds only its own): weights_bytes is the index's total_size, else the weight files present."""
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    total = None
    try:
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            total = json.load(f).get("metadata", {}).get("total_size")
    except (OSError, ValueError, AttributeError):
        pass
    if not isinstance(total, int) or total <= 0:
        total = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors"))
    return _info(ref, path, cfg, total)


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
    return info


def kv_bytes_per_token(info):
    """Per-token KV bytes of the whole model: only the attention layers grow a cache."""
    return 2 * (info.get("kv_layers") or info["layers"]) * info["kv_heads"] * info["head_dim"] * BYTES_PER_KV_ELEMENT


def worst_attention_layers(pattern, n):
    """Most attention layers that any n contiguous layers of the model can hold."""
    best = cur = sum(pattern[:n])
    for i in range(n, len(pattern)):
        cur += pattern[i] - pattern[i - n]
        best = max(best, cur)
    return best


def max_layers(free_bytes, info, ctx_tokens=DEFAULT_CTX_TOKENS):
    """Decoder layers (weights + KV for ctx_tokens) that fit in 90 % of free_bytes.

    A pipeline stage owns contiguous layers, and in a hybrid model their attention layers are not spread evenly,
    so the KV of n layers is charged for the n contiguous layers that hold the most cached tokens. A sliding-window
    layer holds at most its window (mlx-lm's RotatingKVCache), a full-attention layer the whole context."""
    layers = max(info["layers"], 1)
    pattern = info.get("kv_pattern")
    if pattern and len(pattern) == info["layers"]:
        per_token = 2 * info["kv_heads"] * info["head_dim"] * BYTES_PER_KV_ELEMENT
        flags = info.get("kv_window_layers") or [False] * layers
        window = info.get("kv_window") or 0
        peak = window + PREFILL_STEP - 1  # RotatingKVCache._update_concat keeps up to max_size + S - 1 entries during a prefill chunk
        tokens = [(min(ctx_tokens, peak) if flags[i] else ctx_tokens) if pattern[i] else 0 for i in range(layers)]
        budget = free_bytes * 0.9
        for n in range(layers, 0, -1):
            if n * info["weights_bytes"] / layers + per_token * worst_attention_layers(tokens, n) <= budget:
                return n
        return 0
    per_layer = (info["weights_bytes"] + kv_bytes_per_token(info) * ctx_tokens) / layers
    return int(free_bytes * 0.9 // per_layer)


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


def pinned_route(links, a, b):
    """The route between two nodes that carried traffic in both directions, else None.
    A stored pin that lacks one direction (written before probe.measured_gbps required both)
    is dropped and the pair's stored routes are ranked again."""
    for pair in links.get("pairs", []):
        names = {pair.get("a"), pair.get("b")}
        if names == {a, b}:
            stored = pair.get("pinned")
            if stored and probe.measured_gbps(stored) > 0:
                return stored
            return probe.pin_pair(pair.get("routes", []))
    return None


def plan_placement(nodes, links, info, ctx_tokens=DEFAULT_CTX_TOKENS, no_decode=(), max_stages=None, _disk=True):
    """nodes: {name: facts}; links: links dict. Returns the plan dict. A node's layers are capped by its free memory and
    by the free space of its model volume (issue 81)."""
    def cap(n):
        memory = max_layers(nodes[n]["memory_free_bytes"], info, ctx_tokens)
        return min(memory, disk_layers(nodes[n], info)) if _disk else memory

    kv_tok = kv_bytes_per_token(info)

    # Keep every unified-memory node available for prefill; only the final rank
    # must be eligible for decode.
    ranks = [n for n, f in nodes.items() if f.get("unified_memory", True)]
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
    plan = None
    route_missing = False  # a candidate had the memory but a boundary had no pinned route
    if not decode_possible:
        counts = []
    elif max_stages:
        # exact request (e.g. --stages 2): use the requested stage count.
        counts = [min(max_stages, len(ranks))]
    else:
        counts = list(range(1, len(ranks) + 1))  # whole on one node first; split only when none fits
    for n_stages in counts:
        chosen = None
        if n_stages == 1:
            # whole model: the eligible node with the most free memory that can hold every layer
            for n in sorted((n for n in ranks if n not in no_decode),
                            key=lambda n: -nodes[n]["memory_free_bytes"]):
                if cap(n) >= L:
                    chosen = [n]
                    break
            if chosen is None:
                continue
        for tail in (reversed(ranks) if chosen is None else ()):
            if tail in no_decode:
                continue
            prefix = [n for n in ranks if n != tail]
            if len(prefix) >= n_stages - 1:
                chosen = prefix[-(n_stages - 1):] + [tail] if n_stages > 1 else [tail]
                break
        if chosen is None:
            continue
        caps = {n: cap(n) for n in chosen}
        if min(caps.values()) < 1 or sum(caps.values()) < L:
            continue
        stages = [{"node": n, "max_layers": min(caps[n], L - n_stages + 1)} for n in chosen]
        ok = True
        boundaries = []
        for i in range(n_stages - 1):
            route = pinned_route(links, stages[i]["node"], stages[i + 1]["node"])
            if not route:
                ok = False
                break
            gbps = probe.measured_gbps(route)
            act_bytes = 2 * info["hidden"] * 2  # 1 token, bf16 hidden states
            rtt = route.get("rtt_tcp_ms") or 0.0
            boundaries.append({
                "from": stages[i]["node"], "to": stages[i + 1]["node"],
                "route": "%s:%s -> %s:%s" % (route["a_iface"], route["a_ip"],
                                             route["b_iface"], route["b_ip"]),
                "gbps": gbps, "rtt_ms": round(rtt, 3),
                "per_token_ms": round(act_bytes * 8 / 1e9 / gbps * 1000 + rtt, 4),
            })
        if not ok:
            route_missing = True
            continue
        plan = {"mode": "pipeline" if n_stages > 1 else "replica",
                "model": info["ref"], "layers": L, "ctx_tokens": ctx_tokens,
                "kv_layers": info.get("kv_layers") or L,
                "kv_bytes_per_token": kv_tok,
                "decode_tail": stages[-1]["node"],
                "stages": stages, "boundaries": boundaries}
        break
    if plan is None and _disk and plan_placement(nodes, links, info, ctx_tokens, no_decode, max_stages, _disk=False)["mode"] != "none":
        return {"mode": "none", "reason": "no feasible plan: not enough free disk for the model files on the candidate nodes"}
    if plan is None:
        plan = {"mode": "none",
                "reason": "no feasible plan: a boundary lacks a measured pinned route" if route_missing
                else "no feasible plan: the candidate stages cannot hold the model in free memory"}
    return plan


def plan_table(plan):
    if plan["mode"] == "none":
        return "NO PLAN: %s" % plan.get("reason")
    kv_layers = plan.get("kv_layers", plan["layers"])
    held = "" if kv_layers == plan["layers"] else ", %d with KV" % kv_layers
    lines = ["whole on %s" % plan["stages"][0]["node"] if len(plan["stages"]) == 1
             else "split across %d nodes" % len(plan["stages"]),
             "%s: %s (%d layers%s, KV %.1f KB/token)"
             % (plan["mode"].upper(), plan["model"], plan["layers"], held,
                plan["kv_bytes_per_token"] / 1024)]
    for i, s in enumerate(plan["stages"]):
        lines.append("  rank %d  %-16s fits up to %d layers%s"
                     % (i, s["node"], s["max_layers"],
                        "  (engine; samples, runs the last layers)" if i == 0 else ""))
    if plan["mode"] == "pipeline":
        lines.append("  split: chosen at rank start from measured ms/layer (serve --split overrides)")
    for b in plan["boundaries"]:
        lines.append("  boundary %s -> %s via %s  %.1f Gb/s rtt %.2f ms  ~%.3f ms/token"
                     % (b["from"], b["to"], b["route"], b["gbps"], b["rtt_ms"],
                        b["per_token_ms"]))
    return "\n".join(lines)
