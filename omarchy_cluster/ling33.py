"""Text-decoder placement model for Ling-3.3-flash, not an inference backend."""
from __future__ import annotations

import itertools
from functools import cache

RELEASE = "inclusionAI/Ling-3.3-flash"
BF16 = 2
FP32 = 4
PACKED_INDEX_SCALE_BYTES = 4
PACKED_PENDING_META_BYTES = 48  # three int64 rotary positions plus three int64 counters
# Bound the search on large inventories, not the number of layers per stage.
GROUP_CANDIDATES = 4096
SEARCH_STATES = 20000


def recognizes(cfg):
    """Use the CSA/KDA config signature, not a model name or bare MLA rank."""
    text = cfg.get("text_config", cfg)
    return (text.get("model_type") == "bailing_hybrid" and bool(text.get("short_conv_kernel_size"))
            and int(text.get("index_compress_ratio") or 1) > 1)


def metadata(cfg, weights):
    """Read the official nested text config, also allowing text-only exports of this layout."""
    if not recognizes(cfg):
        return None
    text = cfg.get("text_config", cfg)
    ratio = int(text["index_compress_ratio"])
    layers = int(text["num_hidden_layers"])
    schedule = text["layer_group_size"]
    if not isinstance(schedule, list) or len(schedule) != layers or set(schedule) != {0, 1}:
        raise ValueError("Ling placement needs its explicit mixed KDA/CSA layer_group_size schedule")
    first_moe = int(text.get("first_k_dense_replace") or 0)
    routed = _routed_layer_bytes(cfg, text)
    embed = head = int(text.get("vocab_size") or 0) * int(text["hidden_size"]) * BF16
    if embed + head > weights:
        embed = head = 0
    resident = weights - embed - head
    # Use the known routed matrix sizes for the big dense-vs-MoE difference. Distribute the remaining
    # non-table tensors (including unassigned vision tensors) as an estimate; no weights are downloaded.
    if routed * (layers - first_moe) > resident:
        routed = 0  # e.g. an export with a different packing or a checkpoint with no local weights
    base, extra = divmod(resident - routed * (layers - first_moe), layers)
    return {
        "csa_pattern": [flag == 0 for flag in schedule],
        "heads": int(text["num_attention_heads"]), "head_dim": int(text["head_dim"]),
        "conv_kernel": int(text["short_conv_kernel_size"]),
        "latent_dim": int(text["kv_lora_rank"]) + int(text["qk_rope_head_dim"]),
        "rope_dim": int(text["qk_rope_head_dim"]), "index_dim": int(text["index_head_dim"]),
        "index_ratio": ratio, "index_weighted": bool(text.get("index_weighted_pooling")),
        "max_context": int(text.get("max_position_embeddings") or 0),
        "layer_weights": [base + (i < extra) + (routed if i >= first_moe else 0) for i in range(layers)],
        "embed": embed, "head": head,
    }


def _routed_layer_bytes(cfg, text):
    q = cfg.get("quantization_config") or cfg.get("quantization") or {}
    if q.get("quant_method") != "fp8":
        return 0  # keep total on-disk bytes; only the released packing is priced by tensor shape
    hidden, inter = int(text["hidden_size"]), int(text["moe_intermediate_size"])
    bh, bi = q.get("weight_block_size", (128, 128))
    blocks = (-(-hidden // bh)) * (-(-inter // bi))
    # Gate, up and down projections, with one FP32 scale per stored FP8 block.
    return int(text["num_experts"]) * 3 * (hidden * inter + blocks * FP32)


def reference_bytes_per_token(profile):
    """Full reference CSA latent plus one shared raw indexer feature row, not 64 KV heads."""
    return BF16 * (profile["latent_dim"] + 2 * profile["rope_dim"]
                   + profile["index_dim"] * (1 + profile["index_weighted"]))


def stage_memory(info, first, end, ctx_tokens, *, tp=1, sequences=1, prefix_snapshots=0,
                 index_cache="reference"):
    """Per-rank logical residency of decoder layers [first, end). CSA is replicated within TP."""
    p = info["ling33"]
    if not 0 <= first < end <= len(p["csa_pattern"]):
        raise ValueError("Ling stages must own a nonempty contiguous layer interval")
    if tp < 1 or p["heads"] % tp:
        raise ValueError("Ling TP width must divide the KDA head count")
    csa = sum(p["csa_pattern"][first:end])
    kda = end - first - csa
    dim = p["head_dim"]
    # One FP32 square state and BF16 Q/K/V short-convolution histories per local head.
    # Prefix snapshots retain additional KDA states; they do not pretend to shorten the CSA context.
    heads_per_rank = p["heads"] // tp
    live_kda = kda * sequences * heads_per_rank * (dim * dim * FP32 + 3 * dim * p["conv_kernel"] * BF16)
    snapshot_bytes = prefix_snapshots * live_kda
    kda_bytes = live_kda + snapshot_bytes
    latent_bytes = csa * sequences * ctx_tokens * p["latent_dim"] * BF16
    if index_cache == "reference":
        index_per_seq = ctx_tokens * (reference_bytes_per_token(p) - p["latent_dim"] * BF16)
    elif index_cache == "pooled":
        # The packed index keeps a key plus a scale word per *completed block*, not one key per head.
        # Reserve the raw weighted-pooling tail and its position/counter metadata separately.
        blocks = ctx_tokens // p["index_ratio"]
        pending = p["index_ratio"] * p["index_dim"] * BF16 * (1 + p["index_weighted"])
        # SGLang's packed buffer is uint8: one byte per key channel, not BF16 like the pending tail.
        index_per_seq = blocks * (p["index_dim"] + PACKED_INDEX_SCALE_BYTES) + pending + PACKED_PENDING_META_BYTES
    else:
        raise ValueError("Ling index cache must be reference or pooled")
    index_bytes = csa * sequences * index_per_seq
    layer_weights = sum(p["layer_weights"][first:end])
    tables = (p["embed"] if first == 0 else 0) + (p["head"] if end == info["layers"] else 0)
    # Tables are conservatively replicated on their stage. Each rank needs the unsharded source files on disk.
    weight_bytes = -(-layer_weights // tp) + tables
    return {"kda_layers": kda, "csa_layers": csa, "kda_state_bytes": kda_bytes,
            "kda_live_bytes": live_kda, "kda_snapshot_bytes": snapshot_bytes,
            "csa_latent_bytes": latent_bytes, "csa_index_bytes": index_bytes,
            "weights_bytes": weight_bytes, "disk_bytes": layer_weights + tables,
            "total_bytes": weight_bytes + kda_bytes + latent_bytes + index_bytes}


def plan(nodes, links, info, ctx_tokens, *, no_decode=(), max_stages=None, tp=1, sequences=1,
         prefix_snapshots=0, index_cache="reference", check_disk=True):
    """Find a memory-feasible ordered PP partition over equal-width, same-backend TP groups."""
    from . import models, planner

    def no_plan(reason):
        return {"mode": "none", "reason": reason}

    profile = info["ling33"]
    layers = info["layers"]
    if type(tp) is not int or tp < 1 or profile["heads"] % tp:
        return no_plan("Ling TP width must divide the KDA head count")
    if profile["max_context"] and ctx_tokens > profile["max_context"]:
        return no_plan("requested context exceeds the Ling checkpoint limit")
    if type(sequences) is not int or sequences < 1 or type(prefix_snapshots) is not int or prefix_snapshots < 0:
        return no_plan("Ling placement needs positive sequences and nonnegative prefix snapshots")
    if max_stages is not None and (type(max_stages) is not int or not 1 <= max_stages <= layers):
        return no_plan("Ling placement needs one or more layers per pipeline stage")

    ranks = sorted((n for n in nodes if nodes[n].get("unified_memory", True)),
                   key=lambda n: (-nodes[n]["memory_free_bytes"], n))
    exclude_tail = set(no_decode)
    model_key = models.cache_key(info["ref"])

    def disk_budget(n):
        space = nodes[n].get("model_volume_free_bytes")
        if not check_disk or space is None:
            return float("inf")
        already = (nodes[n].get("cached_models") or {}).get(model_key, 0)
        return space + min(already, info["weights_bytes"])

    @cache
    def connected(a, b):
        return planner.pinned_route(links, a, b) is not None

    @cache
    def memory(first, end):
        return stage_memory(info, first, end, ctx_tokens, tp=tp, sequences=sequences,
                            prefix_snapshots=prefix_snapshots, index_cache=index_cache)

    # Group by measured runtime backend first, so Apple<->DGX traffic is only across PP boundaries.
    pools = {}
    for i, name in enumerate(ranks):
        backend = nodes[name].get("gpu_backend") if tp > 1 else None
        if tp == 1 or backend:
            pools.setdefault(backend, []).append(i)
    # Interleave backend pools so a large CUDA inventory cannot hide Apple groups (or vice versa).
    by_backend = (itertools.combinations(p, tp) for p in pools.values())
    options = (ids for row in itertools.zip_longest(*by_backend) for ids in row if ids is not None)
    groups = []
    truncated = False
    for i, ids in enumerate(itertools.islice(options, GROUP_CANDIDATES + 1)):
        if i == GROUP_CANDIDATES:
            truncated = True
            break
        names = tuple(ranks[i] for i in ids)
        if not all(connected(a, b) for a, b in itertools.combinations(names, 2)):
            continue
        groups.append((names, sum(1 << i for i in ids),
                       min(nodes[n]["memory_free_bytes"] * 9 // 10 for n in names),
                       min(disk_budget(n) for n in names)))
    groups.sort(key=lambda g: (-g[2], g[0]))
    cap = min(len(ranks) // tp, layers)
    if max_stages is not None and max_stages > cap:
        return no_plan("no Ling placement: fewer nodes than the requested TP/PP rank count")
    if not groups:
        reason = "TP group search budget exhausted" if truncated else "not enough connected same-backend TP ranks"
        return no_plan(f"no Ling placement: {reason}")

    states = 0

    @cache
    def partition(first, left, used, lead, previous):
        nonlocal states
        states += 1
        if states > SEARCH_STATES:
            return None
        for names, mask, budget, disk in groups:
            if states > SEARCH_STATES:
                return None
            if mask & used:
                continue
            leader = next((n for n in names if n not in exclude_tail), None) if left == 1 else names[0]
            if leader is None or (previous is not None and not connected(previous, leader)):
                continue
            if left == 1 and lead is not None and not connected(leader, lead):
                continue  # the PP return hop must also exist
            # Try small to large: once memory or disk exceeds its budget, extending never improves the fit.
            for end in (range(first + 1, layers - left + 2) if left > 1 else (layers,)):
                charge = memory(first, end)
                if charge["total_bytes"] > budget or charge["disk_bytes"] > disk:
                    break
                stage = {"node": leader, "nodes": list(names), "layer_start": first, "layer_end": end, **charge}
                if left == 1:
                    return (stage,)
                tail = partition(end, left - 1, used | mask, lead or leader, leader)
                if tail is not None:
                    return (stage, *tail)
        return None

    for count in ([max_stages] if max_stages is not None else range(1, cap + 1)):
        stages = partition(0, count, 0, None, None)
        if stages is not None:
            names = [s["node"] for s in stages]
            return {"mode": "ling-placement", "placement_only": True, "model": info["ref"], "layers": layers,
                    "ctx_tokens": ctx_tokens, "sequences": sequences, "prefix_snapshots": prefix_snapshots,
                    "tp": tp, "pp": count, "index_cache": index_cache, "decode_tail": names[-1],
                    "stages": list(stages), "boundaries": planner._boundaries(links, names, info)}
        if states > SEARCH_STATES:
            break
    reason = ("search budget exhausted" if truncated or states > SEARCH_STATES else
              "no connected split fits the per-rank memory and model-volume budgets")
    return no_plan(f"no Ling placement: {reason}")


def table(result):
    lines = [f"Ling placement estimate (not a serve plan): {result['model']}",
             f"  TP {result['tp']} x PP {result['pp']}, {result['ctx_tokens']} tokens/sequence, "
             f"{result['sequences']} sequences, {result['prefix_snapshots']} extra KDA snapshots/sequence, "
             f"CSA index cache: {result['index_cache']}"]
    for s in result["stages"]:
        lines.append(f"  layers [{s['layer_start']},{s['layer_end']}): {', '.join(s['nodes'])} "
                     f"({s['kda_layers']} KDA + {s['csa_layers']} CSA); per rank "
                     f"{s['total_bytes'] / 2**30:.2f} GiB (weights {s['weights_bytes'] / 2**30:.2f}, "
                     f"KDA state {s['kda_state_bytes'] / 2**20:.1f} MiB, "
                     f"CSA latent {s['csa_latent_bytes'] / 2**20:.1f} MiB, index {s['csa_index_bytes'] / 2**20:.1f} MiB)")
    return "\n".join(lines)
