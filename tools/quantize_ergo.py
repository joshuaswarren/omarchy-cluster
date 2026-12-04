#!/usr/bin/env python3
"""Re-quantize Amazon-FMR/Ergo to the lab-resident recipe.

The released checkpoint (626 GB) cannot be fully resident on any lab node or the whole ring
(544 GB fleet RAM), and its bf16 attention + shared experts dominate per-token bytes
(36.6 of 54.6 GB/token). This tool loads each released shard through the Ergo adapter's own
sanitize (layer renames, shared-expert/router transposes, residual-gate folding - one source
of truth, no reimplementation), then rewrites it as a standard mlx quantized checkpoint:

  - routed experts (released MXFP4 group-32): dequantize -> affine 3-bit group-64
  - attention qkv/o, shared expert, dense mlp, embedding, lm_head: affine 4-bit group-64
  - router, norms, residual scales: passed through after sanitize

Output keys are the sanitized model.layers.* names the adapter passes through unchanged, and
config.json carries a `quantization` map (global 4-bit/64, per-fc1/fc2 3-bit entries) that
mlx-lm applies natively and omarchy-cluster's config-only timing requires. Peak RSS is
bounded by requantizing experts in EXPERT_SLICE chunks.
"""
import argparse
import collections
import json
import os
import re
import struct
import sys
import time

import mlx.core as mx
import numpy

GROUP = 64
BITS_ATTN = 4
BITS_ROUTED = 3
EXPERT_SLICE = 16  # experts per dequantize chunk; bounds peak RSS to ~2 GB

ROUTED = {"mlp.switch_mlp.fc1", "mlp.switch_mlp.fc2"}
# indexed by the sanitized suffix below; kept alongside AFFINE_4BIT for the config map
AFFINE_4BIT = ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.up_proj",
               "mlp.shared_experts.down_proj", "mlp.up_proj", "mlp.down_proj",
               "embed_tokens", "lm_head")


def load_adapter(adapter_path):
    sys.path.insert(0, adapter_path)
    import mlx_omarchy_ergo.ergo as ergo  # the Ergo class from omarchy-mlx
    return ergo


class _NoPack:
    """Stub instance for Model.sanitize: its only self-use is the final packed-expert
    nn.quantize pass, which this tool replaces with its own dequantize->requant."""

    def _quantize_packed_experts(self, weights, packed):
        return None


def read_shard(path):
    """{name: mx.array} for one safetensors shard, via per-tensor offsets."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        dtypes = {"BF16": mx.bfloat16, "F32": mx.float32, "F16": mx.float16,
                  "U8": mx.uint8, "U32": mx.uint32, "MXFP4": mx.uint8}
        numpy_dtypes = {"BF16": numpy.uint16, "F32": numpy.float32, "F16": numpy.float16,
                        "U8": numpy.uint8, "U32": numpy.uint32, "MXFP4": numpy.uint8}
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            f.seek(base + meta["data_offsets"][0])
            raw = f.read(meta["data_offsets"][1] - meta["data_offsets"][0])
            np_raw = numpy.frombuffer(raw, dtype=numpy_dtypes[meta["dtype"]]).reshape(meta["shape"])
            loaded = mx.array(np_raw)
            # BF16 has no numpy dtype: the uint16 bit pattern is reinterpreted in place.
            out[name] = loaded.view(mx.bfloat16) if meta["dtype"] == "BF16" else loaded.astype(dtypes[meta["dtype"]])
        return out


def requant_routed(weight_u32, scales_u8, bits, verify, name):
    """Adapter-sanitized packed experts [E, out, words] U32 + E8M0 scales -> affine bits/G64."""
    n_experts = weight_u32.shape[0]
    weights, scales, biases = [], [], []
    checked = 0
    for lo in range(0, n_experts, EXPERT_SLICE):
        hi = min(lo + EXPERT_SLICE, n_experts)
        w = mx.dequantize(weight_u32[lo:hi], scales_u8[lo:hi], group_size=32, bits=4, mode="mxfp4")
        if checked < verify:
            rel = (mx.abs(w - mx.dequantize(*mx.quantize(w, group_size=GROUP, bits=bits),
                                            group_size=GROUP, bits=bits)).max()
                   / mx.abs(w).max())
            print("  verify %s experts[%d:%d] max-rel-err %.4f" % (name, lo, hi, rel.item()),
                  flush=True)
            checked += 1
        qw, qs, qb = mx.quantize(w, group_size=GROUP, bits=bits)
        weights.append(qw.astype(mx.uint32))
        scales.append(qs.astype(mx.bfloat16))
        biases.append(qb.astype(mx.bfloat16))
    return mx.concatenate(weights), mx.concatenate(scales), mx.concatenate(biases)


def quant_weight(w, bits, verify, name):
    qw, qs, qb = mx.quantize(w, group_size=GROUP, bits=bits)
    if verify > 0:
        deq = mx.dequantize(qw, qs, qb, group_size=GROUP, bits=bits)
        rel = mx.abs(w.astype(mx.float32) - deq.astype(mx.float32)).max() / mx.abs(w).max()
        print("  verify %s %d-bit max-rel-err %.4f" % (name, bits, rel.item()), flush=True)
    return qw.astype(mx.uint32), qs.astype(mx.bfloat16), qb.astype(mx.bfloat16)


def classify(sanitized_key):
    """Sanitized model.* weight key -> ('routed'|'affine'|None, module path)."""
    m = re.match(r"^(model\.layers\.\d+)\.(.+)\.weight$", sanitized_key)
    if m and m.group(2) in ROUTED:
        return "routed", "%s.%s" % (m.group(1), m.group(2))
    stem = sanitized_key[: -len(".weight")] if sanitized_key.endswith(".weight") else None
    if stem:
        rest = re.sub(r"^model\.layers\.\d+\.", "", stem)
        if rest in AFFINE_4BIT or stem in ("model.embed_tokens", "lm_head"):
            return "affine", stem
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="released checkpoint dir (65 shards)")
    ap.add_argument("--output", required=True, help="output dir (created)")
    ap.add_argument("--adapter", default=os.path.expanduser("~/omarchy-mlx/serve"),
                    help="dir holding mlx_omarchy_ergo (omarchy-mlx checkout serve/)")
    ap.add_argument("--routed-bits", type=int, default=BITS_ROUTED)
    ap.add_argument("--attn-bits", type=int, default=BITS_ATTN)
    ap.add_argument("--layers", default="", help="comma list of layer numbers (default all)")
    ap.add_argument("--verify", type=int, default=2, help="spot checks per class")
    args = ap.parse_args()

    ergo = load_adapter(args.adapter)
    os.makedirs(args.output, exist_ok=True)
    idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))
    weight_map = idx["weight_map"]
    only = set(int(x) for x in args.layers.split(",")) if args.layers else None

    quant_entries = {}
    stats = collections.Counter()
    t0 = time.time()
    for shard in sorted(set(weight_map.values())):
        released = read_shard(os.path.join(args.model, shard))
        layers = {int(m.group(1)) for k in released if (m := re.match(r"layers\.(\d+)\.", k))}
        if only is not None and layers and not layers.issubset(only):
            continue
        tensors = ergo.Model.sanitize(_NoPack(), released)
        out_tensors = {}
        for key in sorted(tensors):
            kind, module = classify(key)
            value = tensors[key]
            if kind == "routed":
                scales_key = key.rsplit(".weight", 1)[0] + ".scales"
                qw, qs, qb = requant_routed(value, tensors[scales_key], args.routed_bits,
                                            args.verify, key)
                quant_entries[module] = {"group_size": GROUP, "bits": args.routed_bits,
                                         "mode": "affine"}
                out_tensors[key] = qw
                out_tensors[module + ".scales"] = qs
                out_tensors[module + ".biases"] = qb
                stats["routed"] += 1
            elif kind == "affine" and value.ndim == 2 and value.dtype in (mx.bfloat16, mx.float16, mx.float32):
                module = key.rsplit(".weight", 1)[0]
                if module not in quant_entries:
                    qw, qs, qb = quant_weight(value, args.attn_bits, args.verify, key)
                    quant_entries[module] = {"group_size": GROUP, "bits": args.attn_bits,
                                             "mode": "affine"}
                    out_tensors[key] = qw
                    out_tensors[module + ".scales"] = qs
                    out_tensors[module + ".biases"] = qb
                    stats["affine"] += 1
            else:
                out_tensors[key] = value
        out_name = "quant-" + shard
        mx.save_safetensors(os.path.join(args.output, out_name), out_tensors)
        for name in out_tensors:
            weight_map[name] = out_name
        print("shard %s -> %s (%d tensors, %.1f min)" % (shard, out_name, len(out_tensors),
                                                         (time.time() - t0) / 60), flush=True)
        del released, tensors, out_tensors

    json.dump({"metadata": idx.get("metadata", {}), "weight_map": weight_map},
              open(os.path.join(args.output, "model.safetensors.index.json"), "w"))
    config = json.load(open(os.path.join(args.model, "config.json")))
    config.pop("quantization_config", None)
    config["quantization"] = dict({"group_size": GROUP, "bits": BITS_ATTN, "mode": "affine"},
                                  **quant_entries)
    json.dump(config, open(os.path.join(args.output, "config.json"), "w"), indent=1)
    for extra in ("generation_config.json", "chat_template.jinja", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"):
        src = os.path.join(args.model, extra)
        if os.path.isfile(src):
            os.link(src, os.path.join(args.output, extra))
    print("done: %d routed + %d affine tensors, %.1f min total"
          % (stats["routed"], stats["affine"], (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
