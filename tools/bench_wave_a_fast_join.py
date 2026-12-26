#!/usr/bin/env python3
"""Matched ABBA for Wave A fast-join and cross-slot KV+GDN cloning on real hybrid MLX.

MLX_DISABLE_COMPILE=1 python3 tools/bench_wave_a_fast_join.py --baseline <trusted-commit>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omarchy_cluster import micro_prefill


class _Detokenizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self._buf = ""

    def add_token(self, token):
        self._buf += f"{token},"

    def finalize(self):
        pass

    @property
    def last_segment(self):
        out, self._buf = self._buf, ""
        return out


class _Tokenizer:
    eos_token_ids = set()

    @property
    def detokenizer(self):
        return _Detokenizer()


def _finish(gen):
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value


def _load_baseline(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=ROOT, text=True, timeout=10,
    ).strip()
    pkg_name = "omarchy_cluster._wave_a_baseline"
    pkg_dir = directory / "_wave_a_baseline"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    for name in ("slot_state", "micro_prefill"):
        (pkg_dir / f"{name}.py").write_bytes(
            subprocess.check_output(
                ["git", "show", f"{commit}:omarchy_cluster/{name}.py"],
                cwd=ROOT, timeout=10,
            )
        )
    pkg_spec = importlib.util.spec_from_file_location(
        pkg_name, pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(pkg_spec)
    sys.modules[pkg_name] = pkg
    pkg_spec.loader.exec_module(pkg)

    loaded = {}
    for name in ("slot_state", "micro_prefill"):
        mod_name = f"{pkg_name}.{name}"
        spec = importlib.util.spec_from_file_location(mod_name, pkg_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded[name] = mod
    return loaded["micro_prefill"]


def _build_hybrid_model(directory, layers, hidden, mx, utils):
    text_config = {
        "model_type": "qwen3_5",
        "vocab_size": 128,
        "hidden_size": hidden,
        "intermediate_size": hidden * 2,
        "num_hidden_layers": layers,
        "head_dim": 16,
        "num_attention_heads": max(2, hidden // 16),
        "num_key_value_heads": 1,
        "linear_num_value_heads": max(2, hidden // 16),
        "linear_num_key_heads": max(2, hidden // 16),
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "full_attention_interval": 4,
    }
    model_dir = directory / f"qwen3_5_{layers}L"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": text_config})
    )
    model, _ = utils.load_model(model_dir, lazy=True, strict=False)
    mx.eval(model.parameters())
    return model


def _run_abba(name, rounds, fn):
    old, new, ratios = [], [], []
    meta_a, meta_b = None, None
    # Warmup both arms and check parity before timing.
    _, out_a, meta_a = fn(0)
    _, out_b, meta_b = fn(1)
    if out_a != out_b:
        raise RuntimeError(f"{name}: warmup parity mismatch: {out_a!r} != {out_b!r}")
    for _ in range(rounds):
        block = []
        for arm in (0, 1, 1, 0):
            ms, out, meta = fn(arm)
            if out != out_a:
                raise RuntimeError(f"{name}: timed parity mismatch on arm {arm}: {out!r} != {out_a!r}")
            block.append(ms)
            if arm == 0:
                meta_a = meta
            else:
                meta_b = meta
        a, b, c, d = block
        old.extend((a, d))
        new.extend((b, c))
        ratios.append((a + d) / (b + c))
    print(
        f"{name}: {statistics.median(old):.2f} -> {statistics.median(new):.2f} ms; "
        f"{statistics.median(ratios):.2f}x matched median ({rounds} ABBA blocks); "
        f"meta {meta_a} -> {meta_b}; exact greedy tokens",
        flush=True,
    )


def bench_pf2048_warm_fast_join(model, baseline_mp, args, tok):
    """Warm <=512-tok fast-join TTFT under concurrent pf2048 prefill (24L, quantum=8 -> 3 slices)."""
    prefix = [(i * 7 + 1) % 120 + 1 for i in range(args.prefix)]
    pf_prompt = [(i * 11 + 3) % 120 + 1 for i in range(args.pf_tokens)]
    join_prompt = prefix + [41]
    arms = [
        (baseline_mp, baseline_mp.SlicedPrefill.load(model, args.quantum, True)),
        (micro_prefill, micro_prefill.SlicedPrefill.load(model, args.quantum, True)),
    ]
    # Prime the identical prefix checkpoint in both arms.
    for _, adapter in arms:
        _finish(adapter.generate(prefix + [17], 1, tok, None, None))

    def run(arm):
        mp_mod, adapter = arms[arm]
        join_res = {}
        first_ns = None
        admit_ns = None
        primary_slices = 0
        slices_at_first = None

        def run_primary():
            nonlocal primary_slices
            gen = adapter.generate(pf_prompt, 1, tok, None, None)
            for item in gen:
                primary_slices += 1
                yield item

        def on_join_text(_):
            nonlocal first_ns, slices_at_first
            if first_ns is None:
                first_ns = time.perf_counter_ns()
                slices_at_first = primary_slices

        def run_join():
            join_res.update((yield from adapter.generate(join_prompt, 2, tok, None, on_join_text)))

        admitted = False

        def take_join():
            nonlocal admitted, admit_ns
            if not admitted:
                admitted = True
                admit_ns = time.perf_counter_ns()
                return run_join()
            return None

        mp_mod.serve_pair(run_primary(), take_join)
        if join_res["cloned_prompt_tokens"] != args.prefix:
            raise RuntimeError("expected warm checkpoint hit on both arms")
        ttft_ms = (first_ns - admit_ns) / 1e6
        return ttft_ms, join_res["text"], f"slices_before_tok0={slices_at_first}"

    _run_abba(
        f"pf{args.pf_tokens}_warm_fast_join (24L, q={args.quantum}, prefix={args.prefix})",
        args.pf_rounds,
        run,
    )


def bench_live_serve_pair_clone(model, baseline_mp, args, tok):
    """Fast-join arriving while primary (<=512 tok) is decoding."""
    shared = [(i * 5 + 2) % 120 + 1 for i in range(args.prefix)]
    p_prompt = shared + [13]
    j_prompt = shared + [29]

    def run(arm):
        mp_mod = baseline_mp if arm == 0 else micro_prefill
        adapter = mp_mod.SlicedPrefill.load(model, args.quantum, True)
        p_chunks, j_res = [], {}
        admit_ns = None
        first_ns = None

        def run_p():
            yield from adapter.generate(p_prompt, 4, tok, None, p_chunks.append)

        def on_j(_):
            nonlocal first_ns
            if first_ns is None:
                first_ns = time.perf_counter_ns()

        def run_j():
            j_res.update((yield from adapter.generate(j_prompt, 2, tok, None, on_j)))

        admitted = False

        def take_j():
            nonlocal admitted, admit_ns
            if not admitted and len(p_chunks) == 1:
                admitted = True
                admit_ns = time.perf_counter_ns()
                return run_j()
            return None

        mp_mod.serve_pair(run_p(), take_j)
        ttft_ms = (first_ns - admit_ns) / 1e6
        return ttft_ms, j_res["text"], f"cloned={j_res['cloned_prompt_tokens']}"

    _run_abba(
        f"live_serve_pair_clone (16L, q={args.quantum}, prefix={args.prefix})",
        args.rounds,
        run,
    )


def bench_shared_system_queries(model, baseline_mp, args, tok):
    """Six distinct queries sharing a system prompt with no manual priming."""
    sys_prefix = [(i * 9 + 4) % 120 + 1 for i in range(args.prefix)]
    queries = [
        sys_prefix + [(q * 13 + j + 1) % 120 + 1 for j in range(args.query_tokens)]
        for q in range(args.queries)
    ]

    def run(arm):
        mp_mod = baseline_mp if arm == 0 else micro_prefill
        adapter = mp_mod.SlicedPrefill.load(model, args.quantum, True)
        t0 = time.perf_counter_ns()
        texts = []
        cloned_total = 0
        for prompt in queries:
            res = _finish(adapter.generate(prompt, 2, tok, None, None))
            texts.append(res["text"])
            cloned_total += res["cloned_prompt_tokens"]
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        return elapsed_ms, tuple(texts), f"cloned_total={cloned_total}"

    _run_abba(
        f"shared_system_queries (16L, {args.queries}x[{args.prefix}+{args.query_tokens}])",
        args.rounds,
        run,
    )


def main():
    import mlx.core as mx
    from mlx_lm import utils

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="trusted commit containing prior Wave A")
    ap.add_argument("--quantum", type=int, default=8, choices=(8, 16))
    ap.add_argument("--prefix", type=int, default=256)
    ap.add_argument("--query-tokens", type=int, default=16)
    ap.add_argument("--queries", type=int, default=6)
    ap.add_argument("--pf-tokens", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--pf-rounds", type=int, default=3)
    args = ap.parse_args()

    mx.set_default_device(mx.cpu)
    mx.random.seed(23)
    tok = _Tokenizer()
    with tempfile.TemporaryDirectory(prefix="wave-a-abba-") as tmp:
        directory = Path(tmp)
        baseline_mp = _load_baseline(args.baseline, directory)
        model_16 = _build_hybrid_model(directory, 16, args.hidden, mx, utils)
        model_24 = _build_hybrid_model(directory, 24, args.hidden, mx, utils)
        bench_live_serve_pair_clone(model_16, baseline_mp, args, tok)
        bench_shared_system_queries(model_16, baseline_mp, args, tok)
        bench_pf2048_warm_fast_join(model_24, baseline_mp, args, tok)


if __name__ == "__main__":
    main()
