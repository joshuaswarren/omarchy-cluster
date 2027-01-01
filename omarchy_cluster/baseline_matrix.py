"""Milestone 1 vendor-OS baseline matrix (CL02).

One host on its vendor OS (macOS or DGX OS) runs the pinned solo matrix:
cold plus ``--repeats`` warm runs for each milestone model
(Llama-3.1-8B-Q4 and Qwen3-1.7B-Q4) through the same ``cl02-baseline/1``
runner as ``baseline_solo``, writing the per-run layout the CL04 Spark row
produced::

    OUT/llama8b/run.json                     cold run
    OUT/llama8b/exo-pair-details.json
    OUT/llama8b-warm/repeat-1/run.json       warm repeats
    OUT/qwen17b/run.json
    OUT/qwen17b-warm/repeat-*/run.json
    OUT/matrix.json                        matrix summary + digest table

    python -m omarchy_cluster.baseline_matrix --power-source nvidia-smi \
        --iface eth0 --out-dir ~/cl02-out

``--dry-run`` exercises the whole matrix on CPU against the loopback mock
with no EXO server, model download or power probe — the CPU self-test.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from omarchy_cluster import exo_pair

# Pinned milestone models in matrix order; slugs match the CL04 receipt
# layout (~/cl02-out/{llama8b,qwen17b}[-warm]).
MATRIX_MODELS = (
    ("llama8b", "Llama-3.1-8B-Q4"),
    ("qwen17b", "Qwen3-1.7B-Q4"),
)

MATRIX_SCHEMA_VERSION = "cl02-matrix/1"

_NUMERIC_SUMMARY_KEYS = ("ttft_s", "decode_tok_s", "total_s")


def _parse_expect_digests(pairs: Sequence[str]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not exo_pair.HEX16_RE.fullmatch(value):
            raise SystemExit(
                f"--expected-digest wants MODEL_KEY=hex16, got {pair!r}"
            )
        if key not in exo_pair.PINNED_MODELS:
            raise SystemExit(
                f"--expected-digest model {key!r} is not a pinned model"
            )
        digests[key] = value
    return digests


def _write_run(out_dir: Path, record: dict, details: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(
        json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    (out_dir / "exo-pair-details.json").write_text(
        json.dumps(details, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )


def _summarize(record: dict) -> dict:
    metrics = record["metrics"]
    row = {key: metrics[key] for key in _NUMERIC_SUMMARY_KEYS}
    row["token_digest"] = metrics["token_digest"]
    row["errors"] = metrics["errors"]
    return row


def run_model_matrix(
    *,
    slug: str,
    model_key: str,
    repeats: int,
    out_root: Path,
    expected_digests: dict[str, str],
    run_kwargs: dict,
) -> dict:
    """Cold + warm runs for one model; returns the matrix.json model block."""
    pin = exo_pair.PINNED_MODELS[model_key]
    runs: list[tuple[str, dict]] = []
    for index in range(1 + repeats):
        label = slug if index == 0 else f"{slug}-warm/repeat-{index}"
        run_kwargs_one = dict(run_kwargs)
        base_url = run_kwargs_one.pop("base_url")
        run_kwargs_one["expected_token_digest"] = expected_digests.get(model_key)
        if run_kwargs_one["prompt_tokens"] is None:
            run_kwargs_one["prompt_tokens"] = pin.default_prompt_tokens
        if run_kwargs_one["max_new_tokens"] is None:
            run_kwargs_one["max_new_tokens"] = pin.default_max_new_tokens
        if run_kwargs_one.get("dry_run"):
            with exo_pair.MockExoServer(
                prompt_tokens=run_kwargs_one["prompt_tokens"]
            ) as mock:
                record, details = exo_pair.run_exo_pair(
                    base_url=mock.base_url,
                    mock_lan_bytes=16 * 1024 * 1024,
                    **run_kwargs_one,
                )
            if not mock.deleted_instances:
                raise exo_pair.ExoRunnerError(
                    f"Dry-run teardown failed for {label}: mock instance was not deleted"
                )
        else:
            record, details = exo_pair.run_exo_pair(
                base_url=base_url,
                **run_kwargs_one,
            )
        errors = exo_pair.validate_cl02_record(record)
        if errors:
            raise exo_pair.ExoRunnerError(
                f"cl02-baseline/1 validation failed for {label}: {'; '.join(errors)}"
            )
        _write_run(out_root / label, record, details)
        runs.append((label, record))

    cold = _summarize(runs[0][1])
    warm = [_summarize(record) for _, record in runs[1:]]
    digests_identical = len({r["metrics"]["token_digest"] for _, r in runs}) == 1
    errors = {e for _, r in runs for e in r["metrics"]["errors"]}
    if not digests_identical:
        errors.add("token_digest differs across cold/warm runs")
    block = {
        "model": runs[0][1]["model"]["id"],
        "cold": cold,
        "warm_repeats": warm,
        "warm_median": {
            key: statistics.median(row[key] for row in warm) if warm else None
            for key in _NUMERIC_SUMMARY_KEYS
        },
        "digests_identical": digests_identical,
        "errors": sorted(errors),
    }
    return block


def run_matrix(
    *,
    models: Sequence[tuple[str, str]],
    repeats: int,
    out_root: Path,
    expected_digests: dict[str, str],
    run_kwargs: dict,
) -> dict:
    """Full matrix; returns the matrix.json document."""
    began = time.time()
    blocks = {
        slug: run_model_matrix(
            slug=slug, model_key=model_key, repeats=repeats,
            out_root=out_root, expected_digests=expected_digests,
            run_kwargs=dict(run_kwargs, model_key=model_key),
        )
        for slug, model_key in models
    }
    matrix = {
        "schema": MATRIX_SCHEMA_VERSION,
        "run_id": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "seed": run_kwargs.get("seed"),
        "repeats": repeats,
        "dry_run": bool(run_kwargs.get("dry_run")),
        "power_source": run_kwargs.get("power_source"),
        "models": blocks,
        "wall_s": round(time.time() - began, 3),
        "errors": sorted({e for block in blocks.values() for e in block["errors"]}),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "matrix.json").write_text(
        json.dumps(matrix, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return matrix


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Milestone 1 vendor-OS baseline matrix: cold + warm runs per pinned model."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the whole matrix on CPU against the loopback mock (self-test).",
    )
    parser.add_argument(
        "--exo-url",
        default=f"http://127.0.0.1:{exo_pair.EXO_DEFAULT_PORT}",
        help=f"Coordinator EXO API URL (default: http://127.0.0.1:{exo_pair.EXO_DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--exo-repo",
        type=Path,
        default=None,
        help="Local EXO checkout to verify against the pinned commit before running.",
    )
    parser.add_argument(
        "--allow-dirty-exo",
        action="store_true",
        help="Allow dirty working tree in --exo-repo (commit SHA is still enforced).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[key for _, key in MATRIX_MODELS],
        default=[key for _, key in MATRIX_MODELS],
        help="Pinned models to run (default: the full milestone matrix).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Warm repeats per model after the cold run (default: 3).",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=None,
        help="Override prompt token count for every model (default: each model pin).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Greedy decoding seed (default: 42).")
    parser.add_argument(
        "--sharding", default="Pipeline", choices=("Pipeline", "Tensor"),
        help="Preferred EXO sharding strategy (default: Pipeline).",
    )
    parser.add_argument(
        "--instance-meta", default="MlxRing", choices=("MlxRing", "MlxJaccl"),
        help="Preferred EXO backend transport (default: MlxRing).",
    )
    parser.add_argument(
        "--iface", default=None,
        help="Network interface to measure LAN throughput across each request.",
    )
    parser.add_argument(
        "--power-source", default="none", choices=sorted(exo_pair.ALLOWED_POWER_SOURCES),
        help="Host power probe (nvidia-smi | powermetrics | none; default: none).",
    )
    parser.add_argument(
        "--token-id-cmd", default=None,
        help="Command mapping generated text to JSON token IDs (as in exo_pair).",
    )
    parser.add_argument(
        "--expected-digest",
        action="append",
        default=[],
        metavar="MODEL_KEY=HEX16",
        help="Expected strict token digest per model key; repeatable.",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True,
        help="Matrix output root (per-run dirs + matrix.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    digests = _parse_expect_digests(args.expected_digest)
    exo_commit = exo_pair.EXO_PINNED_COMMIT
    if args.exo_repo is not None:
        exo_commit = exo_pair.verify_exo_checkout(
            args.exo_repo, exo_pair.EXO_PINNED_COMMIT, allow_dirty=args.allow_dirty_exo
        )
    models = [(slug, key) for slug, key in MATRIX_MODELS if key in args.models]
    matrix = run_matrix(
        models=models,
        repeats=args.repeats,
        out_root=args.out_dir,
        expected_digests=digests,
        run_kwargs={
            "base_url": args.exo_url,
            "prompt_tokens": args.prompt_tokens,
            "max_new_tokens": None,
            "seed": args.seed,
            "min_nodes": 1,
            "sharding": args.sharding,
            "instance_meta": args.instance_meta,
            "iface": None if args.dry_run else args.iface,
            "power_source": "none" if args.dry_run else args.power_source,
            "exo_commit": exo_commit,
            "dry_run": args.dry_run,
            "token_id_cmd": args.token_id_cmd,
        },
    )
    print(json.dumps(matrix, indent=2))
    return 0 if not matrix["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
