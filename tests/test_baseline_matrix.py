"""CPU dry-run self-test for the Milestone 1 baseline matrix (CL02).

``baseline_matrix --dry-run`` runs the whole pinned matrix (both models,
cold + warm repeats) against the loopback mock with no EXO server, model
download or power probe, and must emit schema-valid ``cl02-baseline/1``
records in the CL04 layout plus a ``matrix.json`` summary.
"""

from __future__ import annotations

import json

import pytest

from omarchy_cluster import baseline_matrix, exo_pair


def _run_dry(tmp_path, *extra: str) -> tuple[int, dict]:
    rc = baseline_matrix.main(["--dry-run", "--out-dir", str(tmp_path), *extra])
    return rc, json.loads((tmp_path / "matrix.json").read_text())


def test_dry_run_matrix_emits_full_layout(tmp_path) -> None:
    rc, matrix = _run_dry(tmp_path, "--repeats", "2")
    assert rc == 0
    assert matrix["schema"] == baseline_matrix.MATRIX_SCHEMA_VERSION == "cl02-matrix/1"
    assert matrix["dry_run"] is True
    assert matrix["errors"] == []
    assert sorted(matrix["models"]) == ["llama8b", "qwen17b"]

    run_files = sorted(tmp_path.glob("**/run.json"))
    assert len(run_files) == 2 * (1 + 2)  # per model: cold + 2 warm
    for run_file in run_files:
        assert exo_pair.validate_cl02_record(json.loads(run_file.read_text())) == []

    assert (tmp_path / "llama8b" / "run.json").is_file()
    assert (tmp_path / "llama8b" / "exo-pair-details.json").is_file()
    assert (tmp_path / "llama8b-warm" / "repeat-1" / "run.json").is_file()
    assert (tmp_path / "llama8b-warm" / "repeat-2" / "run.json").is_file()
    assert (tmp_path / "qwen17b" / "run.json").is_file()
    assert (tmp_path / "qwen17b-warm" / "repeat-2" / "run.json").is_file()


def test_dry_run_matrix_marks_models_and_digests(tmp_path) -> None:
    rc, matrix = _run_dry(tmp_path, "--repeats", "1")
    assert rc == 0
    llama = matrix["models"]["llama8b"]
    assert llama["model"] == "Llama-3.1-8B-Q4"
    assert llama["digests_identical"] is True
    assert len(llama["warm_repeats"]) == 1
    qwen = matrix["models"]["qwen17b"]
    assert qwen["model"] == "Qwen3-1.7B-Q4"
    assert qwen["digests_identical"] is True


def test_model_subset_runs_only_that_model(tmp_path) -> None:
    rc, matrix = _run_dry(tmp_path, "--repeats", "0", "--models", "Qwen3-1.7B-Q4")
    assert rc == 0
    assert list(matrix["models"]) == ["qwen17b"]
    assert (tmp_path / "qwen17b" / "run.json").is_file()
    assert not (tmp_path / "llama8b").exists()


def test_digest_drift_across_runs_surfaces_in_errors(tmp_path, monkeypatch) -> None:
    real_run = exo_pair.run_exo_pair
    seen_llama = {"n": 0}

    def drifting(**kwargs):
        record, details = real_run(**kwargs)
        if kwargs.get("model_key") == "Llama-3.1-8B-Q4":
            seen_llama["n"] += 1
            if seen_llama["n"] > 1:
                record = dict(
                    record,
                    metrics=dict(record["metrics"], token_digest="f" * 16),
                )
        return record, details

    monkeypatch.setattr(exo_pair, "run_exo_pair", drifting)
    rc, matrix = _run_dry(tmp_path, "--repeats", "1", "--models", "Llama-3.1-8B-Q4")
    assert rc == 1
    assert matrix["models"]["llama8b"]["digests_identical"] is False
    assert matrix["errors"] == ["token_digest differs across cold/warm runs"]


def test_expected_digest_arg_validation() -> None:
    with pytest.raises(SystemExit):
        baseline_matrix._parse_expect_digests(["Llama-3.1-8B-Q4=nothex"])
    with pytest.raises(SystemExit):
        baseline_matrix._parse_expect_digests(["NoSuchModel=" + "0" * 16])
    assert baseline_matrix._parse_expect_digests(
        ["Llama-3.1-8B-Q4=" + "3cd8e00e67750471"]
    ) == {"Llama-3.1-8B-Q4": "3cd8e00e67750471"}


def test_matrix_records_all_eight_metrics(tmp_path) -> None:
    rc, _ = _run_dry(tmp_path, "--repeats", "0", "--models", "Llama-3.1-8B-Q4")
    assert rc == 0
    record = json.loads((tmp_path / "llama8b" / "run.json").read_text())
    assert sorted(record["metrics"]) == [
        "decode_tok_s",
        "energy_j",
        "errors",
        "generated_tokens",
        "lan_mbps",
        "power_avg_w",
        "power_source",
        "ram_peak_mb",
        "token_digest",
        "total_s",
        "ttft_s",
        "vram_peak_mb",
    ]
