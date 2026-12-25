"""bits_per_weight refuses malformed quantization configs instead of crashing
or pricing experts free (group_size 0 / non-positive bits)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from omarchy_cluster.planner import bits_per_weight, expert_shape


def _cfg(q):
    cfg = {
        "model_type": "qwen3_moe",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 4,
    }
    if q is not None:
        cfg["quantization"] = q
    return cfg


def test_mx_format_default_pricing():
    assert bits_per_weight(_cfg({"mode": "mxfp4"})) == 4 + 8 / 32


def test_mx_format_respects_supplied_bits_and_group():
    assert bits_per_weight(_cfg({"mode": "mxfp4", "bits": 3, "group_size": 64})) == 3 + 8 / 64


def test_affine_bits_and_group():
    assert bits_per_weight(_cfg({"bits": 4, "group_size": 32})) == 4 + 32 / 32


def test_no_quantization_is_bf16():
    assert bits_per_weight(_cfg(None)) == 16


def test_zero_group_size_refused_by_name():
    with pytest.raises(ValueError, match="group_size"):
        bits_per_weight(_cfg({"mode": "mxfp4", "group_size": 0}))


def test_negative_group_size_refused():
    with pytest.raises(ValueError, match="group_size"):
        bits_per_weight(_cfg({"mode": "mxfp8", "group_size": -32}))


def test_zero_bits_refused_by_name():
    with pytest.raises(ValueError, match=r"\bbits\b"):
        bits_per_weight(_cfg({"bits": 0, "group_size": 32}))


def test_negative_bits_refused():
    with pytest.raises(ValueError, match=r"\bbits\b"):
        bits_per_weight(_cfg({"mode": "mxfp4", "bits": -4}))


def test_expert_shape_surfaces_the_refusal():
    with pytest.raises(ValueError, match="group_size"):
        expert_shape(_cfg({"mode": "mxfp4", "group_size": 0}))


def test_expert_shape_prices_valid_mx_config():
    experts, top_k, expert_bytes, moe_layers = expert_shape(
        _cfg({"mode": "mxfp4"}))
    assert (experts, top_k, moe_layers) == (8, 2, 4)
    assert expert_bytes > 0


def test_nan_bits_refused():
    with pytest.raises(ValueError, match=r"\bbits\b"):
        bits_per_weight(_cfg({"bits": float("nan"), "group_size": 32}))


def test_infinite_bits_refused():
    with pytest.raises(ValueError, match=r"\bbits\b"):
        bits_per_weight(_cfg({"bits": float("inf"), "group_size": 32}))


def test_infinite_group_size_refused():
    with pytest.raises(ValueError, match="group_size"):
        bits_per_weight(_cfg({"mode": "mxfp4", "group_size": float("inf")}))
