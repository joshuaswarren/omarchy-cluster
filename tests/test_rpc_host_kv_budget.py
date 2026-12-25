"""Offline RPC placement checks for the gateway's resident KV budget."""

import pytest

from omarchy_cluster import llamacpp_engine as lce


def model(layers=3, layer_bytes=4, kv_per_token=2):
    return {
        "n_layer": layers,
        "layer_bytes": layer_bytes,
        "per_layer": [layer_bytes] * layers,
        "other_bytes": 0,
        "total_bytes": layers * layer_bytes,
        "kv_bytes_per_token_layer": kv_per_token,
    }


def test_automatic_placement_does_not_steal_the_host_kv_bytes_from_page_cache():
    # Two host layers fit only if they get no KV cache. Keep one instead
    # and use both RPC devices; no weights need paging with that assignment.
    result = lce.place(model(), [6, 6], host_cache=8, ctx_tokens=1)
    assert (result["host_layers"], result["host_bytes"], result["paged_bytes"]) == (1, 4, 0)
    assert result["weights"] == [1, 2]


@pytest.mark.parametrize(("host_cache", "paged"), [(12, 0), (8, 4), (4, 8)])
def test_fixed_host_split_reserves_kv_before_pricing_pageable_weights(host_cache, paged):
    result = lce.place(model(), [6], host_cache=host_cache, ctx_tokens=1, host_layers=2)
    assert result["host_layers"] == 2
    assert result["host_bytes"] == 8
    assert result["paged_bytes"] == paged
    assert result["weights"] == [2]


def test_fixed_host_split_rejects_more_kv_than_ram_even_if_all_weights_can_page():
    with pytest.raises(ValueError, match="host KV cache"):
        lce.place(model(), [6], host_cache=3, ctx_tokens=1, host_layers=2)


def test_automatic_split_refuses_when_neither_host_kv_nor_rpc_layers_fit():
    with pytest.raises(ValueError, match="no device order fits"):
        lce.place(model(), [6], host_cache=3, ctx_tokens=1)


@pytest.mark.parametrize("host_layers", [-1, 4, 1.5, True])
def test_fixed_host_layer_count_must_name_a_model_prefix(host_layers):
    with pytest.raises(ValueError, match="--host-layers"):
        lce.place(model(), [20], host_cache=20, ctx_tokens=1, host_layers=host_layers)


def test_no_host_kv_is_charged_when_all_layers_fit_on_devices():
    result = lce.place(model(), [18], host_cache=0, ctx_tokens=1)
    assert (result["host_layers"], result["host_bytes"], result["paged_bytes"]) == (0, 0, 0)
    assert result["weights"] == [4]


def test_host_split_distinguishes_sliding_window_from_full_attention_kv():
    info = model(layers=2, layer_bytes=400)
    info.update(swa_window=1, swa_layers=[True, False])
    short_kv = (lce.SWA_SLOTS + lce.SWA_UBATCH) * 2
    result = lce.place(info, [2500], host_cache=short_kv, ctx_tokens=1024, host_layers=1)
    assert result["paged_bytes"] == 400
    info["swa_layers"].reverse()
    with pytest.raises(ValueError, match="host KV cache"):
        lce.place(info, [2500], host_cache=short_kv, ctx_tokens=1024, host_layers=1)
