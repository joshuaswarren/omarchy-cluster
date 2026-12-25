"""Keep GGUF sliding-attention head widths in the RPC KV budget."""

import struct

import pytest

from omarchy_cluster import llamacpp_engine as lce


CONTEXT = 4096
WINDOW = 128
SHORT_CONTEXT = WINDOW * lce.SWA_SLOTS + lce.SWA_UBATCH
FULL_PER_TOKEN = 2 * (64 + 32) * 2


def _gguf(path, *, fields=None, pattern=(True, False)):
    """Tiny GGUF header with one 32-byte tensor per layer; no model load."""
    arch = "fixture"
    pack = struct.pack

    def string(s):
        data = s.encode()
        return pack("<Q", len(data)) + data

    attn = {
        "head_count": 4, "head_count_kv": 2, "key_length": 64,
        "value_length": 32, "sliding_window": WINDOW, **(fields or {}),
    }
    entries = [("general.architecture", 8, string(arch)),
               (f"{arch}.block_count", 4, pack("<I", 2)),
               (f"{arch}.embedding_length", 4, pack("<I", 256))]
    entries += [(f"{arch}.attention.{name}", 4, pack("<I", value)) for name, value in attn.items()]
    if pattern is not None:
        entries.append((f"{arch}.attention.sliding_window_pattern", 9,
                        pack("<IQ", 7, len(pattern)) + bytes(pattern)))
    data = b"GGUF" + pack("<IQQ", 3, 2, len(entries))
    data += b"".join(string(key) + pack("<I", kind) + raw for key, kind, raw in entries)
    for layer in range(2):
        data += string(f"blk.{layer}.attn_q.weight") + pack("<IQIQ", 1, 8, 0, 32 * layer)
    path.write_bytes(data + bytes(-len(data) % 32 + 64))
    return lce.gguf_info(str(path))


@pytest.mark.parametrize(("fields", "dims"), [
    ({"key_length_swa": 128, "value_length_swa": 64}, (128, 64)),
    ({"key_length_swa": 16}, (16, 32)),
    ({"value_length_swa": 8}, (64, 8)),
    ({}, (64, 32)),
])
def test_swa_overrides_apply_only_to_window_layers(tmp_path, fields, dims):
    info = _gguf(tmp_path / "tiny.gguf", fields=fields)
    assert info["per_layer"] == [32, 32]
    assert info["kv_bytes_per_token_layer"] == FULL_PER_TOKEN
    swa_per_token = 2 * sum(dims) * 2
    assert lce.layer_kv_bytes(info, CONTEXT) == [swa_per_token * SHORT_CONTEXT, FULL_PER_TOKEN * CONTEXT]
    assert lce.layer_kv_bytes(info, 16) == [swa_per_token * 16, FULL_PER_TOKEN * 16]


def test_rpc_placement_cannot_borrow_from_wider_resident_swa_kv(tmp_path):
    info = _gguf(tmp_path / "tiny.gguf", fields={"key_length_swa": 128, "value_length_swa": 64})
    remote = [32 + FULL_PER_TOKEN * CONTEXT]
    swa_kv = 2 * (128 + 64) * 2 * SHORT_CONTEXT
    with pytest.raises(ValueError, match="host KV cache"):
        lce.place(info, remote, host_cache=swa_kv - 1, ctx_tokens=CONTEXT, host_layers=1)
    fit = lce.place(info, remote, host_cache=swa_kv, ctx_tokens=CONTEXT, host_layers=1)
    assert (fit["host_layers"], fit["paged_bytes"], fit["weights"]) == (1, 32, [2])


def test_remote_split_reserves_the_same_swa_width(tmp_path):
    info = _gguf(tmp_path / "tiny.gguf", fields={"key_length_swa": 128, "value_length_swa": 64})
    sliding = 32 + 2 * (128 + 64) * 2 * SHORT_CONTEXT
    full = 32 + FULL_PER_TOKEN * CONTEXT
    with pytest.raises(ValueError, match="does not fit the RPC devices"):
        lce.tensor_split(info, [sliding - 1, full], CONTEXT)
    assert lce.tensor_split(info, [sliding, full], CONTEXT) == [1, 2]


@pytest.mark.parametrize("pattern", [None, (True,)])
def test_unknown_pattern_reserves_the_larger_geometry_at_full_context(tmp_path, pattern):
    info = _gguf(tmp_path / "tiny.gguf", fields={"key_length_swa": 128}, pattern=pattern)
    assert lce.layer_kv_bytes(info, CONTEXT) == [2 * (128 + 32) * 2 * CONTEXT] * 2


def test_explicit_zero_swa_width_is_not_a_free_cache(tmp_path):
    with pytest.raises(ValueError, match="attention.key_length_swa"):
        _gguf(tmp_path / "tiny.gguf", fields={"key_length_swa": 0})
