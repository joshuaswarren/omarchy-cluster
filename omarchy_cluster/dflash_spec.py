"""Shared constants for compact 3-layer DFlash2 edge-draft / hub-verify (workbook #76).

The edge host keeps a ~474 MiB FP8 drafter resident and streams tap activations
to a hub verifier over LAN or Thunderbolt. Conv projections and the candidate
selector stay in BF16/FP32 math even when the backbone is FP8-block quantized.
"""
from __future__ import annotations

import struct
from collections.abc import Iterable, Sequence

# Red Hat Inkling-2-Mini-speculator.dflash2-FP8 on-disk footprint (measured card).
DFLASH2_FP8_BYTES = 474 * 1024 * 1024

# Five verifier tap layers at H=2304 in bf16: 5 * 2304 * 2 ~= 23 KiB/token.
DEFAULT_HIDDEN_DIM = 2304
DEFAULT_TAP_LAYERS: tuple[int, ...] = (0, 41, 42, 47, 48)
TAP_BYTES_PER_TOKEN = len(DEFAULT_TAP_LAYERS) * DEFAULT_HIDDEN_DIM * 2

DEFAULT_BLOCK_SIZE = 8
DEFAULT_NUM_SPECULATIVE = 7

# Request bounds (edge /generate and hub /verify HTTP handlers).
MAX_MAX_TOKENS = 4096
MAX_BLOCK_SIZE = 128
MAX_HTTP_BODY_BYTES = 1 << 20
# Conservative JSON overhead for edge verify_body metadata (excludes tap_blob_b64).
_VERIFY_JSON_OVERHEAD = 320

# Modules that must not be FP8/INT4 (vllm#74266, Red Hat selective quant).
BF16_FP32_MATH_MODULES: tuple[str, ...] = (
    "conv.kernel_projection",
    "candidate_selector",
)

_WIRE_MAGIC = b"DFT1"
_WIRE_VERSION = 1
_WIRE_HEADER_BYTES = len(_WIRE_MAGIC) + 5 + 4  # magic + version/layers/hidden + n_pos


def parse_tap_layers(value: str | Sequence[int] | None) -> tuple[int, ...]:
    """Comma-separated layer ids or an explicit sequence."""
    if value is None:
        return DEFAULT_TAP_LAYERS
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        if not parts:
            return DEFAULT_TAP_LAYERS
        return tuple(int(p) for p in parts)
    return tuple(int(x) for x in value)


def tap_bytes_per_token(num_taps: int, hidden_dim: int = DEFAULT_HIDDEN_DIM) -> int:
    return int(num_taps) * int(hidden_dim) * 2


def expected_tap_bytes(
    num_positions: int,
    tap_layers: Sequence[int] | None = None,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
) -> int:
    """Payload lane bytes only (bf16 tap data); excludes DFT1 wire framing."""
    layers = tap_layers or DEFAULT_TAP_LAYERS
    return int(num_positions) * tap_bytes_per_token(len(layers), hidden_dim)


def wire_tap_blob_bytes(
    num_positions: int,
    tap_layers: Sequence[int] | None = None,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
) -> int:
    """Full on-wire blob size from pack_tap_blob (header + layer ids + payloads)."""
    layers = tap_layers or DEFAULT_TAP_LAYERS
    n_layers = len(layers)
    n_pos = int(num_positions)
    per_pos = n_layers * (2 + int(hidden_dim) * 2)
    return _WIRE_HEADER_BYTES + n_pos * per_pos


def estimate_verify_json_bytes(
    num_draft_tokens: int,
    tap_layers: Sequence[int] | None = None,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
) -> int:
    """Upper bound on POST /verify JSON size for one draft block."""
    n = int(num_draft_tokens)
    wire = wire_tap_blob_bytes(n, tap_layers, hidden_dim)
    b64_len = ((wire + 2) // 3) * 4
    return _VERIFY_JSON_OVERHEAD + b64_len + (6 * n)


def http_limited_max_block_size(
    tap_layers: Sequence[int] | None = None,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    max_body: int = MAX_HTTP_BODY_BYTES,
) -> int:
    """Largest block_size where one edge->hub /verify body fits max_body."""
    lo, hi = 2, MAX_BLOCK_SIZE
    best = 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if estimate_verify_json_bytes(mid - 1, tap_layers, hidden_dim) <= max_body:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def pack_tap_blob(
    taps_by_position: Sequence[Sequence[Sequence[int]]],
    tap_layers: Sequence[int],
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
) -> bytes:
    """Pack per-position tap vectors.

    Each inner sequence is one tap layer's bf16 payload as unsigned 16-bit
    values (already rounded). Length must equal hidden_dim."""
    layers = tuple(tap_layers)
    n_pos = len(taps_by_position)
    header = _WIRE_MAGIC + struct.pack("<BHH", _WIRE_VERSION, len(layers), hidden_dim)
    body = bytearray()
    for pos_vecs in taps_by_position:
        if len(pos_vecs) != len(layers):
            raise ValueError(
                f"position has {len(pos_vecs)} taps, expected {len(layers)}",
            )
        for layer_id, vec in zip(layers, pos_vecs):
            if len(vec) != hidden_dim:
                raise ValueError(
                    f"layer {layer_id} vec len {len(vec)} != hidden {hidden_dim}",
                )
            body += struct.pack("<H", int(layer_id))
            body += struct.pack("<" + "H" * hidden_dim, *vec)
    return header + struct.pack("<I", n_pos) + bytes(body)


def unpack_tap_blob(blob: bytes) -> tuple[tuple[int, ...], int, list[list[list[int]]]]:
    """Inverse of pack_tap_blob; returns (tap_layers, hidden_dim, taps_by_position)."""
    if len(blob) < _WIRE_HEADER_BYTES:
        raise ValueError("tap blob too short")
    if blob[: len(_WIRE_MAGIC)] != _WIRE_MAGIC:
        raise ValueError("bad tap magic")
    version, n_layers, hidden = struct.unpack_from("<BHH", blob, len(_WIRE_MAGIC))
    if version != _WIRE_VERSION:
        raise ValueError(f"unsupported tap wire version {version}")
    off = len(_WIRE_MAGIC) + 5
    (n_pos,) = struct.unpack_from("<I", blob, off)
    off += 4
    tap_layer_ids: list[int] = []
    taps: list[list[list[int]]] = []
    for _ in range(n_pos):
        pos_layers: list[list[int]] = []
        pos_layer_ids: list[int] = []
        for _ in range(n_layers):
            if off + 2 > len(blob):
                raise ValueError("truncated tap blob")
            (layer_id,) = struct.unpack_from("<H", blob, off)
            off += 2
            need = hidden * 2
            if off + need > len(blob):
                raise ValueError("truncated tap payload")
            vec = list(struct.unpack_from("<" + "H" * hidden, blob, off))
            off += need
            pos_layer_ids.append(layer_id)
            pos_layers.append(vec)
        if not tap_layer_ids:
            tap_layer_ids = pos_layer_ids
        elif pos_layer_ids != tap_layer_ids:
            raise ValueError("inconsistent tap layer ids across positions")
        taps.append(pos_layers)
    return tuple(tap_layer_ids), hidden, taps


def _bf16_module_match(name: str, keep: str) -> bool:
    if name == keep or name.endswith("." + keep):
        return True
    if name.startswith(keep + ".") or ("." + keep + ".") in name:
        return True
    return False


def validate_selective_quant(quantized_modules: Iterable[str]) -> list[str]:
    """Return bf16/fp32 modules incorrectly listed as quantized."""
    bad = []
    for name in quantized_modules:
        for keep in BF16_FP32_MATH_MODULES:
            if _bf16_module_match(name, keep):
                bad.append(name)
                break
    return bad
