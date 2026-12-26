"""Fork attention and recurrent caches at a completed token boundary.

The caller owns the model namespace and only captures after all layers have
completed and materialized their state. Never derive a shorter checkpoint by
trimming: the Gated DeltaNet convolution and recurrence cannot be rewound.
"""

from dataclasses import dataclass
from typing import Callable


def _copy_state(value, copy_array):
    if isinstance(value, list):
        return [_copy_state(item, copy_array) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state(item, copy_array) for item in value)
    if value is None or isinstance(value, (int, float, str, bytes)):
        return value
    out = copy_array(value)
    if out is None or out is value:
        raise ValueError("cache copier did not produce an independent array")
    return out


def _clone(cache, copy_array):
    """mlx-lm's state round-trip includes cache metadata and nested CacheList."""
    state = _copy_state(cache.state, copy_array)
    meta = _copy_state(cache.meta_state, copy_array)
    clone = type(cache).from_state(state, meta)
    if type(clone) is not type(cache) or clone is cache:
        raise ValueError("cache factory did not produce a new cache of the same type")
    return clone


def make_mlx_cache_cloner():
    """Clone live MLX-LM cache handles without trimming spare KV capacity."""
    from mlx_lm.models.cache import CacheList, KVCache, QuantizedKVCache

    def clone(cache, copy_array):
        kind = type(cache)
        if kind is CacheList:
            return CacheList(*(clone(child, copy_array) for child in cache.caches))
        if kind is KVCache:
            out = KVCache()
        elif kind is QuantizedKVCache:
            out = QuantizedKVCache(group_size=cache.group_size, bits=cache.bits)
        else:
            # Recurrent state and unrecognized cache classes keep their
            # state/meta_state contract, with no assumptions about storage.
            return _clone(cache, copy_array)

        # .state is the serialization view up to offset, not the allocated
        # backing array. Round-tripping it makes the first append reallocate.
        out.keys = _copy_state(cache.keys, copy_array)
        out.values = _copy_state(cache.values, copy_array)
        out.offset = cache.offset
        out.step = cache.step
        return out

    return clone


def _at_boundary(cache, count):
    offset = getattr(cache, "offset", None)
    return ((offset is None or offset == count)
            and all(_at_boundary(child, count) for child in getattr(cache, "caches", ())))


@dataclass(frozen=True)
class SlotCheckpoint:
    """One model-local boundary; each compatible fork gets private cache handles."""

    identity: object
    tokens: tuple
    _cache: tuple
    _clone_cache: Callable = _clone

    @classmethod
    def capture(cls, identity, tokens, cache, copy_array, *, clone_cache=None):
        """Retain an independent snapshot, or None if a layer is unsupported."""
        try:
            if isinstance(tokens, (str, bytes)):
                return None
            tokens, cache = tuple(tokens), tuple(cache)
            if not tokens or not cache or not all(_at_boundary(c, len(tokens)) for c in cache):
                return None
            clone_cache = clone_cache if clone_cache is not None else _clone
            cloned = tuple(clone_cache(c, copy_array) for c in cache)
            if not all(_at_boundary(c, len(tokens)) for c in cloned):
                return None
            return cls(identity, tokens, cloned, clone_cache)
        except Exception:  # unsupported cache or copier must not fail a request
            return None

    def fork(self, identity, prompt, copy_array):
        """Reuse only a strict prefix, leaving a prompt token for the logits."""
        try:
            n = len(self.tokens)
            if (identity is not self.identity or isinstance(prompt, (str, bytes))
                    or len(prompt) <= n or tuple(prompt[:n]) != self.tokens):
                return None
            cache = [self._clone_cache(c, copy_array) for c in self._cache]
            return cache if all(_at_boundary(c, n) for c in cache) else None
        except Exception:
            return None
