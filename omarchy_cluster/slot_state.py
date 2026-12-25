"""Fork attention and recurrent caches at a completed token boundary.

The caller owns the model namespace and only captures after all layers have
completed and materialized their state. Never derive a shorter checkpoint by
trimming: the Gated DeltaNet convolution and recurrence cannot be rewound.
"""

from dataclasses import dataclass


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

    @classmethod
    def capture(cls, identity, tokens, cache, copy_array):
        """Retain an independent snapshot, or None if a layer is unsupported."""
        try:
            if isinstance(tokens, (str, bytes)):
                return None
            tokens, cache = tuple(tokens), tuple(cache)
            if not tokens or not cache or not all(_at_boundary(c, len(tokens)) for c in cache):
                return None
            cloned = tuple(_clone(c, copy_array) for c in cache)
            if not all(_at_boundary(c, len(tokens)) for c in cloned):
                return None
            return cls(identity, tokens, cloned)
        except Exception:  # unsupported cache or copier must not fail a request
            return None

    def fork(self, identity, prompt, copy_array):
        """Reuse only a strict prefix, leaving a prompt token for the logits."""
        try:
            n = len(self.tokens)
            if (identity is not self.identity or isinstance(prompt, (str, bytes))
                    or len(prompt) <= n or tuple(prompt[:n]) != self.tokens):
                return None
            cache = [_clone(c, copy_array) for c in self._cache]
            return cache if all(_at_boundary(c, n) for c in cache) else None
        except Exception:
            return None
