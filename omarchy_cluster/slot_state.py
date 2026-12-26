"""Fork attention and recurrent caches at a completed token boundary.

The caller owns the model namespace and only captures after all layers have
completed and materialized their state. Never derive a shorter checkpoint by
trimming: the Gated DeltaNet convolution and recurrence cannot be rewound.
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

DEFAULT_CHECKPOINT_SLOTS = 4
DEFAULT_MAX_PREFIX_TOKENS = 512
MIN_SHARED_PREFIX_TOKENS = 16


def _extend_lcp(a, b, best):
    """Improve `best` if these token tuples (both longer than it) agree further."""
    lo = best + 1
    if a[:lo] != b[:lo]:
        return best
    hi = min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        # Compare whole blocks in tuple equality; never rescan the part we
        # already know matches. The remaining interval halves each probe.
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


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


class SlotCheckpointCache:
    """Bounded LRU store of model-local hybrid KV+GDN checkpoints.

    Supports longest-strict-prefix lookup across concurrent or alternating
    slots and forward-only shared-prefix boundary discovery (without ever
    trimming Gated DeltaNet recurrent state).
    """

    def __init__(self, max_entries=DEFAULT_CHECKPOINT_SLOTS,
                 max_prefix_tokens=DEFAULT_MAX_PREFIX_TOKENS,
                 min_shared_prefix=MIN_SHARED_PREFIX_TOKENS):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        if type(max_prefix_tokens) is not int or max_prefix_tokens < 1:
            raise ValueError("max_prefix_tokens must be a positive integer")
        if type(min_shared_prefix) is not int or min_shared_prefix < 1:
            raise ValueError("min_shared_prefix must be a positive integer")
        self.max_entries = max_entries
        self.max_prefix_tokens = max_prefix_tokens
        self.min_shared_prefix = min_shared_prefix
        self._max_recent = max(8, 2 * max_entries)
        self._entries = OrderedDict()
        self._recent = OrderedDict()

    def __len__(self):
        return len(self._entries)

    @property
    def latest(self):
        return next(reversed(self._entries.values())) if self._entries else None

    def clear(self):
        self._entries.clear()
        self._recent.clear()

    def _record_prefix(self, identity, prefix):
        key = (id(identity), prefix)
        self._recent[key] = identity
        self._recent.move_to_end(key)
        while len(self._recent) > self._max_recent:
            self._recent.popitem(last=False)

    def remember(self, identity, prompt):
        """Track the token prefix (up to max_prefix_tokens) of a seen prompt."""
        if isinstance(prompt, (str, bytes)):
            return
        try:
            n = len(prompt)
        except TypeError:
            return
        if n < 2:
            return
        prefix = tuple(prompt[:min(n - 1, self.max_prefix_tokens)])
        if prefix:
            self._record_prefix(identity, prefix)

    def put(self, checkpoint):
        """Retain an independent checkpoint under LRU eviction."""
        if not isinstance(checkpoint, SlotCheckpoint):
            return False
        if len(checkpoint.tokens) > self.max_prefix_tokens:
            return False
        key = (id(checkpoint.identity), checkpoint.tokens)
        self._entries[key] = checkpoint
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._record_prefix(checkpoint.identity, checkpoint.tokens)
        return True

    def fork(self, identity, prompt, copy_array):
        """Fork the longest matching strict prefix checkpoint, or (None, 0)."""
        if isinstance(prompt, (str, bytes)) or not self._entries:
            return None, 0
        try:
            prompt_t = tuple(prompt)
        except TypeError:
            return None, 0
        plen = len(prompt_t)
        ident_id = id(identity)
        matches = [
            (key, cp) for key, cp in self._entries.items()
            if key[0] == ident_id and cp.identity is identity
            and len(cp.tokens) < plen and prompt_t[:len(cp.tokens)] == cp.tokens
        ]
        matches.sort(key=lambda item: len(item[1].tokens), reverse=True)
        for key, cp in matches:
            cache = cp.fork(identity, prompt_t, copy_array)
            if cache is not None:
                self._entries.move_to_end(key)
                return cache, len(cp.tokens)
        return None, 0

    def shared_split(self, identity, prompt, offset=0):
        """Return a forward capture split point when prompt shares a >=min_shared_prefix
        new prefix with a cached or recently seen prompt on the same identity."""
        if isinstance(prompt, (str, bytes)):
            return None
        try:
            last_boundary = len(prompt) - 1
        except TypeError:
            return None
        limit = min(last_boundary, self.max_prefix_tokens)
        if limit <= offset:
            return None
        head = tuple(prompt[:limit])
        ident_id = id(identity)
        best = 0
        for key, cp in self._entries.items():
            if key[0] == ident_id and cp.identity is identity and len(cp.tokens) > best:
                best = _extend_lcp(head, cp.tokens, best)
                if best == limit:
                    break
        if best < limit:
            for (rec_id, prefix), ident in self._recent.items():
                if rec_id == ident_id and ident is identity and len(prefix) > best:
                    best = _extend_lcp(head, prefix, best)
                    if best == limit:
                        break
        if (best - offset < self.min_shared_prefix
                or best >= last_boundary
                or best > self.max_prefix_tokens):
            return None
        existing = self._entries.get((ident_id, head[:best]))
        if existing is not None and existing.identity is identity:
            return None
        return best
