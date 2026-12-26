import numpy as np
import pytest

from omarchy_cluster.slot_state import SlotCheckpoint, SlotCheckpointCache


class KV:
    def __init__(self, keys, values, offset):
        self.keys, self.values, self.offset = keys, values, offset

    @property
    def state(self):
        return self.keys[:self.offset], self.values[:self.offset]

    @property
    def meta_state(self):
        return (str(self.offset),)

    @classmethod
    def from_state(cls, state, meta):
        return cls(*state, int(meta[0]))


class GDN:
    def __init__(self, state, meta):
        self.state, self.meta_state = state, meta

    def trim(self, _):
        pytest.fail("recurrent state must never be trimmed")

    @classmethod
    def from_state(cls, state, meta):
        return cls(state, meta)


class CacheList:
    def __init__(self, *caches):
        self.caches = caches

    @property
    def state(self):
        return [c.state for c in self.caches]

    @property
    def meta_state(self):
        return ([type(c).__name__ for c in self.caches], [c.meta_state for c in self.caches])

    @classmethod
    def from_state(cls, state, meta):
        return cls(*[KV.from_state(s, m) for name, s, m in zip(meta[0], state, meta[1]) if name == "KV"])


def hybrid():
    attn = CacheList(KV(np.arange(4), np.arange(4) + 10, 2),
                     KV(np.arange(4) + 20, np.arange(4) + 30, 2))
    gdn = GDN([np.array([1, 2, 3]), np.array([4, 5]), None], ["metadata"])
    return [attn, gdn]


def test_forks_preserve_both_attention_pairs_and_both_recurrent_arrays():
    model = object()
    source = hybrid()
    snapshot = SlotCheckpoint.capture(model, [11, 12], source, np.copy)
    assert snapshot.tokens == (11, 12)
    source[0].caches[0].keys[:] = 99
    source[1].state[0][:] = 99
    first = snapshot.fork(model, [11, 12, 13], np.copy)
    sibling = snapshot.fork(model, [11, 12, 14], np.copy)
    first[0].caches[1].values[:] = 99
    first[1].state[1][:] = 99
    first[1].meta_state[0] = "changed"
    for cache in (sibling, snapshot.fork(model, [11, 12, 15], np.copy)):
        kv, kv_alt = cache[0].caches
        assert kv.offset == kv_alt.offset == 2
        assert kv.keys.tolist() == [0, 1]
        assert kv.values.tolist() == [10, 11]
        assert kv_alt.keys.tolist() == [20, 21]
        assert kv_alt.values.tolist() == [30, 31]
        assert [a.tolist() for a in cache[1].state[:2]] == [[1, 2, 3], [4, 5]]
        assert cache[1].state[2] is None
        assert cache[1].meta_state == ["metadata"]


@pytest.mark.parametrize("prompt", [[], [11], [11, 12], [11, 0, 13], [0, 12, 13], "111213"])
def test_exact_strict_prefix_and_namespace_required(prompt):
    model = object()
    snapshot = SlotCheckpoint.capture(model, (11, 12), hybrid(), np.copy)
    assert snapshot.fork(model, prompt, np.copy) is None
    assert snapshot.fork(object(), [11, 12, 13], np.copy) is None


def test_rejects_partial_nested_attention_boundary():
    source = hybrid()
    source[0].caches[1].offset = 1  # halfway through a sliced forward
    assert SlotCheckpoint.capture(object(), [11, 12], source, np.copy) is None


def test_unsupported_cache_and_copy_are_all_or_nothing():
    model = object()
    assert SlotCheckpoint.capture(model, [], hybrid(), np.copy) is None
    assert SlotCheckpoint.capture(model, [11, 12], [], np.copy) is None
    assert SlotCheckpoint.capture(model, [11, 12], hybrid() + [object()], np.copy) is None
    assert SlotCheckpoint.capture(model, [11, 12], hybrid(), lambda x: x) is None
    snapshot = SlotCheckpoint.capture(model, [11, 12], hybrid(), np.copy)
    assert snapshot.fork(model, [11, 12, 13], lambda _: None) is None
    assert snapshot.fork(model, [11, 12, 13], np.copy) is not None


def _hybrid_at(offset):
    attn = CacheList(KV(np.arange(offset + 2), np.arange(offset + 2) + 10, offset),
                     KV(np.arange(offset + 2) + 20, np.arange(offset + 2) + 30, offset))
    gdn = GDN([np.array([offset, 2, 3]), np.array([4, offset]), None], ["meta"])
    return [attn, gdn]


def test_checkpoint_cache_prefers_longest_prefix_and_pins_hot_shared_entry():
    model = object()
    other = object()
    pool = SlotCheckpointCache(max_entries=3, max_prefix_tokens=512, min_shared_prefix=4)

    shared = list(range(10, 18))  # 8 tokens
    c_shared = SlotCheckpoint.capture(model, shared, _hybrid_at(8), np.copy)
    c_leaf1 = SlotCheckpoint.capture(model, shared + [101, 102], _hybrid_at(10), np.copy)
    c_leaf2 = SlotCheckpoint.capture(model, shared + [201, 202], _hybrid_at(10), np.copy)
    assert pool.put(c_shared)
    assert pool.put(c_leaf1)
    assert pool.put(c_leaf2)
    assert len(pool) == 3

    # Longest strict prefix wins.
    cache, offset = pool.fork(model, shared + [101, 102, 999], np.copy)
    assert offset == 10 and cache[0].caches[0].offset == 10
    # Cross-identity fork is rejected.
    assert pool.fork(other, shared + [101, 102, 999], np.copy) == (None, 0)

    # Touching shared as MRU before adding a new leaf evicts the coldest leaf, not shared.
    cache, offset = pool.fork(model, shared + [301], np.copy)
    assert offset == 8 and cache[0].caches[0].offset == 8
    c_leaf3 = SlotCheckpoint.capture(model, shared + [301, 302], _hybrid_at(10), np.copy)
    assert pool.put(c_leaf3)
    assert len(pool) == 3
    assert pool.fork(model, shared + [401], np.copy)[1] == 8
    assert pool.fork(model, shared + [201, 202, 999], np.copy)[1] == 8  # leaf2 evicted

    pool.clear()
    assert len(pool) == 0 and pool.latest is None


def test_prefix_search_matches_scalar_reference_at_each_divergence():
    from omarchy_cluster.slot_state import _extend_lcp

    head = tuple(range(1000, 1512))
    for boundary in range(513):
        same = tuple(int(str(token)) for token in head)
        for candidate in (same[:boundary], same[:boundary] + (0,) + same[boundary + 1:]):
            span = min(len(head), len(candidate))
            expected = next((i for i in range(span) if head[i] != candidate[i]), span)
            for best in (0, max(boundary - 1, 0), boundary, boundary + 1):
                if best < span:
                    assert _extend_lcp(head, candidate, best) == max(best, expected)


def test_checkpoint_cache_shared_split_discovers_lcp_without_trimming_gdn():
    model = object()
    other = object()
    pool = SlotCheckpointCache(max_entries=4, max_prefix_tokens=512, min_shared_prefix=8)

    # A pf2048 prompt remembers its first 512 token IDs without storing KV/GDN arrays.
    sys_prefix = list(range(100, 132))  # 32 tokens
    pf2048_a = sys_prefix + [500 + i for i in range(2016)]
    pf2048_b = sys_prefix + [9000 + i for i in range(2016)]
    pool.remember(model, pf2048_a)
    assert len(pool) == 0

    # A different model identity gets no split suggestion.
    assert pool.shared_split(other, pf2048_b, 0) is None
    # Same identity discovers the 32-token shared prefix boundary.
    assert pool.shared_split(model, pf2048_b, 0) == 32
    # Below min_shared_prefix (4 < 8) does not trigger a split.
    assert pool.shared_split(model, sys_prefix[:4] + [777] * 40, 0) is None
    # A prompt ending right after sys_prefix (len == 33) lets normal prompt[:-1] capture handle it.
    assert pool.shared_split(model, sys_prefix + [777], 0) is None

    # Once sys_prefix is cached, shared_split skips it and only splits if >= min_shared_prefix new tokens match.
    cp = SlotCheckpoint.capture(model, sys_prefix, _hybrid_at(32), np.copy)
    assert pool.put(cp)
    assert pool.shared_split(model, pf2048_b, offset=32) is None
    # Deeper branch: 12 new shared tokens past offset=32 triggers a split at 44.
    deep_a = sys_prefix + list(range(200, 212)) + [1, 2, 3]
    deep_b = sys_prefix + list(range(200, 212)) + [9, 8, 7]
    pool.remember(model, deep_a)
    assert pool.shared_split(model, deep_b, offset=32) == 44
    # A 512-token shared prefix between two pf2048 prompts hits the max_prefix_tokens cap cleanly.
    long_sys = list(range(1000, 1512))
    pool.remember(model, long_sys + [1] * 1536)
    assert pool.shared_split(model, long_sys + [2] * 1536, offset=0) == 512
