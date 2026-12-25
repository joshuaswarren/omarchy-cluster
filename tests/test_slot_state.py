import numpy as np
import pytest

from omarchy_cluster.slot_state import SlotCheckpoint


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
