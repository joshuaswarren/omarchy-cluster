"""vkprobe's pure parts: count_blocks refuses a max_blocks of 0 (nothing is
measured, yet a 0-byte cap with stopped_at_limit=True would claim the driver
refused it) and frees every allocated block even when one alloc raises. No
libvulkan, no GPU."""

import pytest

from omarchy_cluster import vkprobe


def test_zero_blocks_is_refused_by_name():
    with pytest.raises(ValueError, match="at least 1"):
        vkprobe.count_blocks(lambda: None, lambda h: None, 0)
    with pytest.raises(ValueError, match="at least 1"):
        vkprobe.count_blocks(lambda: None, lambda h: None, -3)


def test_blocks_count_until_refused():
    handles = iter([1, 2, 3])
    freed = []
    got = vkprobe.count_blocks(lambda: next(handles, None),
                               lambda h: freed.append(h), 8)
    assert got == 3
    assert sorted(freed) == [1, 2, 3]


def test_blocks_stop_at_the_limit():
    got = vkprobe.count_blocks(lambda: 1, lambda h: None, 4)
    assert got == 4


def test_every_block_is_freed_when_an_alloc_raises():
    state = {"n": 0}

    def alloc():
        if state["n"] >= 2:
            raise OSError("driver exploded mid-probe")
        state["n"] += 1
        return state["n"]

    with pytest.raises(OSError):
        vkprobe.count_blocks(alloc, lambda h: state.setdefault("freed", []).append(h), 8)
    assert sorted(state.get("freed", [])) == [1, 2]
