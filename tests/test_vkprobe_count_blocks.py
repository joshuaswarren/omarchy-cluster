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


def test_properties_offsets_match_the_c_layout():
    # The probe reads deviceType and deviceName out of a flat C struct by
    # byte offset. The offsets must match VkPhysicalDeviceProperties on
    # LP64: sType(4) + pad(4) + pNext(8) puts apiVersion at 16, so
    # deviceType sits at 32 and deviceName[256] at 36. Reading deviceType
    # from 16 would test apiVersion against the GPU-type enum and refuse
    # every real GPU; reading the name from 20 would prefix driver/vendor/
    # device-id bytes onto it. (These are the module's own constants, so a
    # regression to the old literals fails here instead of in the field.)
    s = b"\xff" * 1024
    assert vkprobe._PROPS_DEVICE_TYPE.stop - vkprobe._PROPS_DEVICE_TYPE.start == 4
    assert vkprobe._PROPS_DEVICE_TYPE.start == 32
    assert vkprobe._PROPS_DEVICE_NAME.start == 36
    assert vkprobe._PROPS_DEVICE_NAME.stop - vkprobe._PROPS_DEVICE_NAME.start == 256
    # the slices carve disjoint, adjacent, in-bounds windows
    assert vkprobe._PROPS_DEVICE_NAME.start >= vkprobe._PROPS_DEVICE_TYPE.stop
    assert vkprobe._PROPS_DEVICE_NAME.stop <= len(s)


def test_gpu_type_detection_reads_device_type_not_api_version():
    # a Vulkan 1.3 apiVersion (0x00403000) at offset 16 must not be mistaken
    # for a device type: the discrete-GPU code is 2.
    props = bytearray(1024)
    props[16:20] = ((1 << 22) | (3 << 12)).to_bytes(4, "little")  # apiVersion 1.3
    props[32:36] = (2).to_bytes(4, "little")                      # VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    props[36:36 + 256] = b"Apple M2 Max" + b"\0"
    assert int.from_bytes(bytes(props[vkprobe._PROPS_DEVICE_TYPE]), "little") == 2
    assert int.from_bytes(bytes(props[16:20]), "little") not in vkprobe._GPU_TYPES
    name = bytes(props[vkprobe._PROPS_DEVICE_NAME]).split(b"\0", 1)[0].decode(errors="replace")
    assert name == "Apple M2 Max"
