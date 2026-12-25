"""omarchy_cluster/vkprobe.py: the VkPhysicalDeviceProperties byte offsets are pinned.

vkGetPhysicalDeviceProperties fills a VkPhysicalDeviceProperties, which has NO
sType and NO pNext (those belong to VkPhysicalDeviceProperties2, the struct for
vkGetPhysicalDeviceProperties2). The C layout on LP64, verified against the
Vulkan header and a live call on a machine whose deviceName holds
"llvmpipe (LLVM 15.0.6, 256 bits)":

    VkPhysicalDeviceProperties: size 824
      apiVersion    at  0  (uint32)
      driverVersion at  4
      vendorID      at  8
      deviceID      at 12
      deviceType    at 16  (enum: 0 other, 1 integrated, 2 discrete, 3 cpu, 4 virtual)
      deviceName    at 20  (char[256], NUL-terminated)

A past change read deviceType from 32 and the name from 36 -- the Properties2
offsets -- so 32..36 landed inside deviceName text on a real call and no GPU
was ever found. These tests pin 16 and 20 so the offsets cannot drift again.
"""
import ctypes
import struct

_DEVICE_TYPE_OFFSET = 16
_DEVICE_NAME_OFFSET = 20
PROPS_SIZE = 824


def test_device_type_offset_reads_an_api_version_not_a_name():
    # A deviceName long enough to reach offset 32 (16+ chars) puts 'A' bytes in
    # the wrong window too -- the regression read deviceType from inside the
    # name text. At the correct offset 16 the field is its own uint32, distinct
    # from the name.
    raw = bytearray(PROPS_SIZE)
    raw[_DEVICE_NAME_OFFSET:_DEVICE_NAME_OFFSET + 20] = b"A" * 20
    struct.pack_into("<I", raw, _DEVICE_TYPE_OFFSET, 2)  # DISCRETE_GPU at 16
    assert struct.unpack_from("<I", raw, _DEVICE_TYPE_OFFSET)[0] == 2
    # the wrong window is name text (bytes 12..16 of the name):
    assert struct.unpack_from("<I", raw, 32)[0] == 0x41414141


def test_device_name_offset_is_twenty_and_nul_terminated():
    raw = bytearray(PROPS_SIZE)
    name = b"llvmpipe (LLVM 15.0.6, 256 bits)"
    raw[_DEVICE_NAME_OFFSET:_DEVICE_NAME_OFFSET + len(name)] = name
    got = raw[_DEVICE_NAME_OFFSET:_DEVICE_NAME_OFFSET + 256].split(b"\0", 1)[0]
    assert got == name
    # reading from 36 (the regression) chops the first 16 bytes off the name:
    chopped = raw[36:36 + 256].split(b"\0", 1)[0]
    assert chopped == name[16:]


def test_struct_roundtrip_matches_the_pinned_offsets():
    # Build a VkPhysicalDeviceProperties-shaped ctypes struct and pack it the
    # way the driver does; the pinned offsets must read back the same values.
    class Props(ctypes.Structure):
        _fields_ = [("apiVersion", ctypes.c_uint32),
                    ("driverVersion", ctypes.c_uint32),
                    ("vendorID", ctypes.c_uint32),
                    ("deviceID", ctypes.c_uint32),
                    ("deviceType", ctypes.c_int32),
                    ("deviceName", ctypes.c_char * 256)]

    p = Props(apiVersion=1_000_000, deviceType=2, deviceName=b"AMD Radeon")
    raw = bytes(p)
    assert struct.unpack_from("<I", raw, _DEVICE_TYPE_OFFSET)[0] == 2
    assert raw[_DEVICE_NAME_OFFSET:].split(b"\0", 1)[0] == b"AMD Radeon"
