"""omarchy_cluster.vkprobe: the VkPhysicalDeviceProperties offsets are pinned through the real reader.

vkGetPhysicalDeviceProperties fills a VkPhysicalDeviceProperties, which has NO
sType and NO pNext (those belong to VkPhysicalDeviceProperties2). The C layout
on LP64, verified against the Vulkan header and a live call on a machine whose
deviceName holds "llvmpipe (LLVM 15.0.6, 256 bits)":

    VkPhysicalDeviceProperties: size 824
      apiVersion    at  0  (uint32)
      driverVersion at  4
      vendorID      at  8
      deviceID      at 12
      deviceType    at 16  (enum: 0 other, 1 integrated, 2 discrete, 3 cpu, 4 virtual)
      deviceName    at 20  (char[256], NUL-terminated)

A past change (#382, closed) read deviceType from 32 and the name from 36 --
the Properties2 offsets -- and put those wrong offsets back into vkprobe.py's
own constants, so the probe refused every real GPU. These tests drive the
module's actual read_device_properties(): a packed ctypes struct must decode
through it, and the 32/36 windows must provably land in name text.
"""
import ctypes
import struct

from omarchy_cluster import vkprobe


def _packed_props():
    """A VkPhysicalDeviceProperties-shaped struct packed like the driver fills it."""
    class Props(ctypes.Structure):
        _fields_ = [("apiVersion", ctypes.c_uint32),
                    ("driverVersion", ctypes.c_uint32),
                    ("vendorID", ctypes.c_uint32),
                    ("deviceID", ctypes.c_uint32),
                    ("deviceType", ctypes.c_int32),
                    ("deviceName", ctypes.c_char * 256)]

    return bytes(Props(apiVersion=1_000_000, driverVersion=2_000_000,
                       vendorID=0x1002, deviceID=0x747E,
                       deviceType=2, deviceName=b"AMD Radeon Graphics"))


def test_reader_decodes_type_and_name_from_a_packed_struct():
    device_type, name = vkprobe.read_device_properties(_packed_props())
    assert device_type == 2  # DISCRETE_GPU: the probe's accepted kind
    assert name == "AMD Radeon Graphics"


def test_reader_picks_the_gpu_type_out_of_several_candidates():
    # exactly the loop probe() runs: the first device whose decoded type is a
    # GPU kind is chosen, CPU (3) and other (0) are refused.
    props = _packed_props()
    candidates = []
    for override_type in (0, 3):  # VK_PHYSICAL_DEVICE_TYPE_OTHER, _CPU
        raw = bytearray(props)
        struct.pack_into("<i", raw, 16, override_type)
        candidates.append(raw)
    raw = bytearray(props)  # the discrete GPU last
    candidates.append(raw)
    chosen = next(r for r in candidates
                  if vkprobe.read_device_properties(r)[0] in vkprobe._GPU_TYPES)
    assert vkprobe.read_device_properties(chosen)[1] == "AMD Radeon Graphics"


def test_wrong_windows_read_name_text_not_type():
    # The regression (#382) read deviceType from 32..36 and the name from 36:
    # both windows sit inside deviceName text, which is why no GPU was found.
    props = _packed_props()
    wrong_type = struct.unpack_from("<I", props, 32)[0]
    assert wrong_type != 2  # not the packed deviceType: it is name padding bytes
    wrong_name = props[36:36 + 256].split(b"\0", 1)[0].decode(errors="replace")
    assert wrong_name == "ics"  # only the name's last 3 bytes survive the 36 cut
    device_type, name = vkprobe.read_device_properties(props)
    assert (device_type, name) == (2, "AMD Radeon Graphics")  # the real windows
