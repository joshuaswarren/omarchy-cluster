"""Node facts: OS, chip, unified memory, GPU backend, free memory, interfaces."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess

from . import AGENT_VERSION

# Apple Silicon device-tree target codes -> marketing names (Linux SoC naming).
CHIP_NAMES = {
    "t8103": "Apple M1",
    "t6000": "Apple M1 Pro",
    "t6001": "Apple M1 Max",
    "t6002": "Apple M1 Ultra",
    "t6020": "Apple M2 Pro",
    "t6021": "Apple M2 Max",
    "t6022": "Apple M2 Ultra",
    "t6030": "Apple M3 Pro",
    "t6031": "Apple M3 Max",
    "t6034": "Apple M3 Max",
    "t8132": "Apple M4",
    "t6040": "Apple M4 Pro",
    "t6041": "Apple M4 Max",
    "t6042": "Apple M4 Ultra",
    "t8142": "Apple M5",
    "t6050": "Apple M5 Max",
    "t8152": "Apple M6",
}

# MCDMA (RDMA transport, github.com/ashhart/MCDMA) detection inputs.
IB_ROOT = "/sys/class/infiniband"
MCDMA_PEER = "~/.local/libexec/mcdma"
SOFT_IB_PREFIXES = ("rxe", "siw")


def _run(cmd, timeout=6):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _apple_chip_code():
    try:
        raw = open("/proc/device-tree/compatible", "rb").read().decode("utf-8", "replace")
    except OSError:
        return None
    for part in raw.split("\x00"):
        m = re.fullmatch(r"apple,t(\d+)", part.strip())
        if m:
            return "t" + m.group(1)
    return None


def _is_apple_silicon_linux():
    return platform.system() == "Linux" and _apple_chip_code() is not None


def _is_unified_nvidia_linux():
    """True for unified-memory NVIDIA Linux SoCs (e.g. DGX Spark / GB10), where GPU and CPU share system RAM."""
    if platform.system() != "Linux" or not shutil.which("nvidia-smi"):
        return False
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return False
    return all(
        "GB10" in ln.upper() or "[N/A]" in ln or "NOT SUPPORTED" in ln.upper()
        for ln in lines
    )


def _is_unified_memory():
    return platform.system() == "Darwin" or _is_apple_silicon_linux() or _is_unified_nvidia_linux()


def perf_cores(cpu_root="/sys/devices/system/cpu"):
    """Number of the fastest CPU cores, the default llama.cpp thread count. One slow core in an
    OpenMP team holds every op back: on an M1 Max, decode with 2 threads ran 37.7 tok/s on two
    performance cores and 24.0 with one efficiency core in the pair. Linux: CPUs at the highest
    cpu_capacity. macOS: hw.perflevel0.physicalcpu. Falls back to every CPU."""
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]).strip()
        return int(out) if out.isdigit() and int(out) > 0 else (os.cpu_count() or 4)
    caps = []
    try:
        for name in os.listdir(cpu_root):
            if re.fullmatch(r"cpu\d+", name):
                with open(os.path.join(cpu_root, name, "cpu_capacity")) as f:
                    caps.append(int(f.read()))
    except (OSError, ValueError):
        caps = []
    return caps.count(max(caps)) if caps else (os.cpu_count() or 4)


def chip():
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        return out or platform.machine()
    code = _apple_chip_code()
    if code:
        return CHIP_NAMES.get(code, "Apple " + code.upper())
    for line in _run(["lscpu"]).splitlines():
        if line.startswith("Model name:"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def os_name():
    if platform.system() == "Darwin":
        return "macOS " + (platform.mac_ver()[0] or platform.release())
    pretty = ""
    try:
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME="):
                pretty = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return pretty or platform.system() + " " + platform.release()


def memory_total_bytes():
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"]).strip()
        return int(out) if out.isdigit() else 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def memory_free_bytes():
    if platform.system() == "Darwin":
        pagesize = int(_run(["sysctl", "-n", "hw.pagesize"]).strip() or "16384")
        free = inactive = 0
        for line in _run(["vm_stat"]).splitlines():
            if line.startswith("Pages free:"):
                free = int(line.split()[-1].rstrip("."))
            elif line.startswith("Pages inactive:"):
                inactive = int(line.split()[-1].rstrip("."))
        return (free + inactive) * pagesize
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def gpu_client_budget_bytes(drm_root="/sys/class/drm"):
    """Bytes this process may still commit on the GPU, or None where no per-client limit applies (macOS, NVIDIA,
    a kernel without the gpu_memory file). The linux-aurora kernel refuses a Honeykrisp client's allocation once
    it holds client_limit bytes even when MemAvailable is larger (VK_ERROR_OUT_OF_DEVICE_MEMORY), so a budget is
    the limit less what the process already holds (user_committed). client_limit 0 means the kernel sets no limit;
    a render node without the file belongs to another driver, so the scan goes on."""
    try:
        nodes = sorted(os.listdir(drm_root))
    except OSError:
        return None
    for name in nodes:
        if not name.startswith("renderD"):
            continue
        try:
            with open(os.path.join(drm_root, name, "device", "gpu_memory")) as f:
                values = {k: v.strip() for k, _, v in (line.partition(" ") for line in f)}
        except OSError:
            continue
        limit = values.get("client_limit", "")
        if not limit.isdigit() or int(limit) == 0:
            continue
        held = values.get("user_committed", "0")
        return max(int(limit) - (int(held) if held.isdigit() else 0), 0)
    return None


def vulkan_heap_budget_bytes(fraction=0.85):
    """Bytes the loaded MLX device heap can hold, or None. A Vulkan ICD may expose a heap well below MemAvailable
    (the M2 Max system ICD: 62 GiB of 94 GB; the allocator refused at ~91 percent of it, 2026-12-07), and
    HK_SYSMEM does not move that ICD's heap. Read only when mlx.core is already loaded: the rank has it, the
    agent must never import it."""
    import sys
    mx = sys.modules.get("mlx.core")
    info = getattr(mx, "device_info", None)
    if info is None:
        return None
    try:
        total = int(info().get("total_memory") or 0)
    except Exception:  # noqa: BLE001 - a backend without device_info keeps the other limits
        return None
    return int(total * fraction) if total > 0 else None


def memory_budget_bytes():
    """Free memory a GPU allocation may actually use: MemAvailable, or less where the kernel caps one client's
    GPU memory below it (gpu_client_budget_bytes), the loaded device heap is smaller (vulkan_heap_budget_bytes), or
    OMARCHY_MEMORY_BUDGET_BYTES names this rank's share of a node it shares with another rank.
    The rank budgets layers and streamed experts against this."""
    limits = [memory_free_bytes(), gpu_client_budget_bytes(), vulkan_heap_budget_bytes()]
    explicit = os.environ.get("OMARCHY_MEMORY_BUDGET_BYTES", "").strip()
    if explicit.isdecimal():
        limits.append(int(explicit))
    return min(b for b in limits if b is not None)


def gpu_backend():
    """metal on macOS; on Linux: cuda (NVIDIA), vulkan (any ICD), else none."""
    if platform.system() == "Darwin":
        return "metal"
    if shutil.which("nvidia-smi"):
        return "cuda"
    try:
        if any(f.endswith(".json") for f in os.listdir("/usr/share/vulkan/icd.d")):
            return "vulkan"
    except OSError:
        pass
    return "none"


def boot_id():
    if platform.system() == "Darwin":
        return _run(["sysctl", "-n", "kern.boottime"]).strip()
    try:
        return open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError:
        return ""


def _prefix_from_netmask_hex(hexstr):
    try:
        return bin(int(hexstr, 16)).count("1")
    except ValueError:
        return 0


def _linux_thunderbolt(name, net_root="/sys/class/net"):
    """True for a thunderbolt-net interface: its device sits on the thunderbolt bus."""
    if name.startswith("thunderbolt"):
        return True
    bus = os.path.realpath(os.path.join(net_root, name, "device", "subsystem"))
    return os.path.basename(bus) == "thunderbolt"


def _linux_tb_peer(name, net_root="/sys/class/net"):
    """The Thunderbolt bus device a thunderbolt-net interface sits on ("2-1": the entry of the machine at the
    other end of that cable in ``thunderbolt_bus()["peers"]``), or None when sysfs does not say. The interface's
    device is a service of that bus device ("2-1.0" under "2-1"); it is what ties an interface, and so its
    addresses, to one cable on a machine that has several."""
    service = os.path.realpath(os.path.join(net_root, name, "device"))
    if os.path.basename(os.path.realpath(os.path.join(service, "subsystem"))) != "thunderbolt":
        return None
    port = os.path.basename(os.path.dirname(service))
    return port if port and os.path.basename(service).startswith(port + ".") else None


def _read_text(path):
    """File content, or "" when it cannot be read (empty GID slots raise OSError)."""
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _linux_rdma_netdevs(ib_root=IB_ROOT):
    """Network interfaces behind an ACTIVE hardware RDMA port (Soft-RoCE and siw excluded)."""
    names = set()
    try:
        devs = sorted(os.listdir(ib_root))
    except OSError:
        return names
    for dev in devs:
        if dev.startswith(SOFT_IB_PREFIXES):
            continue
        ports = os.path.join(ib_root, dev, "ports")
        for port in sorted(os.listdir(ports)) if os.path.isdir(ports) else []:
            if "ACTIVE" not in _read_text(os.path.join(ports, port, "state")):
                continue
            gids = os.path.join(ports, port, "gid_attrs", "ndevs")
            for gid in sorted(os.listdir(gids)) if os.path.isdir(gids) else []:
                names.add(_read_text(os.path.join(gids, gid)).strip())
    names.discard("")
    return names


def _linux_interfaces():
    out = _run(["ip", "-j", "addr"])
    try:
        data = json.loads(out)
    except ValueError:
        return []
    result = []
    rdma = _linux_rdma_netdevs()
    for dev in data:
        name = dev.get("ifname", "")
        if name in ("lo", ""):
            continue
        ips = [
            {"ip": a["local"], "prefix": int(a.get("prefixlen", 0))}
            for a in dev.get("addr_info", [])
            if a.get("family") == "inet"
        ]
        if not ips:
            continue
        speed = None
        try:
            s = open("/sys/class/net/%s/speed" % name).read().strip()
            if s.isdigit():
                speed = int(s)
        except OSError:
            pass
        result.append({
            "name": name,
            "ips": ips,
            "speed_mbps": speed,
            "wireless": os.path.isdir("/sys/class/net/%s/wireless" % name) or name.startswith("wl"),
            "thunderbolt": _linux_thunderbolt(name),
            "rdma": name in rdma,
        })
        port = _linux_tb_peer(name) if result[-1]["thunderbolt"] else None
        if port:
            result[-1]["tb_peer"] = port
    return result


def _mac_interfaces():
    ports = {}
    out = _run(["networksetup", "-listallhardwareports"])
    portname = ""
    for line in out.splitlines():
        if line.startswith("Hardware Port:"):
            portname = line.split(":", 1)[1].strip()
        elif line.startswith("Device:"):
            ports[line.split(":", 1)[1].strip()] = portname

    transport = mcdma()
    rdma = {d[len("rdma_"):] for d in transport["devices"]} if transport["available"] else set()
    out = _run(["ifconfig", "-a"])
    result = []
    cur = None
    info = None
    for line in out.splitlines() + ["\0"]:
        m = re.match(r"^(\S+?): flags=", line)
        if m or line == "\0":
            if info and info["ips"]:
                result.append(info)
            cur = m.group(1) if m else None
            info = {"name": cur, "ips": [], "speed_mbps": None,
                    "wireless": ports.get(cur) in ("Wi-Fi", "AirPort"),
                    "thunderbolt": ports.get(cur, "").startswith("Thunderbolt"),
                    "rdma": cur in rdma} if cur else None
            if cur == "lo0":
                cur, info = None, None
            continue
        if info is None:
            continue
        m = re.match(r"\s+inet (\d+\.\d+\.\d+\.\d+) netmask 0x([0-9a-fA-F]+)", line)
        if m:
            info["ips"].append({"ip": m.group(1), "prefix": _prefix_from_netmask_hex(m.group(2))})
            continue
        # "10Gbase-T" but "2500Base-T" and "100GBase-CR4": Apple spells it both ways (xnu bsd/net/if_media.h)
        m = re.search(r"media: (?:\S+ \()?(\d+)(\S*)base", line, re.I)
        if m and info["speed_mbps"] is None:
            mult = 1000 if "g" in (m.group(2) or "").lower() else 1
            info["speed_mbps"] = int(m.group(1)) * mult
    return result


def interfaces():
    if platform.system() == "Darwin":
        return _mac_interfaces()
    return _linux_interfaces()


def mcdma():
    """MCDMA (RDMA) on this node: {"available", "reason", "devices"}. Detection only.
    macOS: Apple Thunderbolt RDMA enabled (`rdma_ctl status`) with an rdma_en* interface.
    Linux: an ACTIVE port under /sys/class/infiniband and the MCDMA peer tool. "soft_transport" is true
    when every active device is a software provider (rxe Soft-RoCE, siw): a verbs run over it measures
    the kernel network stack, never an RDMA NIC, so its numbers must not be mixed with hardware ones."""
    if platform.system() == "Darwin":
        if not shutil.which("rdma_ctl"):
            return {"available": False, "reason": "no rdma_ctl", "devices": []}
        status = _run(["rdma_ctl", "status"]).strip() or "unknown"
        devs = [i for i in _run(["ifconfig", "-l"]).split() if i.startswith("rdma_en")]
        if status != "enabled":
            return {"available": False, "reason": "rdma_ctl status: %s" % status, "devices": devs}
        if not devs:
            return {"available": False, "reason": "rdma enabled but no rdma_en interface", "devices": []}
        return {"available": True, "reason": "rdma_ctl enabled", "devices": devs}
    try:
        names = sorted(os.listdir(IB_ROOT))
    except OSError:
        names = []
    if not names:
        return {"available": False, "reason": "no /sys/class/infiniband devices", "devices": []}
    active = []
    for d in names:
        ports = os.path.join(IB_ROOT, d, "ports")
        try:
            plist = sorted(os.listdir(ports))
        except OSError:
            continue
        for port in plist:
            try:
                with open(os.path.join(ports, port, "state")) as f:
                    if "ACTIVE" in f.read():
                        active.append("%s/%s" % (d, port))
            except OSError:
                pass
    if not active:
        return {"available": False, "reason": "no ACTIVE infiniband port", "devices": []}
    soft = all(a.startswith(SOFT_IB_PREFIXES) for a in active)
    if not os.access(os.path.expanduser(MCDMA_PEER), os.X_OK):
        return {"available": False, "reason": "no MCDMA peer tool at %s" % MCDMA_PEER, "devices": active,
                "soft_transport": soft}
    return {"available": True, "reason": "ACTIVE port and peer tool", "devices": active, "soft_transport": soft}


_DATA_VOLUME_JXA = ('ObjC.import("Foundation"); var k = "NSURLVolumeAvailableCapacityForImportantUsageKey"; '
                    'ObjC.unwrap($.NSURL.fileURLWithPath("/System/Volumes/Data")'
                    '.resourceValuesForKeysError($.NSArray.arrayWithObject($(k)), null).objectForKey(k));')


def data_volume_free():
    """(bytes, source) free on the macOS Data volume, the one that holds swap. "important": the space macOS
    itself offers apps, which counts purgeable space (content caches, local snapshots) that df leaves out
    (85 GB by df, 435 GB usable on the Mac Studio). "statvfs": df's number, used when that read fails; it
    is a floor, not a fact. (None, None) when neither works."""
    out = _run(["/usr/bin/osascript", "-l", "JavaScript", "-e", _DATA_VOLUME_JXA], timeout=10).strip()
    if out.isdigit():
        return int(out), "important"
    try:
        st = os.statvfs("/System/Volumes/Data")
        return st.f_bavail * st.f_frsize, "statvfs"
    except OSError:
        return None, None


def macos_memory():
    """macOS only: {"memory_free_pages_bytes": free pages, "memory_purgeable_bytes",
    "memory_file_backed_bytes": cached file pages (dropped without swapping),
    "memory_reclaimable_bytes": inactive + speculative pages (anonymous ones swap),
    "data_volume_free_bytes": free space on the volume that holds swap}."""
    pagesize = int(_run(["sysctl", "-n", "hw.pagesize"]).strip() or "16384")
    pages = {"Pages free": 0, "Pages inactive": 0, "Pages speculative": 0, "Pages purgeable": 0,
             "File-backed pages": 0}
    for line in _run(["vm_stat"]).splitlines():
        for k in pages:
            if line.startswith(k + ":"):
                pages[k] = int(line.split()[-1].rstrip("."))
    data_free, data_source = data_volume_free()
    m = re.search(r"percentage:\s*(\d+)%", _run(["memory_pressure", "-Q"]))
    return {"memory_pressure_free_pct": int(m.group(1)) if m else None,
            "memory_free_pages_bytes": pages["Pages free"] * pagesize,
            "memory_purgeable_bytes": pages["Pages purgeable"] * pagesize,
            "memory_file_backed_bytes": pages["File-backed pages"] * pagesize,
            "memory_reclaimable_bytes": (pages["Pages inactive"] + pages["Pages speculative"]) * pagesize,
            "data_volume_free_bytes": data_free, "data_volume_free_source": data_source}


def model_volume_free():
    """Free bytes of the volume the Hugging Face cache lives on (the nearest existing parent of the cache directory),
    where a rank puts the shard files it downloads. None when it cannot be read."""
    path = os.path.expanduser(os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or "~/.cache/huggingface", "hub"))
    while path and not os.path.exists(path) and path != os.path.dirname(path):
        path = os.path.dirname(path)
    try:
        st = os.statvfs(path)
    except OSError:
        return None
    return st.f_bavail * st.f_frsize


def cached_models():
    """{repo: weight bytes} of the complete models in this node's cache (omarchy_cluster.models.cached_weight_bytes)."""
    try:
        from . import models
        return models.cached_weight_bytes()
    except OSError:
        return {}


def transports():
    """What this node could carry beyond plain TCP. Detection only: nothing here opens a device."""
    from . import tbxdma_transport
    return {"mcdma": mcdma(), "tb_xdma": tbxdma_transport.detect()}


def thunderbolt_bus():
    """This node's Thunderbolt bus as link discovery needs it (tbxdma_transport.bus_facts): its own router ids,
    the hosts cabled to it, and which tb_xdma device ends at which of them. Read from sysfs; empty off Linux."""
    from . import tbxdma_transport
    return tbxdma_transport.bus_facts()


def collect_facts():
    facts = {
        "agent_version": AGENT_VERSION,
        "name": socket.gethostname().split(".")[0],
        "os": os_name(),
        "arch": platform.machine(),
        "chip": chip(),
        "gpu_backend": gpu_backend(),
        "unified_memory": _is_unified_memory(),
        "memory_total_bytes": memory_total_bytes(),
        "memory_free_bytes": memory_free_bytes(),
        "model_volume_free_bytes": model_volume_free(),
        "cached_models": cached_models(),
        "interfaces": interfaces(),
        "boot_id": boot_id(),
        "tools": {"iperf3": bool(shutil.which("iperf3"))},
        "transports": transports(),
        "thunderbolt": thunderbolt_bus(),
    }
    if platform.system() == "Darwin":
        facts.update(macos_memory())
    return facts
