"""omarchy-cluster agent: HTTP facts + measurement endpoints, 1 Hz heartbeat, TCP sink, UDP echo."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import AGENT_VERSION
from . import facts as facts_mod
from . import roce_ring
from . import roce_transport
from . import tls
from . import token as cluster_token
from . import tract
from .discover import advertise_start

DEFAULT_HTTP_PORT = 8025
DEFAULT_SINK_PORT = 8026
DEFAULT_UDP_PORT = 8027
DEFAULT_IPERF_PORT = 5210
# Where omarchy-mlx puts an MLX python (user install, then the package); checked after
# $OMARCHY_CLUSTER_PYTHON and before the agent's own interpreter.
RANK_PYTHONS = ("~/.local/share/mlx-omarchy/venv/bin/python", "/usr/lib/omarchy-mlx/venv/bin/python")


def default_rank_python():
    """This node's python for ranks when serve did not name one."""
    for p in (os.environ.get("OMARCHY_CLUSTER_PYTHON"),) + RANK_PYTHONS:
        if p and os.access(os.path.expanduser(p), os.X_OK):
            return os.path.expanduser(p)
    return sys.executable


# llama-server slot files (joint-engine KV handoff) live flat under this dir;
# /v1/kv serves only names that match the basename charset below.
KV_DIR = os.path.expanduser("~/.local/state/omarchy-cluster/kv")
_KV_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


def kv_file_path(name, base=None):
    """Resolve a kv basename under the kv dir; a name may not leave it."""
    if not _KV_NAME.match(name) or name in (".", "..") or os.path.basename(name) != name:
        raise ValueError("bad kv name %r" % name)
    return os.path.join(base or KV_DIR, name)


def kv_put(path, rfile, nbytes):
    """Write nbytes from rfile to path via a temp file + rename, so a reader
    never sees a half-written slot file. A short body raises instead of
    publishing a truncated file. Returns (bytes, sha256): the digest is what
    the node actually stored, so the joint engine can compare it with the
    digest of the bytes the transport sent."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".kv-")
    n = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as f:
            while n < nbytes:
                chunk = rfile.read(min(1 << 20, nbytes - n))
                if not chunk:
                    break
                f.write(chunk)
                digest.update(chunk)
                n += len(chunk)
        if n != nbytes:
            raise ValueError("short body: %d of %d bytes" % (n, nbytes))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return n, digest.hexdigest()


def kv_list_dir(base=None):
    """The slot files a node holds: name, bytes and mtime of every regular
    file in the kv dir that a `/v1/kv?name=` GET could serve, sorted by name.
    In-flight `.kv-*` writes and dotfiles stay hidden; a missing dir lists
    empty rather than failing (non-coherent KV visibility)."""
    root = base or KV_DIR
    out = []
    try:
        entries = os.scandir(root)
    except OSError:
        return out
    with entries:
        for e in entries:
            try:
                if e.name.startswith(".") or not e.is_file():
                    continue
                kv_file_path(e.name, root)  # list only names a GET could serve
                st = e.stat()
            except (ValueError, OSError):
                continue
            out.append({"name": e.name, "bytes": st.st_size,
                        "mtime_s": round(st.st_mtime, 3)})
    out.sort(key=lambda r: r["name"])
    return out


# TraCT shared-region KV (#262 wiring): OMARCHY_TRACT_REGION arms it with a
# region file every participating host maps (mmap file here, DAX on real
# CXL). OMARCHY_TRACT_NODE picks this agent's lock node id; node 0 also
# hosts the lock manager. OMARCHY_TRACT_NODES sizes new regions;
# OMARCHY_TRACT_MIB their chunk space. When armed, /v1/kv POSTs also
# publish into the region (a peer host sees the slot through TraCT
# coherence, no LAN copy), GETs fall back to a region fetch when the file
# is not local, and listings merge. Any region failure leaves the file
# behavior exactly as before - the region is additive visibility, never a
# hard dependency.
_TRACT = None
_TRACT_MU = threading.Lock()


def tract_kv_state():
    """(region, node) for this agent, or None when TraCT is not armed or
    the region cannot be opened."""
    global _TRACT
    path = os.environ.get("OMARCHY_TRACT_REGION")
    if not path:
        return None
    with _TRACT_MU:
        if _TRACT is None:
            try:
                reg = tract.open_or_create(
                    path,
                    n_nodes=int(os.environ.get("OMARCHY_TRACT_NODES", "4")),
                    mib=int(os.environ.get("OMARCHY_TRACT_MIB", "64")))
            except (OSError, tract.TractUnavailable):
                return None
            try:
                node_id = int(os.environ.get("OMARCHY_TRACT_NODE", "0"))
                node = tract.Node(reg, node_id)
            except ValueError:
                return None
            if node_id == 0:
                tract.LockManager(reg).start()
            _TRACT = (reg, node)
        return _TRACT


def kv_list_tract():
    """Region-held objects when TraCT is armed; [] when it is not. The
    caller merges with the file listing - a file row wins the name."""
    st = tract_kv_state()
    if st is None:
        return []
    try:
        return tract.kv_list(*st)
    except tract.TractUnavailable:
        return []


def median(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[len(xs) // 2]


class Heartbeat:
    """1 Hz tick; seq/age tell consumers the agent loop is alive."""

    def __init__(self):
        self.seq = 0
        self.last = time.monotonic()
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.wait(1.0):
            self.seq += 1
            self.last = time.monotonic()

    def age(self):
        return time.monotonic() - self.last


class AgentState:
    """Facts cache (collect_facts shells out; keep it to 2 s freshness)."""

    def __init__(self, hb):
        self.hb = hb
        self._facts = None
        self._at = 0.0
        self._lock = threading.Lock()

    def facts(self):
        with self._lock:
            if self._facts is None or time.monotonic() - self._at > 2.0:
                self._facts = facts_mod.collect_facts()
                self._at = time.monotonic()
            return dict(self._facts)


# ---- measurement primitives (used by agent endpoints and unit-testable) ----

def tcp_rtt(host, port=DEFAULT_HTTP_PORT, bind_ip=None, count=3, timeout=2.0):
    times = []
    for _ in range(count):
        s = socket.socket()
        s.settimeout(timeout)
        try:
            if bind_ip:
                s.bind((bind_ip, 0))
            t0 = time.perf_counter()
            s.connect((host, port))
            times.append((time.perf_counter() - t0) * 1000.0)
        except OSError:
            break  # a dead route costs one timeout, not `count` of them
        finally:
            s.close()
    return median(times)


def udp_rtt(host, port=DEFAULT_UDP_PORT, bind_ip=None, count=5, timeout=1.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        if bind_ip:
            s.bind((bind_ip, 0))
    except OSError:
        s.close()
        return None
    times = []
    try:
        for _ in range(count):
            t0 = time.perf_counter()
            s.sendto(b"ping", (host, port))
            try:
                s.recvfrom(2048)
                times.append((time.perf_counter() - t0) * 1000.0)
            except socket.timeout:
                pass
    finally:
        s.close()
    return median(times)


def blast(host, port=DEFAULT_SINK_PORT, seconds=10.0, bind_ip=None, chunk=1 << 20):
    """Send zeros to a sink for `seconds`; return bytes handed to the socket."""
    s = socket.socket()
    s.settimeout(seconds + 5.0)
    try:
        if bind_ip:
            s.bind((bind_ip, 0))
        s.connect((host, port))
    except OSError:
        s.close()
        return 0
    buf = bytes(chunk)
    sent = 0
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            sent += s.send(buf)
    except OSError:
        pass
    finally:
        s.close()
    return sent


def sink_serve(port=DEFAULT_SINK_PORT, seconds=10.0):
    """Accept one connection, discard bytes until EOF or deadline.

    Returns (received_bytes, elapsed_seconds)."""
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.settimeout(seconds + 5.0)
    try:
        srv.bind(("", port))
        srv.listen(1)
        conn, _ = srv.accept()
        with conn:
            t0 = time.monotonic()  # transfer time only: the wait for the blaster's connect is not
            conn.settimeout(2.0)
            total = 0
            deadline = t0 + seconds
            while time.monotonic() < deadline:
                try:
                    chunk = conn.recv(1 << 20)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                total += len(chunk)
            return total, time.monotonic() - t0
    finally:
        srv.close()


def _ip_arg(value, field):
    """A literal IP for an iperf3 argv element. Rejects anything that is not an
    IP and normalizes what is: a request string beginning with '-' would be
    read by iperf3 as one of its own options."""
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        raise ValueError("%s must be an IP address" % field)


def iperf_client(dst_ip, bind_ip, seconds, port=DEFAULT_IPERF_PORT):
    # Some iperf3 3.22 builds reject client-side -1 and -P and may lack
    # --connect-timeout; every one of those is a default value anyway.
    cmd = ["iperf3", "-c", _ip_arg(dst_ip, "ip"), "-p", str(int(port)), "-B",
           _ip_arg(bind_ip, "bind_ip"), "-t", str(int(seconds)), "-J"]
    for extra in (["--connect-timeout", "2000"], []):
        try:
            p = subprocess.run(cmd + extra, capture_output=True,
                               text=True, timeout=seconds + 25)
        except (OSError, subprocess.SubprocessError):
            return None
        if p.returncode == 0:
            break
    if p.returncode != 0:
        return None
    try:
        j = json.loads(p.stdout)
        end = j["end"]
        return {
            "gbps_sent": end["sum_sent"]["bits_per_second"] / 1e9,
            "gbps_received": end["sum_received"]["bits_per_second"] / 1e9,
        }
    except (ValueError, KeyError):
        return None


def iperf_server(bind_ip, seconds, port=DEFAULT_IPERF_PORT):
    cmd = ["iperf3", "-s", "-1", "-B", _ip_arg(bind_ip, "bind_ip"), "-p", str(int(port))]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 20)
        return p.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ---- background services ----

def udp_echo_server(port=DEFAULT_UDP_PORT, stop=None):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", port))
    s.settimeout(0.5)
    while stop is None or not stop.is_set():
        try:
            data, addr = s.recvfrom(2048)
            s.sendto(data, addr)
        except socket.timeout:
            continue
    s.close()


def beat_facts(static):
    """What a heartbeat tells the hub page: fixed facts once (cached in `static`),
    free memory and load every beat."""
    if not static:
        static.update(chip=facts_mod.chip(), os=facts_mod.os_name(), gpu_backend=facts_mod.gpu_backend(),
                      memory_total_bytes=facts_mod.memory_total_bytes(), cpus=os.cpu_count() or 0)
    return {**static, "memory_free_bytes": facts_mod.memory_free_bytes(), "load1": os.getloadavg()[0]}


def hub_heartbeat(hub, hb, stop, name=None):
    """Optional: POST a 1 s heartbeat to the control hub (task-4 surface)."""
    name = name or socket.gethostname().split(".")[0]
    static = {}
    while not stop.is_set():
        try:
            req = urllib.request.Request(
                hub.rstrip("/") + "/v1/heartbeat",
                data=json.dumps({"name": name, "seq": hb.seq, "t": time.time(),
                                 "facts": beat_facts(static)}).encode(),
                headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=2).read()
        except Exception:
            pass
        stop.wait(1.0)


def rank_start(req):
    """Spawn this node's pipeline rank. Returns the wrapper pid."""
    state_dir = os.path.expanduser("~/.local/state/omarchy-cluster")
    log_dir = os.path.expanduser("~/.local/share/omarchy-cluster")
    os.makedirs(state_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    hostfile = os.path.join(state_dir, "ring-hostfile.json")
    with open(hostfile, "w") as f:
        f.write(req["hostfile_content"])
    env = dict(os.environ, **{str(k): str(v) for k, v in (req.get("env") or {}).items()})
    env.update(MLX_RANK=str(req["rank"]), MLX_HOSTFILE=hostfile, HF_HUB_OFFLINE="1")
    # A pipeline rank's GPU queue can wait on a long ring operation (a 256-token prefill over 62 layers takes about 40 s).
    # omarchy-mlx stops a timeline wait that makes no progress for 10 s by default; the first wait in the process sets the limit.
    env.setdefault("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "120000000000")
    # Borealis (the renamed Honeykrisp driver) caps one process at a heap of 50% of RAM unless HK_SYSMEM
    # / BRL_SYSMEM says otherwise: a 16 GB M1 stopped at 8.07 GB (issue 11). Set both spellings: pre-rename
    # drivers read HK_, renamed ones read BRL_ (Ryan 2026-11-20).
    # The placement planner budgets free RAM, so the heap must not be the lower limit. A request or the environment may still set it.
    if sys.platform == "linux":
        sysmem = str(facts_mod.memory_total_bytes())
        if "HK_SYSMEM" in env and "BRL_SYSMEM" not in env:
            env["BRL_SYSMEM"] = env["HK_SYSMEM"]
        elif "BRL_SYSMEM" in env and "HK_SYSMEM" not in env:
            env["HK_SYSMEM"] = env["BRL_SYSMEM"]
        else:
            env.setdefault("HK_SYSMEM", sysmem)
            env.setdefault("BRL_SYSMEM", sysmem)
    if req.get("pythonpath"):
        env["PYTHONPATH"] = ":".join(
            os.path.expanduser(p) for p in req["pythonpath"].split(":") if p)
    else:
        env["PYTHONPATH"] = os.path.expanduser("~/.local/share/omarchy-cluster/src")
    cmd = []
    if req.get("gpu_turn_minutes"):
        cmd += [os.path.expanduser("~/bin/gpu-turn"), "-m", str(req["gpu_turn_minutes"]), "--"]
    cmd += [req.get("python") or default_rank_python(), "-m", "omarchy_cluster.rank",
            "--model", req["model"], "--layers", req["layers"],
            "--rank", str(req["rank"]), "--hostfile", hostfile,
            "--engine-port", str(req.get("engine_port", 8031))]
    # rank 1 (decoder) polls rank 0's engine for prompts. Without this
    # flag rank1_worker has no engine URL and ap.error()s at startup.
    if int(req["rank"]) > 0 and req.get("engine_url"):
        cmd += ["--engine", req["engine_url"]]
    log = os.path.join(log_dir, "rank%d.log" % req["rank"])
    with open(log, "w") as lf:
        pid = subprocess.Popen(cmd, env=env, cwd=log_dir, stdout=lf,
                               stderr=subprocess.STDOUT,
                               start_new_session=True).pid
    # The env a rank actually got survives only in its process; the env
    # dict above is exactly what Popen passed it. Record the slice a
    # receipt cites — the declared keys plus the MLX_/HK_/BRL_/HF_ knobs,
    # minus credentials — so /v1/rank/status shows what the rank got, not
    # what the request asked for.
    declared = {str(k): str(v) for k, v in (req.get("env") or {}).items()}
    launch_env = {k: v for k, v in env.items()
                  if (k.startswith(_LAUNCH_ENV_PREFIXES) or k in declared)
                  and not _LAUNCH_ENV_SECRET.search(k)}
    launch = {"rank": int(req["rank"]), "model": req["model"], "layers": req["layers"],
              "engine_port": int(req.get("engine_port", 8031)), "pid": pid, "log": log,
              "env": launch_env, "started_at": time.time()}
    try:
        path = os.path.join(state_dir, "rank%d.launch.json" % int(req["rank"]))
        fd, tmp = tempfile.mkstemp(dir=state_dir, prefix=".launch-")
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(launch))
        os.replace(tmp, path)
    except OSError as e:
        # Visibility must not fail a launch: the rank is already running.
        print("rank%d: launch record not written: %s" % (int(req["rank"]), e),
              file=sys.stderr, flush=True)
    return {"pid": pid, "log": log}


_LAUNCH_NAME = re.compile(r"rank\d+\.launch\.json")
_LAUNCH_ENV_PREFIXES = ("MLX_", "HK_", "BRL_", "HF_", "OMARCHY_", "GGML_", "PYTHONPATH")
# Credential-looking names, as whole _-separated words, so DEFER_TOKENS and
# MONKEY pass but HF_TOKEN / OPENAI_API_KEY never reach the record.
_LAUNCH_ENV_SECRET = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSW[A-Z]*|CREDENTIALS?|KEY)(?:_|$)")


def _launch_records():
    d = os.path.expanduser("~/.local/state/omarchy-cluster")
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    out = []
    for name in names:
        if not _LAUNCH_NAME.fullmatch(name):
            continue
        try:
            with open(os.path.join(d, name)) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue  # a torn write or a foreign file is not a launch record
        if (isinstance(rec, dict)
                and isinstance(rec.get("rank"), int)
                and isinstance(rec.get("pid"), int)):
            out.append(rec)
    return out


def rank_status():
    """Launch records for every rank this agent started, with liveness:
    which stage of a live ring holds which model slice and chunk env."""
    out = []
    for rec in _launch_records():
        try:
            rec["alive"] = bool(_session_pids(int(rec["pid"])))
        except (KeyError, TypeError, ValueError):
            rec["alive"] = False
        out.append(rec)
    return {"launches": out}


def _session_pids(sid):
    """Live pids in session `sid`. rank_start setsid()s the wrapper, but GNU
    timeout under gpu-turn moves itself and the rank into their own process
    group, so a killpg(wrapper) leaves the rank running (and holding the GPU)."""
    try:
        os.waitpid(sid, os.WNOHANG)  # reap our own wrapper so it is not counted as a zombie
    except ChildProcessError:
        pass
    out = subprocess.run(["ps", "-A", "-o", "pid="], capture_output=True, text=True).stdout
    pids = []
    for value in out.split():
        try:
            if os.getsid(int(value)) == sid:
                pids.append(int(value))
        except (ValueError, OSError):
            pass
    return pids


def _signal_all(pids, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except OSError:
            pass


def rpc_start(req):
    """Spawn a llama.cpp RPC server (ggml-rpc-server) for `serve --engine llamacpp
    --rpc-node`. Binds all interfaces. "cache": true adds -c, so a later load reuses
    weights from local disk; off by default because the server then writes this node's
    whole share to disk (42 GB would have filled a 99% full Mac system disk). Binary:
    req, else $OMARCHY_CLUSTER_RPC_SERVER, else PATH. Threads for the server's CPU device:
    req, else the performance cores (facts.perf_cores); ggml-rpc-server's own default is
    half of all CPUs, efficiency cores included. "env": {KEY: VALUE} is added to the
    server's environment (HK_SYSMEM, LLAMA_CACHE for -c, GGML_METAL_*), so a node needs no
    wrapper script; the token already lets a caller pick the binary, so this adds no reach."""
    log_dir = os.path.expanduser("~/.local/share/omarchy-cluster")
    os.makedirs(log_dir, exist_ok=True)
    binary = req.get("binary") or os.environ.get("OMARCHY_CLUSTER_RPC_SERVER") or "ggml-rpc-server"
    cmd = [binary, "-H", "0.0.0.0", "-p", str(int(req.get("port", 50060)))]
    if req.get("cache"):
        cmd.append("-c")
    cmd += ["-t", str(int(req.get("threads") or facts_mod.perf_cores()))]
    if req.get("device"):
        cmd += ["-d", str(req["device"])]
    extra = {str(k): str(v) for k, v in (req.get("env") or {}).items()}
    log = os.path.join(log_dir, "rpc-server.log")
    with open(log, "w") as lf:
        pid = subprocess.Popen(cmd, cwd=log_dir, stdout=lf, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True,
                               env=dict(os.environ, **extra)).pid
    return {"pid": pid, "log": log, "cmd": cmd, "env": sorted(extra)}


def rpc_stop(req):
    """SIGKILL every RPC server LISTENing on `port` (default 50060). Hard kill on
    purpose: the node-loss drill needs the abrupt failure a crash produces — a
    graceful close could let the engine unwind cleanly instead of surfacing the
    real failure mode."""
    import signal
    port = int(req.get("port", 50060))
    killed = listener_pids(port)
    _signal_all(killed, signal.SIGKILL)
    for _ in range(50):  # a killed process can hold the socket briefly
        if not listener_pids(port):
            break
        time.sleep(0.1)
    return {"killed": killed, "still_listening": listener_pids(port)}


def gpu_cap(req=None):
    """Bytes one process can allocate on this node's Vulkan GPU (vkprobe), cached per
    boot. Run with HK_SYSMEM/BRL_SYSMEM at the machine's RAM so the address space, not the heap
    setting, is what stops it. {"alloc_cap_bytes": None} where there is no such GPU."""
    if sys.platform != "linux":
        return {"alloc_cap_bytes": None}
    path = os.path.expanduser("~/.local/state/omarchy-cluster/gpu-cap.json")
    boot = facts_mod.boot_id()
    try:
        with open(path) as f:
            cached = json.load(f)
        if cached.get("boot_id") == boot and not (req or {}).get("fresh"):
            return cached
    except (OSError, ValueError):
        pass
    sysmem = str(facts_mod.memory_total_bytes())
    env = dict(os.environ, HK_SYSMEM=sysmem, BRL_SYSMEM=sysmem,
               PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # never push the node past its headroom: blocks beyond free RAM take real memory
    spare_gib = max(1, int((facts_mod.memory_free_bytes() - 6_000_000_000) // (1 << 30)))
    p = subprocess.run([sys.executable, "-m", "omarchy_cluster.vkprobe", str(spare_gib)], env=env,
                       capture_output=True, text=True, timeout=300)
    if p.returncode:
        return {"alloc_cap_bytes": None, "error": p.stderr.strip()[-300:]}
    res = dict(json.loads(p.stdout), boot_id=boot)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f)
    return res


def rank_stop(req):
    import signal
    import time as _time
    pid = int(req["pid"])
    d = os.path.expanduser("~/.local/state/omarchy-cluster")
    for rec in _launch_records():
        if rec.get("pid") == pid:
            try:
                os.remove(os.path.join(d, "rank%d.launch.json" % int(rec["rank"])))
            except (KeyError, TypeError, ValueError, OSError):
                pass
    pids = _session_pids(pid)
    if not pids:
        return {"stopped": pid, "escalated": False, "ports_swept": []}
    _signal_all(pids, signal.SIGTERM)
    # A rank stuck in a distributed collective defers SIGTERM forever; escalate.
    escalated = False
    for _ in range(6):
        pids = _session_pids(pid)
        if not pids:
            break
        _time.sleep(0.5)
    else:
        escalated = True
        _signal_all(pids, signal.SIGKILL)
    ports = []
    for value in req.get("ports", []):
        try:
            port = int(value)
        except ValueError:
            continue
        if not 1 <= port <= 65535:
            continue
        for listener in listener_pids(port):
            try:
                os.kill(listener, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        ports.append(port)
    return {"stopped": pid, "escalated": escalated, "ports_swept": ports}


def listener_pids(port):
    """PIDs LISTENing on TCP `port`: lsof when installed (exit 1 means none
    listen), /proc on Linux without lsof (Arch base), else none."""
    try:
        out = subprocess.check_output(
            ["lsof", "-tiTCP:%d" % int(port), "-sTCP:LISTEN"],
            stderr=subprocess.DEVNULL, text=True)
    except subprocess.CalledProcessError:
        return []
    except OSError:
        return _listener_pids_proc(port) if os.path.isdir("/proc") else []
    return [int(p) for p in out.split()]


def _listener_pids_proc(port):
    """PIDs with a socket LISTENing on `port`, via /proc/net/tcp{,6} plus
    /proc/*/fd."""
    hexport = "%04X" % int(port)
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = f.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            # sl local_address rem_address st ... inode
            if len(fields) > 9 and fields[3] == "0A" and \
                    fields[1].rsplit(":", 1)[1] == hexport:
                inodes.add(fields[9])
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        fddir = "/proc/%s/fd" % entry
        try:
            fds = os.listdir(fddir)
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fddir, fd))
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in inodes:
                pids.append(int(entry))
                break
    return pids


def build_sender_link(shim, buf_len, recv_info, sender_ip):
    """The /v1/roce-arm sender link: mirror the receiver's ring geometry so
    the hop goes windowed; connect() still falls back to stop-and-wait on
    any geometry mismatch. The sender's own RoCEv2 GID matches by the
    sender_ip the receiver passes, else the first IPv4-mapped table entry -
    no configuration required."""
    return roce_transport.RoceLink(
        shim, "sender", buf_len=buf_len,
        ring=(recv_info.get("ring") is not None),
        path_mtu=recv_info.get("path_mtu"),
        local_ip=sender_ip)


def receiver_id(info):
    """Which receiver a wire's info names: its queue pair, and the buffer that a sender writes into."""
    return tuple(info[k] for k in ("gid", "qp_num", "psn", "rkey", "vaddr"))


def wait_seconds(value, default, low, high):
    """How long a request says to wait, held to [low, high]; `default` when it names none. A value that is not
    a number is ValueError (the caller's 400), and so is NaN: every comparison with it is false, so it passes
    min() and max() untouched and a deadline made from it never arrives."""
    seconds = float(default if value is None else value)
    if math.isnan(seconds):
        raise ValueError("seconds is not a number")
    return min(max(seconds, low), high)


class Handler(BaseHTTPRequestHandler):
    agent = None  # AgentState
    roce_armed = {}  # name -> (sender shims, sender links, kv path, armed at)
    roce_recv = {}  # token -> (shim, receiver link, armed at): probe-verify receivers
    # HTTP/1.1 keep-alive: every response carries an explicit
    # Content-Length, so the roce control connection stays up across hops
    # instead of paying a TLS handshake per POST
    protocol_version = "HTTP/1.1"
    ROCE_ARM_TTL = 600.0  # an armed link older than this is reaped
    roce_lock = __import__("threading").Lock()

    @classmethod
    def roce_reap(cls, now=None):
        """Close and drop armed links past their TTL - armed QPs/MRs never
        leak. Callers hold roce_lock across pop/close/store sequences."""
        import time as _t
        now = now if now is not None else _t.monotonic()
        with cls.roce_lock:
            for name in list(cls.roce_armed):
                entry = cls.roce_armed.get(name)
                if entry and now - entry[3] > cls.ROCE_ARM_TTL:
                    for shim in cls.roce_armed.pop(name)[0]:
                        shim.close()
            for token in list(cls.roce_recv):
                entry = cls.roce_recv.get(token)
                if entry and now - entry[2] > cls.ROCE_ARM_TTL:
                    shim = cls.roce_recv.pop(token)[0]
                    shim.close()

    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= 32 * 1024 * 1024:
            raise ValueError("request body length must be between 0 and 33554432 bytes")
        if not n:
            return {}
        return json.loads(self.rfile.read(n) or b"{}")

    def _authed(self):
        """Every route needs the cluster token; the agent binds 0.0.0.0, so nothing here answers the LAN without it."""
        token = cluster_token.read()
        if token and hmac.compare_digest(token, self.headers.get("X-Cluster-Token", "")):
            return True
        # drain the request body or the keep-alive connection mis-frames
        # the next request on this socket
        try:
            remaining = int(self.headers.get("Content-Length", 0) or 0)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (ValueError, OSError):
            pass
        self._json(403, {"error": "bad or missing cluster token"})
        return False

    def do_GET(self):
        if not self._authed():
            return
        if self.path == "/v1/health":
            return self._json(200, {"ok": True, "version": AGENT_VERSION})
        if self.path == "/v1/facts":
            f = self.agent.facts()
            f["heartbeat_seq"] = self.agent.hb.seq
            f["heartbeat_age_s"] = round(self.agent.hb.age(), 3)
            return self._json(200, f)
        if self.path == "/v1/rank/status":
            return self._json(200, rank_status())
        if self.path.startswith("/v1/kv"):
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query,
                                             keep_blank_values=True)
            if "name" not in query:  # no name: the non-coherent KV inventory
                rows = kv_list_dir()
                held = {r["name"] for r in rows}
                rows += [r for r in kv_list_tract() if r["name"] not in held]
                return self._json(200, {"kv": rows})
            try:
                path = kv_file_path(query["name"][0])
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            try:
                st = os.stat(path)
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
            except OSError:
                st = None  # not a local file: try the shared region below
            if st is None:
                state = tract_kv_state()
                if state is not None:
                    try:
                        data = tract.kv_fetch(*state, query["name"][0])
                    except (KeyError, tract.TractUnavailable):
                        data = None
                    if data is not None:
                        self.send_response(200)
                        self.send_header("Content-Type",
                                         "application/octet-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                return self._json(404, {"error": "not found"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(st.st_size))
            self.end_headers()
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
            return
        self._json(404, {"error": "not found"})

    def do_DELETE(self):
        if not self._authed():
            return
        if self.path.startswith("/v1/kv"):
            query_name = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query).get("name", [""])[0]
            try:
                path = kv_file_path(query_name)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            try:
                os.unlink(path)
                return self._json(200, {"deleted": True})
            except FileNotFoundError:
                return self._json(200, {"deleted": False})
            except OSError as e:
                return self._json(500, {"error": str(e)})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authed():
            return
        if self.path == "/v1/roce-listen":
            # Probe-time verify, receiver side: arm a receiver link and hand
            # back a session token + this end's QP info. The probe relays it
            # to the sender's /v1/roce-arm + /v1/roce-go.
            try:
                req = self._body()
            except ValueError:
                return self._json(400, {"error": "bad json"})
            shim = roce_transport.load_shim()
            if shim is None:
                return self._json(503, {"error": "no RoCE shim on this host"})
            try:
                link = roce_transport.RoceLink(
                    shim, "receiver",
                    buf_len=int(req.get("buf_len") or 1 << 20),
                    path_mtu=req.get("path_mtu"),
                    local_ip=req.get("local_ip"))
            except (roce_transport.RoceUnavailable, ValueError) as e:
                shim.close()
                return self._json(503, {"error": str(e)})
            import secrets as _secrets
            import time as _t
            token = _secrets.token_hex(8)
            self.roce_reap()
            with self.roce_lock:
                self.roce_recv[token] = (shim, link, _t.monotonic())
            return self._json(200, {"token": token, **link.info})
        if self.path == "/v1/roce-recv":
            # Probe-time verify, second half: connect the armed receiver to
            # the sender's QP and pull the transfer, then hash and drop the
            # received file - a one-shot session leaves no state behind.
            try:
                req = self._body()
            except ValueError:
                return self._json(400, {"error": "bad json"})
            try:
                path = kv_file_path(req["name"])
            except (KeyError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            self.roce_reap()
            with self.roce_lock:
                # pop transfers ownership to this handler: the entry leaves
                # the reapable table before the transfer starts, so the TTL
                # reaper cannot close the shim under an in-flight recv
                armed = self.roce_recv.pop(req.get("token"), None)
            if armed is None:
                return self._json(404, {"error": "no armed receiver for token"})
            shim, link, _at = armed
            try:
                link.connect(req["peer"])
                n = link.recv_file(path, deadline_s=wait_seconds(
                    req.get("seconds"), 60.0, 0.0, 120.0))
                import hashlib as _hl
                digest = _hl.sha256()
                with open(path, "rb") as f:
                    for blk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(blk)
                os.unlink(path)
                return self._json(200, {"bytes": n,
                                        "sha256": digest.hexdigest()})
            except (KeyError, TypeError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            except (roce_transport.RoceUnavailable, OSError) as e:
                return self._json(503, {"error": str(e)})
            finally:
                # ownership was taken with the pop above; close it exactly once
                shim.close()
        if self.path == "/v1/roce-arm":
            try:
                req = self._body()
            except ValueError:
                return self._json(400, {"error": "bad json"})
            try:
                path = kv_file_path(req["name"])
                # "wires" carries one receiver info per wire for a
                # multi-wire hop; absent, the top-level fields arm a single
                # link exactly as before (pre-multi-wire peers).
                wire_reqs = req["wires"] if "wires" in req else [req]
                if (not isinstance(wire_reqs, list) or not wire_reqs
                        or len(wire_reqs) > roce_transport.RING_MAX_WIRES):
                    raise ValueError(
                        "wires must be a list of 1..%d receiver infos"
                        % roce_transport.RING_MAX_WIRES)
                recv_infos = []
                for w in wire_reqs:
                    info = {k: w[k] for k in ("qp_num", "psn", "gid",
                                              "rkey", "vaddr", "buf_len",
                                              "path_mtu")}
                    # optional ring geometry (new peers only; an absent key
                    # keeps pre-ring peers on the stop-and-wait path)
                    info["ring"] = w.get("ring")
                    recv_infos.append(info)
            except (KeyError, TypeError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            shims, links = [], []
            try:
                for recv_info in recv_infos:
                    shim = roce_transport.load_shim()
                    if shim is None:
                        break  # fewer shims than wires: arm what opened
                    shims.append(shim)
                    try:
                        # parse before anything is registered: a bad buf_len
                        # must 400 without leaking the freshly loaded shim
                        buf_len = int(recv_info["buf_len"])
                        link = build_sender_link(
                            shim, buf_len, recv_info, req.get("sender_ip"))
                        link.receiver = receiver_id(recv_info)
                        links.append(link)
                    except BaseException:
                        shim.close()
                        shims.pop()
                        raise
                if not links:
                    raise roce_transport.RoceUnavailable(
                        "no RoCE shim on this host")
                self.roce_reap()
                with self.roce_lock:
                    old = self.roce_armed.pop(req["name"], None)
                    if old is not None:
                        for old_shim in old[0]:
                            old_shim.close()  # superseded same-name arm
                    import time as _t
                    self.roce_armed[req["name"]] = (shims, links, path,
                                                    _t.monotonic())
                reply = dict(links[0].info)
                if len(links) > 1 or "wires" in req:
                    reply["wires"] = [link.info for link in links]
                return self._json(200, reply)
            except roce_transport.RoceUnavailable as e:
                for shim in shims:
                    shim.close()
                return self._json(503, {"error": str(e)})
            except OSError as e:
                for shim in shims:
                    shim.close()
                return self._json(500, {"error": str(e)})
            except (KeyError, ValueError) as e:
                # bad buf_len/ip fields: nothing registered may leak
                for shim in shims:
                    shim.close()
                return self._json(400, {"error": str(e)})
        if self.path == "/v1/roce-go":
            try:
                req = self._body()
            except ValueError:
                return self._json(400, {"error": "bad json"})
            self.roce_reap()
            if not req.get("name"):
                return self._json(400, {"error": "missing name"})
            try:
                # `seconds`: how long a caller that knows will wait for the receiver's ack. The send below runs
                # under roce_lock, and without a bound a receiver that never acks (it gave up, its agent died)
                # held this agent's listen, arm, go and reap for the transfer deadline of 600 s.
                wait_s = wait_seconds(req.get("seconds"), 600.0, 1.0, 600.0)
                # one critical section from lookup to send: the TTL reaper or a superseding arm closes the shim it
                # pops, so a lookup released before the send would write through a closed shim
                with self.roce_lock:
                    named = self.roce_armed.get(req["name"])
                    if named is None and not any(
                            getattr(e[1][0], "connected", False)
                            for e in self.roce_armed.values()):
                        return self._json(404, {"error": "no armed link for %r"
                                                % req["name"]})
                    wire_reqs = req["wires"] if "wires" in req else [req]
                    if not isinstance(wire_reqs, list):
                        return self._json(400, {"error": "wires must be a list"})
                    recv_infos = []
                    for w in wire_reqs:
                        info = {k: w[k] for k in ("qp_num", "psn", "gid",
                                                  "rkey", "vaddr", "buf_len",
                                                  "path_mtu")}
                        info["ring"] = w.get("ring")
                        recv_infos.append(info)
                    # A link group serves any name, but only for the receiver
                    # it was armed for: a WRITE lands in that receiver's
                    # memory, and several receivers can keep a group here.
                    # The file path comes from THIS request.
                    asking = [receiver_id(info) for info in recv_infos]
                    armed = next(
                        (e for e in (named, *self.roce_armed.values())
                         if e is not None
                         and [link.receiver for link in e[1]] == asking), None)
                    if armed is None:
                        return self._json(404, {"error": "no link is armed for "
                                                "the receiver that asks for %r"
                                                % req["name"]})
                    links = armed[1]
                    path = kv_file_path(req["name"])
                    if len(links) == 1:
                        link = links[0]
                        if not getattr(link, "connected", False):
                            link.connect(recv_infos[0])
                        n = link.send_file(path, recv_infos[0], deadline_s=wait_s)
                    else:
                        # every wire connects first: WireGroup refuses a
                        # non-windowed link, and a mixed ring pair fails the
                        # hop to the caller's TCP fallback rather than
                        # trickling a subset of the stream
                        for link, info in zip(links, recv_infos):
                            if not getattr(link, "connected", False):
                                link.connect(info)
                        n = roce_ring.WireGroup(links).send_file(path, deadline_s=wait_s)
                out = {"bytes": n, **links[0].info}
                if len(links) == 1:
                    if links[0].last_ack_wait_s is not None:
                        out["hop_us"] = round(
                            links[0].last_ack_wait_s * 1e6, 1)
                    # write_us is the link (one WRITE, post to completion);
                    # hop_us is the wait for the receiving process's ack
                    write_s = getattr(links[0], "last_write_s", None)
                    if write_s is not None:
                        out["write_us"] = max(round(write_s * 1e6, 1), 0.1)
                else:
                    out["wires"] = len(links)
                return self._json(200, out)
            except (KeyError, TypeError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            except roce_transport.RoceUnavailable as e:
                return self._json(503, {"error": str(e)})
            except OSError as e:
                return self._json(500, {"error": str(e)})
            # keep-armed reuse: the shim stays open with the entry; the TTL
            # reaper and a superseding arm own the cleanup
        if self.path.startswith("/v1/kv"):
            query_name = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query).get("name", [""])[0]
            try:
                path = kv_file_path(query_name)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return self._json(400, {"error": "empty body"})
            try:
                stored, sha = kv_put(path, self.rfile, n)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except OSError as e:
                return self._json(500, {"error": str(e)})
            # The file is canonical; the region copy is additive visibility
            # for hosts that map it. A failed publish never fails the POST.
            published = False
            state = tract_kv_state()
            if state is not None:
                try:
                    tract.kv_publish_file(*state, query_name, path)
                    published = True
                except tract.TractUnavailable:
                    pass
            return self._json(200, {"bytes": stored, "sha256": sha,
                                    "tract": published})
        if self.path in ("/v1/rank/start", "/v1/rank/stop", "/v1/rpc/start", "/v1/rpc/stop", "/v1/gpu-cap"):
            try:
                req = self._body()
            except ValueError:
                return self._json(400, {"error": "bad json"})
            try:
                if self.path == "/v1/rank/start":
                    return self._json(200, rank_start(req))
                if self.path == "/v1/rpc/start":
                    return self._json(200, rpc_start(req))
                if self.path == "/v1/rpc/stop":
                    return self._json(200, rpc_stop(req))
                if self.path == "/v1/gpu-cap":
                    return self._json(200, gpu_cap(req))
                return self._json(200, rank_stop(req))
            except KeyError as e:
                return self._json(400, {"error": "missing field %s" % e})
            except Exception as e:  # noqa: BLE001 - report failure to caller
                return self._json(500, {"error": str(e)})
        try:
            req = self._body()
        except ValueError:
            return self._json(400, {"error": "bad json"})
        try:
            if self.path == "/v1/rtt":
                return self._json(200, {
                    "tcp_ms": tcp_rtt(req["ip"], req.get("port", DEFAULT_HTTP_PORT), req.get("bind_ip")),
                    "udp_ms": udp_rtt(req["ip"], req.get("udp_port", DEFAULT_UDP_PORT), req.get("bind_ip")),
                })
            if self.path == "/v1/blast":
                sent = blast(req["ip"], req.get("port", DEFAULT_SINK_PORT),
                             req.get("seconds", 10.0), req.get("bind_ip"))
                return self._json(200, {"sent_bytes": sent})
            if self.path == "/v1/sink-serve":
                recv, elapsed = sink_serve(req.get("port", DEFAULT_SINK_PORT), req.get("seconds", 10.0))
                return self._json(200, {"received_bytes": recv, "elapsed_s": round(elapsed, 3)})
            if self.path == "/v1/iperf-server":
                ok = iperf_server(req["bind_ip"], req.get("seconds", 10.0), req.get("port", DEFAULT_IPERF_PORT))
                return self._json(200, {"ok": ok})
            if self.path == "/v1/iperf-client":
                res = iperf_client(req["ip"], req["bind_ip"], req.get("seconds", 10.0),
                                   req.get("port", DEFAULT_IPERF_PORT))
                if res is None:
                    return self._json(200, {"ok": False})
                res["ok"] = True
                return self._json(200, res)
        except KeyError as e:
            return self._json(400, {"error": "missing field %s" % e})
        except Exception as e:  # noqa: BLE001 - report any failure to the caller
            return self._json(500, {"error": str(e)})
        self._json(404, {"error": "not found"})


def _secure(srv):
    """Serve TLS with this node's own key (made on first start). The handshake runs in the handler's thread, not in
    accept(): a client that stalls mid-handshake must not stop the listener."""
    srv.socket = tls.server_context(os.path.expanduser("~/.config/omarchy-cluster")).wrap_socket(
        srv.socket, server_side=True, do_handshake_on_connect=False)


def serve(port=DEFAULT_HTTP_PORT, name=None, hub=None):
    name = name or socket.gethostname().split(".")[0]
    hb = Heartbeat()
    hb.start()
    stop = threading.Event()
    threading.Thread(target=udp_echo_server, args=(DEFAULT_UDP_PORT, stop), daemon=True).start()
    if hub:
        threading.Thread(target=hub_heartbeat, args=(hub, hb, stop, name), daemon=True).start()
    adv = advertise_start(name, port)
    Handler.agent = AgentState(hb)
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    srv.daemon_threads = True
    _secure(srv)
    print("omarchy-cluster agent %s listening on :%d (mdns %s)"
          % (AGENT_VERSION, port, "up" if adv and adv.poll() is None else "unavailable"), flush=True)
    try:
        srv.serve_forever()
    finally:
        stop.set()
        if adv:
            adv.terminate()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy-cluster agent")
    ap.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    ap.add_argument("--name", default=None, help="mDNS and hub node name (default: short hostname)")
    ap.add_argument("--hub", default=None, help="control-hub base URL for 1 s heartbeats")
    args = ap.parse_args(argv)
    serve(port=args.port, name=args.name, hub=args.hub)


if __name__ == "__main__":
    main()
