"""Joint-request engine: prefill on one llama-server, KV handoff, decode on another.

The engine serves the same `POST /generate` contract as the llamacpp engine, so
the gateway fronts it unchanged. Behind it two already-running llama-servers,
each started with `--slot-save-path` pointed at that node's kv directory:

  1. the prefill server (e.g. Spark on CUDA) evaluates the prompt, warming
     slot KV — `n_predict 1`, the one token it decodes is past the prompt
     prefix and decode-side reuse drops it;
  2. `POST /slots/<id>?action=save` writes the slot's KV to its save dir;
  3. the file hops to the decode node's kv dir — a local copy when both
     servers share a host, else through the node agent's `/v1/kv` endpoint;
  4. `POST /slots/<id>?action=restore` loads it on the decode server;
  5. the decode request carries the same prompt: llama-server reuses the
     cached prefix and generates every token on the decode host.

A module lock serializes the whole handoff: two in-flight joint requests would
interleave save/restore on the same slot file. Both servers need the same model
and context, and exclusive use of the configured slot — run them `-np 1` or keep
other clients off that slot.

Reload invariant (Workbook #144): a request is never dropped because a
llama-server reloaded mid-handoff. A connection-level phase failure — refused,
reset, silent close — waits a bounded time for that side's /health, then
replays the whole chain once: prefill always precedes decode on the new server
generation, so a request never resumes decode onto a stale or empty slot. An
HTTP refusal is a live server answering, not a reload, and fails as before.
After decode, `telemetry.prefill_before_decode` records the check itself:
"held" when the decode server evaluated only boundary tokens (the restored KV
served the prompt), "violated" when it re-prefilled a real share (llama.cpp
keeps the reply correct either way; the flag is how a silent degradation
shows), "unchecked" when the timings do not say.

Every request replies with `telemetry`: the card's eight metrics — token digest,
TTFT, decode tok/s, total time, per-node memory, errors, LAN throughput for the
KV hop, and power (null: no agent power probe exists yet; sample out of band).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import agent, client, facts, roce_transport, tract

KV_DIR = os.path.expanduser("~/.local/state/omarchy-cluster/kv")
PREFILL_N_PREDICT = 1  # warm the slot; this one token is dropped by prefix reuse on decode
_CHUNK = 1 << 20
RELOAD_WAIT_S = 120.0  # bounded /health wait for a llama-server that dropped mid-request (a reload)
REPLAY_MAX = 1         # a request replays the prefill -> decode chain at most once
PREFILL_BOUNDARY = 4   # decode may evaluate this many boundary tokens itself
PREFILL_TAIL = 10      #   plus up to 1/10th of the prompt before the restore counts as missed

_REQUEST_LOCK = threading.Lock()


class LocalKv:
    """A kv directory on this host (the llama-server's --slot-save-path)."""

    def __init__(self, path):
        self.path = path


class AgentKv:
    """A kv directory on a cluster node, reached through its agent /v1/kv."""

    def __init__(self, ip, port):
        self.ip, self.port = ip, int(port)


class TractKv:
    """A kv endpoint that lives in a TraCT shared region: slot payloads are
    published under the two-tiered lock + FP visibility barrier, and read
    back digest-verified. `path` is the region file (mmap/DAX); `node_id`
    is this endpoint's lock identity. Node 0's process hosts the lock
    manager; every other node id needs that manager running."""

    def __init__(self, path, node_id=0):
        self.path, self.node_id = os.path.expanduser(path), int(node_id)


_tract_cache = {}
_tract_mu = threading.Lock()


def _tract_region(path, node_id):
    """(region, node) for a TractKv endpoint, opened once per (path, node).
    Node 0 also starts the lock manager: the region needs exactly one
    manager, and node 0 is its owner by convention. A non-0 endpoint with
    no manager running sees acquire timeouts -> TractUnavailable -> the
    caller falls back to the file/agent path."""
    key = (os.path.abspath(path), int(node_id))
    with _tract_mu:
        ent = _tract_cache.get(key)
        if ent is None:
            reg = tract.open_or_create(
                path, n_nodes=int(os.environ.get("OMARCHY_TRACT_NODES", "4")),
                mib=int(os.environ.get("OMARCHY_TRACT_MIB", "64")))
            mgr = tract.LockManager(reg) if node_id == 0 else None
            if mgr is not None:
                mgr.start()
            ent = (reg, tract.Node(reg, node_id, acquire_timeout_s=5.0), mgr)
            _tract_cache[key] = ent
        return ent[0], ent[1]


class JointError(Exception):
    def __init__(self, phase, message, down=False, url=None):
        super().__init__(message)
        self.phase = phase
        # down marks a connection-level failure (refused, reset, silent close,
        # timeout): the server went away mid-request — a reload signature. An
        # HTTP reply means the server is alive and refused; that is not a
        # reload and does not earn a replay.
        self.down = down
        self.url = url


def _post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("error") or e.read().decode(errors="replace")
        except (ValueError, OSError):
            detail = str(e)
        raise JointError(url, "%s: %s" % (e.code, detail), url=url) from None
    except OSError as e:
        raise JointError(url, str(e), down=True, url=url) from None


class _HashingReader:
    """A file object that hashes what it yields, so a push can compare the
    digest it sent with the digest the destination stored."""

    def __init__(self, f):
        self._f = f
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self._f.read(size)
        if chunk:
            self.digest.update(chunk)
        return chunk


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _agent_open_slot(ip, port, name, timeout):
    url = client.agent_url(ip, port, "/v1/kv?name=" + urllib.parse.quote(name))
    req = urllib.request.Request(url, headers=client._headers())
    return client.urlopen(req, timeout)


def _agent_pull(ip, port, name, dest, timeout=600):
    """GET /v1/kv?name= on a node agent into dest. Returns (bytes, sha256):
    the digest of the bytes the source published, which the transport carries
    to the destination side of the hop."""
    n = 0
    digest = hashlib.sha256()
    with _agent_open_slot(ip, port, name, timeout) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            f.write(chunk)
            n += len(chunk)
    return n, digest.hexdigest()


def _agent_push(ip, port, name, src, timeout=600):
    """POST src's bytes to /v1/kv?name= on a node agent. Returns
    (bytes, sha256, verified): the digest of the bytes the engine sent, and
    whether the agent's reply confirms it stored those bytes. A reply without
    a digest (an agent from before kv_put hashed its writes) leaves the hop
    unchecked, never failed."""
    with open(src, "rb") as f:
        body = _HashingReader(f)
        return _agent_upload(ip, port, name, body, os.path.getsize(src), body.digest, timeout)


def _agent_upload(ip, port, name, body, size, digest, timeout):
    url = client.agent_url(ip, port, "/v1/kv?name=" + urllib.parse.quote(name))
    req = urllib.request.Request(url, data=body, method="POST", headers=client._headers({
        "Content-Type": "application/octet-stream",
        "Content-Length": str(size),
    }))
    with client.urlopen(req, timeout) as r:
        reply = json.loads(r.read())
    if reply.get("bytes") != size:
        raise JointError("transport", f"agent wrote {reply.get('bytes')} of {size} bytes for {name}")
    sent = digest.hexdigest()
    stored = reply.get("sha256")
    if stored is not None and stored != sent:
        raise JointError("transport", f"the agent stored bytes hashing to {stored} for {name}; "
                                      f"the engine sent bytes hashing to {sent}")
    return size, sent, None if stored is None else True


def _relay_slot_chunks(source, size, digest):
    """urllib sends each view synchronously before asking for the next chunk."""
    block = memoryview(bytearray(min(_CHUNK, size)))
    for offset in range(0, size, _CHUNK):
        chunk = block[:min(_CHUNK, size - offset)]
        read = source.readinto(chunk)
        if read != len(chunk):
            raise JointError("transport", f"source slot ended at {offset + read} of {size} bytes")
        digest.update(chunk)
        yield chunk


def _agent_relay(src, dst, name, timeout):
    """Pipe a length-framed slot GET directly into the destination agent's POST."""
    with _agent_open_slot(src.ip, src.port, name, timeout) as source:
        size = source.length  # HTTPResponse's parsed Content-Length; None for chunked bodies
        if size is None:
            # An intermediary can replace Content-Length with chunked framing.
            # The destination still requires a fixed-size body, so spool once.
            with tempfile.TemporaryFile() as staged:
                shutil.copyfileobj(source, staged, _CHUNK)
                size = staged.tell()
                staged.seek(0)
                body = _HashingReader(staged)
                return _agent_upload(dst.ip, dst.port, name, body, size, body.digest, timeout)
        digest = hashlib.sha256()
        body = _relay_slot_chunks(source, size, digest)
        return _agent_upload(dst.ip, dst.port, name, body, size, digest, timeout)


def _agent_kv_list(ip, port, timeout=10):
    """GET /v1/kv with no name on a node agent: the slot files that node holds."""
    url = client.agent_url(ip, port, "/v1/kv")
    req = urllib.request.Request(url, headers=client._headers())
    with client.urlopen(req, timeout) as r:
        return json.loads(r.read()).get("kv", [])


def kv_list(kv, timeout=10):
    """The slot files at a kv endpoint: a LocalKv reads its dir directly,
    an AgentKv asks the node's agent, a TractKv scans the region's
    directory under the two-tiered lock."""
    if isinstance(kv, LocalKv):
        return agent.kv_list_dir(kv.path)
    if isinstance(kv, TractKv):
        reg, node = _tract_region(kv.path, kv.node_id)
        return tract.kv_list(reg, node)
    return _agent_kv_list(kv.ip, kv.port, timeout)


def kv_inventory(cfg, timeout=10):
    """Non-coherent KV visibility: which slot files each side of the joint
    handoff holds. A side that cannot be reached reports its error instead of
    hiding the other side's listing."""
    out = {}
    for side, label in (("prefill_kv", "prefill"), ("decode_kv", "decode")):
        kv = cfg.get(side)
        if kv is None:
            out[label] = {"error": "no kv endpoint"}
            continue
        try:
            out[label] = {"kv": kv_list(kv, timeout)}
        except Exception as e:  # noqa: BLE001 - visibility reports, never fails
            out[label] = {"error": str(e)}
    return out


def kv_visible_bytes(kv, name, timeout=10):
    """Size of slot file `name` as the endpoint itself lists it: None when the
    listing succeeds and the file is not there. Raises when the endpoint cannot
    be listed (an unreachable or older node agent), which the caller treats as
    unchecked rather than failed."""
    for row in kv_list(kv, timeout):
        if row.get("name") == name:
            return int(row["bytes"])
    return None


def transport_kv(name, src, dst, timeout=600):
    """Move slot file `name` from endpoint src to endpoint dst.

    Returns {"bytes", "seconds", "path"}: path is "loopback" for a same-host
    copy and "lan" when the file crossed an agent link (possibly twice). It
    also returns "sha256" (the digest of the bytes that moved) and
    "sha_verified" (True when the destination confirmed that digest, None
    when the transport reported none: an agent from before the digest, or a
    transport that does not report one)."""
    t0 = time.monotonic()
    sha = None
    verified = None
    if isinstance(src, TractKv) or isinstance(dst, TractKv):
        return _transport_tract(name, src, dst, t0)
    if isinstance(src, LocalKv):
        src_path = os.path.join(src.path, name)
        if isinstance(dst, LocalKv):
            os.makedirs(dst.path, exist_ok=True)
            dst_path = os.path.join(dst.path, name)
            same = os.path.exists(dst_path) and os.path.samefile(src_path, dst_path)
            if same:
                sha = _file_sha256(src_path)  # one --slot-save-path serves both servers: the file is already where restore reads it
            else:
                try:
                    digest = hashlib.sha256()
                    with open(src_path, "rb") as s, open(dst_path, "wb") as d:
                        for chunk in iter(lambda: s.read(_CHUNK), b""):
                            digest.update(chunk)
                            d.write(chunk)
                    sha = digest.hexdigest()
                except OSError:
                    if os.path.exists(dst_path):
                        os.remove(dst_path)  # a partial copy is not a slot file
                    raise
            n = os.path.getsize(src_path)
            path = "loopback"
            verified = sha is not None
        else:
            n, sha, verified = _agent_push(dst.ip, dst.port, name, src_path, timeout)
            path = "lan"
    elif isinstance(dst, AgentKv):
        n, sha, verified = _agent_relay(src, dst, name, timeout)
        path = "lan"
    else:
        with tempfile.NamedTemporaryFile(prefix="joint-kv-", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            n, sha = _agent_pull(src.ip, src.port, name, tmp_path, timeout)
            os.makedirs(dst.path, exist_ok=True)
            shutil.move(tmp_path, os.path.join(dst.path, name))
            verified = True  # the moved temp is the bytes the pull hashed
            path = "lan"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return {"bytes": n, "seconds": max(time.monotonic() - t0, 1e-6), "path": path,
            "sha256": sha, "sha_verified": verified}


def _same_region(a, b):
    """True when two TractKv endpoints name the same region file."""
    if a.path == b.path:
        return True
    try:
        return os.path.exists(a.path) and os.path.samefile(a.path, b.path)
    except OSError:
        return False


def _transport_tract(name, src, dst, t0):
    """Move slot file `name` across one or two TractKv endpoints: the
    region carries the payload under the two-tiered lock + FP barrier and
    every digest line matches #263's parity contract. `path` reports
    "tract" when the region delivers the payload to its destination, and
    the real wire for the last leg otherwise (region -> agent is "lan")."""
    if isinstance(src, TractKv) and isinstance(dst, TractKv) \
            and _same_region(src, dst):
        # Same region: the object is already where both sides see it.
        # Verify rather than copy - the digest check is the visibility proof.
        reg, node = _tract_region(src.path, src.node_id)
        data = tract.kv_fetch(reg, node, name)
        return {"bytes": len(data),
                "seconds": max(time.monotonic() - t0, 1e-6),
                "path": "tract",
                "sha256": hashlib.sha256(data).hexdigest(),
                "sha_verified": True}
    # Materialize the source into the destination region, or out of the
    # source region toward the destination.
    tmp_path = None
    try:
        if isinstance(dst, TractKv):
            dreg, dnode = _tract_region(dst.path, dst.node_id)
            if isinstance(src, TractKv):
                sreg, snode = _tract_region(src.path, src.node_id)
                data = tract.kv_fetch(sreg, snode, name)
                sha = tract.kv_publish(dreg, dnode, name, data)
                n = len(data)
            else:
                if isinstance(src, LocalKv):
                    src_path = os.path.join(src.path, name)
                else:  # AgentKv: pull the bytes first
                    fd, tmp_path = tempfile.mkstemp(prefix="joint-kv-")
                    os.close(fd)
                    n, _ = _agent_pull(src.ip, src.port, name, tmp_path)
                    src_path = tmp_path
                sha = tract.kv_publish_file(dreg, dnode, name, src_path)
                n = os.path.getsize(src_path)
            return {"bytes": n,
                    "seconds": max(time.monotonic() - t0, 1e-6),
                    "path": "tract", "sha256": sha, "sha_verified": True}
        # dst is LocalKv or AgentKv: fetch the object out of src's region.
        sreg, snode = _tract_region(src.path, src.node_id)
        if isinstance(dst, LocalKv):
            os.makedirs(dst.path, exist_ok=True)
            n, sha = tract.kv_fetch_file(sreg, snode, name,
                                         os.path.join(dst.path, name))
            verified = True  # fetch verified the digest before the rename
        else:
            fd, tmp_path = tempfile.mkstemp(prefix="joint-kv-")
            os.close(fd)
            n, _sha = tract.kv_fetch_file(sreg, snode, name, tmp_path)
            n, sha, verified = _agent_push(dst.ip, dst.port, name, tmp_path)
        return {"bytes": n,
                "seconds": max(time.monotonic() - t0, 1e-6),
                "path": "tract" if isinstance(dst, LocalKv) else "lan",
                "sha256": sha, "sha_verified": verified}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def tract_medium(path, node_id=0):
    """A transport() that runs the KV hop through a TraCT region even when
    both endpoints are file/agent endpoints: src materializes into the
    region under the two-tiered lock + FP, then lands on dst digest-
    verified. Returns None when the region cannot be opened - the caller
    keeps the file/agent transport, which is the fallback story."""
    try:
        _tract_region(path, node_id)
    except (OSError, tract.TractUnavailable):
        return None
    medium = TractKv(path, node_id)

    def transport(name, src, dst, timeout=600.0):
        if isinstance(src, TractKv) or isinstance(dst, TractKv):
            return transport_kv(name, src, dst, timeout)
        t1 = transport_kv(name, src, medium, timeout)
        t2 = transport_kv(name, medium, dst, timeout)
        return {"bytes": t2["bytes"],
                "seconds": t1["seconds"] + t2["seconds"],
                "path": "tract",
                "sha256": t2.get("sha256") or t1.get("sha256"),
                "sha_verified": t2.get("sha_verified")}
    return transport


def _sampling(req):
    """llama-server sampling fields: greedy unless the request carries `sampling`
    (same rule as the llamacpp engine)."""
    sampling = {"temperature": 0, **(req.get("sampling") or {})}
    if req.get("sampling"):
        sampling = {"top_p": 1.0, "top_k": 0, "min_p": 0.0, **sampling}
    return sampling


def _new_telemetry():
    return {"token_ids_sha256": None, "ttft_ms": None, "decode_tokps": None,
            "total_s": None, "memory": {"prefill": None, "decode": None},
            "errors": [], "lan_mbps": None, "transport": None, "kv_bytes": 0,
            "kv_visible": None, "kv_sha256": None, "kv_sha256_ok": None,
            "power_watts": None, "power_source": "none",
            "phases": {}}


def joint_generate(cfg, req, transport=None):
    """One joint request: prefill -> slot save -> KV transport -> restore -> decode.

    cfg: prefill_url, decode_url, prefill_kv (LocalKv|AgentKv), decode_kv,
    slot, kv_name, probes ({side: callable -> dict|None} for the memory metric),
    optional rdma_route (a links.json route with a measured RoCE hop).
    Always returns a dict with `telemetry`; failures carry `error` too.
    The slot file and both servers' slot state are shared, so the whole
    handoff runs under a module lock."""
    transport = transport or transport_kv
    if cfg.get("tract"):
        tr = tract_medium(cfg["tract"],
                          int(os.environ.get("OMARCHY_TRACT_NODE", "0")))
        if tr is not None:
            base = transport

            def transport(name, src, dst, timeout=600.0):
                try:
                    return tr(name, src, dst, timeout)
                except tract.TractUnavailable:
                    return base(name, src, dst, timeout)  # region down: TCP as before
    if cfg.get("rdma_route"):
        roce = roce_transport.roce_kv_transport(
            cfg["rdma_route"], cfg["prefill_kv"], cfg["decode_kv"])
        if roce is not None:
            base = transport

            def transport(name, src, dst, timeout=600.0):
                try:
                    return roce(name, src, dst, timeout)
                except roce_transport.RoceUnavailable as e:
                    # say why: the reply only shows transport "lan", and a
                    # hop that never used its RoCE route looked healthy
                    print("joint: RoCE KV hop unavailable (%s); using the agent HTTP path" % e,
                          file=sys.stderr, flush=True)
                    return base(name, src, dst, timeout)  # tools absent: TCP as before
    with _REQUEST_LOCK:
        res = _joint_generate_locked(cfg, req, transport)
    for attempt in range(REPLAY_MAX):
        down_url = _reload_url(res, cfg)
        if down_url is None:
            break
        # Zero-drop reload (Workbook #144, INTELLECT-4 App C.3): a llama-server
        # that went away mid-request gets a bounded /health wait, then the
        # request replays the whole chain — prefill before decode on the new
        # server generation, never a decode resumed onto stale slot state.
        # The health wait runs outside the request lock so one reloading
        # server cannot stall every other queued request for reload_wait_s;
        # only the replay's chain is exclusive. wait_http is imported lazily:
        # llamacpp_engine imports this module.
        from .llamacpp_engine import wait_http
        try:
            wait_http(down_url + "/health",
                      deadline_s=float(cfg.get("reload_wait_s", RELOAD_WAIT_S)))
        except (TimeoutError, OSError) as e:
            res["telemetry"]["errors"].append(
                {"phase": "reload-wait", "message": str(e)})
            break
        with _REQUEST_LOCK:
            replay = _joint_generate_locked(cfg, req, transport)
        replay["telemetry"]["reload_replay"] = {
            "attempt": attempt + 1,
            "after_phase": res["telemetry"]["errors"][-1]["phase"],
            "waited_on": down_url}
        replay["telemetry"]["errors"] = res["telemetry"]["errors"] + replay["telemetry"]["errors"]
        res = replay
    return res


def _reload_url(res, cfg):
    """The llama-server base url whose connection-level drop ended a failed
    attempt — the reload signature — or None when the failure is an HTTP
    refusal, a local/agent problem, or the request simply succeeded."""
    if "error" not in res:
        return None
    errs = (res.get("telemetry") or {}).get("errors") or []
    if not errs:
        return None
    last = errs[-1]
    url = last.get("url")
    if not last.get("down") or not url:
        return None
    for side in (cfg["prefill_url"], cfg["decode_url"]):
        if url == side or url.startswith(side + "/"):
            return side
    return None


def _check_kv_visible(kv, name, sent, tel):
    """Before restore: the decode side must list the slot file at the size the
    transport wrote. A missing or different-sized file would otherwise surface
    as an opaque restore error, or restore the wrong state. A listing that
    cannot be read leaves the handoff unchecked, never failed."""
    t0 = time.monotonic()
    try:
        seen = kv_visible_bytes(kv, name)
    except Exception as e:  # noqa: BLE001 - visibility is advisory when unreadable
        tel["kv_visible"] = {"checked": False, "reason": str(e)}
        return
    finally:
        tel["phases"]["visible_ms"] = (time.monotonic() - t0) * 1e3
    if seen is None:
        raise JointError("visibility", "the decode kv dir does not list %s after the "
                                       "transport wrote %d bytes" % (name, sent))
    if seen != sent:
        raise JointError("visibility", "the decode kv dir lists %s at %d bytes; the "
                                       "transport wrote %d" % (name, seen, sent))
    tel["kv_visible"] = {"checked": True, "bytes": seen,
                         "saved_bytes_match": seen == tel["kv_bytes"]}


def _joint_generate_locked(cfg, req, transport):
    tel = _new_telemetry()
    t0 = time.perf_counter()
    slot, kv_name = cfg["slot"], cfg["kv_name"]
    prompt = req.get("prompt") or ""
    max_tokens = int(req.get("max_tokens", 64))
    try:
        if req.get("messages"):  # a chat request: both servers evaluate the templated conversation
            try:
                prompt = _post(cfg["decode_url"] + "/apply-template", {"messages": req["messages"]})["prompt"]
            except (JointError, KeyError, TypeError) as e:
                raise JointError("template", "the decode llama-server could not apply its chat template: %s" % e,
                                 down=getattr(e, "down", False), url=getattr(e, "url", None))
        # Phase 1 — prefill on the prefill server (one token warms the slot).
        pf = _post(cfg["prefill_url"] + "/completion",
                   {"prompt": prompt, "n_predict": PREFILL_N_PREDICT, "id_slot": slot,
                    "cache_prompt": True, "model": cfg.get("model"),
                    **_sampling(req)})
        if pf.get("error"):
            raise JointError("prefill", str(pf["error"]))
        pft = pf.get("timings") or {}
        tel["phases"]["prefill_ms"] = float(pft.get("prompt_ms", 0.0))
        tel["phases"]["prefill_eval_n"] = int(pft.get("prompt_n", 0))

        # Phase 2 — serialize the slot's KV on the prefill host.
        try:
            saved = _post(cfg["prefill_url"] + "/slots/%d?action=save" % slot,
                          {"filename": kv_name})
        except JointError as e:
            raise JointError("save", "%s (the prefill llama-server needs "
                                     "--slot-save-path for slot save/restore)" % e,
                             down=e.down, url=e.url)
        if saved.get("error"):
            raise JointError("save", str(saved["error"]))
        tel["kv_bytes"] = int(saved.get("n_written", 0))
        tel["phases"]["save_ms"] = float((saved.get("timings") or {}).get("save_ms", 0.0))

        # Phase 3 — move the file to the decode host's kv dir.
        try:
            tr = transport(kv_name, cfg["prefill_kv"], cfg["decode_kv"])
        except Exception as e:
            raise JointError("transport", str(e)) from e
        tel["transport"] = tr["path"]
        tel["kv_sha256"] = tr.get("sha256")
        tel["kv_sha256_ok"] = tr.get("sha_verified")
        tel["phases"]["transfer_ms"] = tr["seconds"] * 1e3
        if tr["path"] == "lan" and tr["seconds"] > 0:
            tel["lan_mbps"] = round(tr["bytes"] * 8 / 1e6 / tr["seconds"], 2)
        else:
            tel["lan_mbps"] = None
        _check_kv_visible(cfg["decode_kv"], kv_name, tr["bytes"], tel)

        # Phase 4 — load the KV on the decode server.
        try:
            restored = _post(cfg["decode_url"] + "/slots/%d?action=restore" % slot,
                             {"filename": kv_name})
        except JointError as e:
            raise JointError("restore", "%s (the decode llama-server needs "
                                        "--slot-save-path for slot save/restore)" % e,
                             down=e.down, url=e.url)
        if restored.get("error"):
            raise JointError("restore", str(restored["error"]))
        tel["phases"]["restore_ms"] = float((restored.get("timings") or {}).get("restore_ms", 0.0))

        # Phase 5 — decode on the decode host; the restored prefix makes its
        # prompt evaluation free, so every generated token is computed there.
        dec = _post(cfg["decode_url"] + "/completion",
                    {"prompt": prompt, "n_predict": max_tokens, "id_slot": slot,
                     "cache_prompt": True, "model": cfg.get("model"),
                     **_sampling(req)})
        if dec.get("error"):
            raise JointError("decode", str(dec["error"]))
        dt = dec.get("timings") or {}
        tel["phases"]["decode_ms"] = float(dt.get("predicted_ms", 0.0))
        decode_prompt_n_raw = dt.get("prompt_n")
        tel["phases"]["decode_prompt_n"] = int(decode_prompt_n_raw or 0)
        # prefill-before-decode: the restored slot must serve the prompt, so a
        # working handoff leaves the decode server only the boundary token(s)
        # to evaluate. Evaluating a real share means the restore did not hold
        # (a decode-server reload between restore and decode wipes slot
        # memory). llama.cpp re-prefilled internally, so the reply is still
        # correct — the marker records the break instead of failing or
        # silently paying for a second handoff.
        prefill_n = tel["phases"]["prefill_eval_n"]
        tel["prefill_before_decode"] = (
            ("held" if tel["phases"]["decode_prompt_n"] <= max(PREFILL_BOUNDARY, prefill_n // PREFILL_TAIL)
             else "violated")
            if prefill_n and decode_prompt_n_raw is not None else "unchecked")
        tokps = dt.get("predicted_per_second")
        tel["decode_tokps"] = float(tokps) if tokps is not None else None
        text = dec.get("content") or ""

        # Metrics that need one more round-trip: token digest + memory probes.
        try:
            ids = _post(cfg["decode_url"] + "/tokenize", {"content": text},
                        timeout=60).get("tokens") or []
            tel["token_ids_sha256"] = hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        except JointError as e:
            entry = {"phase": "tokenize", "message": str(e)}
            if e.down:
                entry["down"] = True
                if e.url:
                    entry["url"] = e.url
            tel["errors"].append(entry)
        for side in ("prefill", "decode"):
            probe = (cfg.get("probes") or {}).get(side)
            if probe is not None:
                try:
                    tel["memory"][side] = probe()
                except Exception as e:  # noqa: BLE001 - a failed probe is a missing metric
                    tel["errors"].append({"phase": "probe-" + side, "message": str(e)})
        elapsed = time.perf_counter() - t0
        tel["ttft_ms"] = round(elapsed * 1e3, 1)
        tel["total_s"] = round(elapsed, 3)
        finish = "length" if dec.get("stop_type") == "limit" else "stop"
        return {"text": text,
                "prompt_tokens": int(dt.get("prompt_n", 0)) + int(pft.get("prompt_n", 0)),
                "completion_tokens": int(dt.get("predicted_n", 0)),
                "prefill_ms": tel["phases"]["prefill_ms"],
                "decode_ms": tel["phases"]["decode_ms"],
                "tokps": tel["decode_tokps"] or 0.0, "finish_reason": finish,
                "telemetry": tel}
    except JointError as e:
        entry = {"phase": e.phase, "message": str(e)}
        if e.down:
            entry["down"] = True
            if e.url:
                entry["url"] = e.url
        tel["errors"].append(entry)
        tel["total_s"] = round(time.perf_counter() - t0, 3)
        return {"error": str(e), "telemetry": tel}


def healthy(cfg, timeout=2.0):
    """Both llama-servers answer /health."""
    for url in (cfg["prefill_url"], cfg["decode_url"]):
        try:
            with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
                if r.status != 200:
                    return False
        except OSError:
            return False
    return True


def kv_endpoint(value, default_dir=None):
    """`local`, `local=DIR`, `tract=PATH[:NODE]`, `NAME`/`HOST:PORT` handled
    by the caller's resolver: this parses `local[=DIR]`, `tract=` and
    `HOST:PORT` only."""
    if value == "local" or value.startswith("local="):
        path = value.partition("=")[2] or default_dir or KV_DIR
        return LocalKv(os.path.expanduser(path))
    if value.startswith("tract="):
        spec = value[len("tract="):]
        path, sep, node = spec.rpartition(":")
        if sep and node.isdigit():
            return TractKv(path, node)
        return TractKv(spec, 0)
    host, sep, port = value.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError("%s: expected local[=DIR] or HOST:PORT" % value)
    return AgentKv(host, int(port))


def default_probe(endpoint):
    """The memory metric for a kv endpoint: agent facts for a remote node,
    local facts here. None for the unmeasurable case."""
    if isinstance(endpoint, AgentKv):
        def remote():
            f = client.fetch_facts(endpoint.ip, endpoint.port, timeout=5)
            return {"ram_free_bytes": f.get("memory_free_bytes"),
                    "gpu_backend": f.get("gpu_backend")}
        return remote

    def local():
        return {"ram_free_bytes": facts.memory_free_bytes()}
    return local


class JointHandler(BaseHTTPRequestHandler):
    cfg = None

    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200 if healthy(self.cfg) else 503,
                              {"ok": healthy(self.cfg)})
        if self.path == "/kv":
            return self._json(200, kv_inventory(self.cfg))
        if self.path == "/status":
            return self._json(200, {"engine": "joint",
                                    "prefill": self.cfg["prefill_url"],
                                    "decode": self.cfg["decode_url"],
                                    "slot": self.cfg["slot"],
                                    "model": self.cfg.get("model")})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= 32 * 1024 * 1024:
                raise ValueError("request body length must be between 0 and 33554432 bytes")
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        try:
            return self._json(200, joint_generate(self.cfg, req))
        except Exception as e:  # noqa: BLE001 - the gateway relays it as 502
            return self._json(200, {"error": "joint engine: %s" % e})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy_cluster.joint_engine")
    ap.add_argument("--prefill-url", required=True, help="prefill llama-server base URL")
    ap.add_argument("--decode-url", required=True, help="decode llama-server base URL")
    ap.add_argument("--prefill-kv", required=True,
                    help="where the prefill server's --slot-save-path lives: "
                         "local[=DIR] or HOST:PORT (the node's agent)")
    ap.add_argument("--decode-kv", default="local",
                    help="same for the decode server (default: local kv dir)")
    ap.add_argument("--kv-dir", default=KV_DIR,
                    help="this host's slot-save dir for a 'local' kv endpoint")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--kv-name", default="joint-kv.bin")
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--model", default=None, help="label reported on /status")
    ap.add_argument("--rdma-route", default=None,
                    help="links.json route dict (JSON) whose pinned path is a "
                         "live RoCE hop: enables the RDMA KV transport when "
                         "verbs is available, HTTP otherwise")
    ap.add_argument("--tract-region", default=None,
                    help="TraCT region file both hosts map (DAX/shared): the "
                         "KV hop runs through the two-tiered lock + FP "
                         "visibility barrier with file/agent fallback")
    args = ap.parse_args(argv)
    cfg = {"prefill_url": args.prefill_url.rstrip("/"),
           "decode_url": args.decode_url.rstrip("/"),
           "prefill_kv": kv_endpoint(args.prefill_kv, args.kv_dir),
           "decode_kv": kv_endpoint(args.decode_kv, args.kv_dir),
           "slot": args.slot, "kv_name": args.kv_name, "model": args.model,
           "rdma_route": json.loads(args.rdma_route) if args.rdma_route else None,
           "tract": args.tract_region,
           "probes": {}}
    cfg["probes"] = {"prefill": default_probe(cfg["prefill_kv"]),
                     "decode": default_probe(cfg["decode_kv"])}
    JointHandler.cfg = cfg
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), JointHandler)
    srv.daemon_threads = True
    print("joint engine on :%d (prefill %s -> decode %s, slot %d)"
          % (args.port, cfg["prefill_url"], cfg["decode_url"], cfg["slot"]), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
