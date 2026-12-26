"""Edge-draft / hub-verify engine for compact 3-layer DFlash2 drafters.

The edge process drafts speculative tokens locally (FP8 drafter resident on
the small host) and ships tap activations over HTTP to a hub verifier that
runs the target model and returns how many draft tokens to accept.

Both sides expose the cluster gateway's `POST /generate` on the edge engine;
the hub exposes `POST /verify` for the edge loop and optional `GET /status`.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import concurrent.futures
import hashlib
import hmac
import ipaddress
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import dflash_spec as spec
from . import token as cluster_token

DraftFn = Callable[[Dict[str, Any], List[int], int], Dict[str, Any]]
VerifyFn = Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]


class EdgeHubError(Exception):
    def __init__(self, phase: str, message: str):
        super().__init__(message)
        self.phase = phase


def _optional_int(obj: Dict[str, Any], *keys: str, default: int) -> int:
    for key in keys:
        if key not in obj:
            continue
        val = obj[key]
        if val is None or val == "":
            continue
        try:
            return int(val)
        except (TypeError, ValueError):
            raise EdgeHubError("request", "invalid %s: %r" % (key, val)) from None
    return int(default)


def _clamp_generation_params(
    max_tokens: int,
    block_size: int,
    *,
    tap_layers: Sequence[int] | None = None,
    hidden_dim: int = spec.DEFAULT_HIDDEN_DIM,
) -> tuple[int, int]:
    if max_tokens < 1 or max_tokens > spec.MAX_MAX_TOKENS:
        raise EdgeHubError(
            "request",
            "max_tokens must be between 1 and %d" % spec.MAX_MAX_TOKENS,
        )
    block_cap = spec.http_limited_max_block_size(tap_layers, hidden_dim)
    if block_size < 2 or block_size > block_cap:
        raise EdgeHubError(
            "request",
            "block_size must be between 2 and %d" % block_cap,
        )
    return max_tokens, block_size


def _parse_verify_response(vres: Dict[str, Any], draft_tokens: List[int]) -> tuple[int, List[int]]:
    accepted_raw: Any = vres.get("accepted")
    if accepted_raw is None:
        accepted_raw = 0
    try:
        accepted = int(accepted_raw)
    except (TypeError, ValueError):
        raise EdgeHubError("verify", "invalid accepted: %r" % vres.get("accepted")) from None
    if accepted < 0:
        raise EdgeHubError("verify", "accepted must be >= 0 (got %d)" % accepted)
    if accepted > len(draft_tokens):
        raise EdgeHubError(
            "verify",
            "accepted %d > draft %d" % (accepted, len(draft_tokens)),
        )
    raw_verified = vres.get("verified_tokens")
    if raw_verified is None:
        verified = draft_tokens[:accepted]
    else:
        # A reply is JSON from another process: only an array of token ids is one. A string or an object of the
        # right length used to pass the length check as its characters or keys, and a list holding a string, null,
        # a float or a bool passed as well; edge_generate renders every token with "%d" and catches only
        # EdgeHubError, so those ended the request with a TypeError instead of a verify-phase error.
        if not isinstance(raw_verified, list):
            raise EdgeHubError(
                "verify",
                "verified_tokens must be a list of token ids, got %s" % type(raw_verified).__name__,
            )
        if len(raw_verified) != accepted:
            raise EdgeHubError(
                "verify",
                "verified_tokens len %d != accepted %d" % (len(raw_verified), accepted),
            )
        for i, tok in enumerate(raw_verified):
            if not isinstance(tok, int) or isinstance(tok, bool):
                raise EdgeHubError("verify", "verified_tokens[%d] is not a token id: %r" % (i, tok))
        verified = list(raw_verified)
    return accepted, verified


def _post(
    url: str,
    payload: dict,
    timeout: float = 600,
    *,
    use_cluster_bearer: bool = False,
) -> dict:
    headers = {"Content-Type": "application/json"}
    if use_cluster_bearer:
        tok = cluster_token.read()
        if tok:
            headers["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("error") or e.read().decode(errors="replace")
        except (ValueError, OSError):
            detail = str(e)
        raise EdgeHubError(url, "%s: %s" % (e.code, detail)) from None
    except OSError as e:
        raise EdgeHubError(url, str(e)) from None


def edge_cfg(
    *,
    hub_verify_url: str,
    tap_layers: Sequence[int] | str | None = None,
    hidden_dim: int = spec.DEFAULT_HIDDEN_DIM,
    block_size: int = spec.DEFAULT_BLOCK_SIZE,
    model: Optional[str] = None,
    draft_fn: Optional[DraftFn] = None,
    overlap: Optional[bool] = None,
) -> Dict[str, Any]:
    layers = spec.parse_tap_layers(tap_layers)
    if overlap is None:
        overlap = os.environ.get("OMARCHY_DFLASH_OVERLAP", "1") != "0"
    return {
        "hub_verify_url": hub_verify_url.rstrip("/"),
        "tap_layers": layers,
        "hidden_dim": int(hidden_dim),
        "block_size": int(block_size),
        "num_speculative": max(0, int(block_size) - 1),
        "model": model,
        "drafter_bytes": spec.DFLASH2_FP8_BYTES,
        "tap_bytes_per_token": spec.tap_bytes_per_token(len(layers), hidden_dim),
        "draft_fn": draft_fn or simulate_draft,
        "overlap": bool(overlap),
    }


def hub_cfg(
    *,
    verifier_url: Optional[str] = None,
    tap_layers: Sequence[int] | str | None = None,
    hidden_dim: int = spec.DEFAULT_HIDDEN_DIM,
    block_size: int = spec.DEFAULT_BLOCK_SIZE,
    model: Optional[str] = None,
    verify_fn: Optional[VerifyFn] = None,
) -> Dict[str, Any]:
    layers = spec.parse_tap_layers(tap_layers)
    return {
        "verifier_url": (verifier_url.rstrip("/") if verifier_url else None),
        "tap_layers": layers,
        "hidden_dim": int(hidden_dim),
        "block_size": int(block_size),
        "model": model,
        "verify_fn": verify_fn or simulate_verify,
    }


def simulate_draft(cfg: Dict[str, Any], prefix_ids: List[int], n_draft: int) -> Dict[str, Any]:
    """Deterministic draft tokens + tap blob for unit tests (no MLX)."""
    layers = cfg["tap_layers"]
    hidden = cfg["hidden_dim"]
    start = prefix_ids[-1] if prefix_ids else 0
    draft_tokens = [start + i + 1 for i in range(n_draft)]
    taps = []
    for i, _tok in enumerate(draft_tokens):
        pos = []
        for layer in layers:
            base = (layer * 17 + i * 3) & 0xFFFF
            pos.append([(base + j) & 0xFFFF for j in range(hidden)])
        taps.append(pos)
    blob = spec.pack_tap_blob(taps, layers, hidden)
    return {"draft_tokens": draft_tokens, "tap_blob": blob}


def simulate_verify(cfg: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """Accept all but the last draft token unless block_index is odd (test hook)."""
    draft = list(body.get("draft_tokens") or [])
    if not draft:
        return {"accepted": 0, "verified_tokens": [], "reason": "empty-draft"}
    block_index = _optional_int(body, "block_index", default=0)
    accept_n = max(1, len(draft) - (1 if block_index % 2 else 0))
    accept_n = min(accept_n, len(draft))
    verified = draft[:accept_n]
    return {"accepted": accept_n, "verified_tokens": verified, "reason": "simulate"}


def hub_verify(cfg: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """Run verification on the hub (callable backend or HTTP verifier)."""
    tap_b64 = body.get("tap_blob_b64") or body.get("tap_b64")
    if tap_b64:
        try:
            blob = base64.b64decode(tap_b64, validate=True)
        except (ValueError, binascii.Error) as e:
            raise EdgeHubError("verify", "bad tap_blob_b64: %s" % e) from None
        n_pos = len(body.get("draft_tokens") or [])
        nbytes = spec.wire_tap_blob_bytes(
            n_pos,
            cfg["tap_layers"],
            cfg["hidden_dim"],
        )
        if len(blob) < nbytes:
            raise EdgeHubError(
                "verify",
                "tap blob shorter than %d bytes expected (wire)" % nbytes,
            )
        try:
            layers, hidden, _taps = spec.unpack_tap_blob(blob)
        except ValueError as e:
            raise EdgeHubError("verify", str(e)) from None
        if tuple(layers) != tuple(cfg["tap_layers"]):
            raise EdgeHubError("verify", "tap layers %s != configured %s" % (layers, cfg["tap_layers"]))
        if hidden != cfg["hidden_dim"]:
            raise EdgeHubError("verify", "tap hidden %d != configured %d" % (hidden, cfg["hidden_dim"]))
    if cfg.get("verifier_url"):
        return _post(cfg["verifier_url"] + "/verify", body, use_cluster_bearer=False)
    fn = cfg["verify_fn"]
    return fn(cfg, body)


def edge_generate(cfg: Dict[str, Any], req: Dict[str, Any]) -> Dict[str, Any]:
    """Gateway-shaped generation: draft blocks on edge, verify on hub."""
    t0 = time.perf_counter()
    tel: Dict[str, Any] = {
        "engine": "edge-draft",
        "phases": {},
        "errors": [],
        "tap_bytes_sent": 0,
        "draft_blocks": 0,
        "accepted_tokens": 0,
        "rejected_tokens": 0,
        "hub_verify_url": cfg["hub_verify_url"],
        "tap_layers": list(cfg["tap_layers"]),
        "tap_bytes_per_token": cfg["tap_bytes_per_token"],
        "drafter_fp8_bytes": cfg["drafter_bytes"],
        "bf16_fp32_modules": list(spec.BF16_FP32_MATH_MODULES),
    }
    try:
        prompt = str(req.get("prompt") or "")
        max_tokens = _optional_int(req, "max_tokens", "n_predict", default=64)
        block_size = _optional_int(req, "block_size", default=cfg["block_size"])
        max_tokens, block_size = _clamp_generation_params(
            max_tokens,
            block_size,
            tap_layers=cfg["tap_layers"],
            hidden_dim=cfg["hidden_dim"],
        )
        n_spec = max(0, block_size - 1)
        draft_fn = cfg["draft_fn"]
        prompt_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash = prompt_digest.hex()[:16]
        prefix_ids: List[int] = [
            int.from_bytes(prompt_digest[:2], "big") & 0xFFFF,
        ]
        out_tokens: List[int] = []
        # Pipelined draft/verify (default on; OMARCHY_DFLASH_OVERLAP=0 or
        # edge_cfg(overlap=False) restores the serial loop): the verify POST
        # runs on a worker thread while the edge drafts the NEXT block on the
        # optimistic all-accepted context. A verify whose committed tokens are
        # exactly the drafted ones keeps the prefetched block (the hub round
        # trip overlaps draft compute instead of idling the edge); any partial
        # accept or corrected token list discards it and the next block drafts
        # on the true context — the output stream is identical to the serial
        # loop either way, since only verified tokens are ever committed.
        overlap = bool(cfg.get("overlap", True))
        tel["overlap"] = overlap
        tel["prefetch_drafts"] = 0
        tel["prefetch_hits"] = 0
        tel["prefetch_misses"] = 0
        prefetch: Optional[Dict[str, Any]] = None  # optimistic next draft_out
        prefetch_ok = overlap  # adaptive gate: only while the last draft landed verbatim
        pool = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1)
            if overlap else None
        )
        verify_url = cfg["hub_verify_url"] + "/verify"

        def _draft(committed: List[int], n_draft: int) -> Dict[str, Any]:
            t_d0 = time.perf_counter()
            out = draft_fn(cfg, prefix_ids + committed, n_draft)
            tel["phases"]["draft_ms"] = tel["phases"].get("draft_ms", 0.0) + round(
                (time.perf_counter() - t_d0) * 1e3, 3)
            return out

        try:
            while len(out_tokens) < max_tokens:
                if prefetch is not None:
                    draft_out = prefetch
                    prefetch = None
                else:
                    n_draft = min(n_spec, max_tokens - len(out_tokens))
                    if n_draft <= 0:
                        break
                    draft_out = _draft(out_tokens, n_draft)
                draft_tokens = list(draft_out["draft_tokens"])
                tap_blob = draft_out.get("tap_blob") or b""
                tap_b64 = base64.b64encode(tap_blob).decode("ascii")
                tel["tap_bytes_sent"] += len(tap_blob)
                verify_body = {
                    "prompt_hash": prompt_hash,
                    "prefix_len": len(prefix_ids) + len(out_tokens),
                    "block_index": tel["draft_blocks"],
                    "draft_tokens": draft_tokens,
                    "tap_blob_b64": tap_b64,
                    "block_size": block_size,
                }
                if pool is not None:
                    fut = pool.submit(
                        _post, verify_url, verify_body, use_cluster_bearer=True)
                    if prefetch_ok:
                        n_next = min(
                            n_spec, max_tokens - len(out_tokens) - len(draft_tokens))
                        if n_next > 0:
                            prefetch = _draft(out_tokens + draft_tokens, n_next)
                            tel["prefetch_drafts"] += 1
                    t_v0 = time.perf_counter()
                    vres = fut.result()
                else:
                    t_v0 = time.perf_counter()
                    vres = _post(verify_url, verify_body, use_cluster_bearer=True)
                tel["phases"]["verify_ms"] = tel["phases"].get("verify_ms", 0.0) + round(
                    (time.perf_counter() - t_v0) * 1e3, 3)
                tel["draft_blocks"] += 1
                accepted, verified = _parse_verify_response(vres, draft_tokens)
                tel["accepted_tokens"] += accepted
                tel["rejected_tokens"] += len(draft_tokens) - accepted
                out_tokens.extend(verified[: max_tokens - len(out_tokens)])
                # The prefetch assumed the committed continuation is exactly
                # this draft block; keep it only when it is.
                prefetch_ok = verified == draft_tokens
                if prefetch is not None and not prefetch_ok:
                    tel["prefetch_misses"] += 1
                    prefetch = None
                elif prefetch is not None:
                    tel["prefetch_hits"] += 1
                if accepted == 0:
                    break
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        text = " ".join("t%d" % t for t in out_tokens) if out_tokens else ""
        elapsed = time.perf_counter() - t0
        tel["ttft_ms"] = round(elapsed * 1e3, 1)
        tel["total_s"] = round(elapsed, 3)
        return {
            "text": text,
            "prompt_tokens": len(prefix_ids),
            "completion_tokens": len(out_tokens),
            "tokps": round(len(out_tokens) / elapsed, 2) if elapsed > 0 and out_tokens else 0.0,
            "finish_reason": "length" if len(out_tokens) >= max_tokens else "stop",
            "telemetry": tel,
        }
    except EdgeHubError as e:
        tel["errors"].append({"phase": e.phase, "message": str(e)})
        tel["total_s"] = round(time.perf_counter() - t0, 3)
        return {"error": str(e), "telemetry": tel}


def _http_status_for_generate(res: Dict[str, Any]) -> int:
    if not res.get("error"):
        return 200
    errs = (res.get("telemetry") or {}).get("errors") or []
    phase = errs[0].get("phase") if errs else "generate"
    return 400 if phase == "request" else 502


class _DflashHttpHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _peer_is_local(self):
        return ipaddress.ip_address(self.client_address[0]).is_loopback

    def _authorized(self):
        if self._peer_is_local():
            return True
        token = cluster_token.read()
        return bool(token) and hmac.compare_digest(
            (self.headers.get("Authorization") or "").encode(),
            ("Bearer " + token).encode(),
        )

    def _refuse_unauthorized(self):
        body = json.dumps({
            "error": "bearer token required: send the cluster token as Authorization: Bearer",
        }).encode()
        self.send_response(401)
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError as e:
            raise EdgeHubError("request", "invalid Content-Length") from e
        if n < 0 or n > spec.MAX_HTTP_BODY_BYTES:
            raise EdgeHubError(
                "request",
                "Content-Length out of range (max %d)" % spec.MAX_HTTP_BODY_BYTES,
            )
        if n == 0:
            return {}
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise EdgeHubError("request", "short body read")
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as e:
            raise EdgeHubError("request", str(e)) from e
        if not isinstance(req, dict):
            raise EdgeHubError("request", "body must be a JSON object")
        return req


class HubHandler(_DflashHttpHandler):
    cfg: Dict[str, Any] = {}

    def do_GET(self):
        if not self._authorized():
            return self._refuse_unauthorized()
        if self.path == "/health":
            return self._json(200, {"ok": True, "role": "hub-verify"})
        if self.path == "/status":
            return self._json(200, {
                "engine": "hub-verify",
                "model": self.cfg.get("model"),
                "tap_layers": list(self.cfg["tap_layers"]),
                "hidden_dim": self.cfg["hidden_dim"],
                "block_size": self.cfg["block_size"],
                "verifier_url": self.cfg.get("verifier_url"),
                "bf16_fp32_modules": list(spec.BF16_FP32_MATH_MODULES),
            })
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._refuse_unauthorized()
        if self.path != "/verify":
            return self._json(404, {"error": "not found"})
        try:
            req = self._read_json_body()
        except EdgeHubError as e:
            return self._json(400, {"error": str(e), "phase": e.phase})
        try:
            return self._json(200, hub_verify(self.cfg, req))
        except EdgeHubError as e:
            code = 400 if e.phase == "request" else 502
            return self._json(code, {"error": str(e), "phase": e.phase})


class EdgeHandler(_DflashHttpHandler):
    cfg: Dict[str, Any] = {}

    def do_GET(self):
        if not self._authorized():
            return self._refuse_unauthorized()
        if self.path == "/health":
            return self._json(200, {"ok": True, "role": "edge-draft"})
        if self.path == "/status":
            return self._json(200, {
                "engine": "edge-draft",
                "model": self.cfg.get("model"),
                "hub_verify_url": self.cfg["hub_verify_url"],
                "tap_layers": list(self.cfg["tap_layers"]),
                "hidden_dim": self.cfg["hidden_dim"],
                "block_size": self.cfg["block_size"],
                "drafter_fp8_bytes": self.cfg["drafter_bytes"],
                "tap_bytes_per_token": self.cfg["tap_bytes_per_token"],
                "bf16_fp32_modules": list(spec.BF16_FP32_MATH_MODULES),
            })
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._refuse_unauthorized()
        if self.path != "/generate":
            return self._json(404, {"error": "not found"})
        try:
            req = self._read_json_body()
        except EdgeHubError as e:
            return self._json(400, {"error": str(e), "phase": e.phase})
        res = edge_generate(self.cfg, req)
        return self._json(_http_status_for_generate(res), res)


def serve_hub(cfg: Dict[str, Any], host: str, port: int) -> None:
    HubHandler.cfg = cfg
    srv = ThreadingHTTPServer((host, port), HubHandler)
    srv.daemon_threads = True
    print("hub-verify on %s:%d" % (host, port), flush=True)
    srv.serve_forever()


def serve_edge(cfg: Dict[str, Any], host: str, port: int) -> None:
    EdgeHandler.cfg = cfg
    srv = ThreadingHTTPServer((host, port), EdgeHandler)
    srv.daemon_threads = True
    print("edge-draft on %s:%d -> hub %s" % (host, port, cfg["hub_verify_url"]), flush=True)
    srv.serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy_cluster.dflash_edge_hub")
    ap.add_argument("--role", choices=("edge", "hub"), required=True)
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--hub-verify-url", default=None, help="edge: hub base URL")
    ap.add_argument("--verifier-url", default=None, help="hub: optional downstream verifier")
    ap.add_argument("--tap-layers", default=None, help="comma-separated layer ids")
    ap.add_argument("--hidden-dim", type=int, default=spec.DEFAULT_HIDDEN_DIM)
    ap.add_argument("--block-size", type=int, default=spec.DEFAULT_BLOCK_SIZE)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-overlap", action="store_true",
                    help="edge: serial draft->verify rounds (default pipelines them)")
    args = ap.parse_args(argv)
    if args.role == "edge":
        if not args.hub_verify_url:
            ap.error("--role edge needs --hub-verify-url")
        cfg = edge_cfg(
            hub_verify_url=args.hub_verify_url,
            tap_layers=args.tap_layers,
            hidden_dim=args.hidden_dim,
            block_size=args.block_size,
            model=args.model,
            overlap=not args.no_overlap,
        )
        serve_edge(cfg, args.host, args.port)
    else:
        cfg = hub_cfg(
            verifier_url=args.verifier_url,
            tap_layers=args.tap_layers,
            hidden_dim=args.hidden_dim,
            block_size=args.block_size,
            model=args.model,
        )
        serve_hub(cfg, args.host, args.port)


if __name__ == "__main__":
    sys.exit(main())
