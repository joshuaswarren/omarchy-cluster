"""OpenAI-compatible gateway over the pipeline engine (:8020).

Proxies /v1/chat/completions and /v1/completions to the rank-0 engine and
answers /health for router-style checks. Not registered in LiteLLM by this
command; the router side happens under the router rules.
Malformed completion bodies receive HTTP 400 before reaching the engine.
"""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import token as cluster_token
from .concurrency import AdaptiveConcurrency
from .handoff import HANDOFF_MODEL, HandoffError, HandoffRouter, stream_frames
from .prefix_hash import PrefixTracker
from .reasoning_lru import (
    ReasoningLRU,
    default_cache,
    prepare_chat_request,
    prometheus_metrics,
    record_chat_completion,
    structured_log,
)

GATEWAY_PORT = 8020
MAX_CONCURRENT = 4  # llama-server's default slot count; the MLX ranks queue behind their own worker
QUEUE_WAIT_S = 600.0
STREAM_TIMEOUT_S = 1800.0


def _stream_timeout():
    raw = os.environ.get("OMARCHY_STREAM_TIMEOUT_S")
    if raw:
        try:
            v = float(raw)
            if v > 0:
                return v
        except ValueError:
            pass
    return STREAM_TIMEOUT_S
# Default 0.0 keeps configured k>1 concurrency active for any model/chip speed;
# pass --concurrency-floor-tokps (or set Gateway.floor_tokps) to enable an
# aggregate tok/s downshift floor. Previously hardcoded to 154.63 from one 4B
# receipt, which throttled slower models/clusters to k=1 after two requests.
CONCURRENCY_FLOOR_TOKPS = 0.0
RATE_WINDOW = 8  # completions per aggregate-rate reading (two rounds of 4 clients)
PROBE_AFTER = 16  # completions below the floor at k=1 before the gate tries the configured k again


class Slots:
    """One shared admission gate whose limit can change while requests run or
    wait: a permit pool (held under a condition) plus the current limit every
    waiter re-checks. A downshift therefore also stops waiters already parked
    on it; replacing the semaphore would leave the old queue running at the
    old limit in its own permit pool. A request admitted before a downshift
    finishes at the old limit; the new limit binds future entries. Parked
    waiters hold arrival tickets and only the head of the ticket queue may
    take a freed permit, so queued requests are served in arrival order even
    when the limit changes underneath them. acquire/release match the
    semaphore calls the request path already makes."""

    def __init__(self, limit):
        self._cond = threading.Condition()
        self.limit = limit
        self.held = 0
        self._tickets = deque()  # parked waiters, arrival order

    def acquire(self, timeout):
        deadline = time.monotonic() + timeout
        ticket = object()
        with self._cond:
            self._tickets.append(ticket)
            while True:
                if self._tickets[0] is ticket and self.held < self.limit:
                    self._tickets.popleft()
                    self.held += 1
                    self._cond.notify_all()  # the next ticket may use another free permit
                    return True
                left = deadline - time.monotonic()
                if left <= 0:
                    self._tickets.remove(ticket)
                    self._cond.notify_all()  # a departed head frees the next one to re-check
                    return False
                self._cond.wait(left)

    def release(self):
        with self._cond:
            if self.held <= 0:
                raise RuntimeError("slot released without holding one")
            self.held -= 1
            self._cond.notify_all()

    @property
    def waiting(self):
        """Requests parked for a permit right now (the queued count an adaptive controller reads)."""
        with self._cond:
            return len(self._tickets)

    def resize(self, limit):
        with self._cond:
            self.limit = limit
            self._cond.notify_all()  # a raise must re-evaluate every waiter; a lower just blocks future entries


class Gateway(BaseHTTPRequestHandler):
    engine: str | None = None  # base url of rank-0 engine
    handoff: HandoffRouter | None = None  # operator opt-in, selected by model id
    handoff_slots = Slots(MAX_CONCURRENT)  # a tier may itself use this gateway's engine
    reasoning_cache: ReasoningLRU | None = None  # set in serve()
    prefix: PrefixTracker | None = None  # out-of-process prompt-prefix hashing, set in serve()
    adaptive: AdaptiveConcurrency | None = None  # Little's-Law concurrency control, set in serve()
    max_concurrent = MAX_CONCURRENT
    slots = Slots(MAX_CONCURRENT)  # engine calls in flight at once
    queue_wait_s = QUEUE_WAIT_S  # how long a request waits for a slot before the 503
    floor_tokps = CONCURRENCY_FLOOR_TOKPS
    _measured = deque(maxlen=RATE_WINDOW)  # (admitted, finish, completion tokens) of the last completions
    PROBE_AFTER = PROBE_AFTER
    _off_count = 0  # completions that missed the floor since the gate last had a reason to try k>1
    _running = 0
    _busy_s = 0.0  # seconds with at least one request admitted, before the current busy stretch
    _busy_since = 0.0  # when the current busy stretch began
    _count_lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _prefix_timing(self, fut):
        """Prompt-prefix digest telemetry when the out-of-process hash caught up; {} while pending."""
        if self.prefix is None or fut is None:
            return {}
        info = self.prefix.collect(fut)
        return info or {}

    def _peer_is_local(self):
        return ipaddress.ip_address(self.client_address[0]).is_loopback

    def _authorized(self):
        """Loopback callers are this machine's own. Any other caller needs the cluster token."""
        if self._peer_is_local():
            return True
        token = cluster_token.read()
        return bool(token) and hmac.compare_digest(
            (self.headers.get("Authorization") or "").encode(), ("Bearer " + token).encode())

    def _refuse(self):
        body = json.dumps({"error": "bearer token required: send the cluster token as Authorization: Bearer"}).encode()
        self.send_response(401)
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @classmethod
    def _admit(cls):
        """Count a request in when it gets its slot. Returns the time."""
        with cls._count_lock:
            now = time.perf_counter()
            if Gateway._running == 0:
                Gateway._busy_since = now
            Gateway._running += 1
            return now

    @classmethod
    def _retire(cls):
        """Count a request out, before its slot is released."""
        with cls._count_lock:
            Gateway._running -= 1
            if Gateway._running == 0:
                Gateway._busy_s += time.perf_counter() - Gateway._busy_since

    @classmethod
    def _aggregate_rate(cls, samples):
        """Tokens per second of engine-busy time over a window of (admitted, finish, tokens)
        samples. Busy time is the union of the [admitted, finish] intervals: concurrent
        requests overlap, so they shorten it (that is the k>1 gain), and an idle gap between
        bursts is not served work, so it adds nothing. The queue wait before admission is
        outside the interval too."""
        if len(samples) < 2:
            return None
        busy = 0.0
        first, last = None, None
        for admitted, finish, _ in sorted((a, f, t) for a, f, t in samples):
            if last is None:
                first, last = admitted, finish
            elif admitted > last:
                busy += last - first
                first, last = admitted, finish
            else:
                last = max(last, finish)
        busy += last - first
        return sum(t for _, _, t in samples) / busy if busy > 0 else None

    @classmethod
    def _record_rate(cls, admitted, tokens, inflight=None):
        """Aggregate completion throughput over the last RATE_WINDOW completions on the
        gateway's own wall clock (per-request tok/s falls when streams share an engine,
        so it is the wrong gate signal). Above floor_tokps the configured k runs; at or
        below it the gate switches off and requests queue one at a time. resize() keeps
        one shared permit pool: waiters already parked re-check the new limit.

        Serving at k=1 can only measure the k=1 rate, so it can never show that k>1 would
        clear the floor. After PROBE_AFTER completions below the floor with the gate off,
        the gate allows the configured k again and judges it on a fresh window: two
        completions at k>1 that clear the floor keep it on, two that do not switch it off.

        With an adaptive controller attached (Workbook #144, Gateway.adaptive) the fixed
        floor gate is replaced by the Little's-Law controller: this completion feeds its
        turnover clock and one poll, where inflight is the units in flight including this
        one and queued is the requests parked at the Slots gate. Its clock runs only while a
        request is admitted: on the wall clock a pause between requests would read as a
        window of almost no throughput, and two of those lower the limit."""
        with cls._count_lock:
            finish = time.perf_counter()
            cls._measured.append((admitted, finish, tokens))
            if cls.adaptive is not None:
                inflight = max(1, int(inflight if inflight is not None
                                      else getattr(cls.slots, "held", 0)))
                queued = getattr(cls.slots, "waiting", 0)
                cls.adaptive.record_completion(tokens, inflight)
                busy = Gateway._busy_s + finish - Gateway._busy_since
                cls.adaptive.observe(queued=queued, inflight=inflight, generated=tokens,
                                     finished=1, latency=max(0.0, finish - admitted), now=busy)
                return
            rate = cls._aggregate_rate(list(cls._measured))
            if rate is None:
                return
            limit = getattr(cls.slots, "limit", None)  # a foreign gate (a test double) cannot resize
            if rate > cls.floor_tokps:
                k = cls.max_concurrent
                cls._off_count = 0
            else:
                cls._off_count += 1
                if limit == 1 and cls._off_count >= cls.PROBE_AFTER:
                    k = cls.max_concurrent  # probe: a fresh window decides
                    cls._measured.clear()
                    cls._off_count = 0
                else:
                    k = 1
            if limit is not None and k != limit:
                cls.slots.resize(k)

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            try:
                with urllib.request.urlopen(self.engine + "/health", timeout=2) as r:
                    r.read()
                return self._json(200, {"ok": True})
            except Exception:  # noqa: BLE001 - health check reports failure, not stack
                return self._json(503, {"ok": False})
        if not self._authorized():
            return self._refuse()
        if self.path in ("/metrics", "/v1/metrics"):
            body = prometheus_metrics(self.reasoning_cache)
            body = (body + adaptive_metrics(self.adaptive, self.prefix)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if self.path == "/v1/models":
            names = ["omarchy-cluster"]
            if self.handoff is not None:
                names.append(HANDOFF_MODEL)
            return self._json(200, {"object": "list", "data": [
                {"id": name, "object": "model", "owned_by": "omarchy-cluster"} for name in names]})
        if self.path in ("/models", "/v1/models/local"):
            from . import models
            return self._json(200, {"object": "list", "data": models.list_local()})
        if self.path in ("/status", "/v1/status"):
            try:
                with urllib.request.urlopen(self.engine + "/status", timeout=5) as r:
                    status = json.loads(r.read())
            except Exception as e:  # noqa: BLE001
                return self._json(502, {"error": "engine: %s" % e})
            with self._count_lock:
                status["running"] = Gateway._running
            return self._json(200, status)
        self._json(404, {"error": "not found"})

    def _handoff_reply(self, req):
        slots = self.handoff_slots
        if not slots.acquire(timeout=self.queue_wait_s):
            return self._json(503, {"error": "all handoff slots are busy; retry"})
        try:
            answer = self.handoff.complete(req)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except HandoffError as e:
            return self._json(502, {"error": str(e)})
        finally:
            slots.release()
        if not req.get("stream"):
            return self._json(200, answer)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        for frame in stream_frames(answer):
            self.wfile.write(frame.encode())
        self.wfile.flush()

    def do_POST(self):
        if not self._authorized():
            return self._refuse()
        if self.path in ("/models/pull", "/v1/models/pull"):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= 32 * 1024 * 1024:
                    raise ValueError("request body length must be between 0 and 33554432 bytes")
                req = json.loads(self.rfile.read(n) or b"{}")
                from . import models
                repo = req.get("repo") if isinstance(req, dict) else None
                if not models.valid_repo(repo):
                    raise ValueError("body must be a JSON object with a \"repo\" field like \"org/name\"")
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            from . import models
            try:
                path = models.pull(repo)
            except models.ModelsError as e:
                return self._json(500, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - a failed download is a client-visible error
                return self._json(502, {"error": "pull: %s" % e})
            total, weights = models._snapshot_info(path)
            return self._json(200, {"repo": repo, "path": path, "bytes": total, "weights": weights})
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= 32 * 1024 * 1024:
                raise ValueError("request body length must be between 0 and 33554432 bytes")
            req = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(req, dict):
                raise TypeError("request body must be a JSON object")
            payload = {"prompt": req.get("prompt"), "messages": req.get("messages"),
                       "max_tokens": int(req.get("max_tokens", 64)),
                       "timing": bool(req.get("timing")), "raw": bool(req.get("raw")),
                       "stream": bool(req.get("stream"))}
            if payload["max_tokens"] < 1:  # the engines read -1 as no limit: one request would hold the engine
                raise ValueError("max_tokens must be at least 1")
            sampling = _sampling(req)
            payload["greedy"] = sampling is None
            if sampling:
                payload["sampling"] = sampling
            asked = req.get("model")
            if self.handoff is not None and asked == HANDOFF_MODEL:
                if self.path != "/v1/chat/completions":
                    raise ValueError("handoff requires /v1/chat/completions")
                return self._handoff_reply(req)
            if isinstance(payload.get("messages"), list):
                # The JSON decoder made this tree for this request, and the remaining
                # path only reads non-message fields from req. No snapshot is needed.
                payload, rs = prepare_chat_request(payload, self.reasoning_cache, in_place=True)
                if not rs.get("skipped"):
                    print(structured_log("prepare", self.reasoning_cache, request_stats=rs), flush=True)
                aid = req.get("assistant_message_id")
                arc = req.get("assistant_reasoning_content")
                if isinstance(aid, str) and isinstance(arc, str) and arc:
                    record_chat_completion({}, self.reasoning_cache,
                        assistant_id=aid, reasoning_content=arc)
            if asked and asked != "omarchy-cluster":
                # the app's model picker must not silently answer with the loaded model (issue 71)
                try:
                    with urllib.request.urlopen(self.engine + "/status", timeout=5) as r:
                        loaded = (json.loads(r.read()) or {}).get("model")
                except Exception:  # noqa: BLE001 - an unreachable engine stays the engine's 502 path
                    loaded = None
                if loaded and str(asked) not in _names(loaded):
                    return self._json(400, {"error": "gateway has %s loaded; refusing request for %s"
                                             % (loaded, asked)})
        except (ValueError, TypeError, OverflowError) as e:
            return self._json(400, {"error": str(e)})
        data = json.dumps(payload).encode()
        prefix_fut = None
        if self.prefix is not None:
            # Out-of-process hashing (Workbook #144): submit before admission so the digest
            # computes off the request thread while the request waits for its slot.
            prefix_fut = self.prefix.submit(_prompt_text(payload))
        rq = urllib.request.Request(self.engine + "/generate", data=data,
                                    headers={"Content-Type": "application/json"})
        slots = self.slots  # the gate resizes in place; release the object you acquired
        if not slots.acquire(timeout=self.queue_wait_s):
            body = json.dumps({"error": "all %d request slots are busy; retry"
                               % getattr(slots, "limit", self.max_concurrent)}).encode()
            self.send_response(503)
            self.send_header("Retry-After", "5")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        admitted = self._admit()  # exclude queued time; the engine starts work now
        if payload.get("stream"):
            # SSE pass-through (issue 95): engine chunk events become OpenAI delta chunks,
            # the engine's final event becomes a terminating chunk with usage and [DONE].
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                now = int(time.time())
                for item in _engine_items(rq, self.engine):
                    if "chunk" in item:
                        body = json.dumps({"id": "chatcmpl-omarchy-%d" % now, "created": now,
                                           "model": req.get("model", "omarchy-cluster"),
                                           "object": "chat.completion.chunk",
                                           "choices": [{"index": 0,
                                                        "delta": {"content": item["chunk"]}}]})
                    else:
                        if item.get("error"):
                            body = json.dumps({"error": item["error"]})
                        else:
                            self._record_rate(admitted, item.get("completion_tokens", 0),
                                              inflight=getattr(slots, "held", 0))
                            body = json.dumps({"id": "chatcmpl-omarchy-%d" % now, "created": now,
                                               "model": req.get("model", "omarchy-cluster"),
                                               "object": "chat.completion.chunk",
                                               "choices": [{"index": 0, "delta": {},
                                                            "finish_reason": item.get("finish_reason", "stop")}],
                                               "usage": {"prompt_tokens": item.get("prompt_tokens", 0),
                                                         "completion_tokens": item.get("completion_tokens", 0)},
                                               "timings": {"prefill_ms": item.get("prefill_ms"),
                                                           "decode_ms": item.get("decode_ms"),
                                                           "tokens_per_s": item.get("tokps"),
                                                           **self._prefix_timing(prefix_fut)}})
                    self.wfile.write(("data: %s\n\n" % body).encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            finally:
                self._retire()
                slots.release()
        try:
            with urllib.request.urlopen(rq, timeout=_stream_timeout()) as r:
                res = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 400:  # the engine refused the request itself: the client needs its reason
                return self._json(400, {"error": _error_text(e)})
            return self._json(502, {"error": "engine: %s" % e})
        except Exception as e:  # noqa: BLE001
            return self._json(502, {"error": "engine: %s" % e})
        else:
            if not res.get("client_error") and "error" not in res:
                # Like streaming, record while we still hold the permit.
                # Releasing first could admit a replacement at the old
                # limit and count both it and this completion in turnover.
                self._record_rate(admitted, res["completion_tokens"],
                                  inflight=getattr(slots, "held", 0))
        finally:
            self._retire()
            slots.release()
        if res.get("client_error"):
            return self._json(400, {"error": res["error"]})
        if "error" in res:
            return self._json(502, {"error": "engine: %s" % res["error"]})
        now = int(time.time())
        common = {
            "id": "chatcmpl-omarchy-%d" % now,
            "created": now,
            "model": req.get("model", "omarchy-cluster"),
            "usage": {"prompt_tokens": res["prompt_tokens"],
                      "completion_tokens": res["completion_tokens"],
                      "total_tokens": res["prompt_tokens"] + res["completion_tokens"]},
            "timings": {"prefill_ms": res["prefill_ms"], "decode_ms": res["decode_ms"],
                        "tokens_per_s": res["tokps"],
                        **{k: res[k] for k in ("poll_ms", "step_ms", "expert_read") if k in res},
                        **({"llama_server": res["raw_timings"]} if "raw_timings" in res else {}),
                        **self._prefix_timing(prefix_fut)},
        }
        finish = res.get("finish_reason", "stop")
        if self.path == "/v1/chat/completions":
            return self._json(200, {**common, "object": "chat.completion", "choices": [{
                "index": 0,
                "message": _assistant_message(res, req),
                "finish_reason": finish}]})
        return self._json(200, {**common, "object": "text_completion", "choices": [{
            "index": 0, "text": res["text"], "finish_reason": finish}]})




def _assistant_message(res, req):
    msg = {"role": "assistant", "content": res["text"]}
    aid = req.get("assistant_message_id") if isinstance(req, dict) else None
    arc = res.get("reasoning_content") or (req.get("assistant_reasoning_content") if isinstance(req, dict) else None)
    if isinstance(aid, str) and aid:
        msg["id"] = aid
    if isinstance(arc, str) and arc:
        msg["reasoning_content"] = arc
        record_chat_completion({}, Gateway.reasoning_cache,
            assistant_id=msg.get("id"), reasoning_content=arc)
    return msg

def _error_text(http_error):
    try:
        return json.loads(http_error.read())["error"]
    except (ValueError, KeyError, TypeError):
        return str(http_error)


def _engine_items(rq, engine):
    """The engine's reply to a streamed request as items. The client already has its 200, so an engine
    that refuses, fails or breaks off mid-reply ends the stream with one error item, never in silence."""
    try:
        with urllib.request.urlopen(rq, timeout=_stream_timeout()) as r:
            if "text/event-stream" in r.headers.get("Content-Type", ""):
                final = False
                for item in _sse_items(r):
                    final = "chunk" not in item
                    yield item
                if not final:
                    raise ConnectionError("the stream ended before its final event")
            else:
                # JSON-only engines (llama.cpp, sushi) ignore `stream`; replay their reply as a
                # chunk + final event so callers still get the completion (issue 120).
                yield from _json_reply_items(json.loads(r.read()), engine)
    except urllib.error.HTTPError as e:
        yield {"error": _error_text(e) if e.code == 400 else "engine: %s" % e}
    except Exception as e:  # noqa: BLE001 - the reason goes to the client as an event
        yield {"error": "engine: %s" % e}


def _sse_items(response):
    """Yield parsed JSON payloads from an engine's SSE data: lines."""
    for raw in response:
        line = raw.decode(errors="replace").strip()
        if line.startswith("data: "):
            yield json.loads(line[6:])


def _json_reply_items(res, engine="engine"):
    """Replay a non-SSE /generate reply as a chunk item plus a final item, so
    JSON-only engines (llama.cpp, sushi) still satisfy the stream contract.
    A client_error without an error string names the engine instead of the
    generic text; a string client_error is itself the message."""
    if not isinstance(res, dict):
        yield {"error": "engine: malformed reply"}
        return
    if res.get("error") or res.get("client_error"):
        err = res.get("error")
        if not err:
            client_error = res.get("client_error")
            err = client_error if isinstance(client_error, str) \
                else "%s: client error" % engine
        yield {"error": err}
        return
    yield {"chunk": res.get("text") or ""}
    yield res


def _number(req, key, lo, hi, lo_open=False):
    v = req.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo < v if lo_open else lo <= v) or v > hi:
        raise ValueError("%s must be a number in %s%s, %s]" % (key, "(" if lo_open else "[", lo, hi))
    return v


def _names(loaded):
    """Every name a request may use for the loaded model: the name itself, its last path part, and for a GGUF file kept
    under its repo id (Darkhorse's models/<org>/<repo>/<file>.gguf) that <org>/<repo>: the catalog asks by repo id."""
    loaded = str(loaded)
    names = {loaded, loaded.rsplit("/", 1)[-1]}
    parts = loaded.split("/")
    if loaded.endswith(".gguf") and len(parts) >= 3:
        names.add("/".join(parts[-3:-1]))
    return names


def _sampling(req):
    """Sampling settings from an OpenAI-style request: None for greedy (temperature 0). Without a temperature the
    engine picks it: the model card's sampling, with this request's top_p and seed, or greedy for a model without one."""
    temperature = _number(req, "temperature", 0, 2)
    top_p = _number(req, "top_p", 0, 1, lo_open=True)
    seed = req.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32):
        raise ValueError("seed must be an integer in [0, 2**32)")
    if temperature == 0:
        return None
    return {k: v for k, v in (("temperature", temperature), ("top_p", top_p), ("seed", seed)) if v is not None}


def _prompt_text(payload):
    """Append-only text for prompt-prefix hashing: the raw prompt, or every chat message's
    role and content in order, so a growing conversation shares the prefix it shares with
    the engine (Workbook #144, renderer prefix preservation)."""
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        parts.append("%s\x00%s\n" % (m.get("role", ""), content))
    return "".join(parts)


def _prom_name(key):
    """Prometheus metric name for a concurrency gauge key like ``concurrency/queued_share``."""
    return "omarchy_gateway_" + key.replace("/", "_").replace("-", "_")


def adaptive_metrics(adaptive, prefix=None):
    """Prometheus text for the concurrency controller and the prompt-prefix hasher (empty when both off)."""
    if adaptive is None and prefix is None:
        return ""
    lines = []
    if adaptive is not None:
        for key, value in adaptive.gauges().items():
            name = _prom_name(key)
            lines.append("# TYPE %s gauge" % name)
            lines.append("%s %s" % (name, value))
    if prefix is not None:
        snap = prefix.index.snapshot()
        for key in ("requests", "blocks", "reused_blocks", "seen_blocks"):
            name = "omarchy_gateway_prompt_prefix_%s" % key
            lines.append("# TYPE %s counter" % name)
            lines.append("%s %d" % (name, snap[key]))
        hstats = prefix.hasher.stats()
        lines.append("# TYPE omarchy_gateway_prompt_hash_fallbacks_total counter")
        lines.append("omarchy_gateway_prompt_hash_fallbacks_total %d" % hstats["inline_fallbacks"])
        lines.append("# TYPE omarchy_gateway_prompt_hash_mode info")
        lines.append('omarchy_gateway_prompt_hash_mode{mode="%s"} 1' % hstats["mode"])
    return "\n".join(lines) + "\n"


def serve(port=GATEWAY_PORT, engine="http://127.0.0.1:8031", max_concurrent=MAX_CONCURRENT,
          floor_tokps=CONCURRENCY_FLOOR_TOKPS, handoff_config=None):
    config = handoff_config or os.environ.get("OMARCHY_HANDOFF_CONFIG")
    Gateway.handoff = None
    if config:
        with open(config, encoding="utf-8") as f:
            Gateway.handoff = HandoffRouter.from_config(json.load(f))
    Gateway.engine = engine.rstrip("/")
    Gateway.reasoning_cache = default_cache()
    Gateway.max_concurrent = max_concurrent
    Gateway.floor_tokps = floor_tokps
    Gateway.slots = Slots(max_concurrent)
    Gateway.handoff_slots = Slots(max_concurrent)
    Gateway._measured.clear()
    Gateway._off_count = 0
    # Workbook #144: out-of-process prompt-prefix hashing on by default (lazy worker);
    # OMARCHY_PROMPT_PREFIX_HASH=0 turns it off.
    Gateway.prefix = PrefixTracker() if os.environ.get("OMARCHY_PROMPT_PREFIX_HASH", "1") != "0" else None
    # Opt-in Little's-Law adaptive concurrency over the same Slots gate: replaces the fixed
    # floor gate with a climb/step/trim controller. Off unless OMARCHY_ADAPTIVE_CONCURRENCY=1.
    if os.environ.get("OMARCHY_ADAPTIVE_CONCURRENCY", "0") not in ("0", "", "false", "False"):
        adaptive = AdaptiveConcurrency(max_cap=max_concurrent, min_cap=1, initial=max_concurrent,
                                       clock=time.perf_counter)
        adaptive.bind(set_limit=Gateway.slots.resize, get_inflight=lambda: Gateway.slots.held)
        Gateway.adaptive = adaptive
    else:
        Gateway.adaptive = None
    srv = ThreadingHTTPServer(("0.0.0.0", port), Gateway)
    srv.daemon_threads = True
    print("omarchy-cluster gateway on :%d -> engine %s" % (port, Gateway.engine), flush=True)
    srv.serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omarchy-cluster gateway")
    ap.add_argument("--port", type=int, default=GATEWAY_PORT)
    ap.add_argument("--engine", default="http://127.0.0.1:8031")
    ap.add_argument("--handoff-config", metavar="FILE",
                    help="enable model 'handoff' with planner, scorer and workers JSON (or OMARCHY_HANDOFF_CONFIG)")
    ap.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT, metavar="N",
                    help="requests the gateway passes to the engine at once; more wait for a slot (default %(default)s)")
    ap.add_argument("--concurrency-floor-tokps", type=float, default=CONCURRENCY_FLOOR_TOKPS, metavar="TOKPS",
                    help="aggregate tok/s below which k>1 switches down to k=1 (default %(default)s = disabled)")
    ap.add_argument("--adaptive-concurrency", action="store_true",
                    help="size concurrency by Little's-Law queued share and throughput elasticity "
                         "(climb/step/trim; replaces the floor gate; or OMARCHY_ADAPTIVE_CONCURRENCY=1)")
    ap.add_argument("--no-prompt-prefix-hash", action="store_true",
                    help="keep prompt-prefix SHA-256 hashing in-process (or OMARCHY_PROMPT_PREFIX_HASH=0)")
    args = ap.parse_args(argv)
    if args.max_concurrent < 1:
        ap.error("--max-concurrent must be at least 1")
    if args.concurrency_floor_tokps < 0:
        ap.error("--concurrency-floor-tokps must be >= 0")
    if args.adaptive_concurrency:
        os.environ["OMARCHY_ADAPTIVE_CONCURRENCY"] = "1"
    if args.no_prompt_prefix_hash:
        os.environ["OMARCHY_PROMPT_PREFIX_HASH"] = "0"
    serve(port=args.port, engine=args.engine, max_concurrent=args.max_concurrent,
          floor_tokps=args.concurrency_floor_tokps, handoff_config=args.handoff_config)


if __name__ == "__main__":
    main()
