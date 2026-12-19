"""Opt-in text handoff, above (and independent of) each node's decode policy.

A Node consumes one JSON object and returns one. Chat nodes speak buffered
OpenAI chat; a scorer consumes Nemotron Decision /v1/systemone and returns
answers.route or just {choice, confidence} (e.g. an in-process ANE scorer).
Only operator-supplied worker labels are actionable. No KV, hidden reasoning,
tools, credentials or session state cross model boundaries.
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from urllib.parse import urlsplit

HANDOFF_MODEL = "handoff"


class HandoffError(RuntimeError):
    """The planner cannot answer even without delegation."""


def _number(value):
    try:
        return type(value) in (float, int) and value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class Node:
    model: str
    call: Callable[[dict], dict]
    description: str = ""
    usd_per_million: float | None = None  # blended rate, unless usage supplies cost_usd

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip() or not callable(self.call):
            raise ValueError("each node needs a model and callable")
        if not isinstance(self.description, str):
            raise ValueError("description must be text")
        if self.usd_per_million is not None and not _number(self.usd_per_million):
            raise ValueError("invalid usd_per_million")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def http_node(*, url, model, timeout_s=120, **options):
    """Full URL of an approved endpoint. Never forward caller headers or follow redirects."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("expected an HTTP(S) endpoint without embedded credentials")
    if not _number(timeout_s) or not 0 < timeout_s <= 3600:
        raise ValueError("invalid endpoint timeout_s")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)

    def post(body):
        data = json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
        with opener.open(request, timeout=timeout_s) as response:
            limit = 4 * 1024 * 1024
            raw = response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("oversized reply")
            return json.loads(raw)

    return Node(model, post, **options)


def _usage(reply, node):
    usage = reply.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    tokens = usage.get("total_tokens")
    if tokens is None:
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        output = usage.get("completion_tokens", usage.get("output_tokens", 0))
        if type(prompt) is int and type(output) is int and min(prompt, output) >= 0:
            tokens = prompt + output
    if type(tokens) is not int or not _number(tokens):
        tokens = None
    cost = usage.get("cost_usd", reply.get("cost_usd"))
    if not _number(cost):
        cost = None if tokens is None or node.usd_per_million is None else tokens * (node.usd_per_million / 1e6)
    return {"tokens": tokens, "cost_usd": cost if _number(cost) else None}


def _usage_dict(reply):
    """Client-facing usage: only validated non-negative int counts, or {}."""
    usage = reply.get("usage")
    if not isinstance(usage, dict):
        return {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    output = usage.get("completion_tokens", usage.get("output_tokens"))
    total = usage.get("total_tokens")
    out = {}
    if type(prompt) is int and prompt >= 0:
        out["prompt_tokens"] = prompt
    if type(output) is int and output >= 0:
        out["completion_tokens"] = output
    if type(total) is int and total >= 0:
        out["total_tokens"] = total
    elif out:
        out["total_tokens"] = out.get("prompt_tokens", 0) + out.get("completion_tokens", 0)
    return out

def _messages(body):
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
        or not isinstance(m.get("content"), str) or m.get("tool_calls") for m in messages
    ) or messages[-1]["role"] != "user":
        raise ValueError("handoff requires text messages ending in a user turn")
    if any(k in body for k in ("prompt", "tools", "tool_choice", "response_format", "session", "root_prefix", "parity")):
        raise ValueError("handoff supports stateless text chat only")
    return [{"role": m["role"], "content": m["content"]} for m in messages]


@dataclass(frozen=True)
class Decision:
    reason: str
    confidence: float | None = None
    target: str = "planner"


def _invoke(stages, stage, node, payload):
    event = {"stage": stage, "model": node.model, "cost_usd": None, "tokens": None}
    stages.append(event)
    before = time.perf_counter()
    try:
        reply = node.call({"model": node.model, **deepcopy(payload)})
        if not isinstance(reply, dict) or "error" in reply:
            raise ValueError("bad reply")
        event.update(_usage(reply, node))
        if stage == "decision":
            return reply["answers"]["route"] if "answers" in reply else reply
        choice = reply["choices"][0]
        text = choice["message"]["content"]
        if not isinstance(text, str) or not text.strip() or choice["message"].get("tool_calls"):
            raise ValueError("not a text answer")
        if choice.get("finish_reason") not in (None, "stop", "length"):
            raise ValueError("unexpected finish reason")
        return reply
    except Exception:  # a failing plugin must not expose a prompt or pick another worker
        event["failed"] = True
        return None
    finally:
        event["latency_ms"] = (time.perf_counter() - before) * 1000


class HandoffRouter:
    """Plan once, score once, try at most one worker; otherwise answer on the planner."""

    def __init__(self, planner: Node, workers: Mapping[str, Node], scorer: Node | None, *,
                 threshold: float = 0.85, plan_tokens: int = 512):
        if not _number(threshold) or threshold > 1:
            raise ValueError("threshold must be in [0, 1]")
        if type(plan_tokens) is not int or plan_tokens < 1:
            raise ValueError("plan_tokens must be positive")
        if not workers or any(not isinstance(k, str) or not k.strip() or k == "planner" for k in workers):
            raise ValueError("supply named workers; 'planner' is reserved")
        self.planner, self.workers, self.scorer = planner, dict(workers), scorer
        self.threshold, self.plan_tokens = threshold, plan_tokens

    @classmethod
    def from_config(cls, config, chat_node=http_node):
        """Bind trusted configuration once, never URLs from the chat request."""
        options = dict(config)
        planner = chat_node(**options.pop("planner"))
        workers = {key: chat_node(**spec) for key, spec in options.pop("workers").items()}
        scorer = options.pop("scorer", None)
        if scorer is not None:
            scorer = http_node(**{"timeout_s": 5, **scorer})
        return cls(planner, workers, scorer, **options)

    def _question(self, messages, plan):
        criteria = {"planner": "Keep on the reasoning model if the plan needs more reasoning or is uncertain."}
        criteria.update({key: node.description or node.model for key, node in self.workers.items()})
        return {"state": {"messages": messages, "plan": plan}, "questions": {"route": {
            "type": "choice", "instructions": "Which model can reliably implement this plan?",
            "criteria": criteria}}}

    def decide(self, score) -> Decision:
        """The scorer can nominate one configured tier, never a URL or model override."""
        if score is None:
            return Decision("scorer_failed")
        if not isinstance(score, dict):
            return Decision("invalid_decision")
        label, value = score.get("choice"), score.get("confidence")
        if not isinstance(label, str) or not _number(value) or value > 1:
            return Decision("invalid_decision")
        if label == "planner":
            return Decision("keep_planner", value)
        if label not in self.workers:
            return Decision("unknown_worker", value)
        if value < self.threshold:
            return Decision("low_confidence", value)
        return Decision("delegated", value, label)

    def complete(self, body: Mapping) -> dict:
        messages = _messages(body)
        limit = body.get("max_tokens", 512)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_tokens must be a positive integer")
        started = time.perf_counter()
        stages = []

        def chat(stage, node, turns, tokens):
            return _invoke(stages, stage, node, {
                "messages": turns, "max_tokens": tokens, "stream": False, "temperature": 0})

        answer = None
        decision = Decision("no_scorer")
        if self.scorer is not None:
            request = messages[-1]["content"] + "\n\nWrite only a concise implementation plan, not the final answer."
            draft = chat("plan", self.planner, [*messages[:-1], {"role": "user", "content": request}], self.plan_tokens)
            decision = Decision("plan_failed")
            if draft and draft["choices"][0].get("finish_reason") != "length":
                plan = draft["choices"][0]["message"]["content"]
                score = _invoke(stages, "decision", self.scorer, self._question(messages, plan))
                decision = self.decide(score)
                if decision.target != "planner":
                    turns = [*messages, {"role": "assistant", "content": plan},
                             {"role": "user", "content": "Implement the plan and give the final answer."}]
                    answer = chat("worker", self.workers[decision.target], turns, limit)
                    if not answer:
                        decision = Decision("worker_failed", decision.confidence)
        if answer is None:
            answer = chat("fallback", self.planner, messages, limit)
        if answer is None:
            raise HandoffError("handoff planner failed")
        costs = [event["cost_usd"] for event in stages]
        total = None if None in costs else sum(costs)
        meta = {"target": decision.target, "reason": decision.reason, "confidence": decision.confidence,
                "threshold": self.threshold, "latency_ms": (time.perf_counter() - started) * 1000,
                "cost_usd": total if _number(total) else None, "stages": stages}
        choice = answer["choices"][0]
        return {"id": answer.get("id") or f"chatcmpl-{time.time_ns()}", "object": "chat.completion",
                "created": int(time.time()), "model": HANDOFF_MODEL, "handoff": meta,
                "usage": _usage_dict(answer), "choices": [{
                    "index": 0, "finish_reason": choice.get("finish_reason") or "stop",
                    "message": {"role": "assistant", "content": choice["message"]["content"]}}]}


def stream_frames(answer):
    """Buffer until the final node succeeds; never stream a plan or a partial failed attempt."""
    common = {k: answer[k] for k in ("id", "model", "created")}
    common["object"] = "chat.completion.chunk"
    choice = answer["choices"][0]
    yield "data: " + json.dumps({**common, "choices": [
        {"index": 0, "delta": choice["message"], "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps({**common, "choices": [
        {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
        "usage": answer["usage"], "handoff": answer["handoff"]}) + "\n\n"
    yield "data: [DONE]\n\n"
