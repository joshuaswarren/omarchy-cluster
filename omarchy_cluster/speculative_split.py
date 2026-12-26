"""Runtime split scheduler for provisioned draft and greedy verification adapters."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
import time
from collections import deque
from functools import lru_cache
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import probe
from .dflash_edge_hub import EdgeHubError, _DflashHttpHandler, _post
from .dflash_spec import MAX_MAX_TOKENS

SCHEMA = "omarchy-cluster/spec-split/v1"
HTTP_ENVELOPE_BYTES = 256  # estimate only; profile timings include backend processing
TOKEN_JSON_BYTES = 8


class SplitError(ValueError):
    """A deployment is not usable or an adapter broke the commit contract."""


@dataclass(frozen=True)
class Round:
    width: int
    ms: float
    counts: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    target: dict
    draft: dict | None
    rounds: dict[int, Round]
    widths: tuple[int, ...]  # pick by remaining tokens; zero means finish on target
    estimated_ms: float
    direct_ms: float
    setup_ms: float = 0.0

    def summary(self):
        return {"target": self.target["id"], "verifier_nodes": self.target["nodes"],
                "verifier_fabric": self.target["fabric"],
                "draft": self.draft["id"] if self.draft else None,
                "draft_node": self.draft["node"] if self.draft else None,
                "initial_width": self.widths[-1], "estimated_ms": round(self.estimated_ms, 3),
                "direct_ms": round(self.direct_ms, 3), "setup_ms": round(self.setup_ms, 3)}


def _pair(links, a, b):
    return next((p for p in links.get("pairs", []) if {p["a"], p["b"]} == {a, b} and not p.get("error")), None)


def _rpc_ms(links, a, b, sent, received, endpoint):
    """The adapter leg is HTTP/TCP, even when the verifier's internal fabric is RoCE."""
    if a == b:
        return 0.0  # local RPC overhead belongs in the measured adapter times
    pair = _pair(links, a, b)
    if pair is None:
        return None
    best = None
    for route in pair.get("routes") or ([pair["pinned"]] if pair.get("pinned") else []):
        rtt = route.get("rtt_tcp_ms")
        if rtt is None or not probe.usable(route) or not probe.measured_gbps(route):
            continue
        route_a = route.get("a_node", pair["a"])
        forward, reverse = route["gbps_a2b"], route["gbps_b2a"]
        if a != route_a:
            forward, reverse = reverse, forward
        if endpoint != route.get("b_ip" if a == route_a else "a_ip"):
            continue  # price the address the adapter really uses, not a faster cable with a different IP
        ms = rtt + sent / (forward * 125000) + received / (reverse * 125000)
        best = ms if best is None else min(best, ms)
    return best


def _fits(profile, node, resident_bytes):
    # These are pre-deployment allocatable budgets, not free bytes measured after loading the workload.
    return node in profile["budgets"] and resident_bytes <= profile["budgets"][node]


def _verifier_ok(profile, target):
    names = target["nodes"]
    if not names or set(names) != target["resident_bytes"].keys():
        return False
    if not all(_fits(profile, n, target["resident_bytes"][n]) for n in names):
        return False
    if len(names) < 2:
        return True
    for a, b in zip(names, names[1:] + names[:1]):
        pair = _pair(profile["links"], a, b)
        route = probe.current_pin(pair, allow_pin_only=True) if pair else None
        if route is None:
            return False
        if target["fabric"] == "rocev2" and not (route.get("rdma_capable") and (route.get("latency_us") or 0) > 0):
            return False
    return True


def _direct_cost(profile, target, tokens, *, with_prompt):
    sent = HTTP_ENVELOPE_BYTES + (profile["prompt_wire_bytes"] if with_prompt else 0)
    received = HTTP_ENVELOPE_BYTES + tokens * TOKEN_JSON_BYTES
    rpc = _rpc_ms(profile["links"], profile["coordinator"], target["nodes"][-1], sent, received,
                  urlsplit(target["url"]).hostname)
    return None if rpc is None else tokens * target["decode_ms"] + rpc


def _candidates(profile, target, draft):
    if (draft["verifier"] != target["id"] or draft["target"] != target["model"]
            or draft["tokenizer"] != target["tokenizer"]
            or draft.get("state_format") not in (None, target.get("state_format"))
            or draft["node"] in target["nodes"] or not _fits(profile, draft["node"], draft["resident_bytes"])):
        return None
    links, coordinator, lead = profile["links"], profile["coordinator"], target["nodes"][-1]
    target_ip, draft_ip = urlsplit(target["url"]).hostname, urlsplit(draft["url"]).hostname
    state_bytes = target["state_wire_bytes"] if draft.get("state_format") else 0
    prompt_bytes = profile["prompt_wire_bytes"]
    target_open = _rpc_ms(links, coordinator, lead, HTTP_ENVELOPE_BYTES + prompt_bytes,
                          HTTP_ENVELOPE_BYTES + profile["prompt_tokens"] * TOKEN_JSON_BYTES + state_bytes, target_ip)
    draft_open = _rpc_ms(links, coordinator, draft["node"], HTTP_ENVELOPE_BYTES
                         + profile["prompt_tokens"] * TOKEN_JSON_BYTES, HTTP_ENVELOPE_BYTES, draft_ip)
    if target_open is None or draft_open is None:
        return None
    rounds = {}
    max_width = max((cell["width"] for cell in draft["widths"]), default=0)
    for cell in draft["widths"]:
        k = cell["width"]
        verify_ms = target["verify_ms"].get(str(k))  # calibrated batched verification on the whole deployed target
        if verify_ms is None:
            continue
        # Account for last round's accepted prefix + verifier token and any returned target state.
        proposal = _rpc_ms(links, coordinator, draft["node"],
                           HTTP_ENVELOPE_BYTES + (max_width + 1) * TOKEN_JSON_BYTES + state_bytes,
                           HTTP_ENVELOPE_BYTES + k * TOKEN_JSON_BYTES, draft_ip)
        verify = _rpc_ms(links, coordinator, lead, HTTP_ENVELOPE_BYTES + k * TOKEN_JSON_BYTES,
                         HTTP_ENVELOPE_BYTES + TOKEN_JSON_BYTES + state_bytes, target_ip)
        if proposal is None or verify is None:
            continue
        counts = tuple(cell["accepted_prefix_counts"])
        if k < 1 or len(counts) != k + 1 or any(x < 0 for x in counts) or not sum(counts):
            raise SplitError(f"{draft['id']}: width {k} needs an accepted-prefix histogram over 0..{k}")
        rounds[k] = Round(k, cell["draft_ms"] + verify_ms + proposal + verify, counts)
    setup = target_open + draft_open + target["spec_setup_ms"] + draft["setup_ms"]
    return rounds, setup


def _policy(target, profile, rounds, tokens):
    """Finite-horizon minimum latency: a round emits accepted-prefix + one authoritative token."""
    values, widths = [], []
    for left in range(tokens + 1):
        best = _direct_cost(profile, target, left, with_prompt=False)
        chosen = 0
        for k, cell in sorted(rounds.items()):
            if k >= left:  # leave a slot for correction/bonus, never run past the requested generation
                continue
            expected = cell.ms + math.fsum(count * values[left - accepted - 1]
                                           for accepted, count in enumerate(cell.counts)) / sum(cell.counts)
            if expected < best:
                best, chosen = expected, k
        values.append(best)
        widths.append(chosen)
    return values[-1], tuple(widths)


def select(profile, model, tokens, *, allow_draft=True):
    """Pick one deployed target and at most one compatible draft for the entire request."""
    if profile["schema"] != SCHEMA or not 1 <= tokens <= MAX_MAX_TOKENS:
        raise SplitError("expected a spec-split v1 profile and a supported generation length")
    best = None
    for target in sorted(profile["targets"], key=lambda t: t["id"]):
        if target["model"] != model or not _verifier_ok(profile, target):
            continue
        baseline = _direct_cost(profile, target, tokens, with_prompt=True)
        if baseline is None:
            continue
        direct = Plan(target, None, {}, (0,) * (tokens + 1), baseline, baseline)
        if best is None or direct.estimated_ms < best.estimated_ms:
            best = direct
        for draft in sorted(profile["drafts"], key=lambda d: d["id"]) if allow_draft else ():
            candidate = _candidates(profile, target, draft)
            if not candidate or not candidate[0]:
                continue
            rounds, setup = candidate
            latency, widths = _policy(target, profile, rounds, tokens)
            if widths[-1] and setup + latency < best.estimated_ms:
                best = Plan(target, draft, rounds, widths, setup + latency, baseline, setup)
    if best is None:
        raise SplitError(f"no reachable, memory-feasible verifier deployment for {model}")
    return best


def _call(adapter, path, payload, post):
    try:
        result = post(adapter["url"].rstrip("/") + path, payload)
    except json.JSONDecodeError as exc:
        raise SplitError(f"{adapter['id']} {path}: expected an adapter JSON reply") from exc
    if not isinstance(result, dict):
        raise SplitError(f"{adapter['id']} {path}: expected an adapter JSON object")
    if result.get("error"):
        raise SplitError(f"{adapter['id']} {path}: {result['error']}")
    return result


def _commit(reply, proposed):
    """Only the verifier can commit output. An ordinary round always makes progress."""
    n = reply["accepted"]
    stop = reply.get("stop", False)
    next_token = reply.get("next_token")
    if type(n) is not int or not 0 <= n <= len(proposed):
        raise SplitError("verifier accepted a prefix outside the proposed block")
    if (not stop or next_token is not None) and type(next_token) is not int:
        raise SplitError("verifier did not supply an authoritative correction or bonus token")
    return proposed[:n] + ([next_token] if next_token is not None else []), stop


def generate(profile, model, request, *, post=_post, clock=time.perf_counter, pick=None):
    """Drive provisioned engines, never a simulator; one target KV session is authoritative."""
    tokens = request.get("max_tokens", 64)
    greedy = request.get("greedy") is True and not request.get("sampling")
    plan = pick(tokens, greedy) if pick is not None else select(profile, model, tokens, allow_draft=greedy)
    target, draft = plan.target, plan.draft
    report = {**plan.summary(), "verified_rounds": 0, "proposed_tokens": 0, "accepted_tokens": 0, "fallback": None}
    if draft is None:
        result = _call(target, "/generate", {**request, "stream": False}, post)
    else:
        ts = ds = None
        remaining, committed = tokens, []
        recent = deque(maxlen=2)
        use_state = bool(draft.get("state_format"))
        try:
            opened = _call(target, "/spec/start", {"model": model, "request": {**request, "stream": False},
                                                   "state_format": draft.get("state_format")}, post)
            ts = opened["session"]
            state = opened.get("state") if use_state else None
            if len(opened["prompt_ids"]) > profile["prompt_tokens"]:
                report["fallback"] = "prompt-outside-calibration"
            elif use_state and state is None:
                report["fallback"] = "missing-initial-target-state"
            else:
                ds = _call(draft, "/spec/draft-start", {"draft": draft["id"], "target": model,
                                                         "prompt_ids": opened["prompt_ids"]}, post)["session"]
                for _ in range(tokens):
                    width = plan.widths[remaining]
                    if not width:
                        if remaining:
                            report["fallback"] = "target-faster-at-tail"
                        break
                    t0 = clock()
                    # Only the preceding round's authoritative delta, never the entire prefix:
                    # the draft adapter reconciles it with its pending proposals before drafting.
                    payload = {"session": ds, "width": width, "committed": committed}
                    if use_state:
                        payload["state"] = state
                    proposed = _call(draft, "/spec/propose", payload, post)["tokens"]
                    if len(proposed) != width or any(type(t) is not int for t in proposed):
                        raise SplitError("draft did not return the requested block of token ids")
                    verified = _call(target, "/spec/verify", {"session": ts, "tokens": proposed}, post)
                    committed, stop = _commit(verified, proposed)
                    remaining -= len(committed)
                    report["verified_rounds"] += 1
                    report["proposed_tokens"] += width
                    report["accepted_tokens"] += verified["accepted"]
                    if stop or not remaining:
                        remaining = 0
                        break
                    state = verified.get("state") if use_state else None
                    if use_state and state is None:
                        report["fallback"] = "missing-next-target-state"
                        break
                    recent.append(((clock() - t0) * 1000, len(committed)))
                    if len(recent) == recent.maxlen and sum(ms for ms, _ in recent) > target["decode_ms"] * sum(n for _, n in recent):
                        report["fallback"] = "measured-rounds-slower-than-target"
                        break
            # Target owns decoded text, EOS, and usage, including any target-only tail on the same KV session.
            result = _call(target, "/spec/finish", {"session": ts, "remaining": remaining}, post)
        finally:
            for adapter, session in ((draft, ds), (target, ts)):
                if session is not None:
                    try:
                        _call(adapter, "/spec/close", {"session": session}, post)
                    except (EdgeHubError, SplitError, OSError):
                        pass  # adapters must also expire abandoned sessions; do not retry a mutating request
    return {**result, "telemetry": {**(result.get("telemetry") or {}), "spec_split": report}}


def simulate(profile, model, tokens, *, trials=100, seed=0):
    """Seeded latency simulation from the configured histograms, not a hardware benchmark."""
    plan = select(profile, model, tokens)
    baseline = select(profile, model, tokens, allow_draft=False).estimated_ms
    rng = random.Random(seed)
    elapsed = []
    for _ in range(trials):
        if plan.draft is None:
            elapsed.append(plan.estimated_ms)
            continue
        remaining, total = tokens, plan.setup_ms
        for _ in range(tokens):
            k = plan.widths[remaining]
            if not k:
                total += _direct_cost(profile, plan.target, remaining, with_prompt=False)
                break
            cell = plan.rounds[k]
            accepted = rng.choices(range(k + 1), weights=cell.counts)[0]
            remaining -= accepted + 1
            total += cell.ms
        else:
            total += _direct_cost(profile, plan.target, remaining, with_prompt=False)
        elapsed.append(total)
    ordered = sorted(elapsed)
    return {"simulated": True, "plan": plan.summary(), "trials": trials, "tokens": tokens,
            "target_only_ms": round(baseline, 3), "mean_ms": round(math.fsum(elapsed) / trials, 3),
            "p95_ms": round(ordered[math.ceil(0.95 * trials) - 1], 3)}


class Handler(_DflashHttpHandler):
    profile = None
    model = None
    pick = None

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"ok": True, "role": "spec-split"})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            return self._json(404, {"error": "not found"})
        try:
            body = self._read_json_body()
            result = generate(self.profile, self.model, body, pick=self.pick)
        except (SplitError, EdgeHubError, OSError, KeyError) as exc:
            return self._json(502, {"error": str(exc)})
        return self._json(200, result)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", type=Path)
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--simulate", action="store_true", help="model latency only; never contact inference adapters")
    ap.add_argument("--tokens", type=int, default=128, help="simulated output budget")
    ap.add_argument("--trials", type=int, default=100, help="simulated requests (fixed RNG seed)")
    args = ap.parse_args(argv)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if args.simulate:
        if args.trials < 1:
            ap.error("--trials must be positive")
        print(json.dumps(simulate(profile, args.model, args.tokens, trials=args.trials), indent=2))
        return
    select(profile, args.model, 1)
    Handler.profile, Handler.model = profile, args.model
    Handler.pick = staticmethod(lru_cache(maxsize=64)(
        lambda tokens, greedy: select(profile, args.model, tokens, allow_draft=greedy)))
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
