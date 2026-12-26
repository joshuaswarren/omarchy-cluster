"""Continuous MLX replica service with an inter-token latency budget.

One worker owns the model, a persistent decode batch and at most one prompt
cache in prefill. The policy budgets non-preemptible work against the next
batched decode deadline; a GPU/host overrun is measured, not preempted.
"""
import hashlib
import math
import os
import time
from dataclasses import dataclass, field

SLOTS_ENV = "OMARCHY_MLX_CONTINUOUS_SLOTS"
TARGET_ENV = "OMARCHY_MLX_ITL_TARGET_MS"
MAX_CHUNK = 128
MIN_CHUNK = 16


def config():
    slots = int(os.environ.get(SLOTS_ENV, "0"))
    if not slots:
        return None
    target_ms = float(os.environ.get(TARGET_ENV, "60"))
    if not 2 <= slots <= 8 or not math.isfinite(target_ms) or target_ms <= 0:
        raise ValueError(f"{SLOTS_ENV} needs 2–8 slots and {TARGET_ENV} a positive finite target")
    return slots, target_ms / 1000


def p99(samples):
    """Nearest-rank P99, or None before any inter-token interval exists."""
    return sorted(samples)[math.ceil(0.99 * len(samples)) - 1] if samples else None


class DeadlinePolicy:
    def __init__(self, target, max_chunk=MAX_CHUNK):
        self.target = target
        self.max_chunk = max_chunk
        self.decode_s = {1: target / 4}
        self.join_s = target / 4
        self.prefill_unit_s = target / (2 * max_chunk)
        self.prefill_measured = False

    def observe(self, phase, elapsed, rows=1):
        # Absorb slow samples immediately, let faster samples lower the
        # estimate gradually so jitter does not consume all the slack.
        if phase == "decode":
            self.decode_s[rows] = max(0.95 * self.decode_s.get(rows, 0), elapsed)
        elif phase == "join":
            self.join_s = max(0.95 * self.join_s, elapsed)
        else:
            self.prefill_unit_s = max(0.95 * self.prefill_unit_s, elapsed / rows)
            self.prefill_measured = True

    def decode_budget(self, size):
        if size in self.decode_s:
            return self.decode_s[size]
        nearest = min(self.decode_s, key=lambda n: (abs(n - size), -n))
        return self.decode_s[nearest] * max(1, size / nearest)

    def pick(self, now, last_decode, remaining, decoding):
        """Return (phase, prompt rows). None remaining means no pending prefill."""
        if remaining is None:
            return "decode", 0
        chunk = min(remaining, self.max_chunk)
        if last_decode is None:
            return ("prefill", chunk) if remaining else ("join", 0)
        # Reserve the estimated decode duration and leave a 15% cushion
        # for estimator error and dispatch overhead on both operations.
        reserve = self.decode_budget(decoding if remaining else decoding + 1)
        slack = (last_decode + self.target - now) / 1.15 - reserve
        if not remaining:
            return ("join", 0) if slack >= self.join_s else ("decode", 0)
        if not self.prefill_measured:
            chunk = min(chunk, MIN_CHUNK)
        if slack >= min(chunk, MIN_CHUNK) * self.prefill_unit_s:
            return "prefill", min(chunk, int(slack / self.prefill_unit_s))
        return "decode", 0


@dataclass
class Slot:
    item: tuple
    started: float
    detok: object
    parts: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    first: float = None
    last: float = None
    count: int = 0

    def emit(self, response, now, target, peak_memory):
        self.count += 1
        if self.first is None:
            self.first = now
        else:
            self.gaps.append(now - self.last)
        self.last = now
        reason = response.finish_reason
        if reason != "stop":
            self.detok.add_token(response.token)
        if reason is not None:
            self.detok.finalize()
        text = self.detok.last_segment
        self.parts.append(text)
        if text and self.item[5]:
            self.item[4].put({"chunk": text})
        if reason is not None:
            text = "".join(self.parts)
            elapsed = now - self.first
            tail = p99(self.gaps)
            self.item[4].put({
                "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "prompt_tokens": len(self.item[7]), "completion_tokens": self.count,
                "finish_reason": reason, "transport": "local", "parallel": "local",
                "prefill_ms": round(1000 * (self.first - self.started), 1),
                "decode_ms": round(1000 * elapsed, 1),
                "tokps": round((self.count - 1) / elapsed, 2) if elapsed > 0 else 0.0,
                "peak_memory_gb": round(peak_memory() / 1e9, 2),
                "itl_p99_ms": round(1000 * tail, 2) if tail is not None else None,
                "itl_budget_misses": sum(gap > target for gap in self.gaps),
            })


class ContinuousBatch:
    def __init__(self, slots, target, prompt_batch, detokenizer, sync, peak_memory,
                 clock=time.perf_counter):
        self.slots = slots
        self.policy = DeadlinePolicy(target)
        self.prompt_batch = prompt_batch
        # Build independent detokenizers up front: Qwen BPE initializes a
        # vocabulary lookup, which should not run between two decode tokens.
        self.detokenizers = [detokenizer() for _ in range(slots)]
        self.sync = sync
        self.peak_memory = peak_memory
        self.clock = clock

    @classmethod
    def load(cls, model, tokenizer, slots, target):
        import mlx.core as mx
        from mlx_lm.generate import PromptProcessingBatch, SequenceStateMachine
        from mlx_lm.models.cache import make_prompt_cache

        if getattr(model, "model_type", None) not in ("qwen3_next", "qwen3_5", "qwen3_5_moe"):
            raise ValueError("continuous batching requires an unsharded Qwen3-Next or Qwen3.5 text model")
        # TokenizerWrapper's configured constructor preserves BPE/SPM options
        # and never returns an already-active streaming state.
        detokenizer_factory = tokenizer._detokenizer_class
        state_machine = SequenceStateMachine(
            {"normal": [([t], None) for t in tokenizer.eos_token_ids]}, initial="normal")

        def make_batch(uid, limit, sampler):
            return PromptProcessingBatch(
                model, [uid], [make_prompt_cache(model)], prefill_step_size=MAX_CHUNK,
                samplers=[sampler], state_machines=[state_machine], max_tokens=[limit])

        def fence(changed_batch):
            if changed_batch:
                # Joining or dropping rows can leave a lazy KV/GDN merge or
                # filter in the cache. Pay for it in this tick, not the next.
                mx.eval([cache.state for cache in changed_batch.prompt_cache])
            mx.synchronize()

        return cls(slots, target, make_batch, lambda: detokenizer_factory(tokenizer),
                   fence, mx.get_peak_memory)

    def serve(self, first, take, sampler_for):
        """Run until the current cohort drains; take() never waits or skips the FIFO head."""
        incoming, prompt, decode = first, None, None
        live = {}
        uid = 0
        last_decode = None
        try:
            while incoming is not None or live:
                if prompt is None and len(live) < self.slots:
                    if incoming is None:
                        incoming = take()
                    if incoming is not None:
                        live[uid] = Slot(incoming, self.clock(), self.detokenizers.pop())
                        live[uid].detok.reset()
                        prompt = self.prompt_batch(uid, incoming[1], sampler_for(incoming[3]))
                        tokens, offset = incoming[7], 0
                        uid += 1
                        incoming = None
                remaining = None if prompt is None else len(tokens) - offset - 1
                decoding = len(decode) if decode is not None else 0
                started = self.clock()
                if decoding and last_decode is None:
                    phase, rows = "decode", 0  # deliver the first token before spending slack
                else:
                    phase, rows = self.policy.pick(started, last_decode, remaining, decoding)
                if phase == "prefill":
                    prompt.prompt([tokens[offset:offset + rows]])
                    offset += rows
                elif phase == "join":
                    ready = prompt.generate([tokens[-1:]])
                    prompt = None
                    if decode is None:
                        decode = ready
                    else:
                        decode.extend(ready)
                else:
                    replies = decode.next()
                # The upstream decode step can enqueue GPU work for the next
                # token. Fence it before charging time or starting prefill.
                changed = (phase == "join"
                           or (phase == "decode" and len(decode) < decoding))
                self.sync(decode if changed else None)
                now = self.clock()
                units = decoding if phase == "decode" else (rows or 1)
                self.policy.observe(phase, now - started, units)
                if phase == "decode":
                    for reply in replies:
                        live[reply.uid].emit(reply, now, self.policy.target, self.peak_memory)
                        if reply.finish_reason is not None:
                            self.detokenizers.append(live.pop(reply.uid).detok)
                    if len(decode):
                        last_decode = now
                    else:
                        decode = None
                        last_decode = None
        except Exception as exc:  # a shared decode failure invalidates every admitted cache
            error = {"error": f"{type(exc).__name__}: {exc}"}
            for slot in live.values():
                self.detokenizers.append(slot.detok)
                slot.item[4].put(error)
