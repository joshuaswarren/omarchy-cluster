"""Cooperative layer-sliced prefill on a single MLX rank (no ring collectives).

Each turn advances at most one slice of a <=2048-token prefill block or one
ordinary decode token per slot. There is no wall-clock guarantee on device
work: 8L/16L bound the number of layers between opportunities to run decode.
"""

import copy
import os
import time

from .slot_state import (
    DEFAULT_CHECKPOINT_SLOTS,
    MIN_SHARED_PREFIX_TOKENS,
    SlotCheckpoint,
    SlotCheckpointCache,
)

PREFILL_TOKENS = 2048
FAST_JOIN_TOKENS = 512
LAYERS_ENV = "OMARCHY_MLX_PREFILL_LAYERS"
CLONE_ENV = "OMARCHY_MLX_PREFILL_CLONE"


def config(env=None):
    env = os.environ if env is None else env
    layers = env.get(LAYERS_ENV, "").strip().lower()
    clone = env.get(CLONE_ENV, "").strip().lower()
    if layers not in ("", "0", "off", "8", "16"):
        raise ValueError("%s must be off, 8 or 16" % LAYERS_ENV)
    if clone not in ("", "0", "off", "1", "on"):
        raise ValueError("%s must be off or 1" % CLONE_ENV)
    layers = int(layers) if layers in ("8", "16") else None
    clone = clone in ("1", "on")
    if clone and layers is None:
        raise ValueError("%s requires %s" % (CLONE_ENV, LAYERS_ENV))
    return layers, clone


def fast_join(prompt_tokens):
    """Use the full templated token count (not a suffix or a byte estimate)."""
    return type(prompt_tokens) is int and 0 < prompt_tokens <= FAST_JOIN_TOKENS


def serve_pair(primary, take_join):
    """Run finite work iterators; admit no more than one join per primary.

    After each primary quantum, check for a waiting join or advance the
    existing join one quantum. Exhaustion completes a slot. If the primary
    finishes first, drain its join before serving anything else. One join per
    primary prevents repeated short arrivals from holding a long job indefinitely.
    """
    exhausted = object()
    join = None
    try:
        for _ in primary:
            if join is None:
                join = take_join()
            if join is not None and join is not exhausted:
                if next(join, exhausted) is exhausted:
                    join = exhausted
        if join is not None and join is not exhausted:
            for _ in join:
                pass
    finally:
        primary.close()
        if join is not None and join is not exhausted:
            join.close()


def _new_detokenizer(tokenizer):
    """Return a fresh, isolated detokenizer for one generation.

    Defensive copy: a wrapper that caches or shares its detokenizer cannot
    cross-talk between interleaved serve_pair jobs or carry stale state
    between sequential ones. mlx-lm's TokenizerWrapper.detokenizer already
    yields a new instance per access (0.31.3) or a copy+reset (0.32.2), but
    the property's contract is a stateful instance, not a fresh one.
    """
    src = tokenizer.detokenizer
    try:
        detok = copy.copy(src)
    except (AttributeError, TypeError):
        # mlx-lm 0.31.3's NaiveStreamingDetokenizer declares `text` as a
        # read-only property while inheriting a `text` slot; copy.copy's
        # __setstate__ setattr()s the slot name and hits the property.
        # __new__ + __dict__ copy + reset() gives the same fresh state
        # without touching the slot or the property.
        detok = type(src).__new__(type(src))
        detok.__dict__.update(src.__dict__)
    if hasattr(detok, "__dict__"):
        for k, v in list(detok.__dict__.items()):
            if isinstance(v, (list, bytearray)):
                setattr(detok, k, v.copy())
    if hasattr(detok, "reset"):
        detok.reset()
    return detok


class SlicedPrefill:
    """The text forward prefix for supported unsharded hybrid Qwen models.

    The adapter keeps activations, masks and cache objects local to one job.
    In particular it does not write Qwen4's model-global MTP draft buffers.
    """

    def __init__(self, model, mx, make_cache, attention_mask, ssm_mask, layers, clone=False, *,
                 clone_cache=None, max_checkpoints=DEFAULT_CHECKPOINT_SLOTS,
                 min_shared_prefix=MIN_SHARED_PREFIX_TOKENS):
        self.mx = mx
        self.model = model
        self.make_cache = make_cache
        self.attention_mask = attention_mask
        self.ssm_mask = ssm_mask
        self.quantum = layers
        self.clone = clone
        self.clone_cache = clone_cache
        self._checkpoints = SlotCheckpointCache(
            max_entries=max_checkpoints,
            max_prefix_tokens=FAST_JOIN_TOKENS,
            min_shared_prefix=min_shared_prefix,
        )
        # A checkpoint belongs to this loaded model instance, not a model name.
        self.identity = object()
        # A replica is loaded without PipelineMixin setup. Qwen3.5's outer
        # multimodal wrapper exposes its text trunk through language_model.
        head = getattr(model, "language_model", model)
        self.inner = inner = getattr(head, "model", None)
        if (inner is None or getattr(inner, "pipeline_size", 1) != 1
                or getattr(inner, "pipeline_rank", 0) != 0):
            raise ValueError("sliced prefill requires an unsharded hybrid Qwen model")
        self.layers = tuple(inner.layers)
        model_type = getattr(model, "model_type", None)
        self.hyper = model_type == "qwen4_exp"
        if self.hyper:
            self.fa, self.ssm = inner.first_attention, inner.first_linear
            self.finish = inner.hyper_connection_mixer
            tied = model.args.text.tie_word_embeddings
            alternating = tuple(layer.layer_type == "linear_attention" for layer in self.layers)
        elif model_type in ("qwen3_next", "qwen3_5", "qwen3_5_moe"):
            self.fa, self.ssm = inner.fa_idx, inner.ssm_idx
            self.finish = inner.norm
            tied = head.args.tie_word_embeddings
            alternating = tuple(layer.is_linear for layer in self.layers)
        else:
            raise ValueError("sliced prefill does not support model type %r" % model_type)
        if (self.fa is None or self.ssm is None or not 0 <= self.fa < len(self.layers)
                or not 0 <= self.ssm < len(self.layers) or alternating[self.fa]
                or not alternating[self.ssm]):
            raise ValueError("sliced prefill requires both attention and recurrent layers")
        self.linear = alternating
        self.head = inner.embed_tokens.as_linear if tied else head.lm_head

    @classmethod
    def load(cls, model, layers, clone):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        from mlx_lm.models.cache import make_prompt_cache

        from .slot_state import make_mlx_cache_cloner

        return cls(model, mx, make_prompt_cache, create_attention_mask, create_ssm_mask, layers, clone,
                   clone_cache=make_mlx_cache_cloner() if clone else None)

    def _prepare(self, tokens, cache):
        ids = self.mx.array(tokens)[None]
        h = self.inner.embed_tokens(ids)
        attn_cache = cache[self.fa]
        if self.hyper:
            h = self.mx.tile(h, (1, 1, self.inner.hc))
            attn_cache = attn_cache[0]  # Qwen4 stores two independent KV caches per attention layer.
        return ids, h, self.attention_mask(h, attn_cache), self.ssm_mask(h, cache[self.ssm])

    def _layers(self, ids, h, mask, conv, cache, start, end):
        for i in range(start, end):
            layer, c = self.layers[i], cache[i]
            if self.hyper:
                h = layer(h, mask=mask, conv_mask=conv, cache=c, ids=ids)
            else:
                h = layer(h, mask=conv if self.linear[i] else mask, cache=c)
        return h

    def prefill(self, prefix, cache):
        """Yield after each slice and return the last block's hidden state."""
        mx = self.mx
        h = None
        for offset in range(0, len(prefix), PREFILL_TOKENS):
            ids, h, mask, conv = self._prepare(prefix[offset:offset + PREFILL_TOKENS], cache)
            for start in range(0, len(self.layers), self.quantum):
                end = min(start + self.quantum, len(self.layers))
                h = self._layers(ids, h, mask, conv, cache, start, end)
                # Force both the activation and side-state updates before yielding.
                mx.eval(h, [cache[i].state for i in range(start, end)])
                yield None
        return h

    @property
    def checkpoint(self):
        return self._checkpoints.latest

    @checkpoint.setter
    def checkpoint(self, value):
        if value is None:
            self._checkpoints.clear()
        else:
            self._checkpoints.put(value)

    def _copy_array(self, value):
        # MLX arrays have value semantics: cache updates replace an array
        # handle, and donation cannot mutate a buffer with another live owner.
        # A separate handle keeps snapshots independent without a device-wide
        # buffer copy or synchronizing the whole model at a scheduling boundary.
        return copy.copy(value)

    def _capture_checkpoint(self, prefix_tokens, cache):
        checkpoint = SlotCheckpoint.capture(
            self.identity, prefix_tokens, cache, self._copy_array,
            clone_cache=self.clone_cache,
        )
        if checkpoint is not None:
            self._checkpoints.put(checkpoint)
        return checkpoint

    def generate(self, prompt, max_tokens, tokenizer, sampler, on_text):
        """Yield at each layer slice and between tokens, then return response data."""
        if not prompt or max_tokens <= 0:
            raise ValueError("sliced prefill requires a nonempty prompt and positive max_tokens")
        mx = self.mx
        started = time.perf_counter()
        offset = 0
        cache = None
        if self.clone:
            cache, offset = self._checkpoints.fork(self.identity, prompt, self._copy_array)
        if cache is None:
            cache = self.make_cache(self.model)
        if len(cache) < len(self.layers):
            raise ValueError("hybrid cache missing layer state")
        cache = cache[:len(self.layers)]  # do not retain the optional MTP tail

        offset_for_prefill = offset
        if self.clone:
            split_at = self._checkpoints.shared_split(self.identity, prompt, offset_for_prefill)
            self._checkpoints.remember(self.identity, prompt)
            if split_at is not None:
                yield from self.prefill(prompt[offset_for_prefill:split_at], cache)
                self._capture_checkpoint(prompt[:split_at], cache)
                offset_for_prefill = split_at
                yield None
            if 0 < len(prompt) - 1 <= FAST_JOIN_TOKENS and len(prompt) - 1 != offset_for_prefill:
                yield from self.prefill(prompt[offset_for_prefill:-1], cache)
                self._capture_checkpoint(prompt[:-1], cache)
                offset_for_prefill = len(prompt) - 1
                yield None

        if len(prompt) - offset_for_prefill == 1:
            # A single remaining prompt token (warm exact-prefix clone hit or
            # post-capture final token) is one decode-equivalent quantum: run
            # all layers + logit projection in one turn rather than slicing one
            # token across ceil(L/quantum) fences.
            h = None
        else:
            h = yield from self.prefill(prompt[offset_for_prefill:], cache)

        detokenizer = _new_detokenizer(tokenizer)
        parts = []
        reason = "length"
        input_token = prompt[offset_for_prefill]
        for index in range(max_tokens):
            if index or h is None:
                ids, h, mask, conv = self._prepare([input_token], cache)
                h = self._layers(ids, h, mask, conv, cache, 0, len(self.layers))
            # Only the final prompt position needs a vocabulary projection.
            logits = self.head(self.finish(h[:, -1:, :]))[:, -1, :]
            # Same log-probability input as rank._sampler / mlx-lm.
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            token = mx.argmax(logprobs, axis=-1) if sampler is None else sampler(logprobs)
            mx.eval(token, [c.state for c in cache])
            input_token = token.item()
            if index == 0:
                first = time.perf_counter()
            stopped = input_token in tokenizer.eos_token_ids
            if stopped:
                reason = "stop"
            else:
                detokenizer.add_token(input_token)
            done = stopped or index + 1 == max_tokens
            if done:
                detokenizer.finalize()
            text = detokenizer.last_segment
            parts.append(text)
            if text and on_text is not None:
                on_text(text)
            if done:
                break
            yield None
        decode_s = time.perf_counter() - first
        return {"text": "".join(parts), "prompt_tokens": len(prompt),
                "completion_tokens": index + 1, "finish_reason": reason,
                "prefill_ms": round(1000 * (first - started), 1),
                "decode_ms": round(1000 * decode_s, 1),
                "tokps": round(index / decode_s, 2) if decode_s > 0 else 0.0,
                "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
                "cloned_prompt_tokens": offset}
