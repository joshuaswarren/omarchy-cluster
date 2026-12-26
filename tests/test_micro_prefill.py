import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from omarchy_cluster import micro_prefill as mp, rank


@pytest.mark.parametrize("mode,chosen", [("", None), ("off", None), ("8", 8), ("16", 16)])
def test_configuration_is_opt_in(mode, chosen):
    assert mp.config({mp.LAYERS_ENV: mode}) == (chosen, False)
    if chosen:
        assert mp.config({mp.LAYERS_ENV: mode, mp.CLONE_ENV: "1"}) == (chosen, True)


@pytest.mark.parametrize("env", [{mp.LAYERS_ENV: "32"}, {mp.CLONE_ENV: "on"},
                                 {mp.LAYERS_ENV: "8", mp.CLONE_ENV: "maybe"}])
def test_configuration_fails_closed(env):
    with pytest.raises(ValueError):
        mp.config(env)


def test_opt_in_rank_boot_refuses_a_collective_group(monkeypatch):
    monkeypatch.setenv(mp.LAYERS_ENV, "8")
    monkeypatch.delenv(mp.CLONE_ENV, raising=False)
    worker = rank.Engine.__new__(rank.Engine)
    worker.world = 2
    worker.ready = threading.Event()
    worker._dist_cleanup = lambda: None
    worker._boot()
    assert worker.ready.is_set()
    assert "layer-sliced prefill is single-rank only" in worker._error


@pytest.mark.parametrize("count,eligible", [(0, False), (1, True), (512, True), (513, False),
                                            (True, False), (512.0, False)])
def test_fast_join_inclusive_boundary(count, eligible):
    assert mp.fast_join(count) is eligible


def work(log, name, turns):
    try:
        for index in range(turns):
            log.append((name, index))
            yield
    finally:
        log.append((name, "closed"))


def test_late_join_gets_one_quantum_between_primary_turns_and_only_one_is_admitted():
    log, checks = [], []

    def take_join():
        checks.append(len(log))
        return work(log, "join", 2) if len(checks) > 1 else None

    mp.serve_pair(work(log, "long", 6), take_join)
    assert checks == [1, 2]
    assert log == [("long", 0), ("long", 1), ("join", 0), ("long", 2), ("join", 1),
                   ("long", 3), ("join", "closed"), ("long", 4), ("long", 5), ("long", "closed")]


def test_join_finishes_if_primary_ends_first():
    log = []
    mp.serve_pair(work(log, "primary", 1), lambda: work(log, "join", 3))
    assert log == [("primary", 0), ("join", 0), ("primary", "closed"),
                   ("join", 1), ("join", 2), ("join", "closed")]


def test_aborted_primary_closes_the_join():
    log = []

    def fail():
        yield
        raise RuntimeError("backend")

    with pytest.raises(RuntimeError, match="backend"):
        mp.serve_pair(fail(), lambda: work(log, "join", 3))
    assert log == [("join", 0), ("join", "closed")]


class Cache:
    meta_state = ()

    def __init__(self):
        self.state = 0

    @classmethod
    def from_state(cls, state, meta_state):
        cache = cls()
        cache.state = state
        return cache

    def __getitem__(self, i):
        assert i == 0
        return self


class Tokenizer:
    eos_token_ids = {3}

    @property
    def detokenizer(self):
        class Detokenizer:
            pending = ""

            @property
            def last_segment(self):
                text, self.pending = self.pending, ""
                return text

            def add_token(self, token):
                self.pending += str(token)

            def finalize(self):
                self.pending += "!"

        return Detokenizer()


def fake_backend(quantum, hyper=False):
    calls, fences, masks = [], [], []

    class Layer:
        def __init__(self, index):
            self.index = index
            self.is_linear = index % 2 == 0
            self.layer_type = "linear_attention" if self.is_linear else "full_attention"

        def __call__(self, h, mask, cache, **kwargs):
            if hyper:
                assert h.shape[-1] == 2 and kwargs["ids"].shape == h.shape[:2]
                assert kwargs["conv_mask"][:2] == ("conv", h.shape[1])
            kind, tokens, offset = mask
            assert tokens == h.shape[1] and offset == cache.state
            calls.append((self.index, kind, tokens, offset))
            cache.state += tokens
            return h + 1

    def build_mask(kind):
        def mask(h, cache):
            result = (kind, h.shape[1], cache.state)
            masks.append(result)
            return result
        return mask

    def embed(ids):
        return ids[..., None]

    def head(h):
        next_id = h[..., 0] - 19 + 1  # each executed layer added one
        return 3.0 * (np.arange(8) == next_id[..., None])

    inner = SimpleNamespace(layers=tuple(map(Layer, range(19))), embed_tokens=embed,
                            fa_idx=1, ssm_idx=0, norm=lambda h: h, hc=2,
                            first_linear=0, first_attention=1, hyper_connection_mixer=lambda h: h)
    args = SimpleNamespace(tie_word_embeddings=False)
    model = SimpleNamespace(model=inner, model_type="qwen4_exp" if hyper else "qwen3_next",
                            args=SimpleNamespace(text=args) if hyper else args, lm_head=head)
    mx = SimpleNamespace(array=np.array, tile=np.tile, argmax=np.argmax,
                         logsumexp=lambda x, axis, keepdims: np.log(np.exp(x).sum(axis=axis, keepdims=keepdims)),
                         eval=lambda h, states: fences.append(tuple(states)), get_peak_memory=lambda: 0)
    caches = lambda m: [Cache() for _ in m.model.layers] + ([Cache()] if hyper else [])
    adapter = mp.SlicedPrefill(model, mx, caches, build_mask("attn"), build_mask("conv"), quantum)
    return adapter, calls, fences, masks


@pytest.mark.parametrize("quantum", [8, 16])
@pytest.mark.parametrize("hyper", [False, True])
def test_slices_bound_fenced_layers_and_keep_one_mask_per_pf2048_block(quantum, hyper):
    adapter, calls, fences, masks = fake_backend(quantum, hyper)
    caches = adapter.make_cache(adapter.model)
    steps = adapter.prefill(list(range(2049)), caches)
    assert next(steps) is None
    assert len(calls) == quantum and fences == [(2048,) * quantum]
    assert next(steps) is None
    assert len(calls) == min(2 * quantum, 19)
    assert masks == [("attn", 2048, 0), ("conv", 2048, 0)]
    list(steps)
    assert max(map(len, fences)) == quantum
    assert [count for _, _, count, _ in calls] == [2048] * 19 + [1] * 19
    assert [c.state for c in caches[:19]] == [2049] * 19
    assert masks[-2:] == [("attn", 1, 2048), ("conv", 1, 2048)]
    if hyper:
        assert caches[-1].state == 0  # the MTP tail is untouched


@pytest.mark.parametrize("hyper", [False, True])
def test_generation_slices_the_entire_prompt_and_preserves_streaming(hyper):
    adapter, calls, _, _ = fake_backend(8, hyper)
    emitted = []
    job = adapter.generate([4, 5, 1], 5, Tokenizer(), None, emitted.append)
    for _ in range(3):
        assert next(job) is None
    assert len(calls) == 19 and all(c[2] == 3 for c in calls)
    assert next(job) is None  # token 2
    with pytest.raises(StopIteration) as done:
        next(job)  # EOS 3
    assert done.value.value["completion_tokens"] == 2
    assert done.value.value["prompt_tokens"] == 3
    assert done.value.value["finish_reason"] == "stop"
    assert all(c[2] == 1 for c in calls[19:])
    assert emitted == ["2", "!"]  # fake finalizer flushes a final piece
    assert done.value.value["text"] == "2!"


def test_cross_slot_hit_skips_only_the_checkpoint_prefix():
    def finish(job):
        for _ in range(16):
            try:
                next(job)
            except StopIteration as done:
                return done.value
        pytest.fail("job did not finish")

    adapter, calls, _, _ = fake_backend(8)
    adapter.clone = True
    first = finish(adapter.generate([4, 5, 1], 1, Tokenizer(), None, None))
    assert first["cloned_prompt_tokens"] == 0
    assert first["finish_reason"] == "length"
    assert first["completion_tokens"] == 1
    assert adapter.checkpoint.tokens == (4, 5)
    calls.clear()
    warm = finish(adapter.generate([4, 5, 2], 1, Tokenizer(), None, None))
    assert warm["cloned_prompt_tokens"] == 2
    assert warm["finish_reason"] == "stop"
    assert all(tokens == 1 and offset == 2 for _, _, tokens, offset in calls)
    assert len(calls) == 19

    calls.clear()
    miss = finish(adapter.generate([4, 6, 2], 1, Tokenizer(), None, None))
    assert miss["cloned_prompt_tokens"] == 0
    assert len(calls) == 38


@pytest.mark.parametrize("count,overlaps", [(512, True), (513, False)])
def test_worker_only_joins_eligible_head_and_keeps_deferred_fifo(monkeypatch, count, overlaps):
    class Queue(queue.SimpleQueue):
        def get(self):
            return super().get_nowait()  # stop the existing server loop once all jobs finish

    worker = rank.Engine.__new__(rank.Engine)
    worker._jobs, worker._status, worker._status_lock = Queue(), {}, threading.Lock()
    worker._sliced, worker._prefill_env, worker.model = SimpleNamespace(checkpoint=None), None, None
    monkeypatch.setattr(rank, "_apply_live_env", lambda: {})
    monkeypatch.setattr(rank, "_resolve_mtp_draft", lambda *_: (None, 0))
    log = []
    worker._sliced_job = lambda item: work(log, item[0], 2)
    for name, length in [("long", 2048), ("head", count), ("later", 4)]:
        worker._jobs.put((name, 4, False, None, None, False, None, [0] * length))
    with pytest.raises(queue.Empty):
        worker._serve_jobs()
    assert log[:3] == ([("long", 0), ("head", 0), ("long", 1)] if overlaps else
                       [("long", 0), ("long", 1), ("long", "closed")])
    assert [name for name, step in log if step == 0] == ["long", "head", "later"]
    assert worker._status["running"] == 0


class _SharedStatefulDetokenizer:
    """A shared stateful detokenizer - the wrapper pattern _new_detokenizer
    defends against; supports both rebinding reset() and in-place clear()."""

    def __init__(self, *, clear_in_place=False):
        self._clear_in_place = clear_in_place
        self.tokens = []
        self.buf = bytearray()
        self.offset = 0
        self._finalized = False

    def reset(self):
        if self._clear_in_place:
            self.tokens.clear()
            self.buf.clear()
        else:
            self.tokens = []
            self.buf = bytearray()
        self.offset = 0
        self._finalized = False

    def add_token(self, token):
        self.tokens.append(token)
        self.buf.extend(f"[{token}]".encode())

    def finalize(self):
        self._finalized = True
        self.buf.extend(b"!")

    @property
    def last_segment(self):
        seg = self.buf[self.offset:].decode()
        self.offset = len(self.buf)
        return seg


class _SharedTokenizer:
    eos_token_ids = {7}

    def __init__(self, *, clear_in_place=False):
        self._detokenizer = _SharedStatefulDetokenizer(clear_in_place=clear_in_place)

    @property
    def detokenizer(self):
        return self._detokenizer


@pytest.mark.parametrize("clear_in_place", [False, True])
def test_interleaved_serve_pair_isolates_shared_tokenizer_detokenizer(clear_in_place):
    """Two interleaved generate() jobs sharing one TokenizerWrapper must not cross-talk
    through a shared detokenizer or wipe each other's buffers on reset()."""
    adapter, _, _, _ = fake_backend(8)
    tok = _SharedTokenizer(clear_in_place=clear_in_place)
    # Seed stale state on the shared detokenizer as if a previous request left it dirty.
    tok.detokenizer.add_token(99)

    primary_chunks, join_chunks = [], []
    primary_res, join_res = {}, {}

    def run_primary():
        res = yield from adapter.generate([0, 0, 1], 4, tok, None, primary_chunks.append)
        primary_res.update(res)

    def run_join():
        res = yield from adapter.generate([0, 0, 4], 4, tok, None, join_chunks.append)
        join_res.update(res)

    admitted = False

    def take_join():
        nonlocal admitted
        if not admitted:
            admitted = True
            return run_join()
        return None

    mp.serve_pair(run_primary(), take_join)

    # fake_backend predicts next_id = last_prompt_tok + 1, then +1 per step; EOS is 7.
    # Primary prompt ends in 1 -> tokens 2, 3, 4, 5 (max_tokens=4, length).
    assert primary_chunks == ["[2]", "[3]", "[4]", "[5]!"]
    assert primary_res["text"] == "[2][3][4][5]!"
    assert primary_res["finish_reason"] == "length"
    # Join prompt ends in 4 -> tokens 5, 6, 7 (EOS -> stop).
    assert join_chunks == ["[5]", "[6]", "!"]
    assert join_res["text"] == "[5][6]!"
    assert join_res["finish_reason"] == "stop"
    # The shared instance on tok itself was never corrupted by either generation.
    assert tok.detokenizer.tokens == [99]


def test_sequential_generate_resets_dirty_shared_detokenizer_even_on_immediate_eos():
    """A request that hits EOS on its first token must not emit leftover bytes from an
    earlier request on a shared detokenizer."""
    adapter, _, _, _ = fake_backend(8)
    tok = _SharedTokenizer()
    tok.detokenizer.add_token(42)

    emitted = []
    job = adapter.generate([0, 0, 6], 4, tok, None, emitted.append)
    with pytest.raises(StopIteration) as done:
        for _ in range(16):
            next(job)
    assert emitted == ["!"]
    assert done.value.value["text"] == "!"
    assert done.value.value["finish_reason"] == "stop"
    assert done.value.value["completion_tokens"] == 1


class _SlotsBase:
    """Parent declaring __slots__, like mlx-lm's StreamingDetokenizer."""

    __slots__ = ("text", "tokens", "offset")

    def reset(self):
        self.offset = 0
        self.tokens = []


class _SlotsPropertyDetokenizer(_SlotsBase):
    """Like mlx-lm 0.31.3's NaiveStreamingDetokenizer: inherits a `text` slot
    but shadows it with a read-only property, so copy.copy's __setstate__
    raises AttributeError on setattr(obj, 'text', ...)."""

    def __init__(self):
        self._tokenizer = object()
        self.reset()

    @property
    def text(self):
        return ""

    def reset(self):
        super().reset()
        self._text = ""


def test_new_detokenizer_handles_slots_plus_read_only_property():
    """copy.copy fails on classes that shadow a slot with a read-only property;
    _new_detokenizer must fall back to a fresh instance, not raise."""
    tok = SimpleNamespace(detokenizer=_SlotsPropertyDetokenizer())
    detok = mp._new_detokenizer(tok)
    assert detok is not tok.detokenizer
    assert detok.tokens == []
    assert detok.offset == 0
    assert detok._tokenizer is tok.detokenizer._tokenizer


def _finish(job, limit=256):
    for _ in range(limit):
        try:
            next(job)
        except StopIteration as done:
            return done.value
    pytest.fail("job did not finish")


@pytest.mark.parametrize("hyper", [False, True])
def test_warm_one_token_fast_join_emits_first_token_on_first_turn_against_pf2048(hyper):
    adapter, calls, fences, _ = fake_backend(8, hyper)
    adapter.clone = True
    prefix = [4, 5]
    _finish(adapter.generate(prefix + [1], 1, Tokenizer(), None, None))
    assert adapter.checkpoint.tokens == tuple(prefix)

    calls.clear()
    fences.clear()
    events = []
    join_res = {}

    def run_primary():
        # pf2048 primary takes ceil(19/8) = 3 slices before decode.
        res = yield from adapter.generate([0] * 2048, 1, Tokenizer(), None,
                                          lambda t: events.append(("primary_tok", t)))
        events.append(("primary_done", res["completion_tokens"]))

    def run_join():
        res = yield from adapter.generate(prefix + [2], 2, Tokenizer(), None,
                                          lambda t: events.append(("join_tok", t)))
        join_res.update(res)

    admitted = False

    def traced_primary():
        gen = run_primary()
        slices = 0
        for item in gen:
            slices += 1
            events.append(("primary_slice", slices))
            yield item

    def take_join():
        nonlocal admitted
        if not admitted:
            admitted = True
            return run_join()
        return None

    mp.serve_pair(traced_primary(), take_join)
    assert join_res["cloned_prompt_tokens"] == 2
    assert join_res["finish_reason"] == "stop"
    # Fast-join emitted its first token immediately after primary slice 1, NOT after all 3 slices!
    first_join_idx = next(i for i, e in enumerate(events) if e[0] == "join_tok")
    slices_before = [e[1] for e in events[:first_join_idx] if e[0] == "primary_slice"]
    assert slices_before == [1]


def test_live_serve_pair_cross_slot_clone_hits_while_primary_is_decoding():
    adapter, _, _, _ = fake_backend(8)
    adapter.clone = True
    tok = _SharedTokenizer()
    shared = [1, 2, 0]
    primary_res, join_res = {}, {}
    primary_tokens = []

    def run_primary():
        res = yield from adapter.generate(shared + [1], 4, tok, None, primary_tokens.append)
        primary_res.update(res)

    def run_join():
        res = yield from adapter.generate(shared + [4], 4, tok, None, None)
        join_res.update(res)

    admitted = False

    def take_join():
        nonlocal admitted
        # Admit the join once primary has emitted its first decode token (still decoding 3 more).
        if not admitted and len(primary_tokens) == 1:
            admitted = True
            return run_join()
        return None

    mp.serve_pair(run_primary(), take_join)
    assert admitted
    assert primary_res["cloned_prompt_tokens"] == 0
    assert join_res["cloned_prompt_tokens"] == len(shared)
    assert primary_res["text"] == "[2][3][4][5]!"
    assert join_res["text"] == "[5][6]!"


def test_shared_system_prefix_discovers_lcp_and_reuses_across_queries_and_pf2048():
    adapter, calls, _, _ = fake_backend(8)
    adapter.clone = True
    sys_prefix = [i % 6 for i in range(32)]

    # Request 0: cold, no manual priming.
    r0 = _finish(adapter.generate(sys_prefix + [1, 2, 3, 4], 1, Tokenizer(), None, None))
    assert r0["cloned_prompt_tokens"] == 0

    # Request 1: shares sys_prefix (32 >= 16), discovers LCP=32 and captures forward.
    r1 = _finish(adapter.generate(sys_prefix + [5, 5, 5, 1], 1, Tokenizer(), None, None))
    assert r1["cloned_prompt_tokens"] == 0

    # Requests 2..7: every distinct query hits sys_prefix (32), which stays MRU across LRU evictions.
    for q in range(6):
        calls.clear()
        rk = _finish(adapter.generate(sys_prefix + [q % 5, 4, 3, 2], 1, Tokenizer(), None, None))
        assert rk["cloned_prompt_tokens"] == 32
        # Only the 4-token suffix is processed (3 tokens prefill + 1 final token = 2 * 19 layers).
        assert len(calls) == 38

    # pf2048 prompt sharing sys_prefix also forks the 32-token checkpoint.
    calls.clear()
    rlong = _finish(adapter.generate(sys_prefix + [0] * 2016, 1, Tokenizer(), None, None))
    assert rlong["cloned_prompt_tokens"] == 32
    assert [count for _, _, count, _ in calls] == [2016] * 19

    # Resetting checkpoint clears the entire pool and remembered prefixes (live-env change).
    adapter.checkpoint = None
    assert adapter.checkpoint is None
    assert len(adapter._checkpoints) == 0
    rmiss = _finish(adapter.generate(sys_prefix + [2, 2, 2, 2], 1, Tokenizer(), None, None))
    assert rmiss["cloned_prompt_tokens"] == 0


def test_pf2048_teaches_shared_prefix_boundary_to_subsequent_pf2048_and_fast_join():
    adapter, calls, _, _ = fake_backend(8)
    adapter.clone = True
    sys_prefix = [i % 5 for i in range(64)]

    # Cold pf2048 records only its 512-token prefix IDs, no cached KV/GDN yet.
    r0 = _finish(adapter.generate(sys_prefix + [1] * 1984, 1, Tokenizer(), None, None))
    assert r0["cloned_prompt_tokens"] == 0
    assert len(adapter._checkpoints) == 0

    # Second pf2048 discovers LCP=64, captures sys_prefix forward, then runs remaining 1984 tokens.
    calls.clear()
    r1 = _finish(adapter.generate(sys_prefix + [2] * 1984, 1, Tokenizer(), None, None))
    assert r1["cloned_prompt_tokens"] == 0
    assert [count for _, _, count, _ in calls] == [64] * 19 + [1984] * 19
    assert adapter.checkpoint.tokens == tuple(sys_prefix)

    # Fast-join immediately forks the 64-token checkpoint.
    calls.clear()
    r2 = _finish(adapter.generate(sys_prefix + [2], 1, Tokenizer(), None, None))
    assert r2["cloned_prompt_tokens"] == 64
    assert len(calls) == 19
