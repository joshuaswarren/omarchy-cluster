import os
import queue
import threading
from collections import deque
from types import SimpleNamespace

import pytest

from omarchy_cluster import rank
from omarchy_cluster.bench_continuous import simulate
from omarchy_cluster.continuous_batch import ContinuousBatch, DeadlinePolicy


def test_deadline_budgets_shorter_prefill_and_reserves_larger_decode_after_join():
    policy = DeadlinePolicy(0.060)
    assert policy.pick(0, 0, 128, 1) == ("prefill", 16)  # probe conservatively while decode is live
    policy.observe("prefill", 0.032, 64)
    policy.observe("decode", 0.018, 2)
    assert policy.pick(0.020, 0, 128, 2) == ("prefill", 33)
    assert policy.pick(0.042, 0, 128, 2) == ("decode", 0)
    assert policy.pick(0.020, 0, 0, 2) == ("decode", 0)
    assert policy.pick(0.0, 0, 0, 2) == ("join", 0)
    assert policy.pick(0.200, None, 512, 0) == ("prefill", 128)


def test_matched_simulation_bounds_tail_and_refills_decode_slots():
    workload = [(0, 129, 40), (0, 513, 12), (0.2, 65, 20), (0.4, 33, 22)]
    fixed = simulate(workload, slots=2, fixed=True)
    deadline = simulate(workload, slots=2)
    assert fixed["tokens"] == deadline["tokens"] == sum(job[2] for job in workload)
    assert fixed["itl_samples"] == deadline["itl_samples"] == deadline["tokens"] - len(workload)
    assert deadline["peak_decode_batch"] == 2
    assert deadline["itl_p99_ms"] <= 60 < fixed["itl_p99_ms"]
    assert deadline["itl_qualified_tokens_per_s"] > fixed["itl_qualified_tokens_per_s"]


def test_rank_defers_score_and_drains_batch_before_live_env_changes(monkeypatch):
    class Queue(queue.SimpleQueue):
        def get(self):
            return self.get_nowait()

    worker = rank.Engine.__new__(rank.Engine)
    worker._jobs, worker._status, worker._status_lock = Queue(), {}, threading.Lock()
    worker._sliced, worker.model = None, None
    log = []
    desired = {}
    monkeypatch.setattr(rank, "_read_live_env", lambda: dict(desired))
    monkeypatch.setattr(rank, "_apply_live_env", lambda: dict(desired))
    monkeypatch.setattr(rank, "_resolve_mtp_draft", lambda *_: (None, 0))
    worker._score = lambda tokens: log.append(("score", tokens)) or {"scored": 1}

    def serve(first, take, sampler):
        log.append(("batch", first[0]))
        if first[0] == "before":
            desired["KNOB"] = "new"
        assert take() is None

    worker._continuous = SimpleNamespace(serve=serve)
    before, after, score, last = [queue.SimpleQueue() for _ in range(4)]
    worker._jobs.put(("before", 4, False, None, before, False, None, [1]))
    worker._jobs.put(("after", 4, False, None, after, False, None, [2]))
    worker._jobs.put(({"score": [3]}, 0, False, None, score, False))
    worker._jobs.put(("last", 4, False, None, last, False, None, [4]))
    with pytest.raises(queue.Empty):
        worker._serve_jobs()
    assert log == [("batch", "before"), ("batch", "after"), ("score", [3]), ("batch", "last")]
    assert score.get_nowait() == {"scored": 1}
    assert worker._status["running"] == 0


@pytest.mark.skipif(os.environ.get("OMARCHY_TEST_CPU_MLX") != "1", reason="requires CPU MLX CI dependencies")
def test_real_hybrid_batches_unequal_cache_lengths_with_greedy_parity():
    import mlx.core as mx
    from mlx_lm.models.qwen3_next import Model, ModelArgs

    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    model = Model(ModelArgs.from_dict({
        "model_type": "qwen3_next", "vocab_size": 32, "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 2, "head_dim": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "linear_num_value_heads": 2, "linear_num_key_heads": 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "num_experts": 0, "num_experts_per_tok": 0, "decoder_sparse_step": 1,
        "shared_expert_intermediate_size": 0, "mlp_only_layers": [], "moe_intermediate_size": 0,
        "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5, "full_attention_interval": 2,
    }))
    mx.eval(model.parameters())
    widths = []

    class TrackedModel:
        model_type = "qwen3_next"
        make_cache = staticmethod(model.make_cache)

        def __call__(self, tokens, cache):
            widths.append(tokens.shape)
            return model(tokens, cache=cache)

    class Detokenizer:
        def reset(self):
            self.pending = ""

        def add_token(self, token):
            self.pending = f"{token} "

        def finalize(self):
            pass

        @property
        def last_segment(self):
            value, self.pending = self.pending, ""
            return value

    tok = SimpleNamespace(eos_token_ids={32}, _detokenizer_class=lambda _: Detokenizer())
    worker = ContinuousBatch.load(TrackedModel(), tok, 2, 10.0)
    inputs = [([1, 2, 3], 6), ([4, 5, 6, 7, 8], 4), ([9, 10], 3)]
    jobs = deque((i, limit, False, None, queue.SimpleQueue(), False, None, prompt)
                 for i, (prompt, limit) in enumerate(inputs))
    outputs = [job[4] for job in jobs]

    def take():
        return jobs.popleft() if jobs else None

    # If the batch drains between admissions, run the next cohort like Engine.
    while jobs:
        worker.serve(take(), take, lambda _: None)
    assert (2, 1) in widths, "parity must exercise real batched decode"
    assert len({id(detok) for detok in worker.detokenizers}) == 2
    for result, (prompt, count) in zip(outputs, inputs):
        x, cache = mx.array([prompt]), model.make_cache()
        expected = []
        for _ in range(count):
            token = int(mx.argmax(model(x, cache=cache)[0, -1]).item())
            expected.append(token)
            x = mx.array([[token]])
        assert result.get_nowait()["text"].split() == list(map(str, expected))
