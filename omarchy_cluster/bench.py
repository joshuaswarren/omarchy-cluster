"""omarchy-cluster bench: prefill and decode speed of a streamed mixture-of-experts split, stage by stage.

Each node of the split runs its own stage (`stage`): the rank's layers loaded as serve loads them (rank.py's split and
expert streaming), a prompt of random hidden states through them, then one-token decode steps. It reports the stage's
prefill and per-token decode time and the part of each spent waiting on routed-expert reads (experts.ExpertCache).
`dry` builds a stage of random MXFP4 weights in a directory and runs the same loop, so the read path can be timed on any
machine. `combine` turns the stages' reports into the pipeline's: one request crosses every stage in turn, so a token
costs the sum of the stage times plus one hop per boundary (`--hop-ms`, from probe's links).

The inputs are random hidden states, so the routing is not a real prompt's routing: the cache hit rate, and with it the
read time, is a stress figure, not the rate real text gets.
"""
import os
import json
import math
import statistics
import time

from .experts import expert_caches, read_totals

STAGE_KEYS = ("prompt", "decode")
# Exchanges a served token makes per stage boundary: the activation to the next stage, the forward's all_gather of the
# hidden state (the Ergo class), and rank 0 sharing the sampled token (rank._share_token).
EXCHANGES_PER_BOUNDARY = 3


def combine(stages, hop_ms=0.0, chunk=None, chunk_overhead_ms=0.0, observed=None):
    """The pipeline's numbers from one report per rank of one split (any order; rank 0 runs the last layers).
    hop_ms is one exchange's latency between two nodes; a prompt's activations cost more than that to move, so the
    prefill hop is a lower bound. With `chunk` (tokens) the result also carries `chunked`: the prefill estimated for
    that chunk size overlapped across the stages (prefill_schedule.pipeline_estimate), `chunk_overhead_ms` being what
    each stage pays per chunk. With `observed`, (chunk, measured prefill wall in seconds) pairs from the live ring, it
    carries `autotune`: the per-chunk overhead fitted from them and the chunk size that fit favours
    (prefill_schedule.pipeline_autotune)."""
    splits = {tuple(s.get("split") or ()) for s in stages}
    if len(splits) != 1 or not next(iter(splits)):
        raise ValueError("stage reports must come from one model split (bench --model --split), got %s" % splits)
    split = next(iter(splits))
    # The reports are JSON: a corrupted one carries NaN or a negative time
    # past every check above, then sums into a pipeline estimate that reads
    # as measured. The sums also divide, so a pipeline of zero-time stages
    # must refuse before 1.0/decode rather than crash on it. And a report
    # missing a key must refuse here, before the dereferences below.
    for i, s in enumerate(stages):
        for k in ("rank", "layers", "prompt", "decode", "prefill_s", "decode_s_per_token",
                  "decode_read_s_per_token"):
            if k not in s:
                raise ValueError("stage report %d has no %r" % (i, k))
        if type(s["rank"]) is not int:
            raise ValueError("stage report %d: rank %r is not an integer" % (i, s["rank"]))
        for k in ("layers", "prompt", "decode"):
            if type(s[k]) is not int or s[k] < 1:
                raise ValueError("stage report %d: %s %r is not a positive count" % (i, k, s[k]))
        for k in ("prefill_s", "decode_s_per_token", "decode_read_s_per_token"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool) \
                    or not math.isfinite(s[k]) or s[k] < 0:
                raise ValueError("stage report %d: %s %r is not a finite, non-negative time" % (i, k, s[k]))
    if not isinstance(hop_ms, (int, float)) or isinstance(hop_ms, bool) \
            or not math.isfinite(hop_ms) or hop_ms < 0:
        raise ValueError("hop_ms %r is not a finite, non-negative latency" % (hop_ms,))
    if sorted(s["rank"] for s in stages) != list(range(len(split))):
        raise ValueError("need one report for each rank 0..%d of split %s, got ranks %s"
                         % (len(split) - 1, list(split), sorted(s["rank"] for s in stages)))
    for k in STAGE_KEYS:
        if len({s[k] for s in stages}) != 1:
            raise ValueError("stages ran different %s lengths: %s" % (k, [s[k] for s in stages]))
    hops = (len(stages) - 1) * EXCHANGES_PER_BOUNDARY * hop_ms / 1000.0
    prefill = sum(s["prefill_s"] for s in stages) + hops
    decode = sum(s["decode_s_per_token"] for s in stages) + hops
    if prefill <= 0 or decode <= 0:
        raise ValueError("stage times sum to prefill %r s, decode %r s: a zero-time pipeline has no rate"
                         % (prefill, decode))
    slowest = max(stages, key=lambda s: s["decode_s_per_token"])
    out = {"stages": len(stages), "split": list(split), "layers": sum(s["layers"] for s in stages),
           "prompt": stages[0]["prompt"], "hop_ms": hop_ms, "prefill_s": prefill,
           "prefill_tok_s": stages[0]["prompt"] / prefill, "decode_s_per_token": decode, "decode_tok_s": 1.0 / decode,
           "slowest_stage": slowest["rank"],
           "decode_read_share": sum(s["decode_read_s_per_token"] for s in stages) / decode}
    if chunk:
        from .prefill_schedule import pipeline_estimate
        out["chunked"] = pipeline_estimate(stages, chunk, hop_ms, chunk_overhead_ms)
    if observed:
        from .prefill_schedule import pipeline_autotune
        out["autotune"] = pipeline_autotune(stages, observed, hop_ms)
    return out


def run(layers, caches, hidden, prompt, decode, seed=0, mask="causal", picks=None):
    """Time `prompt` hidden states through the layers in one forward, then `decode` single-token steps; `caches` are the
    KV caches. Decode reports the median step and the median step's read time. The prefill includes first-call kernel
    compiles. `picks`, a routing trace replay table from load_picks, substitutes each streamed layer's recorded
    expert ids for its gate's."""
    import mlx.core as mx
    if decode < 1 or prompt < 1:
        raise ValueError("prompt and decode need at least one token")
    if picks is not None:
        replay_switches(layers, picks)
    streamed = expert_caches(layers)
    key = mx.random.key(seed)
    dtype = mx.float32

    def forward(x, m):
        for layer, c in zip(layers, caches):
            x = layer(x, m, c)
        mx.eval(x)
        return x

    x = mx.random.normal((1, prompt, hidden), key=key).astype(dtype)
    mx.eval(x)
    r0 = read_totals(streamed)
    t = time.perf_counter()
    out = forward(x, mask if prompt > 1 else None)
    prefill_s = time.perf_counter() - t
    r1 = read_totals(streamed)
    steps, step_reads, checksum = [], [], float(mx.sum(out.astype(mx.float32)).item())
    for i in range(decode):
        x = mx.random.normal((1, 1, hidden), key=mx.random.key(seed + 1 + i)).astype(dtype)
        mx.eval(x)
        before = read_totals(streamed)[0]
        t = time.perf_counter()
        out = forward(x, None)
        steps.append(time.perf_counter() - t)
        step_reads.append(read_totals(streamed)[0] - before)
        checksum += float(mx.sum(out.astype(mx.float32)).item())
    r2 = read_totals(streamed)
    lookups = sum(c.lookups for c in streamed)
    step = statistics.median(steps)
    return {"layers": len(layers), "prompt": prompt, "decode": decode, "prefill_s": prefill_s,
            "prefill_tok_s": prompt / prefill_s, "decode_s_per_token": step, "decode_tok_s": 1.0 / step,
            "prefill_read_s": r1[0] - r0[0], "decode_read_s_per_token": statistics.median(step_reads),
            "reads": r2[1] - r0[1], "read_bytes": r2[2] - r0[2], "checksum": checksum,
            "expert_hit_rate": round(1.0 - (r2[1] - r0[1]) / lookups, 4) if lookups else None}


def drop_page_cache(paths):
    """Evict the files' pages, so the next reads come from the disk (posix_fadvise; needs no root). Each file is synced
    first: Linux keeps dirty pages, so a file copied in just before the run would stay cached."""
    if not hasattr(os, "posix_fadvise"):
        raise OSError("--cold needs posix_fadvise, which this platform (%s) lacks" % os.uname().sysname)
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def load_picks(path):
    """{streamed position: [recorded inds per routing call, in call order]} from a routing trace file
    ({picks: [{layer, inds}, ...]}, one entry per layer per call, in forward order). The trace's `layer` fields map
    to the stage's streamed layers by order: the first streamed layer takes the first trace layer's calls."""
    with open(path) as f:
        entries = json.load(f)["picks"]
    by_layer = {}
    for e in entries:
        by_layer.setdefault(int(e["layer"]), []).append(e["inds"])
    return {pos: by_layer[key] for pos, key in enumerate(sorted(by_layer))}


def replay_switches(layers, picks):
    """Wrap each streamed layer's switch so it routes the trace's recorded expert ids instead of its gate's. The
    picks cycle if the run makes more routing calls than the trace holds. The gate's real scores still weight the
    output where the parent applies them, so only which experts are read is decided by the trace."""
    import mlx.core as mx

    class Replayed:
        def __init__(self, inner, calls):
            self._inner, self._calls, self._n = inner, calls, 0

        def __getattr__(self, name):  # projections (.fc1.cache), activation: the wrap must stay transparent
            return getattr(self._inner, name)

        def __call__(self, x, inds):
            recorded = mx.array(self._calls[self._n % len(self._calls)], dtype=inds.dtype)
            self._n += 1
            if recorded.size != inds.size:
                raise ValueError("the trace's call %d routes %d picks, this call wants %d: run --prompt/--decode to "
                                 "the trace's token counts" % (self._n - 1, recorded.size, inds.size))
            return self._inner(x, recorded.reshape(inds.shape))

    streamed = [i for i, layer in enumerate(layers)
                if getattr(getattr(layer, "mlp", None), "switch_mlp", None) is not None]
    if len(streamed) != len(picks):
        raise ValueError("the trace covers %d layers but %d stream" % (len(picks), len(streamed)))
    for pos, i in enumerate(streamed):
        layer = layers[i]
        layer.mlp.switch_mlp = Replayed(layer.mlp.switch_mlp, picks[pos])


def dry_stage(path, layers, experts, top_k, hidden, inter, capacity, seed=0):
    """A stage of `layers` random MoE layers (a quantized dense projection, a router and MXFP4 ReLU^2 experts, as Ergo's
    are stored) whose experts are written to `path` and streamed from there. Returns the layers and their files."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchMLP
    from . import experts as ex

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(hidden)
            self.dense = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, experts, bias=False)
            self.mlp.switch_mlp = SwitchMLP(hidden, inter, experts, activation=lambda v: mx.square(nn.relu(v)))

        def __call__(self, x, mask=None, cache=None):
            x = x + self.dense(self.norm(x))
            h = self.norm(x)
            inds = mx.stop_gradient(mx.argpartition(-self.mlp.gate(h), kth=top_k - 1, axis=-1)[..., :top_k])
            return x + self.mlp.switch_mlp(h, inds).sum(axis=-2) / top_k

    os.makedirs(path, exist_ok=True)
    mx.random.seed(seed)
    stage = [Layer() for _ in range(layers)]
    weight_map, files = {}, []
    for i, layer in enumerate(stage):
        nn.quantize(layer.mlp.switch_mlp, group_size=32, bits=4, mode="mxfp4")
        nn.quantize(layer.dense, group_size=64, bits=4)
        mx.eval(layer.parameters())
        tensors = {}
        for fc, stem in (("fc1", "up_proj"), ("fc2", "down_proj")):
            q = getattr(layer.mlp.switch_mlp, fc)
            tensors["layers.%d.feed_forward.%s" % (i, stem)] = q.weight.view(mx.uint8)
            tensors["layers.%d.feed_forward.%s_scale" % (i, stem)] = q.scales
        name = "model-%05d.safetensors" % (i + 1)
        mx.save_safetensors(os.path.join(path, name), tensors)
        files.append(os.path.join(path, name))
        weight_map.update({k: name for k in tensors})
    ex.stream_experts(stage, path, weight_map, capacity, top_k)
    expert_bytes = (inter * hidden // 2) + (inter * hidden // 32)  # MXFP4 codes and one E8M0 scale per 32
    return stage, files, expert_bytes


def dry(path, layers=4, experts=256, top_k=8, hidden=1024, inter=1024, capacity=16, prompt=64, decode=8, seed=0,
        cold=False):
    """One dry stage built in `path` and timed. cold drops its files from the page cache before the run."""
    stage, files, expert_bytes = dry_stage(path, layers, experts, top_k, hidden, inter, capacity, seed)
    if cold:
        drop_page_cache(files)
    out = run(stage, [None] * len(stage), hidden, prompt, decode, seed)
    return dict(out, mode="dry", rank=0, experts=experts, top_k=top_k, hidden=hidden, inter=inter,
                capacity=capacity, expert_bytes=expert_bytes)


class _Group:
    def __init__(self, rank, size):
        self._rank, self._size = rank, size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


# mlx-lm's stream_generate prefills in chunks of this many tokens; one forward times one chunk as serve runs it.
PREFILL_CHUNK = 2048


def stage(model_dir, split, rank_index, prompt=64, decode=8, seed=0, free_gb=None, cold=False, picks=None):
    """This node's stage of `split` (layers per rank in rank order; rank 0 runs the last layers), loaded as a serve
    rank loads it, and timed. free_gb sets the memory budget the rank sizes its expert cache from (default: the node's
    free memory)."""
    import json
    if not 0 <= rank_index < len(split):
        raise ValueError("rank %d is not a rank of split %s" % (rank_index, list(split)))
    if cold and not hasattr(os, "posix_fadvise"):
        raise OSError("--cold needs posix_fadvise, which this platform (%s) lacks" % os.uname().sysname)
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    window = cfg.get("local_attention_window") or cfg.get("text_config", {}).get("local_attention_window")
    cap = min(PREFILL_CHUNK, window or PREFILL_CHUNK)
    if prompt > cap:  # every layer gets a plain causal mask: past the window, sliding layers would attend too far
        raise ValueError("--prompt %d is over %d (the sliding window or one prefill chunk)" % (prompt, cap))
    import mlx.core as mx
    from pathlib import Path
    from mlx_lm.models.pipeline import PipelineMixin
    from mlx_lm.utils import load_model
    from . import facts, rank as rank_mod
    from .adapters import register_adapters
    os.environ.setdefault("MLX_OMARCHY_PIPELINE_PRUNE", "1")
    if free_gb is not None:
        facts.memory_free_bytes = lambda: int(free_gb * 2 ** 30)
    register_adapters()

    def pipeline(self, g):
        rank_mod._pipeline_split(self, g, split)
        rank_mod._stream_short_layers(self, model_dir)
    PipelineMixin.pipeline = pipeline
    t = time.perf_counter()
    model, _ = load_model(Path(model_dir), lazy=True, strict=False)
    model.model.pipeline(_Group(rank_index, len(split)))
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t
    layers = [layer for layer in model.model.layers if layer is not None]
    caches = model.make_cache()  # the model's layers property holds only this rank's layers
    if len(caches) != len(layers):
        raise RuntimeError("make_cache gave %d caches for %d held layers" % (len(caches), len(layers)))
    if cold:
        drop_page_cache(sorted({c.sources[k].path for c in expert_caches(layers) for k in c.sources}))
    out = run(layers, caches, model.args.hidden_size, prompt, decode, seed,
              picks=load_picks(picks) if picks else None)
    return dict(out, mode="model", rank=rank_index, split=list(split), load_s=load_s)
