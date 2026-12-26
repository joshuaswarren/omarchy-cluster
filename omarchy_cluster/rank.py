"""omarchy-cluster rank runner (mlx-lm pipeline path).

Both ranks run the SAME generation loop, coordinated by mlx-lm's
PipelineMixin collectives. No hand-rolled ring hop.

rank 0 hosts the engine HTTP API and publishes each job's
prompt token ids; rank 1 long-polls for them and runs the same
stream_generate on the same tokens. Only rank 0 samples; it all_gathers
each token so rank 1 feeds that exact token to its layers (_share_token).

Requires a PipelineMixin model (mlx-lm 0.31.3: deepseek_v2/v3,
glm4_moe, glm4_moe_lite, ministral3). qwen2/qwen3 are NOT pipeline
models upstream; use a single node for those.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import os
import queue
import secrets
import struct
import sys
import threading
import time
import traceback
import urllib.request
from urllib.parse import urlencode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_LIVE_ENV_FILE = os.environ.get("OMARCHY_LIVE_ENV") or os.path.expanduser("~/.local/state/omarchy-cluster/live-env")
_live_applied = {}


def _read_live_env():
    want = {}
    try:
        with open(_LIVE_ENV_FILE) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    want[key.strip()] = value.strip()
    except OSError:
        pass
    return want


def _apply_live_env():
    """Apply the live-env snapshot before a job; a removed name is unset."""
    want = _read_live_env()
    if want == _live_applied:
        return dict(_live_applied)
    for key in set(_live_applied) - set(want):
        os.environ.pop(key, None)
    os.environ.update(want)
    _live_applied.clear()
    _live_applied.update(want)
    print("live env now: %s" % json.dumps(want), flush=True)
    return dict(_live_applied)


@contextlib.contextmanager
def _host_recv():
    """Evaluate every recv_like and the all_gather on the host: a GPU queue that waits on the network can trip the device
    watchdog. The all_gather input is evaluated first, so the local GPU work is done before the host waits for the other ranks.
    A scoring forward is long (about 40 s over 256 tokens on the full model); the 13-inch rank timed out the Vulkan timeline
    in the second and third full-model runs while its queue waited that long for the gather.
    The ops run under the same negotiated wire codec as _stream (wire.wire_dtype), so a scoring forward reads the bytes
    the serving forward writes."""
    import mlx.core as mx
    from . import wire
    dist = mx.distributed
    dist_recv, dist_gather, dist_send = dist.recv_like, dist.all_gather, dist.send
    dtype = wire.wire_dtype()
    recv = wire.wrap("recv_like", dist_recv, dtype, mx)
    gather = wire.wrap("all_gather", dist_gather, dtype, mx)
    send = wire.wrap("send", dist_send, dtype, mx)

    def recv_call(x, *a, **k):
        y = recv(x, *a, **k)
        mx.eval(y)
        return y

    def gather_call(x, *a, **k):
        mx.eval(x)
        y = gather(x, *a, **k)
        mx.eval(y)
        return y

    def send_call(x, *a, **k):
        y = send(x, *a, **k)
        mx.eval(y)
        return y

    dist.recv_like, dist.all_gather, dist.send = recv_call, gather_call, send_call
    try:
        yield
    finally:
        dist.recv_like, dist.all_gather, dist.send = dist_recv, dist_gather, dist_send


def _score_q6_panels(model, x, tokens, cache, want_nll, exchange, mx):
    """Qwen3's stock row-wise norm and tied/untied head, before full logits exist."""
    from .q6_score import gather_project

    inner = model.model
    consume = None
    if want_nll:
        head = inner.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
        targets = mx.array(tokens[1:])

        def consume(hidden, start):
            stop = min(start + hidden.shape[1], targets.shape[0])
            if stop == start:
                return None  # no next-token target for the last prompt row
            lp = head(inner.norm(hidden[:, :stop - start]))[0].astype(mx.float32)
            picked = mx.take_along_axis(lp, targets[start:stop, None], axis=-1)[:, 0]
            return mx.logsumexp(lp, axis=-1) - picked

    return inner(x, cache=cache,
                 score_finish=lambda h: gather_project(h, mx, exchange, consume))


def _score_forward(model, tokens, want_nll):
    """One full forward over `tokens` on every rank (the ring collectives stay in lockstep). Rank 0 (want_nll) returns the
    per-token negative log-likelihood of tokens[1:] given the prefix, in nats. The other ranks run the layers and the ring
    gather and stop before the lm_head: generation never runs the head on more than one row there. In the plumbing test a
    head over every prompt row on the M2 ranks coincided with a 10 s Vulkan timeline timeout at 48 rows (32 rows ran);
    the 6-bit matmul alone at 48 rows runs, so the cause is not found."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from .q6_score import PANEL_ROWS
    from .wire import wire_dtype

    cache = make_prompt_cache(model)
    x = mx.array(tokens)[None]
    exchange = getattr(mx.distributed, "_omarchy_q6_score_exchange", None)
    with _host_recv():
        if (exchange is not None and wire_dtype() == "q6" and len(tokens) > PANEL_ROWS
                and getattr(model, "model_type", None) == "qwen3"
                and getattr(model.model, "_omarchy_score_panels", False)
                and not getattr(mx.distributed, "_omarchy_bcast", False)):
            pieces = _score_q6_panels(model, x, tokens, cache, want_nll, exchange, mx)
            return mx.concatenate(pieces).tolist() if want_nll else None
        if not want_nll:
            mx.eval(model.model(x, cache=cache))
            return None
        logits = model(x, cache=cache)
        lp = logits[0, :-1].astype(mx.float32)
        picked = mx.take_along_axis(lp, mx.array(tokens[1:])[:, None], axis=-1)[:, 0]
        nll = mx.logsumexp(lp, axis=-1) - picked
        mx.eval(nll)
    return nll.tolist()


def _get_engine(engine, path, params, timeout=600):
    query = urlencode({key: value for key, value in params.items()
                       if value is not None})
    req = urllib.request.Request(engine + path + ("?" + query if query else ""),
                                 method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _poll_job(engine, last_id):
    """One long-poll of rank 0's engine: the new job, or None if none came
    within the engine's wait window."""
    job = _get_engine(engine, "/prompt/wait", {"after": last_id}, timeout=3600)
    if job.get("id") == last_id or not job.get("prompt"):
        return None
    return job


def _pipeline_split(self, group, counts):
    """PipelineMixin.pipeline with per-rank layer `counts` (rank order; rank 0
    runs the last layers). Replaces mlx-lm 0.31.3's split, which starts rank r
    at (size-r-1) * its own layer count and so drops a layer on an uneven
    split (fixed upstream in ml-explore/mlx-lm 6c5d3a298, #1816)."""
    self.pipeline_rank = group.rank()
    self.pipeline_size = group.size()
    if len(counts) != self.pipeline_size or sum(counts) != len(self.layers) or min(counts) < 1:
        raise ValueError("layer split %s does not cover %d layers on %d ranks"
                         % (counts, len(self.layers), self.pipeline_size))
    self.start_idx = sum(counts[self.pipeline_rank + 1:])
    self.end_idx = self.start_idx + counts[self.pipeline_rank]
    self.layers = self.layers[: self.end_idx]
    self.layers[: self.start_idx] = [None] * self.start_idx


def _tensor_parallel_load(model_ref, group):
    """Load `model_ref` lazily, shard transformer layers across `group` via
    ``model.shard(group)`` (MLX tensor parallelism), materialize only this
    rank's weight shards, and install rank-0 token sharing so heterogeneous
    backends (e.g. Metal + CUDA) never drift on argmax ties."""
    from pathlib import Path

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _download, load_model, load_tokenizer
    from . import planner
    from .adapters import register_adapters

    register_adapters()
    path = planner.find_model_path(model_ref)
    model_path = Path(path) if path else _download(model_ref)
    model, config = load_model(model_path, lazy=True, strict=False)
    if not hasattr(model, "shard"):
        raise RuntimeError(
            "model %s (%s) does not implement tensor-parallel .shard(group)"
            % (model_ref, type(model).__name__))
    model.shard(group)
    if os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") == "1":
        if hasattr(model, "mtp") and model.mtp is not None:
            model.mtp = None
        if (hasattr(model.model, "hyper_connection_mixer") and
                getattr(model.model, "pipeline_rank", 0) <
                getattr(model.model, "pipeline_size", 1) - 1):
            model.model.embed_tokens = None
    for chunk in _parameter_eval_chunks(tree_flatten(model.parameters())):
        mx.eval(chunk)
    tokenizer = load_tokenizer(
        model_path, {"trust_remote_code": True},
        eos_token_ids=config.get("eos_token_id"))
    _bcast_capability_barrier(mx, group)
    _share_token(
        model,
        eager=hasattr(group, "transport_name"),
        rank=group.rank(),
        size=group.size(),
        bcast=getattr(group, "peer_bcast", False),
    )
    return model, tokenizer


def _parallel_mode(dist_cfg=None):
    mode = (dist_cfg or {}).get("parallel") or os.environ.get(
        "OMARCHY_RANK_PARALLEL", "pipeline")
    if mode not in ("pipeline", "tensor"):
        raise ValueError("unknown parallel mode %r (expected pipeline|tensor)"
                         % (mode,))
    return mode


def _configure_tp_gpu_env(dist_cfg=None):
    """Avoid small per-graph op splits on Linux CUDA (e.g. cc 1210 default 20
    ops/graph) during native tensor-parallel execution so all layers in a
    decode step stay in one CUDA graph with minimal lockstep boundary stalls.
    Explicit user env vars always take precedence."""
    if sys.platform != "linux":
        return
    if _parallel_mode(dist_cfg) != "tensor":
        return
    transport = (dist_cfg or {}).get("transport") or os.environ.get(
        "OMARCHY_RANK_TRANSPORT", "mlx-ring")
    if transport == "mlx-ring":
        return
    if os.environ.get("OMARCHY_ROCE_NATIVE", "1").strip().lower() in (
            "0", "false", "no", "off"):
        return
    os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")
    os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "512")


def _sharded_load(model_ref, group, counts=None):
    """Load this rank's layers. Returns model, tokenizer, the split, and each
    rank's measured ms/layer (None when the split was given)."""
    from .adapters import register_adapters
    register_adapters()
    from mlx_lm.models.pipeline import PipelineMixin
    layer_ms = None
    if not counts:
        counts, layer_ms = _measured_split(model_ref, group)

    def pipeline(self, g, **_kw):
        # **_kw: newer model classes call super().pipeline(group, split=split);
        # the split is always `counts` here, so extra kwargs are ignored.
        _pipeline_split(self, g, counts)
        _stream_short_layers(self, model_ref)
    PipelineMixin.pipeline = pipeline
    # rank 0 samples and shares the token (_share_token), so the Ergo adapter may drop the embedding and head a rank never
    # reads. It reads this at split time; the Muse adapter reads it at register time, above, so Muse keeps everything.
    os.environ.setdefault("MLX_OMARCHY_PIPELINE_PRUNE", "1")
    from . import wire
    wire.wire_dtype()  # refuse an unknown codec before the model loads; every rank must read the same wire format
    from . import prefill_schedule
    prefill_schedule.prefill_chunk()  # and an unreadable prefill chunk, for the same reason
    with _deep_tree_frames():
        model, tokenizer = _pipeline_load(model_ref, group, counts)
    import mlx.core as mx
    local_streamed = int(getattr(getattr(model, "model", model), "omarchy_streamed_layers", 0))
    # Same collective as before, but each broadcast-capable rank lifts its
    # payload by the flag: the sum decodes to 'all ranks run broadcast
    # code and opted in'. Older peers complete the identical all_sum and
    # simply don't lift the flag - no unmatched collective, graceful
    # fallback on a mixed-version ring.
    streamed_sum = float(mx.distributed.all_sum(mx.array(
        float(local_streamed) + _capability_lift(mx, group),
        mx.float32), stream=mx.cpu).item())
    total_streamed = int(round(streamed_sum))  # same value older peers decode
    n_bcast, n_wire16 = _capable_counts(streamed_sum)
    size = group.size()
    mx.distributed._omarchy_bcast = n_bcast == size
    mx.distributed._omarchy_wire_bf16 = n_wire16 == size
    model.omarchy_streamed_layers = total_streamed
    if total_streamed > 0 and group.rank() == 0:
        print("rank 0: disk expert-streaming active (%d layers across cluster); "
              "auto-disabling default MTP" % total_streamed, flush=True)
    _share_token(model, eager=hasattr(group, "transport_name"),
                 bcast=getattr(group, "peer_bcast", False))
    return model, tokenizer, counts, layer_ms


def _stream_short_layers(inner, model_ref):
    """When this rank's layers do not fit its free memory and the model's routed experts are quantized, leave them in
    the checkpoint and read them as the router picks them (experts.py), within the planner's resident budget. Runs
    inside the split, before the load evaluates the parameters, so the experts are never loaded whole. Only an
    explicit split (serve --nodes --split) gives a rank more layers than its memory holds; the measured split does not.
    Returns the layers that stream."""
    from . import experts, facts, planner
    info = _split_info(model_ref)
    held = [layer for layer in inner.layers if layer is not None]
    free = facts.memory_budget_bytes()
    if not info.get("stream") or not info.get("weight_map") or len(held) <= planner.max_layers(free, info):
        return 0
    # The tables this rank holds come out of the budget (ErgoModel.pipeline prunes the others with
    # MLX_OMARCHY_PIPELINE_PRUNE=1, after this hook).
    prune = os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") == "1"
    free -= planner.table_bytes(info, inner.pipeline_rank, inner.pipeline_size, prune) / 0.9
    if planner.stream_layers(free, info) < len(held):
        raise RuntimeError("%d layers do not fit this rank's free memory even with their experts streamed (it holds %d)"
                           % (len(held), planner.stream_layers(free, info)))
    moe = sum(1 for layer in held if hasattr(getattr(layer, "mlp", None), "switch_mlp")) or 1
    per_layer = planner.resident_experts(free, len(held), info) // moe
    cap_env = os.environ.get("OMARCHY_STREAM_MAX_PER_LAYER")
    if cap_env is not None and cap_env.strip().isdecimal():
        per_layer = min(per_layer, int(cap_env.strip()))
    n = experts.stream_experts(inner.layers, info["path"], info["weight_map"], per_layer, info["top_k"],
                               rank=inner.pipeline_rank)
    object.__setattr__(inner, "omarchy_streamed_layers", int(n))
    if n:
        experts.reserve_read_buffers(planner.in_flight_bytes(info))
        # Cap MLX's allocator cache when streaming experts so transient buffers do not push the rank into swap.
        import mlx.core as mx
        raw_mb = os.environ.get("OMARCHY_STREAM_CACHE_LIMIT_MB", "1024").strip()
        if raw_mb.isdecimal() and int(raw_mb) > 0 and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(raw_mb) * 1024 * 1024)
        print("rank streams the routed experts of %d layers, %d resident per layer" % (n, per_layer), flush=True)
    return n


def _check_rank_files(path, n_layers, start, end, tables=True):
    """What mlx-lm 0.32's sharded_load checks before a split load: the index names every layer (by layer number, since
    sanitize can rename tensors; layers past the last are MTP layers, which sanitize drops), and this rank's shard files
    are on disk. A lazy load with strict=False would otherwise run a missing tensor as its initial value. `tables`
    False: a pruned middle rank, which reads no embedding or head file."""
    import re
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    present, files = set(), set()
    for key, name in weight_map.items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        layer = int(m.group(1)) if m else None
        if layer is not None:
            present.add(layer)
        if (layer is None and tables) or (layer is not None and start <= layer < end):
            files.add(name)
    missing = sorted(set(range(n_layers)) - present)
    if missing:
        raise ValueError("the checkpoint index has no weights for layers %s" % missing)
    absent = sorted(n for n in files if not os.path.isfile(os.path.join(path, n)))
    if absent:
        raise FileNotFoundError("this rank's shard files are not on disk: %s" % absent)
    return weight_map


def _parameter_eval_chunks(params):
    """A parameter tree as per-layer eval chunks, non-layer parameters (embedding, head, norms) first. One
    mx.eval over a whole 600 GiB pipeline stage issues one Metal command buffer that reads every shard file;
    over NFS that buffer outlives the GPU's command timeout (kIOGPUCommandBufferCallbackErrorTimeout), while a
    layer-sized buffer finishes fast."""
    import re
    groups = {}
    for key, weight in params:
        m = re.search(r"layers\.(\d+)\.", key)
        groups.setdefault(int(m.group(1)) if m else -1, []).append(weight)
    return [groups[i] for i in sorted(groups)]


DEFAULT_MTP_DRAFT_TOKENS = 2


def _mtp_draft_tokens(override=None):
    """Number of native MTP draft tokens to speculate per verify step (0 disables).
    Defaults to DEFAULT_MTP_DRAFT_TOKENS (2) for MTP-capable models; override via
    per-request ``num_draft_tokens``, CLI ``--mtp-draft-tokens``, or
    ``OMARCHY_MTP_DRAFT_TOKENS``."""
    if override is not None:
        return max(0, int(override))
    raw = os.environ.get("OMARCHY_MTP_DRAFT_TOKENS")
    if raw is not None and raw.strip() != "":
        return max(0, int(raw.strip()))
    return DEFAULT_MTP_DRAFT_TOKENS


def _resolve_mtp_draft(model, num_draft_tokens=None):
    """Return ``(draft_model, nd)`` when ``model`` exposes a compatible native
    MTP draft head and ``nd > 0``; otherwise ``(None, 0)``.

    For pipeline-parallel models (``pipeline_size > 1``), requires the draft
    adapter to declare ``supports_pipeline = True`` (rank 0 runs the MTP head
    locally with zero network hops and broadcasts draft/verified tokens once
    per step). Tensor-parallel models stay on standard decode."""
    nd = _mtp_draft_tokens(num_draft_tokens)
    if nd <= 0:
        return None, 0
    draft = getattr(model, "mtp_draft", None)
    if draft is None:
        return None, 0
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    if (getattr(lm, "sharding_group", None) is not None or
            getattr(inner, "sharding_group", None) is not None):
        return None, 0
    if getattr(inner, "pipeline_size", 1) > 1 and not getattr(
            draft, "supports_pipeline", False):
        return None, 0
    # Disk-streamed MoE experts pay ~2x+ synchronous disk misses per K+1 verify
    # step, regressing tok/s despite fewer pipeline hops; auto-disable default
    # MTP whenever any rank streams experts (explicit per-request override kept).
    streamed = int(getattr(model, "omarchy_streamed_layers", 0) or
                   getattr(inner, "omarchy_streamed_layers", 0))
    if streamed > 0 and num_draft_tokens is None:
        return None, 0
    return draft, nd


def _rank_shard_files(weight_map, counts, rank, pruned):
    """The shard files rank `rank` reads under split `counts` (rank order, rank 0 runs the last layers): its layers'
    files, plus the non-layer files (embedding, head, norms) unless the adapter prunes the tables off a middle rank
    (MLX_OMARCHY_PIPELINE_PRUNE=1: rank 0 keeps the head, the last rank keeps the embedding)."""
    import re
    start = sum(counts[rank + 1:])
    end = start + counts[rank]
    tables = not (pruned and 0 < rank < len(counts) - 1)
    files = set()
    for key, name in weight_map.items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        if m is None:
            if tables:
                files.add(name)
        elif start <= int(m.group(1)) < end:
            files.add(name)
    return files


def _rank_files_dir(path, files):
    """A temporary directory with the model's json files and symlinks to `files` only. mlx-lm's lazy load opens every
    shard in the directory for its header, so a rank whose other shards are absent or dangling links (the M5 Max:
    its slice staged on NVMe, the rest symlinked into an unmounted NFS tree, 2026-12-07) loads from this instead."""
    import tempfile
    out = tempfile.mkdtemp(prefix="omarchy-rank-")
    for name in os.listdir(path):
        if name.endswith(".json"):
            os.symlink(os.path.join(path, name), os.path.join(out, name))
    for name in files:
        os.symlink(os.path.join(path, name), os.path.join(out, name))
    return out


def _pipeline_load(model_ref, group, counts=None):
    """mlx-lm's sharded_load for a model on local disk, without its shard-file choice. Before mlx-lm 0.32 that choice
    looks the model's parameter names up in the index, so a checkpoint in its own tensor names (Ergo's released
    shards, renamed by sanitize) refuses to load. A local model needs no choice: the lazy load reads every file's
    header, the split drops the other ranks' layers, and the eval reads only this rank's tensors. With an explicit
    split (`counts`) the lazy load sees only this rank's shard files, so the other ranks' files may be absent. A hub
    id still goes through sharded_load, which downloads only this rank's shards."""
    import shutil
    from pathlib import Path

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model, load_tokenizer, sharded_load
    from . import planner
    path = planner.find_model_path(model_ref)
    if not path or not os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
        return sharded_load(model_ref, group, None)
    load_dir = path
    if counts:
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        pruned = os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") == "1"
        load_dir = _rank_files_dir(path, _rank_shard_files(weight_map, counts, group.rank(), pruned))
    # the lazy arrays read their files at eval, so the link directory lives until the parameters are evaluated
    model, config = load_model(Path(load_dir), lazy=True, strict=False)
    from .roce_distributed import enable_pipeline_layers
    enable_pipeline_layers(model)
    model.model.pipeline(group)
    weight_map = _check_rank_files(path, len(model.model.layers), model.model.start_idx,
                                   model.model.end_idx,
                                   tables=not (os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") == "1"
                                               and 0 < group.rank() < group.size() - 1))
    from . import partition
    if partition.is_partitioned(weight_map):
        n = partition.patch(model.model.layers, path, weight_map, config.get("quantization"))
        print("rank %d: %d expert projections run hot/cold partitioned" % (group.rank(), n),
              flush=True)
    if _mtp_draft_tokens() > 0 and hasattr(model, "load_mtp"):
        # Every rank arms its hidden-state taps (the packed all_sum is lockstep)
        # and gets an mtp_draft shim; the draft head weights load on rank 0 only.
        model.load_mtp(path)
    if os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") == "1":
        prank = getattr(model.model, "pipeline_rank", 0)
        psize = getattr(model.model, "pipeline_size", 1)
        keep_mtp = (
            prank == 0
            and _mtp_draft_tokens() > 0
            and hasattr(model, "mtp") and model.mtp is not None
            and getattr(getattr(model, "mtp_draft", None), "supports_pipeline", False)
        )
        if hasattr(model, "mtp") and model.mtp is not None and not keep_mtp:
            model.mtp = None
        if (hasattr(model.model, "hyper_connection_mixer") and
                prank < psize - 1 and not keep_mtp):
            model.model.embed_tokens = None
    try:
        for chunk in _parameter_eval_chunks(tree_flatten(model.parameters())):
            mx.eval(chunk)
    finally:
        if load_dir != path:
            shutil.rmtree(load_dir, ignore_errors=True)
    tokenizer = load_tokenizer(Path(path), {"trust_remote_code": True}, eos_token_ids=config.get("eos_token_id"))
    mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))  # the same barrier sharded_load ends with
    return model, tokenizer


def _layer_ms(model, n=4, steps=8):
    """This node's decode ms per decoder layer: 1-token steps through 1 and
    through n of the model's last layers (KV prefilled with 16 tokens),
    alternated, fastest of `steps` each. The slope leaves out the embed and
    sync cost every step pays once; alternating and taking the fastest keep
    bursts of other GPU work from landing on one side only. The input is a
    random hidden state, so the embedding table is never built (Ergo's float32
    table is 8.6 GB), and n drops to 2 when n layers would not fit in half the
    free memory (an Ergo MXFP4 layer is about 9 GB)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import KVCache
    from . import facts
    inner = model.model
    per_layer = sum(v.nbytes for _, v in tree_flatten(inner.layers[-1].parameters()))
    n = max(2, min(n, int(facts.memory_free_bytes() * 0.5 // max(per_layer, 1))))
    layers = inner.layers[-n:]
    mx.eval([layer.parameters() for layer in layers])
    caches = [KVCache() for _ in layers]
    hidden = inner.norm.weight.shape[-1]
    h = mx.random.normal((1, 16, hidden), key=mx.random.key(0))
    for layer, cache in zip(layers, caches):
        h = layer(h, "causal", cache)
    mx.eval(h)
    token = mx.random.normal((1, 1, hidden), key=mx.random.key(1))
    mx.eval(token)

    def step_s(k):
        t0 = time.perf_counter()
        h = token
        for layer, cache in zip(layers[:k], caches[:k]):
            h = layer(h, None, cache)
        mx.eval(h)
        return time.perf_counter() - t0

    pairs = [(step_s(1), step_s(n)) for _ in range(steps + 2)][2:]  # first 2 compile kernels
    one, many = min(p[0] for p in pairs), min(p[1] for p in pairs)
    return 1000 * max(many - one, 0.0) / (n - 1)


def _fastest_layer_ms(key, ms, path="~/.local/state/omarchy-cluster/layer-ms.json"):
    """The fastest positive ms/layer this node has measured for `key`, this
    start included. Other GPU work on a node can last through a whole
    calibration (one node measured 9.7 ms/layer under a desktop GPU burst,
    above its peer's 8.0, and the split flipped toward the peer); the split
    must follow capability.
    ponytail: never forgets a faster past; delete the file after a slowdown."""
    path = os.path.expanduser(path)
    try:
        with open(path) as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    known = [v for v in (ms, seen.get(key)) if v and v > 0]
    if not known:
        return ms
    best = min(known)
    if best != seen.get(key):
        seen[key] = best
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(seen, f, indent=1)
    return best


JSON_PATTERNS = ["*.json", "*.py", "tokenizer.model", "*.tiktoken", "tiktoken.model", "*.txt", "*.jsonl", "*.jinja"]


def _download_json(model_ref):
    """The model's config and index without any weight file: what sharded_load itself fetches first."""
    from mlx_lm.utils import _download
    return str(_download(model_ref, allow_patterns=JSON_PATTERNS))


def _config_only_dir(path):
    """A temporary directory with only the model's json files: layers timed from it are random-weight layers on
    every rank, so held and un-held ranks time the same thing (real weights time differently on a MoE: routing)."""
    import shutil
    import tempfile
    out = tempfile.mkdtemp(prefix="omarchy-cfg-")
    for name in os.listdir(path):
        if name.endswith(".json"):
            shutil.copyfile(os.path.join(path, name), os.path.join(out, name))
    return out


def _split_info(model_ref, download=_download_json):
    """The model's numbers for the split. A model this node holds whole is read from its cache; otherwise from the
    json-only download, since a rank holds only its own shard files (issue 96) and must not fetch the rest."""
    from . import planner
    path = planner.find_model_path(model_ref)
    if path:
        # a local path exists but may hold only json files or this rank's own shards: the files present
        # under-report, and the index total is what the split's layer cap must be sized from (review)
        if os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
            return planner.model_info_from_index(path, model_ref)
        return planner.model_info(model_ref)
    return planner.model_info_from_index(download(model_ref), model_ref)


def _measured_split(model_ref, group):
    """Every rank measures its ms per layer and its layer cap (free memory),
    all_gathers both, and runs planner.choose_split on the same numbers.
    The measurement runs in a child process: in-process, rank 0's later Metal
    decode ran ~12x slower in 9 of 13 sessions (ClusterRun5)."""
    import sys
    import mlx.core as mx
    from . import facts, planner
    info = _split_info(model_ref)
    cap = planner.max_layers(facts.memory_budget_bytes(), info)
    # time the layers from the config alone (shapes and quantisation, no weight files): a rank holds only its own shards
    cfg_dir = _config_only_dir(info["path"])
    try:
        out = _time_layers(cfg_dir)
    finally:
        import shutil
        shutil.rmtree(cfg_dir, ignore_errors=True)
    now = float(out.split()[-1])
    ms = _fastest_layer_ms("cfg %s %s" % (sys.executable, model_ref), now)
    rows = mx.distributed.all_gather(mx.array([[ms, cap]], mx.float32), group=group,
                                     stream=mx.cpu).tolist()
    return _choose(rows, info, group, now, ms)


def _quantize_random_like_checkpoint(model, path):
    """Quantize a config-only load the way the real checkpoint is quantized: the config's default bits/group for
    every quantizable module, its explicit per-path entries where it names them. mlx-lm's loader predicate refuses
    the default for a module with no `.scales` in the loaded weights, so an empty checkpoint would otherwise stay
    float32 and time the wrong operators and memory (issue 96 review). A released MXFP4/MXFP8 checkpoint (Ergo,
    gpt-oss) names only `quantization_config.quant_method`, and quantizes only its routed experts.
    The quantized tensors are zeros: the random float32 copy they would be quantized from is never built (one
    Ergo expert tensor is 34 GB in float32), and a kernel reads zeros as fast as any other weights."""
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from mlx_lm.utils import load_config
    config = load_config(Path(path))
    q = config.get("quantization") or {}
    method = (config.get("quantization_config") or {}).get("quant_method")
    experts_only = not q and method in ("mxfp4", "mxfp8")
    if experts_only:
        q = {"group_size": 32, "bits": 4 if method == "mxfp4" else 8, "mode": method}
    if not q:
        return model  # no quantization config: the real checkpoint is float32 and so is this copy
    group_size, bits = q.get("group_size", 64), q.get("bits", 4)
    mode = q.get("mode", "affine")  # the loader forwards the checkpoint's global mode; so must the timing copy

    def predicate(p, module):
        if not hasattr(module, "to_quantized"):
            return False
        if experts_only:
            return isinstance(module, SwitchLinear)
        if p in q:
            entry = q[p]
            return dict(entry) if isinstance(entry, dict) else bool(entry)
        return module.weight.shape[-1] % group_size == 0

    nn.quantize(model, group_size=group_size, bits=bits, mode=mode, class_predicate=predicate)
    for _, module in model.named_modules():
        if "scales" in module:
            for name in ("weight", "scales", "biases"):
                if name in module:
                    module[name] = mx.zeros(module[name].shape, module[name].dtype)
            if getattr(module, "mode", "affine").startswith("mx"):
                module["scales"] = mx.full(module["scales"].shape, 127, mx.uint8)  # E8M0 1.0: a 0 byte is 2^-127, slow on CPU


def _time_layers(cfg_dir):
    """ms per layer measured in a child process (see _measured_split), from the config-only directory."""
    import subprocess
    import sys
    return subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; "
         "from omarchy_cluster.adapters import register_adapters; register_adapters(); "
         "from mlx_lm.utils import load_model; "
         "from omarchy_cluster.rank import _layer_ms, _quantize_random_like_checkpoint; "
         "model, _ = load_model(Path(sys.argv[1]), lazy=True, strict=False); "
         "_quantize_random_like_checkpoint(model, sys.argv[1]); "
         "print(_layer_ms(model))",
         cfg_dir], capture_output=True, text=True, check=True).stdout


def _choose(rows, info, group, now, ms):
    from . import planner
    split = planner.choose_split([r[0] for r in rows], [int(r[1]) for r in rows], info["layers"])
    print("rank %d measured %.2f ms/layer (fastest seen %.2f), cap %d layers; all ranks %s -> split %s"
          % (group.rank(), now, ms, int(rows[group.rank()][1]), rows, split), flush=True)
    if split is None:
        raise RuntimeError("ranks cannot hold %d layers: %s" % (info["layers"], rows))
    return split, [r[0] for r in rows]


TOP_P_CANDIDATES = 4096


def _sampler(sampling, share=None, follow=False, follow_sampler=None):
    """The token picker for stream_generate, or None for plain greedy decode.
    `sampling` is the gateway's {temperature, top_p, seed}; `share` is rank 0's
    all_gather of its pick in a split. Rank 0 alone samples, from one seeded key
    that advances once per token, so a seed fixes the text for a given split.
    A `follow` rank (every rank but 0 in a split) takes rank 0's token instead
    of sampling locally (via `follow_sampler` for eager transports or argmax of
    the one-hot head for lazy mlx-ring)."""
    import mlx.core as mx
    if follow:
        return follow_sampler
    if not sampling:
        if share is None:
            return None
        return lambda logprobs: share(mx.argmax(logprobs, axis=-1))
    seed = sampling.get("seed")
    key = [mx.random.key(seed if seed is not None else secrets.randbits(32))]
    temperature, top_p = sampling.get("temperature") or 1.0, sampling.get("top_p")
    nucleus = top_p is not None and top_p < 1

    def pick(logprobs):
        key[0], step = mx.random.split(key[0])
        scaled = logprobs * (1 / temperature)
        if nucleus:
            # top_p inside the TOP_P_CANDIDATES most likely tokens: a full-vocabulary sort, cumsum and scatter cost
            # 26 ms per token on the lab GPUs (issue 97). The nucleus of a real model is a handful of tokens; where
            # it would exceed the candidates the pick is made among the most likely TOP_P_CANDIDATES.
            n = scaled.shape[-1]
            idx = (mx.argpartition(-scaled, TOP_P_CANDIDATES, axis=-1)[..., :TOP_P_CANDIDATES]
                   if n > TOP_P_CANDIDATES else mx.broadcast_to(mx.arange(n), scaled.shape))
            cand = mx.take_along_axis(scaled, idx, axis=-1)
            order = mx.argsort(-cand, axis=-1)
            cand, idx = mx.take_along_axis(cand, order, axis=-1), mx.take_along_axis(idx, order, axis=-1)
            probs = mx.softmax(cand, axis=-1)
            cand = mx.where(mx.cumsum(probs, axis=-1) - probs < top_p, cand, -mx.inf)  # the token that crosses top_p stays
            y = mx.take_along_axis(idx, mx.argmax(cand + mx.random.gumbel(shape=cand.shape, key=step), axis=-1,
                                                  keepdims=True), axis=-1)[..., 0]
        else:
            # the Gumbel-max trick is what categorical does, without its 26 ms: same distribution, 0.5 ms
            y = mx.argmax(scaled + mx.random.gumbel(shape=scaled.shape, key=step), axis=-1)
        return share(y) if share else y
    return pick


# Capability negotiation rides BELOW the integer payload of the
# load-time all_sum both load paths already run: a capable, opted-in rank
# lifts its payload by _BCAST_FLAG so the capable count sits in bits
# 6..11 of (total - round(total)) * _CAP_SCALE. The total fraction stays
# < 0.5 for size <= 31, so an older peer still decodes the same
# int(round(total)) streamed-layer count it always did (its barrier value
# is unused anyway) - a mixed-version ring reads a low count and every
# new rank falls back, never a desync. Bits 0..5 carry the wire_bf16
# preference count; f32 keeps the field exact while streamed < ~4000.
_CAP_SCALE = 4096.0
_BCAST_FLAG = 64.0 / _CAP_SCALE   # count sits in bits 6..11 of frac*4096
_WIRE_BF16_FLAG = 1.0 / _CAP_SCALE  # count in bits 0..5


def _capability_lift(mx, group):
    """This rank's fractional payload lift for the load-time capability
    all_sum (see the flag comment above). On eager transports
    peer_bcast/wire_bf16 are already hello-negotiated; on the ring
    backend there is no handshake, so the local preferences are
    advertised and the sum counts peers. Past size 31 the lift is
    skipped: it would push the fraction to 0.5 and corrupt an old peer's
    streamed-layer count."""
    if group.size() > 31:
        return 0.0
    from . import roce_distributed
    bcast = getattr(group, "peer_bcast", None)
    if bcast is None:
        bcast = roce_distributed._tcp_bcast_default()
    wire16 = getattr(group, "wire_bf16", None)
    if wire16 is None:
        wire16 = roce_distributed._wire_bf16_default()
    return ((_BCAST_FLAG if bcast else 0.0)
            + (_WIRE_BF16_FLAG if wire16 else 0.0))


def _capable_counts(total):
    """(broadcast, wire_bf16) capable-rank counts from a capability
    all_sum's total (see the flag comment)."""
    frac = float(total) - round(float(total))
    q = int(round(frac * _CAP_SCALE))
    return q >> 6, q & 63


def _bcast_capability_barrier(mx, group):
    """Load-time all-rank barrier (the pre-existing all_sum(1.0)) whose
    payload doubles as broadcast negotiation (see the flag comment)."""
    size = group.size()
    total = mx.distributed.all_sum(mx.array(
        1.0 + _capability_lift(mx, group), mx.float32), stream=mx.cpu)
    mx.eval(total)
    n_bcast, n_wire16 = _capable_counts(float(total.item()))
    mx.distributed._omarchy_bcast = n_bcast == size
    mx.distributed._omarchy_wire_bf16 = n_wire16 == size


def _share_token(model, eager=False, rank=None, size=None, bcast=False):
    """Only rank 0 samples. It all_gathers its token and every other rank
    receives that exact token so backends never drift on argmax near-ties.

    For lazy ``mlx-ring`` (``eager=False``), follower ranks swap ``lm_head``
    for an ``all_gather`` one-hot projection (discarded prefill chunks never
    evaluate it). For eager transports (``eager=True``, e.g. RoCEv2/TCP),
    follower ranks run ``all_gather`` inside ``omarchy_follow_sampler`` so
    prefill chunks never trigger an unmatched collective and followers also
    skip the full-vocab projection (except when ``lm_head`` itself is
    tensor-sharded via ``sharding_group`` and runs ``gather_last_axis`` on
    every rank).

    With negotiated broadcast (``bcast``/``_omarchy_bcast``, any size >= 2)
    the token travels one-way instead: rank 0 sends to rank 1 and each
    follower recv_likes from the previous rank and relays onward - the
    followers' all_gather halves were zeros discarded by ``[:1]`` anyway."""
    import mlx.core as mx
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    if size is None:
        size = getattr(inner, "pipeline_size", 1)
    if rank is None:
        rank = getattr(inner, "pipeline_rank", 0)
    if size == 1:
        return
    tied = "lm_head" not in lm  # tied embeddings: logits come from embed_tokens.as_linear
    sharded_head = getattr(lm, "sharding_group", None) is not None
    gather = mx.distributed.all_gather  # bound now: _stream's timing must not force it during prefill
    # bcast param covers eager transports (peer_bcast hello flag); on the
    # lazy ring the load-time capability all_sum already published the
    # negotiated flag on mx.distributed._omarchy_bcast.
    bcast = (bool(bcast) or getattr(mx.distributed, "_omarchy_bcast", False)) and size >= 2
    if bcast:
        # Token broadcast is one-way (the followers' all_gather halves are
        # zeros discarded by [:1]/[0]): sends return once the payload is
        # handed to the wire, so the sender's next-step compute overlaps
        # the token's flight instead of waiting a full RTT inside the
        # sampler. On >2-rank rings followers relay it hop-to-hop.
        tok_send = mx.distributed.send
        tok_recv = mx.distributed.recv_like
    if rank == 0:
        if bcast:
            model.omarchy_share = lambda y: mx.depends(
                y, tok_send(y.reshape((1,)).astype(mx.int32), 1))
        elif eager or sharded_head:
            model.omarchy_share = lambda y: mx.depends(
                y, gather(y.reshape((1,)).astype(mx.float32)))
        else:
            model.omarchy_share = lambda y: mx.depends(y, gather(y.astype(mx.float32)))
        return
    model.omarchy_follow = True
    if eager or sharded_head:
        def dummy_head(h):
            # Tie dummy output to h so lazy GPU-stream all_sums in layers 0..N-1
            # still evaluate on follower ranks before token all_gather.
            return mx.depends(mx.zeros(h.shape[:-1] + (1,), mx.float32), h)

        if bcast:
            tok_tpl = mx.zeros((1,), mx.int32)  # hoisted: one alloc, not per token
            nxt = rank + 1

            def follow_sampler(logprobs):
                if logprobs is not None:
                    mx.eval(logprobs)
                tok = tok_recv(tok_tpl, rank - 1)
                if nxt < size:  # relay onward: 0 -> 1 -> ... -> size-1
                    tok = mx.depends(tok, tok_send(tok, nxt))
                return tok[:1].astype(mx.int32)
        else:
            def follow_sampler(logprobs):
                if logprobs is not None:
                    mx.eval(logprobs)
                return gather(mx.zeros((1,), mx.float32))[:1].astype(mx.int32)

        model.omarchy_follow_sampler = follow_sampler
        if not sharded_head:
            if tied:
                inner.embed_tokens.as_linear = dummy_head
            else:
                lm.lm_head = dummy_head
        return
    vocab = inner.embed_tokens.weight.shape[0] if tied else lm.lm_head.weight.shape[0]

    if bcast:
        tok_tpl = mx.zeros((1,), mx.int32)
        nxt = rank + 1

        def bcast_head(h):
            # depends: keep the recv after this rank's forward ops; relay
            # onward (0 -> 1 -> ... -> size-1) before the token is read.
            tok = mx.depends(tok_recv(tok_tpl, rank - 1), h)
            if nxt < size:
                tok = mx.depends(tok, tok_send(tok, nxt))
            hot = (mx.arange(vocab) == tok[0].astype(mx.int32)).astype(mx.float32)
            return mx.broadcast_to(hot, h.shape[:-1] + (vocab,))
        # _stream wraps this attr for per-step ring-op marks; lm_head/
        # as_linear was bound at load time, so the installed head must
        # call THROUGH the attr for the wrap to take effect.
        model._omarchy_bcast_head = bcast_head

        def head(h):
            return model._omarchy_bcast_head(h)
    else:
        def head(h):
            # depends: keep this collective after the forward's all_gather of h
            tok = gather(mx.depends(mx.zeros((1,), mx.float32), h))[0]
            hot = (mx.arange(vocab) == tok.astype(mx.int32)).astype(mx.float32)
            return mx.broadcast_to(hot, h.shape[:-1] + (vocab,))
    # _stream swaps this slot for a no-collective dummy while a draft model
    # runs: speculative_generate_step drives token delivery itself, so the
    # head's recv/gather has no partner on rank 0 and would hang the ring.
    model._omarchy_head_slot = (
        inner.embed_tokens, "as_linear") if tied else (lm, "lm_head")
    if tied:
        inner.embed_tokens.as_linear = head
    else:
        lm.lm_head = head


def _init_ring(mx, wait_s=1800, pause_s=2.0):
    """mx.distributed.init(ring), retried while the peer is not listening yet.
    Ranks take their GPU turns independently, so either can start first."""
    end = time.monotonic() + wait_s
    while True:
        try:
            return mx.distributed.init(backend="ring")
        except RuntimeError as exc:
            # any connect errno retries: refused (peer not listening yet) and
            # timeout (a wlan/Tailscale neighbour whose ARP or route wakes late)
            if "Couldn't connect" not in str(exc) or time.monotonic() >= end:
                raise
            time.sleep(pause_s)


def _init_group(mx, dist_cfg=None, world=2):
    """Initialize the distributed collective group.

    When ``dist_cfg`` requests ``transport`` in ``('auto', 'roce', 'tcp')``,
    bootstraps an eager group over ``RoceTensorChannel`` with automatic
    fallback to persistent ``TCP_NODELAY`` and installs it onto
    ``mx.distributed``: a 2-rank ``TensorDistributedGroup``, or for a
    larger pipeline a ``PipelineGroup`` whose hops negotiate one by one from
    the hostfile addresses (``dist_cfg["hosts"]``). Otherwise falls back to
    upstream ``mx.distributed`` ring init unchanged. Returns
    ``(group, cleanup_fn)``.
    """
    dev = (dist_cfg or {}).get("device") or os.environ.get("OMARCHY_MLX_DEVICE")
    if dev == "cpu":
        mx.set_default_device(mx.cpu)
    elif dev == "gpu":
        mx.set_default_device(mx.gpu)

    transport = (dist_cfg or {}).get("transport") or os.environ.get(
        "OMARCHY_RANK_TRANSPORT", "mlx-ring")
    if transport == "mlx-ring":
        return _init_ring(mx), lambda: None
    cfg = dist_cfg or {}
    hosts = cfg.get("hosts")
    if world != 2 and not hosts:
        if transport == "auto":
            return _init_ring(mx), lambda: None
        raise ValueError("transport=%s with world=%d needs the hostfile addresses"
                         % (transport, world))

    from .roce_distributed import (_split_addr, connect_distributed_group,
                                   connect_pipeline_group, install_mx_distributed)
    rank = int(cfg.get("rank", os.environ.get("MLX_RANK", 0)))
    parallel = _parallel_mode(cfg)
    common = {
        "transport": transport,
        "parallel": parallel,
        "max_bytes": int(cfg.get("max_bytes") or (16 << 20)),
        "path_mtu": int(cfg.get("path_mtu") or 1024),
        "gid_index": cfg.get("gid_index"),
        "local_ip": cfg.get("local_ip"),
    }
    if world == 2:
        # serve hands each rank the ring hostfile: rank 1 dials rank 0 there, not its own loopback
        addr0 = _split_addr(hosts[0]) if hosts else ("127.0.0.1", 19490)
        host = cfg.get("host") or os.environ.get("OMARCHY_DIST_HOST") or (
            "0.0.0.0" if rank == 0 else addr0[0])
        port = int(cfg.get("port") or os.environ.get("OMARCHY_DIST_PORT", addr0[1]))
        group = connect_distributed_group(rank=rank, host=host, port=port, **common)
    else:
        if parallel == "tensor":
            raise ValueError("transport=%s tensor parallel supports world=2, got %d"
                             % (transport, world))
        group = connect_pipeline_group(
            rank=rank, world=world, hosts=hosts,
            bind_host=cfg.get("host") or os.environ.get("OMARCHY_DIST_HOST") or "0.0.0.0",
            connect_wait_s=1800.0, **common)
    patch = install_mx_distributed(group, mx_mod=mx)

    def _cleanup():
        patch.restore()
        group.close()

    return group, _cleanup


def rank1_worker(model_ref, engine, counts=None, dist_cfg=None, world=2):
    """rank 1: poll rank0's engine for prompts and run the identical
    stream_generate so the distributed collectives stay in lockstep."""
    _configure_tp_gpu_env(dist_cfg)
    import mlx.core as mx

    parallel = _parallel_mode(dist_cfg)
    group, cleanup = _init_group(mx, dist_cfg, world=world)
    try:
        print("rank 1 ring: rank=%d size=%d device=%s transport=%s hops=%s parallel=%s native=%s"
              % (group.rank(), group.size(), mx.default_device(),
                 getattr(group, "transport_name", "mlx-ring"),
                 getattr(group, "hop_transports", None), parallel,
                 getattr(group, "native_backend", None)), flush=True)
        if parallel == "tensor":
            model, tokenizer = _tensor_parallel_load(model_ref, group)
            print("rank %d tensor_parallel_load done: %s (%d layers sharded across %d ranks), active %.3f GB, peak %.3f GB" % (
                group.rank(), model_ref, len(model.layers), group.size(),
                mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9), flush=True)
        else:
            model, tokenizer, _, _ = _sharded_load(model_ref, group, counts)
            print("rank %d sharded_load done: %s layers %d-%d, active %.3f GB, peak %.3f GB" % (
                group.rank(), model_ref, model.model.start_idx, model.model.end_idx - 1,
                mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9), flush=True)
        print("rank 1 polling %s/prompt/wait" % engine, flush=True)
        last_id = None
        while True:
            try:
                job = _poll_job(engine, last_id)
            except Exception as e:  # noqa: BLE001 - keep polling through errors
                print("rank 1 poll error: %s" % e, flush=True)
                time.sleep(2)
                continue
            if job is None:
                continue
            last_id = job["id"]
            print("rank 1 job %s: %d prompt tokens" % (last_id, len(job["prompt"])), flush=True)
            _apply_live_env()
            if job.get("score"):
                _score_forward(model, job["prompt"], False)
                print("rank 1 completed score job %s" % last_id, flush=True)
                continue
            marks = [] if job.get("timing") else None
            io_before = _expert_totals(model) if marks is not None else None
            parts = [r.text for r in _stream(
                model, tokenizer, job["prompt"], job["max_tokens"], marks,
                num_draft_tokens=job.get("num_draft_tokens"))]
            print("rank 1 completed job %s: text_sha256 %s" % (
                last_id, hashlib.sha256("".join(parts).encode()).hexdigest()), flush=True)
            if marks is not None:
                print("rank 1 job %s step_ms %s expert_read %s" % (
                    last_id, json.dumps(_step_ms(marks)), json.dumps(_expert_io(model, io_before))), flush=True)
    finally:
        cleanup()


_RING_OPS = ("recv_like", "send", "all_gather")


def _stream(model, tokenizer, prompt, max_tokens, marks=None, every=1, on_sample=None, sampling=None, num_draft_tokens=None):
    """mlx-lm stream_generate. Given a `marks` list, the ring ops of every
    `every`-th decode forward are evaluated on entry and exit and timestamped,
    so that step splits into own compute vs ring wait (the forced evals
    serialise it). `on_sample` gets each sampled forward's marks. Prefill
    forwards are never forced: a chunked prefill leaves its all_gather
    unevaluated on every rank, so forcing it on one rank alone (rank 0's
    watch) runs a collective the other ranks never join and the ring hangs.
    Every recv_like result is evaluated on the host, sampled or not: a GPU
    queue that waits on the network trips the Metal command-buffer timeout or
    the Vulkan timeline watchdog when the peer is slow (a long prefill). The
    recv is point-to-point and needed by this rank's forward anyway, so this
    only moves the wait from the GPU to the host."""
    import mlx.core as mx
    from mlx_lm import stream_generate
    from . import prefill_schedule, wire
    chunk = prefill_schedule.prefill_chunk()  # opt-in, read on every rank; before any ring op is wrapped, so a bad value leaks nothing
    timed_steps = marks is not None  # without marks, only the recv_like host eval below runs
    if marks is None:
        marks = []
    dist = mx.distributed
    dtype = wire.wire_dtype()  # one codec, negotiated by --rank-env on every rank
    saved = {name: getattr(dist, name) for name in _RING_OPS}
    state = {"n": 0, "first": len(marks), "tokens": 0,
             "sampler_marks": False, "last_sampled": False}

    def timed(name, op):
        def call(x, *a, **k):
            sampled = (timed_steps and state["tokens"] > 0
                       and not state.get("no_step_boundary")
                       and state["n"] % every == 0)
            state["last_sampled"] = sampled
            if not sampled:
                y = op(x, *a, **k)
                if name == "recv_like":
                    mx.eval(y)
            else:
                mx.eval(x)
                marks.append((name + "<", time.perf_counter()))
                y = op(x, *a, **k)
                mx.eval(y)
                marks.append((name + ">", time.perf_counter()))
            if name == "all_gather" and not state["sampler_marks"]:
                # all_gather is the last ring op of a pipeline forward -
                # but only while no sampler marks steps (the negotiated
                # broadcast path, below, ends steps on send/recv_like).
                if sampled and on_sample:
                    on_sample(marks[state["first"]:])
                state["n"] += 1
                state["first"] = len(marks)
            return y
        return call

    for name, op in saved.items():
        setattr(dist, name, timed(name, wire.wrap(name, op, dtype, mx)))

    # With negotiated broadcast the decode token travels send->recv, not
    # all_gather, so the per-step boundary lives in the samplers: each
    # call bumps the step counter and hands a sampled step's ring-op marks
    # to on_sample. Followers on the lazy path and the upstream MTP step
    # never call these attrs, so their all_gather counting above stands.
    # The wrap must precede _sampler(...) binding the attrs into kw below;
    # without a marks list nothing reads the counters, so the attrs are
    # left untouched (the MTP tests assert sampler identity).
    saved_samplers = []  # (key, fn) pairs; keys may hold unhashable nn.Modules
    if timed_steps:
        for attr in ("omarchy_share", "omarchy_follow_sampler",
                     "_omarchy_bcast_head"):
            fn = getattr(model, attr, None)
            if fn is None:
                continue
            saved_samplers.append((attr, fn))

            def step_marked(fn):
                def call(*a, **k):
                    y = fn(*a, **k)
                    state["sampler_marks"] = True
                    if state["last_sampled"] and on_sample:
                        on_sample(marks[state["first"]:])
                    state["n"] += 1
                    state["first"] = len(marks)
                    return y
                return call
            setattr(model, attr, step_marked(fn))

    draft_model, nd = _resolve_mtp_draft(model, num_draft_tokens)
    spec_step = None
    if draft_model is not None:
        inner = getattr(model, "model", model)
        prank = getattr(inner, "pipeline_rank", 0)
        # In pipeline-parallel MTP, speculative_generate_step broadcasts both
        # draft_tokens and verified tokens from rank 0; rank 0 samples locally
        # and follower ranks skip sampling altogether. On the lazy ring a
        # follower's lm_head runs a token recv/gather per forward, which has
        # no rank-0 partner once the share sampler is gone: hold a dummy head
        # for the job instead (same contract eager followers already get).
        head_slot = getattr(model, "_omarchy_head_slot", None)
        if head_slot is not None and prank != 0:
            obj, attr = head_slot
            saved_samplers.append(((obj, attr), getattr(obj, attr)))

            def mtp_head(h):
                return mx.depends(mx.zeros(h.shape[:-1] + (1,), mx.float32), h)
            setattr(obj, attr, mtp_head)
        # No per-forward ring-op boundary exists under MTP (K tokens per
        # step, token ops driven by the spec step, not the sampler): leave
        # step counting to on_sample's caller rather than force-eval every
        # op of every forward.
        state["no_step_boundary"] = True
        # When the draft shim supplies a ring-aware speculative step, it takes
        # over the lockstep loop: every rank runs it, rank 0 samples and
        # broadcasts the accept count + emitted tokens per verify and
        # followers replay them (stock speculative_generate_step has no
        # distributed plumbing of its own).
        if getattr(inner, "pipeline_size", 1) > 1:
            spec_step = getattr(draft_model, "pipeline_spec_step", None)
        sampler = (_sampler(sampling, share=None, follow=False)
                   if prank == 0 else None)
        kw = {"max_tokens": max_tokens, "sampler": sampler,
              "draft_model": draft_model, "num_draft_tokens": nd}
    else:
        kw = {"max_tokens": max_tokens,
              "sampler": _sampler(sampling, getattr(model, "omarchy_share", None),
                                  getattr(model, "omarchy_follow", False),
                                  getattr(model, "omarchy_follow_sampler", None))}
    if chunk:
        kw["prefill_step_size"] = chunk  # one chunk size on every rank: each forward is one collective set
    spec_orig = None
    if spec_step is not None:
        import mlx_lm.generate as _mgen
        spec_orig = _mgen.speculative_generate_step
        _mgen.speculative_generate_step = spec_step
    marks.append(("start", time.perf_counter()))
    state["first"] = len(marks)
    try:
        with _deep_tree_frames():
            for r in stream_generate(model, tokenizer, prompt, **kw):
                marks.append(("token", time.perf_counter()))
                state["tokens"] += 1
                yield r
    finally:
        if spec_step is not None:
            _mgen.speculative_generate_step = spec_orig
        for attr, fn in saved_samplers:
            if isinstance(attr, tuple):
                obj, name = attr
                setattr(obj, name, fn)
            else:
                setattr(model, attr, fn)
        for name, op in saved.items():
            setattr(dist, name, op)


def _expert_totals(model):
    """(seconds waited, experts read, bytes read) of this rank's streamed experts so far; None when nothing streams."""
    from . import experts
    lm = getattr(model, "language_model", model)
    caches = experts.expert_caches(getattr(getattr(lm, "model", lm), "layers", None) or [])
    return experts.read_totals(caches) if caches else None


def _expert_io(model, before):
    """This rank's streamed-expert reads since `before` (an _expert_totals snapshot): experts read, megabytes, and wall
    ms the forward waited on them, which splits a stage's time into expert I/O and the rest."""
    now = _expert_totals(model)
    if now is None or before is None:
        return None
    return {"reads": now[1] - before[1], "mb": round((now[2] - before[2]) / 1e6, 1),
            "wait_ms": round(1000 * (now[0] - before[0]), 1)}


def _step_ms(marks):
    """Mean ms per interval between consecutive ring marks after the first
    token (decode steps), keyed "a>b"; "token" is the mean inter-token gap
    and "prefill" the start -> first token wall."""
    tokens = [t for name, t in marks if name == "token"]
    if not tokens:
        return {}
    first = [name for name, _ in marks].index("token")
    ring = [(name, t) for name, t in marks[first:] if name != "token"]
    sums, counts = {}, {}
    for (a, ta), (b, tb) in zip(ring, ring[1:]):
        key = a + b
        sums[key] = sums.get(key, 0.0) + tb - ta
        counts[key] = counts.get(key, 0) + 1
    out = {key: round(1000 * sums[key] / counts[key], 2) for key in sums}
    out["prefill"] = round(1000 * (tokens[0] - marks[0][1]), 2)
    if len(tokens) > 1:
        out["token"] = round(1000 * (tokens[-1] - tokens[0]) / (len(tokens) - 1), 2)
    return out


class _Watch:
    """Trips once when `n` consecutive samples exceed `factor` x the reference
    (the lower of `expected`, from calibration or None, and the fastest sample
    seen so far) and the reference by at least `floor_ms`: a sub-ms recv wait
    tripling is noise, not contention (two-rank loopback: 0.07 -> 0.33 ms)."""

    def __init__(self, expected=None, factor=3.0, n=4, floor_ms=5.0):
        self.ref, self.factor, self.n, self.floor_ms, self.run = expected, factor, n, floor_ms, 0

    def add(self, ms):
        slow = self.ref is not None and ms > self.factor * self.ref and ms - self.ref >= self.floor_ms
        self.ref = ms if self.ref is None else min(self.ref, ms)
        self.run = self.run + 1 if slow else 0
        return self.run == self.n


class Engine:
    """rank 0: run mlx-lm stream_generate per request on one worker thread."""

    def __init__(self, model_ref, world, counts=None, dist_cfg=None):
        self.model_ref = model_ref
        self.counts = counts
        self.world = world
        self.dist_cfg = dist_cfg
        self._group = None
        self._dist_cleanup = lambda: None
        self.ready = threading.Event()
        self.tok = None
        self.model = None
        self._sliced = None
        self._continuous = None
        self._prefill_env = None
        self._tokenize_lock = threading.Lock()
        self._jobs = queue.SimpleQueue()  # one worker owns all model work
        self._id = 0
        self._pending = None  # {"id", "prompt" token ids, "max_tokens", "timing"} for rank1
        self._published = self._fetched = None  # perf_counter of publish / rank1's first fetch
        self._cond = threading.Condition()  # guards _pending/_published/_fetched; wakes rank1's long-poll
        self._error = None
        # contention watch: rank 0's own compute and its wait on ranks 1.. per sampled step
        self._watch = {}
        self._status = {"split": None, "layer_ms": None, "every": self.WATCH_EVERY,
                        "parts": {}, "events": [], "running": 0,
                        "transport": "local" if world == 1 else "mlx-ring",
                        "parallel": "local" if world == 1 else _parallel_mode(dist_cfg),
                        "model": self.model_ref}  # what a request's "model" must match (issue 71)
        self._status_lock = threading.Lock()
        threading.Thread(target=self._boot, daemon=True).start()

    WATCH_EVERY = 8  # sample one decode step in 8 (forced evals on rank 0 only)

    def _boot(self):
        try:
            from .continuous_batch import ContinuousBatch, config as batch_config
            from .micro_prefill import SlicedPrefill, config as prefill_config

            layers, clone = prefill_config()
            batch = batch_config()
            if layers is not None and self.world != 1:
                raise ValueError("layer-sliced prefill is single-rank only")
            if batch is not None and (self.world != 1 or layers is not None):
                raise ValueError("continuous batching requires one rank and no layer-sliced prefill")
            _configure_tp_gpu_env(self.dist_cfg)
            import mlx.core as mx
            # world 1: plain full-model load. mlx ring cannot self-connect and
            # sharded_load insists on a group; a replica needs neither. Lazy, so a
            # MoE this node cannot hold streams its routed experts as a split rank does.
            # self.model is set last: wait_ready reads a None model as a failed boot.
            if self.world == 1:
                dev = (self.dist_cfg or {}).get("device") or os.environ.get("OMARCHY_MLX_DEVICE")
                if dev == "cpu":
                    mx.set_default_device(mx.cpu)
                elif dev == "gpu":
                    mx.set_default_device(mx.gpu)
                from mlx_lm.utils import load
                from .adapters import register_adapters
                register_adapters()
                model, tok = load(self.model_ref, lazy=True)
                inner = getattr(model, "model", None)
                if isinstance(getattr(inner, "pipeline_rank", None), int) and any(
                        hasattr(getattr(layer, "mlp", None), "switch_mlp") for layer in model.layers):
                    model.omarchy_streamed_layers = int(_stream_short_layers(inner, self.model_ref))
                mx.eval(model.parameters())
                if layers is not None:
                    self._sliced = SlicedPrefill.load(model, layers, clone)
                    self._status.update(prefill_layers=layers, prefill_clone=clone)
                if batch is not None:
                    self._continuous = ContinuousBatch.load(model, tok, *batch)
                    self._status.update(continuous_slots=batch[0], itl_target_ms=batch[1] * 1000)
                self.model, self.tok = model, tok
                print("rank 0 replica load done: %s" % self.model_ref, flush=True)
            else:
                parallel = _parallel_mode(self.dist_cfg)
                group, cleanup = _init_group(mx, self.dist_cfg, world=self.world)
                self._group = group
                self._dist_cleanup = cleanup
                if group.size() != self.world:
                    raise RuntimeError("ring size %d != %d" % (group.size(), self.world))
                tr_name = getattr(group, "transport_name", "mlx-ring")
                nb_name = getattr(group, "native_backend", None)
                with self._status_lock:
                    self._status["transport"] = tr_name
                    self._status["parallel"] = parallel
                    self._status["native_backend"] = nb_name
                    self._status["hop_transports"] = getattr(group, "hop_transports", None)
                print("rank 0 ring: rank=%d size=%d device=%s transport=%s hops=%s parallel=%s native=%s"
                      % (group.rank(), group.size(), mx.default_device(),
                         tr_name, getattr(group, "hop_transports", None),
                         parallel, nb_name), flush=True)
                if parallel == "tensor":
                    self.model, self.tok = _tensor_parallel_load(self.model_ref, group)
                    print("rank 0 tensor_parallel_load done: %s (%d layers sharded across %d ranks), active %.3f GB, peak %.3f GB" % (
                        self.model_ref, len(self.model.layers), group.size(),
                        mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9),
                        flush=True)
                else:
                    self.model, self.tok, split, layer_ms = _sharded_load(self.model_ref, group, self.counts)
                    print("rank 0 sharded_load done: %s layers %d-%d, active %.3f GB, peak %.3f GB" % (
                        self.model_ref, self.model.model.start_idx, self.model.model.end_idx - 1,
                        mx.get_active_memory() / 1e9, mx.get_peak_memory() / 1e9),
                        flush=True)
                    self._start_watch(split, layer_ms)
        except Exception as e:  # noqa: BLE001 - surfaced via wait_ready
            try:
                self._dist_cleanup()
            except Exception:  # noqa: BLE001
                pass
            # str(e) alone loses the failing file/frame (e.g. MLX's bare
            # '[read] Unable to read from file.'); keep the whole traceback.
            self._error = "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc())
            self.ready.set()
            return
        self.ready.set()
        self._serve_jobs()

    def _serve_jobs(self):
        """One model worker. Only opted-in, prepared local jobs can interleave."""
        from .micro_prefill import fast_join, serve_pair

        deferred = None  # do not put a non-joining head back behind later arrivals
        while True:  # existing blocking server loop; no polling
            item = deferred if deferred is not None else self._jobs.get()
            deferred = None
            messages, max_tokens, timing, sampling, result, stream = item[:6]
            num_draft_tokens = item[6] if len(item) > 6 else None
            with self._status_lock:
                self._status["running"] = 1
            try:
                env = _apply_live_env()
                if self._sliced is not None and env != self._prefill_env:
                    self._sliced.checkpoint = None
                    self._prefill_env = env
                continuous = getattr(self, "_continuous", None)
                if (continuous is not None or self._sliced is not None) and self._can_schedule_local(item):
                    def take_local(batch_mode=continuous is not None, snapshot=env):
                        nonlocal deferred
                        if deferred is not None:
                            return None
                        try:
                            deferred = self._jobs.get_nowait()
                        except queue.Empty:
                            return None
                        # A live-env change waits for all active caches to drain.
                        if batch_mode and _read_live_env() != snapshot:
                            return None
                        try:
                            eligible = (self._can_schedule_local(deferred)
                                        and (batch_mode or fast_join(len(deferred[7]))))
                        except Exception:  # noqa: BLE001 - report on this job's own turn
                            eligible = False
                        if not eligible:
                            return None
                        candidate, deferred = deferred, None
                        return candidate

                    if continuous is not None:
                        continuous.serve(item, take_local, _sampler)
                    else:
                        def take_join():
                            candidate = take_local()
                            return self._sliced_job(candidate) if candidate is not None else None

                        serve_pair(self._sliced_job(item), take_join)
                    continue
                if isinstance(messages, dict) and "score" in messages:
                    res = self._score(messages["score"])
                else:
                    # on_text positionally: older _generate fakes take *args only
                    on_text = (lambda text: result.put({"chunk": text})) if stream else None
                    kw = {}
                    if num_draft_tokens is not None:
                        kw["num_draft_tokens"] = num_draft_tokens
                    if len(item) > 7:
                        kw["prompt_tokens"] = item[7]
                    res = self._generate(messages, max_tokens, timing, sampling, on_text, **kw)
            except Exception as e:  # noqa: BLE001
                res = {"error": "%s: %s" % (type(e).__name__, e)}
            finally:
                with self._status_lock:
                    self._status["running"] = 0
            result.put(res)

    def _can_schedule_local(self, item):
        return (len(item) > 7 and bool(item[7]) and item[1] > 0 and not item[2]
                and _resolve_mtp_draft(self.model, item[6])[0] is None)

    def _sliced_job(self, item):
        _, max_tokens, _, sampling, result, stream, _, prompt = item
        on_text = (lambda text: result.put({"chunk": text})) if stream else None
        try:
            res = yield from self._sliced.generate(prompt, max_tokens, self.tok, _sampler(sampling), on_text)
            res.update(text_sha256=hashlib.sha256(res["text"].encode()).hexdigest(),
                       transport="local", parallel="local")
        except Exception as e:  # noqa: BLE001
            res = {"error": "%s: %s" % (type(e).__name__, e)}
        result.put(res)

    def _score(self, tokens):
        """Teacher-forced scoring: publish the token ids to the other ranks, run the same single forward, return the NLL list."""
        with self._cond:
            self._id += 1
            self._pending = {"id": self._id, "prompt": tokens, "max_tokens": 0, "timing": False, "score": True}
            self._published, self._fetched = time.perf_counter(), None
            self._cond.notify_all()
        t0 = time.perf_counter()
        nll = _score_forward(self.model, tokens, True)
        forward_ms = 1000 * (time.perf_counter() - t0)
        assert nll is not None
        return {"tokens": len(tokens), "scored": len(nll), "mean_nll": sum(nll) / len(nll),
                "nll_sha256": hashlib.sha256(struct.pack("<%df" % len(nll), *nll)).hexdigest(),
                "forward_ms": round(forward_ms, 1), "env": dict(_live_applied), "nll": nll}

    def wait_ready(self):
        """Block until boot ends. No timeout: a rank can sit in its node's
        --gpu-turn queue far past 15 min (an earlier 900 s boot limit killed
        rank 0 while rank 1 then lost the ring); the launcher's wait budget or
        `omarchy-cluster stop` bounds the wait."""
        self.ready.wait()
        if self.model is None:
            raise RuntimeError("engine boot failed: %s" % self._error)

    def _prompt_tokens(self, messages):
        if isinstance(messages, str):
            return self.tok.encode(messages, add_special_tokens=False)
        from .adapters import chat_template_kwargs
        return self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                            **chat_template_kwargs(self.model))

    def _generate(self, messages, max_tokens=64, timing=False, sampling=None, on_text=None,
                  num_draft_tokens=None, prompt_tokens=None):
        """Run one completion. With on_text, each token's text is reported as it decodes
        (the streaming path); the returned dict is unchanged either way."""
        prompt = self._prompt_tokens(messages) if prompt_tokens is None else prompt_tokens
        marks = [] if timing or self._watch else None
        comm_before = (self._group.stats.snapshot()
                       if getattr(self._group, "stats", None) is not None else None)
        _, resolved_nd = _resolve_mtp_draft(self.model, num_draft_tokens)
        with self._cond:
            self._id += 1
            self._pending = {"id": self._id, "prompt": prompt,
                             "max_tokens": max_tokens, "timing": timing,
                             "num_draft_tokens": resolved_nd}
            self._published, self._fetched = time.perf_counter(), None
            self._cond.notify_all()
        response = None
        io_before = _expert_totals(self.model) if timing else None
        parts = []
        draft_accepted = 0
        for response in _stream(self.model, self.tok, prompt, max_tokens, marks,
                                every=1 if timing else self.WATCH_EVERY,
                                on_sample=self._sample if self._watch else None, sampling=sampling,
                                num_draft_tokens=resolved_nd):
            parts.append(response.text)
            if getattr(response, "from_draft", False):
                draft_accepted += 1
            if on_text is not None and response.text:
                on_text(response.text)
        wall_ms = 1000 * (time.perf_counter() - self._published)
        prefill_ms = 1000 * response.prompt_tokens / response.prompt_tps
        text = "".join(parts)
        res = {"text": text,
               "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
               "prompt_tokens": response.prompt_tokens,
               "completion_tokens": response.generation_tokens,
               # mlx-lm names it on the last response; without it the gateway would call a cut-off reply finished
               "finish_reason": (getattr(response, "finish_reason", None)
                                 or ("length" if response.generation_tokens >= max_tokens else "stop")),
               "prefill_ms": round(prefill_ms, 1),
               "decode_ms": round(wall_ms - prefill_ms, 1),
               "tokps": round(response.generation_tps, 2),
               "peak_memory_gb": round(response.peak_memory, 2),
               "transport": getattr(self._group, "transport_name",
                                    "local" if self.world == 1 else "mlx-ring"),
               "parallel": self._status.get("parallel",
                                            "local" if self.world == 1 else "pipeline")}
        if resolved_nd > 0:
            res["num_draft_tokens"] = resolved_nd
            res["draft_accepted"] = draft_accepted
            res["draft_token_fraction"] = round(
                draft_accepted / max(response.generation_tokens, 1), 4)
        if comm_before is not None:
            res["comm"] = self._group.stats.delta(comm_before)
        if self._fetched is not None:
            res["poll_ms"] = round(1000 * (self._fetched - self._published), 1)
        if timing:
            res["step_ms"] = _step_ms(marks)
            res["expert_read"] = _expert_io(self.model, io_before)
        if self._watch:
            with self._status_lock:
                res["watch"] = json.loads(json.dumps(self._status["parts"]))
        return res

    def _start_watch(self, split, layer_ms):
        """Expected ms per step part from calibration. With --split there is
        none; rank 0 then uses its node's fastest-seen ms/layer (layer-ms.json)
        so a serve that starts during contention still flags it, and ranks
        1.. fall back to the fastest step seen."""
        import sys
        own = up = None
        if layer_ms:
            own = split[0] * layer_ms[0]
            up = sum(c * m for c, m in zip(split[1:], layer_ms[1:]))
        else:
            # the same 'cfg ...' key _measured_split writes: config-only timing, the only calibration there is
            best = _fastest_layer_ms("cfg %s %s" % (sys.executable, self.model_ref), 0.0)
            own = split[0] * best if best > 0 else None
        self._watch = {"rank0": _Watch(own), "rank1+": _Watch(up)}
        with self._status_lock:
            self._status.update(split=split, layer_ms=layer_ms)

    def _sample(self, forward_marks):
        """One sampled forward on rank 0: recv wait = ranks 1.. computing,
        recv exit -> all_gather entry = rank 0's own layers."""
        t = dict(forward_marks)
        # Step boundary = the forward's last ring op: all_gather normally,
        # send once broadcast is negotiated (token + boundary h go one-way).
        bound = t.get("all_gather<", t.get("send<"))
        if not {"recv_like<", "recv_like>"} <= t.keys() or bound is None:
            return
        parts = {"rank1+": 1000 * (t["recv_like>"] - t["recv_like<"]),
                 "rank0": 1000 * (bound - t["recv_like>"])}
        for name, ms in parts.items():
            w = self._watch[name]
            tripped = w.add(ms)
            with self._status_lock:
                self._status["parts"][name] = {"last_ms": round(ms, 2), "ref_ms": round(w.ref, 2),
                                               "ratio": round(ms / w.ref, 2), "slow_run": w.run,
                                               "contended": w.run >= w.n}
                if tripped:
                    event = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "part": name,
                             "ms": round(ms, 2), "ref_ms": round(w.ref, 2), "ratio": round(ms / w.ref, 2)}
                    self._status["events"] = (self._status["events"] + [event])[-20:]
            if tripped:
                print("rank 0 contention: %s %.1f ms/step, %.1fx its reference %.1f ms for %d sampled steps"
                      % (name, ms, ms / w.ref, w.ref, w.n), flush=True)

    def status(self):
        with self._status_lock:
            return json.loads(json.dumps(self._status))

    def generate(self, messages, max_tokens=64, timing=False, sampling=None, stream=False, num_draft_tokens=None):
        self.wait_ready()
        result = queue.SimpleQueue()
        item = (messages, max_tokens, timing, sampling, result, stream, num_draft_tokens)
        if self._sliced is not None or getattr(self, "_continuous", None) is not None:
            # Never tokenize a queued, possibly very long request on the model
            # worker while another slot is waiting for its next decode turn.
            try:
                with self._tokenize_lock:
                    item += (list(self._prompt_tokens(messages)),)
            except Exception as e:  # noqa: BLE001
                res = {"error": "%s: %s" % (type(e).__name__, e)}
                return iter((res,)) if stream else res
        self._jobs.put(item)
        if not stream:
            return result.get()

        def events():
            """Chunk dicts then the final dict; the final carries no 'chunk' key."""
            while True:
                item = result.get()
                yield item
                if "chunk" not in item:
                    return
        return events()

    def score(self, tokens):
        self.wait_ready()
        result = queue.SimpleQueue()
        self._jobs.put(({"score": tokens}, 0, False, None, result, False))
        return result.get()

    POLL_WAIT_S = 30.0

    def pending_prompt(self, after):
        """Block until a job other than `after` is published (or POLL_WAIT_S)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._pending and self._pending["id"] != after,
                                       self.POLL_WAIT_S):
                return {"id": after if after is not None else 0}
            if self._fetched is None:
                self._fetched = time.perf_counter()
            return self._pending


class EngineHandler(BaseHTTPRequestHandler):
    engine = None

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
            return self._json(200, {"ok": True})
        if self.path == "/status":
            return self._json(200, self.engine.status())
        if self.path.startswith("/prompt/wait"):
            after = None
            if "after=" in self.path:
                try:
                    after = int(self.path.split("after=")[1].split("&")[0])
                except ValueError:
                    return self._json(400, {"error": "after must be an integer"})
            return self._json(200, self.engine.pending_prompt(after))
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/generate", "/score"):
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= 32 * 1024 * 1024:
                raise ValueError("request body length must be between 0 and 33554432 bytes")
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        messages = req.get("messages") or [{"role": "user",
                                            "content": req.get("prompt", "")}]
        if req.get("raw") and isinstance(req.get("prompt"), str):
            messages = req["prompt"]
        if self.path == "/score":
            tokens = req.get("tokens")
            self.engine.wait_ready()
            if tokens is None:
                tokens = self.engine.tok.encode(req.get("text", ""), add_special_tokens=False)
            try:
                if req.get("limit"):
                    lim = int(req["limit"])
                    if lim < 1:
                        raise ValueError("limit must be a positive integer")
                    tokens = tokens[:lim]
                n_tokens = len(tokens)
            except (TypeError, ValueError, OverflowError) as e:
                # a JSON `Infinity`/`1e999` limit overflows int() itself (w71)
                return self._json(400, {"error": "bad /score request: %s" % e})
            if not isinstance(tokens, list) or n_tokens < 2:
                return self._json(400, {"error": "need at least 2 tokens"})
            vocab = self.engine.model.args.vocab_size
            if not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < vocab for t in tokens):
                return self._json(400, {"error": "token ids must be integers in [0, %d)" % vocab})
            return self._json(200, self.engine.score(tokens))
        sampling = req.get("sampling") or None
        if req.get("greedy") is False and "temperature" not in (sampling or {}):  # temperature left to the model
            from .adapters import default_sampling
            self.engine.wait_ready()
            card = default_sampling(self.engine.model)
            sampling = {**card, **(sampling or {})} if card else None
        try:
            max_tokens = int(req.get("max_tokens", 64))
            if max_tokens < 1:
                # the engines read <=0 as no limit: one request would hold the rank
                raise ValueError("max_tokens must be at least 1")
            gen_kw = {}
            if "num_draft_tokens" in req and req["num_draft_tokens"] is not None:
                gen_kw["num_draft_tokens"] = int(req["num_draft_tokens"])
        except (TypeError, ValueError, OverflowError) as e:
            # a JSON `Infinity`/`1e999` overflows int() itself (w71)
            return self._json(400, {"error": "bad /generate request: %s" % e})
        if req.get("stream"):
            # SSE: chunk events then the final event (issue 95). The client keeps reading
            # until the socket closes; each write flushes so tokens arrive as they decode.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            gen = self.engine.generate(messages, max_tokens=max_tokens,
                                       timing=bool(req.get("timing")), sampling=sampling,
                                       stream=True, **gen_kw)
            for item in gen:
                self.wfile.write(("data: %s\n\n" % json.dumps(item)).encode())
                self.wfile.flush()
            return
        res = self.engine.generate(messages, max_tokens=max_tokens,
                                   timing=bool(req.get("timing")), sampling=sampling, **gen_kw)
        return self._json(200, res)


def serve_engine(model_ref, world, port, counts=None, dist_cfg=None):
    engine = Engine(model_ref, world, counts, dist_cfg=dist_cfg)
    engine.wait_ready()
    EngineHandler.engine = engine
    srv = ThreadingHTTPServer(("0.0.0.0", port), EngineHandler)
    srv.daemon_threads = True
    print("rank 0 engine on :%d world %d (mlx-lm %s path, transport=%s)"
          % (port, world, engine.status().get("parallel"),
             engine.status().get("transport")),
          flush=True)
    try:
        srv.serve_forever()
    finally:
        engine._dist_cleanup()


def _raise_nofile(target=8192):
    """Raise the soft descriptor limit toward `target` - never past the hard
    limit and never below the current soft one. macOS's default ulimit -n is
    256, which EMFILEs once shard files, expert-stream handles and ring
    sockets are open together ('[read] Unable to read from file.')."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        # RLIM_INFINITY is -1 on some platforms/stubs: it means uncapped,
        # not "hard limit -1" (min(target, -1) would silently never raise).
        want = target if hard < 0 else min(target, hard)
        if soft < 0:
            return want  # soft already unlimited
        if want > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        return want
    except (ImportError, OSError, ValueError):
        return None


@contextlib.contextmanager
def _deep_tree_frames(target=8000):
    """Raise the recursion limit for a block that walks a large weight tree
    (model instantiation, mlx-lm wired_limit at generate dispatch: tonight's
    Studio rank2 died in wired_limit's tree_reduce - ~660 tree_reduce frames
    plus caller and mlx_lm frames pushed past python's default 1000, giving
    1974 lines in rank2.log) and restore it after. Scoped so worker threads
    never run long-lived with a raised limit."""
    old = sys.getrecursionlimit()
    if old < target:
        sys.setrecursionlimit(target)
    try:
        yield
    finally:
        sys.setrecursionlimit(old)


def main(argv=None):
    _raise_nofile()
    ap = argparse.ArgumentParser(prog="omarchy-cluster rank")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default=None,
                    help="per-rank layer counts in rank order, e.g. 24,3 (rank 0 runs "
                         "the last layers); empty = measure ms/layer on every rank and "
                         "choose (planner.choose_split)")
    ap.add_argument("--hostfile", default=os.environ.get("MLX_HOSTFILE"))
    ap.add_argument("--rank", type=int, default=int(os.environ.get("MLX_RANK", -1)))
    ap.add_argument("--engine-port", type=int, default=8031)
    ap.add_argument("--engine", default=None,
                    help="rank 1 only: rank 0 engine base URL")
    ap.add_argument("--transport", choices=("mlx-ring", "auto", "roce", "tcp"),
                    default=os.environ.get("OMARCHY_RANK_TRANSPORT", "mlx-ring"),
                    help="distributed collective transport: auto tries 100GbE RoCEv2 "
                         "with clean fallback to TCP; roce/tcp force one; mlx-ring uses "
                         "upstream mx.distributed ring")
    ap.add_argument("--dist-host", default=os.environ.get("OMARCHY_DIST_HOST"),
                    help="rank 0 bind / rank 1 connect host for RoCE/TCP bootstrap")
    ap.add_argument("--dist-port", type=int,
                    default=int(os.environ.get("OMARCHY_DIST_PORT", "19490")))
    ap.add_argument("--roce-local-ip", default=os.environ.get("OMARCHY_ROCE_LOCAL_IP"))
    ap.add_argument("--roce-gid-index", type=int, default=None)
    ap.add_argument("--roce-mtu", type=int, default=int(os.environ.get("OMARCHY_ROCE_MTU", "1024")),
                    help="path MTU to ask for; a hop uses the smaller of what its two ends ask for")
    ap.add_argument("--roce-max-bytes", type=int, default=16 << 20)
    ap.add_argument("--parallel", choices=("pipeline", "tensor"),
                    default=os.environ.get("OMARCHY_RANK_PARALLEL", "pipeline"),
                    help="distributed parallelism mode: pipeline splits layers "
                         "across ranks; tensor shards every layer with model.shard(group)")
    ap.add_argument("--device", choices=("default", "cpu", "gpu"),
                    default=os.environ.get("OMARCHY_MLX_DEVICE", "default"))
    ap.add_argument("--mtp-draft-tokens", type=int, default=None,
                    help="native MTP speculative draft tokens per step (default 2 "
                         "for MTP-capable models; 0 disables)")
    args = ap.parse_args(argv)
    if args.mtp_draft_tokens is not None:
        os.environ["OMARCHY_MTP_DRAFT_TOKENS"] = str(max(0, args.mtp_draft_tokens))
    if args.rank < 0:
        ap.error("need --rank (or MLX_RANK)")
    hosts = None
    if args.hostfile:
        with open(args.hostfile) as f:
            hosts = json.load(f)
        world = len(hosts)
    elif args.transport != "mlx-ring":
        world = 2
    else:
        ap.error("need --hostfile (or MLX_HOSTFILE)")
    counts = [int(n) for n in args.layers.split(",")] if args.layers else None
    dist_cfg = None
    if (args.transport != "mlx-ring" or args.device != "default" or
            args.parallel != "pipeline"):
        dist_cfg = {
            "transport": args.transport,
            "parallel": args.parallel,
            "rank": args.rank,
            "host": args.dist_host,
            "port": args.dist_port,
            "local_ip": args.roce_local_ip,
            "gid_index": args.roce_gid_index,
            "path_mtu": args.roce_mtu,
            "max_bytes": args.roce_max_bytes,
            "device": None if args.device == "default" else args.device,
            "hosts": hosts,
        }
    _configure_tp_gpu_env(dist_cfg)
    if args.rank == 0:
        serve_engine(args.model, world, args.engine_port, counts, dist_cfg=dist_cfg)
    else:
        if not args.engine:
            ap.error("rank 1 needs --engine (rank 0 base URL)")
        print("rank 1 starting (mlx-lm %s path, transport=%s)"
              % (args.parallel, args.transport), flush=True)
        rank1_worker(args.model, args.engine, counts, dist_cfg=dist_cfg, world=world)


if __name__ == "__main__":
    main()
