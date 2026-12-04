"""Runtime receipt for PR #202: _pipeline_load over NFS with per-chunk evals.

Runs on an Apple Silicon Mac (Metal), against a checkpoint on a read-only NFS
mount. Loads the checkpoint through the real rank._pipeline_load (the PR's
chunked-eval path), wraps mx.eval to time every chunk, and reports per-chunk
seconds and bytes. A whole-stage single mx.eval is what timed out over NFS
(kIOGPUCommandBufferCallbackErrorTimeout); the receipt shows the fixed path
completing with layer-sized buffers.

Usage: run_receipt.py <model-dir-on-nfs-mount>
Expects this script's parent directory to also hold the omarchy_cluster package.
"""
import json
import os
import sys
import time

_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_root, "omarchy_cluster")) and _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import mlx.core as mx

timings = []
_orig_eval = mx.eval


def timed_eval(x):
    t0 = time.perf_counter()
    _orig_eval(x)
    dt = time.perf_counter() - t0
    try:
        items = x if isinstance(x, (list, tuple)) else [x]
        nb = sum(a.nbytes for a in items)
    except Exception:
        nb = None
    timings.append({"s": round(dt, 4), "bytes": nb})
    return None


mx.eval = timed_eval

from omarchy_cluster import rank  # noqa: E402  (after the mx.eval wrap so rank calls the timed one)

group = None
try:
    group = mx.distributed.init()
    print("dist group size:", group.size(), flush=True)
except Exception as exc:
    print("dist init failed, group=None:", exc, flush=True)

model_path = sys.argv[1]
t0 = time.perf_counter()
model, tokenizer = rank._pipeline_load(model_path, group)
load_s = time.perf_counter() - t0

total_s = sum(t["s"] for t in timings)
summary = {
    "model_path": model_path,
    "load_s": round(load_s, 2),
    "chunks": len(timings),
    "largest_chunk_s": max(t["s"] for t in timings),
    "total_eval_s": round(total_s, 2),
    "chunks_over_1s": sum(1 for t in timings if t["s"] > 1.0),
    "bytes_loaded": sum(t["bytes"] or 0 for t in timings),
    "read_bps": round(sum(t["bytes"] or 0 for t in timings) / total_s, 0) if total_s else 0,
    "first_chunks": timings[:5],
}
print(json.dumps(summary, indent=1), flush=True)
print("RECEIPT-OK %d chunked evals, largest %.2fs, %.1fs total, %d chunks over 1s"
      % (len(timings), summary["largest_chunk_s"], load_s, summary["chunks_over_1s"]), flush=True)
