"""The full Amazon-FMR/Ergo (MXFP4) on one memory-short machine: one pipeline stage per process, run one after another,
each loading its layers through omarchy_cluster.rank's split with every routed expert streamed (experts.py), and
handing its hidden state to the next stage through a file. The last stage prints the next-token prediction.
This is a prefill of one prompt: it checks the streamed full-size model end to end, not decode speed.

Usage: python ergo_full_forward.py MODEL_DIR STAGE COUNTS FREE_GB WORKDIR "PROMPT"
  COUNTS: layers per pipeline rank, rank 0 first (rank 0 runs the last layers), e.g. 12,14,14,14,10
  STAGE: the rank to run; run size-1 first (it embeds the prompt), then down to 0 (it computes the logits)."""
import os
import resource
import sys
import time

sys.path[:0] = [os.path.expanduser("~/scratch/opus-cluster"), os.path.expanduser("~/scratch/opus-cluster/serve")]
os.environ["OMARCHY_MLX_SERVE"] = os.path.expanduser("~/scratch/opus-cluster/serve")
os.environ["MLX_OMARCHY_PIPELINE_PRUNE"] = "1"
import mlx.core as mx  # noqa: E402
from omarchy_cluster import facts, rank  # noqa: E402

d, stage, counts, free_gb, work, prompt = sys.argv[1], int(sys.argv[2]), [int(c) for c in sys.argv[3].split(",")], \
    float(sys.argv[4]), sys.argv[5], sys.argv[6]
size = len(counts)
facts.memory_free_bytes = lambda: int(free_gb * 2 ** 30)  # this run's budget, not the machine's


class Group:
    def rank(self):
        return stage

    def size(self):
        return size


t0 = time.perf_counter()
from pathlib import Path  # noqa: E402

from mlx_lm.models.pipeline import PipelineMixin  # noqa: E402
from mlx_lm.utils import load_model, load_tokenizer  # noqa: E402
from omarchy_cluster.adapters import register_adapters  # noqa: E402

register_adapters()
PipelineMixin.pipeline = lambda self, g: (rank._pipeline_split(self, g, counts), rank._stream_short_layers(self, d))
model, config = load_model(Path(d), lazy=True, strict=False)
model.model.pipeline(Group())
mx.eval(model.parameters())
inner = model.model
held = [layer for layer in inner.layers if layer is not None]
first = inner.start_idx
print("stage %d: layers %d-%d loaded in %.1f s, RSS %.2f GB" % (
    stage, first, first + len(held) - 1, time.perf_counter() - t0,
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)

tok = load_tokenizer(Path(d), {"trust_remote_code": True})
ids = tok.encode(prompt)
if stage == size - 1:
    h = inner.embed_tokens(mx.array(ids)[None]).astype(mx.float32)
else:
    h = mx.load(os.path.join(work, "h%d.npy" % (stage + 1)))
masks = inner._masks(h, held, [None] * len(held))
t = time.perf_counter()
for i, layer in enumerate(held):
    h = layer(h, masks[layer.self_attn.is_sliding], None)
    mx.eval(h)
    sm = getattr(layer.mlp, "switch_mlp", None)
    reads = sm.fc1.cache.reads if sm is not None and hasattr(sm.fc1, "cache") else 0
    print("  layer %d: %.2f s, distinct experts read %d" % (first + i, time.perf_counter() - t, reads), flush=True)
    t = time.perf_counter()
if stage > 0:
    mx.save(os.path.join(work, "h%d.npy" % stage), h)
else:
    logits = model.lm_head(inner.norm(h)[:, -1:].astype(mx.bfloat16)).astype(mx.float32)[0, -1]
    top = mx.argsort(-logits)[:5].tolist()
    print("prompt %r -> next token %r; top 5 %s" % (prompt, tok.decode([top[0]]), [tok.decode([i]) for i in top]))
print("stage %d peak RSS %.2f GB" % (stage, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
