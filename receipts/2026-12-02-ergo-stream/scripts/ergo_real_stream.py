"""Rank 0 of a two-rank split of the real Amazon-FMR/Ergo (MXFP4) on CPU, through omarchy_cluster.rank's load path:
the hook streams the experts of its layers, the load evaluates only the dense part, then one-token decode steps run
through the held layers on a random hidden state (no ring: the layers are called directly).
Usage: python ergo_real_stream.py MODEL_DIR N_LAST_LAYERS FREE_GB"""
import os, sys, time, resource
sys.path[:0] = [os.path.expanduser("~/scratch/opus-cluster"), os.path.expanduser("~/scratch/opus-cluster/serve")]
os.environ["OMARCHY_MLX_SERVE"] = os.path.expanduser("~/scratch/opus-cluster/serve")
os.environ["MLX_OMARCHY_PIPELINE_PRUNE"] = "1"
import mlx.core as mx
from omarchy_cluster import experts, facts, rank
READ = [0.0]
_NAME = "get_many" if hasattr(experts.ExpertCache, "get_many") else "get"  # the old code reads one at a time
_orig = getattr(experts.ExpertCache, _NAME)


def timed(self, es):
    t = time.perf_counter()
    try:
        out = _orig(self, es)
        mx.eval(out)
        return out
    finally:
        READ[0] += time.perf_counter() - t


setattr(experts.ExpertCache, _NAME, timed)
d, n, free_gb = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
facts.memory_free_bytes = lambda: int(free_gb * 2 ** 30)  # this run's budget, not the node's


class Group:
    def rank(self):
        return 0

    def size(self):
        return 2


rank._share_token = lambda model: None  # needs a real group
rank.mx = mx
t0 = time.perf_counter()
from mlx_lm.models.pipeline import PipelineMixin
from omarchy_cluster.adapters import register_adapters
register_adapters()
PipelineMixin.pipeline = lambda self, g: (rank._pipeline_split(self, g, [n, 64 - n]), rank._stream_short_layers(self, d))
from pathlib import Path
from mlx_lm.utils import load_model
model, _ = load_model(Path(d), lazy=True, strict=False)
model.model.pipeline(Group())
mx.eval(model.parameters())
print("load %.1f s, peak RSS %.2f GB" % (time.perf_counter() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
layers = [l for l in model.model.layers if l is not None]
caches = model.make_cache()
h = mx.random.normal((1, 1, 8192), key=mx.random.key(0)).astype(mx.float32)
for step in range(4):
    t = time.perf_counter()
    x = h
    for layer, c in zip(layers, caches):
        x = layer(x, None, c)
    mx.eval(x)
    reads = sum(l.mlp.switch_mlp.fc1.cache.reads for l in layers if hasattr(l.mlp, "switch_mlp"))
    print("step %d: %.2f s through %d layers (%.2f s of it reading experts), fc1 expert reads so far %d, finite %s" % (
        step, time.perf_counter() - t, len(layers), READ[0], reads, bool(mx.all(mx.isfinite(x)).item())), flush=True)
    print("  checksum %.6f" % mx.sum(x.astype(mx.float32)).item(), flush=True)
    READ[0] = 0.0
    h = mx.random.normal((1, 1, 8192), key=mx.random.key(step + 1))
print("peak RSS %.2f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
