"""Tiny Ergo (wD6's fixture, released MXFP4 layout, one shard per layer like Amazon-FMR/Ergo): logits with every
routed expert streamed from the shards (omarchy_cluster.experts, 1 expert held per projection) vs the resident load
and vs the transformers reference logits in the fixture."""
import json, sys, tempfile
from pathlib import Path
sys.path[:0] = ["mlxwt/serve", "mlxwt/tests/fixtures/ergo", "wt"]
import numpy as np
import mlx.core as mx
import mlx_omarchy_ergo
from mlx_lm.utils import load_model
import weights
from omarchy_cluster import experts

mlx_omarchy_ergo.register()
ref = json.loads(Path("mlxwt/tests/fixtures/ergo/ergo_tiny_reference.json").read_text())
_, state, ids = weights.make_weights()
with tempfile.TemporaryDirectory() as tmp:
    wm = {}
    for k in state:
        shard = "model-%05d-of-00009.safetensors" % (int(k.split(".")[1]) + 2 if k.startswith("layers.") else 1)
        wm[k] = shard
    for shard in set(wm.values()):
        weights.write_safetensors(f"{tmp}/{shard}", {k: v for k, v in state.items() if wm[k] == shard})
    Path(tmp, "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    Path(tmp, "config.json").write_text(json.dumps({**weights.CONFIG, "quantization_config": {"quant_method": "mxfp4"}}))
    resident, _ = load_model(Path(tmp))
    streamed, _ = load_model(Path(tmp), lazy=True)
    n = experts.stream_experts(streamed.model.layers, tmp, wm, capacity=1, chunk=2)
    mx.eval(streamed.parameters())
    x = mx.array(np.array(ids))[None]
    a, b = np.array(resident(x)[0]), np.array(streamed(x)[0])
    logits = np.array(ref["logits"], np.float32) if "logits" in ref else None
    print("layers streaming:", n, "of", len(streamed.model.layers))
    print("streamed == resident (bitwise):", np.array_equal(a, b), "max abs diff:", float(np.abs(a - b).max()))
    if logits is not None:
        print("streamed vs transformers reference max abs:", float(np.abs(b - logits.reshape(b.shape)).max()))
    reads = sum(l.mlp.switch_mlp.fc1.cache.reads for l in streamed.model.layers[1:])
    print("fc1 expert reads over", len(ids), "tokens x", n, "layers:", reads)
