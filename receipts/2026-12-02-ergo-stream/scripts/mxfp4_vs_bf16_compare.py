"""Expert 5 of layer 1 up_proj: MXFP4 through omarchy_cluster.experts.ExpertSource vs the bf16 release."""
import sys
sys.path.insert(0, "../wt")
import mlx.core as mx
import numpy as np
from omarchy_cluster.experts import ExpertSource
w = ExpertSource("Amazon-FMR_Ergo.safetensors", "layers.1.feed_forward.up_proj", as_uint32=True).read(5)
s = ExpertSource("Amazon-FMR_Ergo.safetensors", "layers.1.feed_forward.up_proj_scale").read(5)
print("mxfp4 weight", w.shape, w.dtype, "scales", s.shape, s.dtype)
deq = mx.dequantize(w, s, group_size=32, bits=4, mode="mxfp4").astype(mx.float32)  # [out 4096, in 8192]
ref = ExpertSource("Amazon-FMR_Ergo-bf16.safetensors", "layers.1.feed_forward.up_proj").read(5).astype(mx.float32)
print("bf16", ref.shape)  # bf16 experts are [in, out]
a, b = np.array(deq).ravel(), np.array(ref.T).ravel()
print("corr %.4f  rel_l2 %.4f  nonzero %d/%d" % (np.corrcoef(a, b)[0, 1], np.linalg.norm(a - b) / np.linalg.norm(b),
                                                  np.count_nonzero(b), b.size))
