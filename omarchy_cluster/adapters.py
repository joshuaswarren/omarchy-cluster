"""Model adapters that the omarchy-mlx checkout carries for mlx-lm.

mlx-lm main has no loader for three model types the cluster serves; omarchy-mlx ships one for each under `serve/`:
- `mlx_omarchy_muse`: `muse_spark`, the mlx-community Muse Spark Open checkpoints in the Hugging Face text_config layout
  (the class of mlx-lm pull request 1975).
- `mlx_omarchy_ergo`: `ergo`, the released Amazon Ergo checkpoints (MXFP4, MXFP8, BF16) in their own tensor names.
- `mlx_omarchy_hy4flash`: `hy_v4_flash`, the Hy4.1-Flash checkpoints (MLA latent cache, per-layer
  sliding/sparse attention, sparse experts, the embedded DFly2.1 draft head) in the Hugging Face
  text_config layout.
Both use only mx operations, so they run on Metal and on the Vulkan backend alike. `OMARCHY_MLX_SERVE` names that `serve`
directory; every rank that loads a model calls `register_adapters()` first, so the classes exist before mlx-lm looks the
model type up. A package that is absent is skipped.
An adapter's `SAMPLING` is the sampling its model card recommends; a request that leaves the temperature to the model
gets it (`default_sampling`). Its `CHAT_TEMPLATE_KWARGS` go to every chat template call for that model
(`chat_template_kwargs`).
"""
import importlib
import os
import sys

PACKAGES = ("mlx_omarchy_muse", "mlx_omarchy_ergo", "mlx_omarchy_hy4flash")


def register_adapters():
    """Register every adapter package found. Returns True when one was added, False when none was needed or found."""
    serve = os.environ.get("OMARCHY_MLX_SERVE")
    if serve and serve not in sys.path:
        sys.path.insert(0, serve)
    added = False
    for name in PACKAGES:
        try:
            package = importlib.import_module(name)
        except ImportError:
            continue
        added = bool(package.register()) or added
    return added


def _adapter(model):
    module = type(model).__module__
    for name in PACKAGES:
        if module == getattr(sys.modules.get(name), "MODEL_NAME", None):
            return sys.modules[name]
    return None


def default_sampling(model):
    """The {temperature, top_p} the adapter of `model` recommends, or None (greedy) when no adapter names one."""
    return getattr(_adapter(model), "SAMPLING", None)


def chat_template_kwargs(model):
    """Extra chat template arguments the adapter of `model` needs (Ergo: enable_thinking), {} for any other model."""
    return getattr(_adapter(model), "CHAT_TEMPLATE_KWARGS", {})
