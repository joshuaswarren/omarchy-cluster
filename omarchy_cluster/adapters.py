"""Model adapters that the omarchy-mlx checkout carries for mlx-lm.

mlx-lm main has no loader for two model types the cluster serves; omarchy-mlx ships one for each under `serve/`:
- `mlx_omarchy_muse`: `muse_spark`, the mlx-community Muse Spark Open checkpoints in the Hugging Face text_config layout
  (the class of mlx-lm pull request 1975).
- `mlx_omarchy_ergo`: `ergo`, the released Amazon Ergo checkpoints (MXFP4, MXFP8, BF16) in their own tensor names.
Both use only mx operations, so they run on Metal and on the Vulkan backend alike. `OMARCHY_MLX_SERVE` names that `serve`
directory; every rank that loads a model calls `register_adapters()` first, so the classes exist before mlx-lm looks the
model type up. A package that is absent is skipped.
"""
import importlib
import os
import sys

PACKAGES = ("mlx_omarchy_muse", "mlx_omarchy_ergo")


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
