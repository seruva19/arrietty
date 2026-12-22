"""Tensor-only loading for the pinned legacy Lightning checkpoints.

The released checkpoints contain NumPy scalar metadata.  PyTorch's default
weights-only loader rejects the old ``numpy.core.multiarray.scalar`` global
when NumPy 2 exposes it through ``numpy._core``.  This narrow allowlist keeps
the weights-only unpickler active; Arrietty verifies asset SHA-256 first.
"""

from __future__ import annotations

import numpy as np
import torch


def load_legacy_checkpoint(path):
    scalar = np.core.multiarray.scalar
    allowed = [(scalar, "numpy.core.multiarray.scalar"), (np.dtype, "numpy.dtype")]
    allowed.extend({type(np.dtype(value)) for value in ("float32", "float64", "int32", "int64")})
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)
