from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_heartcodec_compatible(codec_class: Any, checkpoint_dir: Path) -> Any:
    """Load official HeartCodec across Transformers scalar-buffer policies."""
    codec = codec_class.from_pretrained(checkpoint_dir, ignore_mismatched_sizes=True)
    for module in codec.modules():
        initted = getattr(module, "initted", None)
        if isinstance(initted, torch.Tensor) and initted.numel() == 1:
            initted.fill_(True)
    return codec


def initialize_heartlib_rope_caches(model: torch.nn.Module) -> int:
    initialized = 0
    for module in model.modules():
        rope_init = getattr(module, "rope_init", None)
        if callable(rope_init):
            rope_init()
            initialized += 1
    return initialized
