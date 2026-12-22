"""Restricted loader for the DiffRhythm2 BigVGAN decoder checkpoint."""

from collections.abc import Mapping

import torch


def load_generator_checkpoint(path):
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping) or set(loaded) != {"generator"}:
        raise ValueError("DiffRhythm2 decoder checkpoint must contain only generator")
    state = loaded["generator"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError("DiffRhythm2 decoder generator must be a non-empty mapping")
    state = dict(state)
    if any(not isinstance(key, str) or not key for key in state):
        raise ValueError("DiffRhythm2 decoder generator keys must be non-empty strings")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("DiffRhythm2 decoder generator values must be tensors")
    return {"generator": state}

