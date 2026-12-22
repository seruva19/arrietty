"""Restricted loaders for the tensor checkpoints consumed by InspireMusic."""

from collections.abc import Mapping

import torch


def _tensor_mapping(value, *, label):
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} must be a non-empty mapping")
    result = dict(value)
    if any(not isinstance(key, str) or not key for key in result):
        raise ValueError(f"{label} keys must be non-empty strings")
    if any(not isinstance(item, torch.Tensor) for item in result.values()):
        raise ValueError(f"{label} values must be tensors")
    return result


def load_state_dict_checkpoint(path):
    """Load one flat model state dict without permitting pickle globals."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    return _tensor_mapping(loaded, label="InspireMusic state dict")


def load_vqvae_checkpoint(path, *, with_encoder=False):
    """Load the published generator/quantizer VQVAE checkpoint schema."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise ValueError("InspireMusic VQVAE checkpoint must be a mapping")
    allowed = {"generator", "quantizer", "encoder"}
    keys = set(loaded)
    required = {"generator", "quantizer"} | ({"encoder"} if with_encoder else set())
    if not required <= keys or not keys <= allowed:
        raise ValueError(
            "InspireMusic VQVAE checkpoint must contain generator and quantizer"
            + (" and encoder" if with_encoder else "")
        )
    return {
        key: _tensor_mapping(loaded[key], label=f"InspireMusic VQVAE {key}")
        for key in keys
    }

