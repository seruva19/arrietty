from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


_WEIGHT_SUFFIXES = {".bin", ".ckpt", ".pt", ".safetensors"}


def materialize_zero_adapter(source: Path, destination: Path) -> Path:
    """Create a temporary identity adapter. Native absolute parameters come from the base."""
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Adapter does not exist: {source}")
    if source.is_dir():
        target = destination / source.name
        shutil.copytree(source, target)
        weights = [path for path in target.rglob("*") if path.is_file() and path.suffix.lower() in _WEIGHT_SUFFIXES]
        if not weights:
            raise ValueError(f"Adapter directory contains no supported weight files: {source}")
        for path in weights:
            _zero_weight_file(path)
        return target
    if source.suffix.lower() not in _WEIGHT_SUFFIXES:
        raise ValueError(f"Unsupported adapter weight format: {source.suffix or '<none>'}")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / source.name
    shutil.copy2(source, target)
    config = source.parent / "adapter_config.json"
    if config.is_file():
        shutil.copy2(config, destination / config.name)
    _zero_weight_file(target)
    return target


def _zero_weight_file(path: Path) -> None:
    config = path.parent / "adapter_config.json"
    if config.is_file():
        options = json.loads(config.read_text(encoding="utf-8"))
        if options.get("format") != "arrietty-native-v1" and (
            options.get("use_dora") or options.get("bias", "none") != "none" or options.get("modules_to_save")
        ):
            raise ConfigError("Cannot create a frozen base by zeroing DoRA, absolute bias or saved modules")
    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
        import torch

        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
        weights = load_file(path, device="cpu")
        factors = {"lora_a", "lora_b", "lora_up", "lora_down", "lora_embedding_a", "lora_embedding_b"}
        if any(name.lower().removesuffix(".weight").split(".")[-1] not in factors for name in weights):
            raise ConfigError("Cannot guarantee a frozen base for safetensors with non-LoRA factors")
        tensors = {name: torch.zeros_like(value) for name, value in weights.items()}
        save_file(tensors, path, metadata=metadata)
        return

    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and any(
        "lora_magnitude_vector" in str(key) or str(key).endswith(".bias") for key in payload
    ):
        raise ConfigError("Cannot create a frozen base by zeroing DoRA or absolute bias")
    state = _zero_tensors(payload)
    if isinstance(state, dict) and any(str(k).endswith((".magnitude", ".base_bias")) for k in state):
        # Absolute values cannot be inferred from trained weights. Resolve them at load time.
        state["__frozen_base__"] = torch.tensor(True)
    torch.save(state, path)


def _zero_tensors(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return torch.zeros_like(value)
    if isinstance(value, dict):
        return {key: _zero_tensors(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_zero_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_zero_tensors(item) for item in value)
    return value
