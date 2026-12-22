"""The community NAR companion adapter: merge a converted LoRA into YuE2's acoustic branch.

``nar-companion-v4.safetensors`` holds a rank-32 LoRA (``lora_down``/``lora_up`` per target,
applied as ``W + B @ A`` with no alpha scaling, as it was trained) over every NAR attention
and MLP projection, plus replacement ``vae2llm``/``llm2vae`` projections. Merging it changes
only the acoustic path, so AR token generation is untouched.
"""
from __future__ import annotations

from pathlib import Path

from arrietty.config import ConfigError

COMPANION_NAME = "mothersuperior-v4"
IO_KEYS = ("vae2llm.weight", "vae2llm.bias", "llm2vae.weight", "llm2vae.bias")


def _native_companion(path: Path):
    """Validate and normalize the flat v9 safetensors layout."""
    import torch
    from safetensors.torch import load_file

    from arrietty.assets.yue2_realaudio import (
        COMPANION_V9_PIN, IO_SHAPES, LAYERS, NAR_TARGETS, SHAPES,
    )

    try:
        native = load_file(str(path), device="cpu")
    except Exception as exc:
        raise ConfigError(f"Invalid YuE2 native NAR-companion safetensors file: {path}") from exc
    expected = set(IO_KEYS)
    for index in range(LAYERS):
        for module, projections in NAR_TARGETS:
            for projection in projections:
                base = f"layers.{index}.{module}.{projection}"
                expected.update((f"{base}.lora_A", f"{base}.lora_B"))
    if set(native) != expected:
        raise ConfigError(f"YuE2 native NAR companion tensors differ from the v9 architecture: "
                          f"{sorted(set(native) ^ expected)[:4]}")
    rank = 32
    tensors = {}
    for index in range(LAYERS):
        for module, projections in NAR_TARGETS:
            for projection in projections:
                base = f"layers.{index}.{module}.{projection}"
                down, up = native[f"{base}.lora_A"], native[f"{base}.lora_B"]
                out_features, in_features = SHAPES[projection]
                if tuple(down.shape) != (rank, in_features) or tuple(up.shape) != (out_features, rank):
                    raise ConfigError(f"YuE2 native NAR companion shape mismatch at {base}")
                target = f"model.{base}"
                tensors[f"{target}.lora_down.weight"] = down
                tensors[f"{target}.lora_up.weight"] = up
    for name, shape in IO_SHAPES.items():
        if tuple(native[name].shape) != shape:
            raise ConfigError(f"YuE2 native NAR companion projection shape mismatch at {name}")
        tensors[name] = native[name]
    if not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ConfigError("YuE2 native NAR companion contains non-finite tensors")
    metadata = {"format": "yue2-nar-companion-native-v9", "rank": str(rank), "scale": "1.0",
                "layers": str(LAYERS), "source_sha256": COMPANION_V9_PIN[2]}
    return tensors, metadata


def inspect_native_companion(path: Path) -> dict:
    tensors, metadata = _native_companion(path)
    return {"format": "native-safetensors", "tensors": len(tensors), "rank": int(metadata["rank"])}


def load_companion(path: Path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    from arrietty.assets.yue2_realaudio import companion_keys

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    except Exception as exc:
        raise ConfigError(f"Invalid YuE2 NAR-companion safetensors file: {path}") from exc
    if metadata.get("format") in {None, "pt"}:
        return _native_companion(path)
    if metadata.get("format") != "yue2-nar-companion-v1":
        raise ConfigError(f"Not a supported YuE2 NAR companion: {path}")
    tensors = load_file(str(path))
    expected = {f"{key}.{suffix}" for key in companion_keys(int(metadata["layers"]))
                for suffix in ("lora_down.weight", "lora_up.weight")} | set(IO_KEYS)
    if set(tensors) != expected:
        raise ConfigError("NAR companion tensors do not match YuE2's acoustic branch")
    return tensors, metadata


def companion_identity(path: Path, *, applied_in_training: bool, name: str = COMPANION_NAME) -> dict:
    from arrietty.assets.yue2_realaudio import sha256_file

    _, metadata = load_companion(path)
    return {"name": name, "sha256": sha256_file(path), "source_sha256": metadata["source_sha256"],
            "rank": int(metadata["rank"]), "scale": float(metadata["scale"]), "applied_in_training": applied_in_training}


def apply_companion(model, path: Path) -> int:
    """Merge the companion into ``model`` in place; return the number of merged linears."""
    import torch

    from arrietty.assets.yue2_realaudio import companion_keys

    tensors, metadata = load_companion(path)
    layers = int(metadata["layers"])
    if layers != int(model.config.num_hidden_layers):
        raise ConfigError(f"NAR companion targets {layers} layers; this model has {model.config.num_hidden_layers}")
    scale = float(metadata["scale"])
    merged = 0
    with torch.no_grad():
        for key in companion_keys(layers):
            linear = model.get_submodule(key)
            down, up = tensors[f"{key}.lora_down.weight"], tensors[f"{key}.lora_up.weight"]
            if (up.shape[0], down.shape[1]) != tuple(linear.weight.shape):
                raise ConfigError(f"NAR companion shape does not match {key}")
            device = linear.weight.device
            delta = (up.to(device, torch.float32) @ down.to(device, torch.float32)) * scale
            linear.weight.add_(delta.to(linear.weight.dtype))
            merged += 1
        for name in IO_KEYS:
            module, kind = name.split(".")
            target = getattr(model.get_submodule(module), kind)
            if tuple(target.shape) != tuple(tensors[name].shape):
                raise ConfigError(f"NAR companion projection does not match {name}")
            target.copy_(tensors[name].to(target.device, target.dtype))
    return merged
