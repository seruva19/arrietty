"""LoRA for the released Rule-Guided Music DiTRotary_XL_8 backbone.

The upstream objective is diffusion denoising; musical rules guide sampling only.
Source: https://github.com/yjhuangcd/rule-guided-music at
8ab4fa72aad202af16c3ddf676615e52d3d85c63; see vendor/rule-guided-music/UPSTREAM_NOTICE.md for terms.
"""

from __future__ import annotations

import json
import hashlib
import subprocess
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.lora_utils import LoRALinear, freeze_module
from arrietty.assets.vendor import bundled_vendor_source

SOURCE_REVISION = "8ab4fa72aad202af16c3ddf676615e52d3d85c63"
HF_REPOSITORY = "yjhuangcd/rule-guided-music"
HF_REVISION = "e2e1e2530adffc016cb9c047f00cb49282b276a3"
MODEL_NAME = "DiTRotary_XL_8"
VAE_SHA256 = "2499482047f2cd669b0a943c62f5f22cc2513921d669988a008b0c32b2572bbb"
DIFFUSION_SHA256 = "96ce23edff262eee1f4090067fb7fefc69cfefa7b03f4931e10693b40ea86375"
TARGET_SUFFIXES = (
    "attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2",
    "adaLN_modulation.1", "final_layer.linear", "final_layer.adaLN_modulation.1",
)
ADAPTER_FILE = "adapter_model.safetensors"
METADATA_FILE = "adapter_config.json"


def validate_source(source_dir: Path) -> None:
    """Require the reviewed upstream tree before importing its executable code."""
    needed = (
        "LICENSE", "guided_diffusion/dit.py",
        "guided_diffusion/gaussian_diffusion.py", "guided_diffusion/pr_datasets_all.py",
        "guided_diffusion/script_util.py", "music_rule_guidance/rule_maps.py",
        "taming/models/klvae_pedal.py", "taming-transformers/configs/pr/kl/f8-all-onset.yaml",
    )
    for relative in needed:
        if not (source_dir / relative).is_file():
            raise ConfigError(f"Rule-Guided source is missing {relative}")
    bundled = bundled_vendor_source("rule_guided_music")
    if bundled is not None and source_dir.resolve() == bundled.resolve():
        # Release assembly copies this tree from the pinned checkout and records
        # it in the wheel payload inventory; Git metadata is deliberately excluded.
        if not (source_dir / "UPSTREAM_NOTICE.md").is_file():
            raise ConfigError("Packaged Rule-Guided source is missing UPSTREAM_NOTICE.md")
        return
    revision = subprocess.run(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if revision != SOURCE_REVISION:
        raise ConfigError(f"Rule-Guided source must be pinned to {SOURCE_REVISION}; found {revision}")


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected(name: str) -> bool:
    return (name.startswith("blocks.") and name.endswith(TARGET_SUFFIXES[:5])) or name in TARGET_SUFFIXES[5:]


def inject_lora(model: nn.Module, *, rank: int, alpha: int, dropout: float) -> list[str]:
    """Freeze the source DiT and adapt all denoiser attention/MLP/adaLN paths.

    Final-layer targets are essential: the released DiT initializes its output
    layer to zero, so block-only LoRA receives no gradient at the first step.
    """
    if rank < 1 or alpha < 1 or not 0 <= dropout < 1:
        raise ConfigError("Rule-Guided LoRA requires rank/alpha > 0 and dropout in [0, 1)")
    freeze_module(model)
    targets: list[str] = []
    for name, module in list(model.named_modules()):
        if not _selected(name):
            continue
        if not isinstance(module, nn.Linear):
            raise ConfigError(f"Rule-Guided LoRA target is not Linear: {name}")
        parent: nn.Module = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], LoRALinear(module, rank=rank, alpha=alpha,
                                             dropout=dropout, bias_mode="none"))
        targets.append(name)
    if not targets or "final_layer.linear" not in targets:
        raise ConfigError("Rule-Guided DiT does not expose the expected LoRA target structure")
    return targets


def _expected_state(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_A"] = module.lora_A
            state[f"{name}.lora_B"] = module.lora_B
    return state


def save_adapter(directory: Path, model: nn.Module, *, rank: int, alpha: int,
                 dropout: float, base_sha256: str, step: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    state = _expected_state(model)
    if not state:
        raise ConfigError("Rule-Guided model has no LoRA tensors to save")
    save_file({key: value.detach().cpu().contiguous() for key, value in state.items()},
              str(directory / ADAPTER_FILE))
    metadata = {
        "format": "arrietty-rule-guided-lora-v1", "source_revision": SOURCE_REVISION,
        "hf_revision": HF_REVISION, "model": MODEL_NAME, "base_sha256": base_sha256,
        "rank": rank, "alpha": alpha, "dropout": dropout, "step": step,
        "targets": sorted(key.removesuffix(".lora_A") for key in state if key.endswith(".lora_A")),
    }
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_adapter(directory: Path, model: nn.Module, *, base_sha256: str) -> dict:
    metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata.get("format") != "arrietty-rule-guided-lora-v1" or metadata.get("model") != MODEL_NAME:
        raise ConfigError("Rule-Guided adapter format/model mismatch")
    if metadata.get("source_revision") != SOURCE_REVISION or metadata.get("hf_revision") != HF_REVISION:
        raise ConfigError("Rule-Guided adapter source/release revision mismatch")
    if metadata.get("base_sha256") != base_sha256:
        raise ConfigError("Rule-Guided adapter base checkpoint hash mismatch")
    expected = _expected_state(model)
    modules = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    if metadata.get("targets") != sorted(modules):
        raise ConfigError("Rule-Guided adapter target list mismatch")
    if any(
        module.rank != metadata.get("rank") or module.alpha != metadata.get("alpha")
        or (module.dropout.p if isinstance(module.dropout, nn.Dropout) else 0) != metadata.get("dropout")
        for module in modules.values()
    ):
        raise ConfigError("Rule-Guided adapter rank/alpha/dropout mismatch")
    state = load_file(str(directory / ADAPTER_FILE), device="cpu")
    if set(state) != set(expected):
        raise ConfigError("Rule-Guided adapter tensor names mismatch")
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape or not torch.isfinite(tensor).all():
            raise ConfigError(f"Rule-Guided adapter tensor invalid: {name}")
    with torch.no_grad():
        for name, tensor in state.items():
            expected[name].copy_(tensor.to(device=expected[name].device, dtype=expected[name].dtype))
    return metadata


def merged_base_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return an upstream-compatible DiT state with LoRA updates baked in.

    Upstream SCG sampling loads a plain DiT checkpoint. This export is the
    inference bridge; it does not alter the base checkpoint on disk.
    """
    modules = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    if not modules:
        raise ConfigError("Rule-Guided model has no LoRA tensors to merge")
    state = model.state_dict()
    result: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith((".lora_A", ".lora_B")):
            continue
        parent, marker, leaf = key.rpartition(".base.")
        if marker and parent in modules:
            upstream_key = f"{parent}.{leaf}"
            if leaf == "weight":
                module = modules[parent]
                delta = module.lora_B.float() @ module.lora_A.float()
                result[upstream_key] = (value.float() + delta * module.scaling).to(value.dtype).detach().cpu()
            else:
                result[upstream_key] = value.detach().cpu()
        else:
            result[key] = value.detach().cpu()
    return result
