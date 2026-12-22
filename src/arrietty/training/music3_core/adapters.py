from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file, save_file
from torch import nn

from arrietty.training.music3_core.model import MiniMaxMusic3DiT


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.lora_b(self.lora_a(self.dropout(inputs))) * self.scale


def load_dit(checkpoint: Path, *, device: torch.device, dtype: torch.dtype) -> MiniMaxMusic3DiT:
    with init_empty_weights():
        model = MiniMaxMusic3DiT()
    state = load_file(str(checkpoint), device=str(device))
    state = {key: value.to(dtype=dtype) if value.is_floating_point() else value for key, value in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Invalid MiniMax Music 3 DiT checkpoint; missing={missing[:10]}, unexpected={unexpected[:10]}")
    return model.to(device).requires_grad_(False)


def inject_lora(
    model: nn.Module,
    *,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list[str] | None = None,
) -> list[str]:
    targets = {target.strip() for target in (target_modules or []) if target.strip()}
    replaced: list[str] = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full_name = f"{parent_name}.{child_name}".strip(".")
            if targets and child_name not in targets and not any(full_name.endswith(f".{target}") for target in targets):
                continue
            setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
            replaced.append(full_name)
    if not replaced:
        raise RuntimeError("MiniMax Music 3 DiT contains no linear layers for LoRA")
    return replaced


def adapter_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for name, parameter in model.named_parameters() if ".lora_a." in name or ".lora_b." in name]


def adapter_optimizer(config, parameters, *models, lr):
    """Preserve the exact adapter order shared by clipping and optimizer checkpoints."""
    from arrietty.training.lora_utils import configured_optimizer
    from arrietty.training.loraplus import _classify_adapter_param

    names = {p: name for model in models for name, p in model.named_parameters()}
    roles = {str(i): _classify_adapter_param(names[p]) for i, p in enumerate(parameters)}
    return configured_optimizer(nn.ParameterList(parameters), config, lr=lr, role_overrides=roles)


def save_adapter(
    model: nn.Module,
    output_dir: Path,
    *,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list[str] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    }
    path = output_dir / "adapter_model.safetensors"
    save_file(state, path)
    (output_dir / "adapter_config.json").write_text(json.dumps({
        "backend": "minimax_music3", "rank": rank, "alpha": alpha, "dropout": dropout,
        "target_modules": list(target_modules or []), "format_version": 1,
    }, indent=2) + "\n", encoding="utf-8")
    return path


def load_adapter(model: nn.Module, adapter_path: Path, *, rank: int | None = None, alpha: int | None = None, dropout: float = 0.0) -> Path:
    path = adapter_path / "adapter_model.safetensors" if adapter_path.is_dir() else adapter_path
    config_path = path.parent / "adapter_config.json"
    metadata = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    rank = int(rank or metadata.get("rank", 0))
    alpha = int(alpha or metadata.get("alpha", rank))
    if rank <= 0:
        state = load_file(path)
        first = next(value for key, value in state.items() if ".lora_a.weight" in key)
        rank = first.shape[0]
        alpha = rank
    target_modules = [str(item) for item in metadata.get("target_modules", [])]
    inject_lora(model, rank=rank, alpha=alpha, dropout=dropout, target_modules=target_modules)
    missing, unexpected = model.load_state_dict(load_file(path), strict=False)
    unexpected = [name for name in unexpected if ".lora_" in name]
    missing_adapter = [name for name in missing if ".lora_" in name]
    if missing_adapter or unexpected:
        raise RuntimeError(f"Invalid MiniMax Music 3 adapter; missing={missing_adapter[:5]}, unexpected={unexpected[:5]}")
    return path
