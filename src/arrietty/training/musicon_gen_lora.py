from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

from arrietty.config_base import ConfigError


LORA_LAYERS = tuple(range(0, 48, 4))
CONTROL_INJECTION_LAYERS = tuple(range(0, 33, 4))
LORA_COMPONENTS = ("self_attn.in_proj_weight", "self_attn.out_proj", "linear1", "linear2")


@dataclass(frozen=True, slots=True)
class MusiConGenArchitecture:
    decoder_layers: int = 48
    hidden_size: int = 1536
    codebooks: int = 4
    codebook_size: int = 2048
    frame_rate: int = 50
    chord_bins: int = 12
    control_injection_layers: tuple[int, ...] = CONTROL_INJECTION_LAYERS
    lora_layers: tuple[int, ...] = LORA_LAYERS


ARCHITECTURE = MusiConGenArchitecture()


class LoRAWeightParametrization(nn.Module):
    """A low-rank delta for a raw 2-D Parameter, including packed QKV weights."""

    def __init__(self, out_features: int, in_features: int, *, rank: int, alpha: int) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + (self.lora_B @ self.lora_A).to(weight) * self.scaling


def _register_weight(module: nn.Module, attribute: str, *, rank: int, alpha: int) -> None:
    weight = getattr(module, attribute, None)
    if not isinstance(weight, nn.Parameter) or weight.ndim != 2:
        raise ConfigError(f"MusiConGen LoRA target {type(module).__name__}.{attribute} is not a 2-D Parameter")
    weight.requires_grad = False
    adapter = LoRAWeightParametrization(weight.shape[0], weight.shape[1], rank=rank, alpha=alpha)
    # Keep trainable adapter/master weights in fp32 even when the frozen base is
    # fp16/bf16. The composed delta is cast to the base weight in forward().
    adapter.to(device=weight.device, dtype=torch.float32)
    parametrize.register_parametrization(module, attribute, adapter)


def apply_musicon_gen_lora(
    lm: nn.Module,
    *,
    rank: int = 8,
    alpha: int = 16,
    layers: tuple[int, ...] = LORA_LAYERS,
) -> list[str]:
    for parameter in lm.parameters():
        parameter.requires_grad = False
    transformer = getattr(lm, "transformer", None)
    blocks = getattr(transformer, "layers", None)
    if blocks is None or len(blocks) != ARCHITECTURE.decoder_layers:
        raise ConfigError("MusiConGen requires a 48-layer MusicGen-Melody decoder")
    targets: list[str] = []
    for layer_index in layers:
        if layer_index < 0 or layer_index >= len(blocks):
            raise ConfigError(f"MusiConGen LoRA layer is out of range: {layer_index}")
        block = blocks[layer_index]
        _register_weight(block.self_attn, "in_proj_weight", rank=rank, alpha=alpha)
        targets.append(f"transformer.layers.{layer_index}.self_attn.in_proj_weight")
        for name in ("out_proj",):
            _register_weight(getattr(block.self_attn, name), "weight", rank=rank, alpha=alpha)
            targets.append(f"transformer.layers.{layer_index}.self_attn.{name}.weight")
        for name in ("linear1", "linear2"):
            _register_weight(getattr(block, name), "weight", rank=rank, alpha=alpha)
            targets.append(f"transformer.layers.{layer_index}.{name}.weight")
    return targets


def iter_lora_parametrizations(model: nn.Module):
    for module_name, module in model.named_modules():
        for attribute in tuple(getattr(module, "parametrizations", {})):
            parametrizations = getattr(module.parametrizations, attribute)
            for index, adapter in enumerate(parametrizations):
                if isinstance(adapter, LoRAWeightParametrization):
                    yield f"{module_name}.{attribute}".strip("."), index, adapter


def musicon_gen_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, index, adapter in iter_lora_parametrizations(model):
        state[f"{name}.parametrization.{index}.lora_A"] = adapter.lora_A.detach().cpu()
        state[f"{name}.parametrization.{index}.lora_B"] = adapter.lora_B.detach().cpu()
    return state


def save_musicon_gen_adapter(
    model: nn.Module,
    path: Path,
    *,
    rank: int,
    alpha: int,
    base_revision: str,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    state = musicon_gen_lora_state_dict(model)
    if not state:
        raise ConfigError("MusiConGen model has no LoRA parametrizations to save")
    torch.save(state, path / "adapter.pt")
    metadata = {
        "format": "arrietty-musicon-gen-parametrization-v1",
        "architecture": asdict(ARCHITECTURE),
        "rank": rank,
        "alpha": alpha,
        "dropout": 0.0,
        "base_revision": base_revision,
        "targets": sorted({key.split(".parametrization.", 1)[0] for key in state}),
    }
    (path / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def _load_adapter_metadata(path: Path) -> dict[str, Any]:
    root = path.parent if path.is_file() else path
    metadata_path = root / "adapter_config.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid MusiConGen adapter metadata: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ConfigError(f"Invalid MusiConGen adapter metadata: {metadata_path}")
    return metadata


def load_musicon_gen_adapter(
    model: nn.Module,
    path: Path,
    *,
    expected_base_revision: str | None = None,
) -> list[str]:
    adapter_file = path if path.is_file() else path / "adapter.pt"
    if not adapter_file.is_file():
        raise ConfigError(f"MusiConGen adapter not found: {adapter_file}")
    metadata = _load_adapter_metadata(path)
    expected_targets = sorted(name for name, _index, _adapter in iter_lora_parametrizations(model))
    observed_architecture = metadata.get("architecture")
    expected_architecture = json.loads(json.dumps(asdict(ARCHITECTURE)))
    if metadata.get("format") != "arrietty-musicon-gen-parametrization-v1":
        raise ConfigError("Unsupported MusiConGen adapter format")
    if observed_architecture != expected_architecture:
        raise ConfigError("MusiConGen adapter architecture does not match this runtime")
    if metadata.get("targets") != expected_targets:
        raise ConfigError("MusiConGen adapter targets do not exactly match the injected parametrizations")
    adapters = [adapter for _name, _index, adapter in iter_lora_parametrizations(model)]
    ranks = {adapter.rank for adapter in adapters}
    alphas = {adapter.alpha for adapter in adapters}
    if ranks != {metadata.get("rank")} or alphas != {metadata.get("alpha")} or metadata.get("dropout") != 0.0:
        raise ConfigError("MusiConGen adapter hyperparameters do not match the injected parametrizations")
    if expected_base_revision is not None and metadata.get("base_revision") != expected_base_revision:
        raise ConfigError("MusiConGen adapter base revision does not match the verified checkpoint")
    state: dict[str, torch.Tensor] = torch.load(adapter_file, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ConfigError("MusiConGen adapter payload must be a tensor-only state dictionary")
    loaded: list[str] = []
    expected: set[str] = set()
    for name, index, adapter in iter_lora_parametrizations(model):
        key_a = f"{name}.parametrization.{index}.lora_A"
        key_b = f"{name}.parametrization.{index}.lora_B"
        expected.update((key_a, key_b))
        if key_a not in state or key_b not in state:
            continue
        if state[key_a].shape != adapter.lora_A.shape or state[key_b].shape != adapter.lora_B.shape:
            raise ConfigError(f"MusiConGen adapter shape mismatch at {name}")
        with torch.no_grad():
            adapter.lora_A.copy_(state[key_a])
            adapter.lora_B.copy_(state[key_b])
        loaded.append(name)
    unexpected = sorted(set(state) - expected)
    missing = sorted(expected - set(state))
    if unexpected or missing:
        raise ConfigError(
            "MusiConGen adapter does not exactly match the injected parametrizations. "
            f"Missing={missing[:4]}, unexpected={unexpected[:4]}"
        )
    return loaded


def validate_musicon_gen_model(model: Any) -> dict[str, Any]:
    lm = getattr(model, "lm", model)
    compression = getattr(model, "compression_model", None)
    blocks = getattr(getattr(lm, "transformer", None), "layers", ())
    hidden_size = int(getattr(lm, "dim", 0))
    conditioners = getattr(getattr(lm, "condition_provider", None), "conditioners", {})
    chord = conditioners["chord"] if "chord" in conditioners else None
    beat = conditioners["beat"] if "beat" in conditioners else None
    chord_bins = int(getattr(getattr(chord, "output_proj", None), "in_features", 0))
    beat_bins = int(getattr(getattr(beat, "output_proj", None), "in_features", 0))
    fuser = getattr(lm, "fuser", None)
    fuse2cond = getattr(fuser, "fuse2cond", {})
    sum_conditions = set(fuse2cond.get("sum", ()))
    prepend_conditions = set(fuse2cond.get("prepend", ()))
    target_modules_ready = True
    for layer_index in LORA_LAYERS:
        if layer_index >= len(blocks):
            target_modules_ready = False
            break
        block = blocks[layer_index]
        weights = (
            getattr(getattr(block, "self_attn", None), "in_proj_weight", None),
            getattr(getattr(getattr(block, "self_attn", None), "out_proj", None), "weight", None),
            getattr(getattr(block, "linear1", None), "weight", None),
            getattr(getattr(block, "linear2", None), "weight", None),
        )
        if not all(isinstance(weight, nn.Parameter) and weight.ndim == 2 for weight in weights):
            target_modules_ready = False
            break
        if weights[0].shape[0] != 3 * weights[0].shape[1]:
            target_modules_ready = False
            break
    observed = {
        "decoder_layers": len(blocks),
        "hidden_size": hidden_size,
        "codebooks": int(getattr(compression, "num_codebooks", 0)),
        "codebook_size": int(getattr(compression, "cardinality", 0)),
        "frame_rate": int(getattr(compression, "frame_rate", 0)),
        "chord_bins": chord_bins,
        "beat_bins": beat_bins,
        "in_attention": bool(getattr(fuser, "in_attn", False)),
        "sum_conditions": sum_conditions,
        "prepend_conditions": prepend_conditions,
        "lora_targets_ready": target_modules_ready,
    }
    expected = {
        "decoder_layers": ARCHITECTURE.decoder_layers,
        "hidden_size": ARCHITECTURE.hidden_size,
        "codebooks": ARCHITECTURE.codebooks,
        "codebook_size": ARCHITECTURE.codebook_size,
        "frame_rate": ARCHITECTURE.frame_rate,
        "chord_bins": ARCHITECTURE.chord_bins,
        "beat_bins": 1,
        "in_attention": True,
        "sum_conditions": {"chord", "beat"},
        "prepend_conditions": {"chord", "description"},
        "lora_targets_ready": True,
    }
    mismatches = {key: (expected[key], observed[key]) for key in expected if expected[key] != observed[key]}
    if mismatches:
        raise ConfigError(f"MusiConGen checkpoint architecture mismatch: {mismatches}")
    return observed
