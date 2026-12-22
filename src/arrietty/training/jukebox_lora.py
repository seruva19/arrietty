from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch import nn
from torch.nn.utils import parametrize

from arrietty.config_base import ConfigError
from arrietty.assets.jukebox import SOURCE_REVISION, WEIGHTS_TERMS


LORA_LAYERS = tuple(range(0, 72, 4))
LORA_COMPONENTS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
ADAPTER_FORMAT = "arrietty-jukebox-conv1d-parametrization-v1"


@dataclass(frozen=True, slots=True)
class JukeboxArchitecture:
    variant: str = "1b_lyrics"
    level: int = 2
    context_tokens: int = 6144
    prior_width: int = 2048
    prior_depth: int = 72
    heads: int = 2
    attention_order: int = 12
    blocks: int = 64
    lyric_tokens: int = 384
    lyric_vocabulary: int = 79
    music_vocabulary: int = 2048
    vq_levels: int = 3
    sample_rate: int = 44_100
    raw_to_tokens: int = 128
    lora_layers: tuple[int, ...] = LORA_LAYERS
    lora_components: tuple[str, ...] = LORA_COMPONENTS


ARCHITECTURE = JukeboxArchitecture()


class Conv1DLoRAParametrization(nn.Module):
    """LoRA delta for Jukebox ``Conv1D.w`` tensors stored as [in, out]."""

    def __init__(self, in_features: int, out_features: int, *, rank: int, alpha: int) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(in_features, rank, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        delta = (self.lora_A @ self.lora_B) * self.scaling
        return weight + delta.to(device=weight.device, dtype=weight.dtype)


def _transformer_blocks(model: nn.Module):
    top_prior = getattr(model, "prior", model)
    transformer = getattr(top_prior, "transformer", None)
    blocks = getattr(transformer, "_attn_mods", None)
    if blocks is None:
        raise ConfigError("Jukebox 1b_lyrics prior has no prior.transformer._attn_mods")
    return blocks


def _resolve_component(block: nn.Module, component: str) -> nn.Module:
    module = block
    for segment in component.split("."):
        module = getattr(module, segment, None)
        if module is None:
            raise ConfigError(f"Jukebox LoRA component is missing: {component}")
    return module


def _register_conv1d(module: nn.Module, *, rank: int, alpha: int) -> None:
    weight = getattr(module, "w", None)
    if not isinstance(weight, nn.Parameter) or weight.ndim != 2:
        raise ConfigError(f"Jukebox LoRA target {type(module).__name__}.w is not a 2-D Parameter")
    if parametrize.is_parametrized(module, "w"):
        raise ConfigError("Jukebox Conv1D.w already has a parametrization")
    weight.requires_grad_(False)
    adapter = Conv1DLoRAParametrization(weight.shape[0], weight.shape[1], rank=rank, alpha=alpha)
    adapter.to(device=weight.device)
    parametrize.register_parametrization(module, "w", adapter)


def apply_jukebox_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: int = 16,
    layers: tuple[int, ...] = LORA_LAYERS,
) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = _transformer_blocks(model)
    if len(blocks) != ARCHITECTURE.prior_depth:
        raise ConfigError("Jukebox requires the 72-layer 1b_lyrics top prior")
    targets: list[str] = []
    for layer_index in layers:
        if layer_index < 0 or layer_index >= len(blocks):
            raise ConfigError(f"Jukebox LoRA layer is out of range: {layer_index}")
        for component in LORA_COMPONENTS:
            _register_conv1d(_resolve_component(blocks[layer_index], component), rank=rank, alpha=alpha)
            targets.append(f"prior.transformer._attn_mods.{layer_index}.{component}.w")
    return targets


def iter_jukebox_lora(model: nn.Module) -> Iterator[tuple[str, Conv1DLoRAParametrization]]:
    for module_name, module in model.named_modules():
        parametrizations = getattr(module, "parametrizations", None)
        weights = getattr(parametrizations, "w", ()) if parametrizations is not None else ()
        for adapter in weights:
            if isinstance(adapter, Conv1DLoRAParametrization):
                name = module_name
                if not name.startswith("prior."):
                    name = f"prior.{name}"
                yield f"{name}.w", adapter


def jukebox_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, adapter in iter_jukebox_lora(model):
        state[f"{name}.lora_A"] = adapter.lora_A.detach().cpu().contiguous()
        state[f"{name}.lora_B"] = adapter.lora_B.detach().cpu().contiguous()
    return state


def save_jukebox_adapter(
    model: nn.Module,
    path: Path,
    *,
    rank: int,
    alpha: int,
    base_sha256: str,
) -> Path:
    if len(base_sha256) != 64:
        raise ConfigError("Jukebox adapter requires the verified base checkpoint SHA-256")
    state = jukebox_lora_state_dict(model)
    if not state:
        raise ConfigError("Jukebox model has no LoRA parametrizations to save")
    path.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    save_file(state, str(path / "adapter_model.safetensors"), metadata={"format": ADAPTER_FORMAT})
    targets = sorted(key.removesuffix(".lora_A") for key in state if key.endswith(".lora_A"))
    metadata = {
        "format": ADAPTER_FORMAT,
        "source_revision": SOURCE_REVISION,
        "base_variant": ARCHITECTURE.variant,
        "base_checkpoint_sha256": base_sha256,
        "architecture": asdict(ARCHITECTURE),
        "cache_format": "arrietty-jukebox-vq-level2-v1",
        "rank": rank,
        "alpha": alpha,
        "dropout": 0.0,
        "targets": targets,
        "terms": WEIGHTS_TERMS,
        "non_commercial": True,
    }
    (path / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def load_jukebox_adapter(
    model: nn.Module,
    path: Path,
    *,
    expected_base_sha256: str,
) -> list[str]:
    root = path.parent if path.is_file() else path
    adapter_path = path if path.is_file() else root / "adapter_model.safetensors"
    try:
        metadata = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError("Invalid Jukebox adapter metadata") from exc
    adapters = dict(iter_jukebox_lora(model))
    expected_targets = sorted(adapters)
    expected_architecture = json.loads(json.dumps(asdict(ARCHITECTURE)))
    exact = {
        "format": ADAPTER_FORMAT,
        "source_revision": SOURCE_REVISION,
        "base_variant": ARCHITECTURE.variant,
        "base_checkpoint_sha256": expected_base_sha256,
        "architecture": expected_architecture,
        "cache_format": "arrietty-jukebox-vq-level2-v1",
        "dropout": 0.0,
        "targets": expected_targets,
        "terms": WEIGHTS_TERMS,
        "non_commercial": True,
    }
    mismatches = {key: (value, metadata.get(key)) for key, value in exact.items() if metadata.get(key) != value}
    ranks = {adapter.rank for adapter in adapters.values()}
    alphas = {adapter.alpha for adapter in adapters.values()}
    if ranks != {metadata.get("rank")} or alphas != {metadata.get("alpha")}:
        mismatches["hyperparameters"] = ((ranks, alphas), (metadata.get("rank"), metadata.get("alpha")))
    if mismatches:
        raise ConfigError(f"Jukebox adapter metadata mismatch: {mismatches}")
    from safetensors.torch import load_file

    state = load_file(str(adapter_path), device="cpu")
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ConfigError("Jukebox adapter payload must be a tensor-only state dictionary")
    expected_keys = {f"{name}.{suffix}" for name in adapters for suffix in ("lora_A", "lora_B")}
    if set(state) != expected_keys:
        raise ConfigError("Jukebox adapter tensors do not exactly match metadata targets")
    for name, adapter in adapters.items():
        for suffix in ("lora_A", "lora_B"):
            source = state[f"{name}.{suffix}"]
            target = getattr(adapter, suffix)
            if source.shape != target.shape:
                raise ConfigError(f"Jukebox adapter shape mismatch at {name}.{suffix}")
            with torch.no_grad():
                target.copy_(source)
    return expected_targets


def validate_jukebox_model(model: nn.Module) -> dict[str, Any]:
    blocks = _transformer_blocks(model)
    mismatches: dict[str, Any] = {}
    if len(blocks) != ARCHITECTURE.prior_depth:
        mismatches["prior_depth"] = (ARCHITECTURE.prior_depth, len(blocks))
    for index, block in enumerate(blocks):
        for component in LORA_COMPONENTS:
            module = _resolve_component(block, component)
            weight = getattr(module, "w", None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                mismatches[f"layer_{index}.{component}"] = "missing 2-D Conv1D.w"
    if int(getattr(model, "level", -1)) != ARCHITECTURE.level:
        mismatches["level"] = (ARCHITECTURE.level, getattr(model, "level", None))
    if int(getattr(model, "n_ctx", -1)) != ARCHITECTURE.context_tokens:
        mismatches["context_tokens"] = (ARCHITECTURE.context_tokens, getattr(model, "n_ctx", None))
    prior = getattr(model, "prior", None)
    if int(getattr(prior, "width", ARCHITECTURE.prior_width)) != ARCHITECTURE.prior_width:
        mismatches["prior_width"] = ARCHITECTURE.prior_width
    if mismatches:
        raise ConfigError(f"Jukebox 1b_lyrics architecture mismatch: {mismatches}")
    return {"prior_depth": len(blocks), "targets": len(LORA_LAYERS) * len(LORA_COMPONENTS)}
