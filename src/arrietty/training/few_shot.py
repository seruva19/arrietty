"""Few-shot preset resolution, dataset checks and adapter diagnostics."""

import math
from collections.abc import Mapping
from pathlib import Path

import torch

from arrietty.config_base import ConfigError
from arrietty.configs.few_shot import FEW_SHOT_PRESETS, FewShotPolicy, validate_nonnegative
from arrietty.training.lora_pro import active_lora_factors


def resolve_few_shot_preset(preset_name, *, track_count=None, overrides=None):
    policy = FewShotPolicy(preset=preset_name)
    if policy.preset == "none":
        return {"preset": "none", "enabled": False}
    defaults = FEW_SHOT_PRESETS[preset_name]
    low, high = defaults["min_tracks"], defaults["max_tracks"]
    if track_count is not None and (type(track_count) is not int or not low <= track_count <= high):
        raise ConfigError(f"{preset_name} requires {low} to {high} tracks")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ConfigError("Few-shot overrides must be a mapping")
    result = {**defaults, **(overrides or {}), "preset": preset_name, "enabled": True}
    result.setdefault("epochs", result["max_epochs"])
    validate_nonnegative("max_safe_crop_seconds", result["max_safe_crop_seconds"])
    crop = result.get("max_crop_seconds", 0)
    if type(crop) in (int, float) and crop == 0:
        crop = result["max_safe_crop_seconds"]
    validate_nonnegative("max_crop_seconds", crop)
    result["max_crop_seconds"] = crop
    return result


def validate_few_shot_vram_guard(track_durations_sec, *, vram_budget_gb, max_crop_seconds,
                                 base_vram_gb=6.0, vram_gb_per_second=0.25):
    for key, value in (("vram_budget_gb", vram_budget_gb), ("max_crop_seconds", max_crop_seconds),
                       ("base_vram_gb", base_vram_gb), ("vram_gb_per_second", vram_gb_per_second)):
        validate_nonnegative(key, value)
    longest = 0.0
    for duration in track_durations_sec:
        validate_nonnegative("Track duration", duration)
        if duration == 0:
            raise ConfigError("Track durations must be positive")
        longest = max(longest, duration)
    if not longest:
        raise ConfigError("Expected at least one track duration")
    peak = base_vram_gb + longest * vram_gb_per_second
    if max_crop_seconds and longest > max_crop_seconds:
        raise ConfigError(f"Longest track ({longest:g}s) exceeds the {max_crop_seconds:g}s crop limit")
    if vram_budget_gb and peak > vram_budget_gb:
        raise ConfigError(f"Estimated peak VRAM ({peak:g} GB) exceeds the {vram_budget_gb:g} GB budget")
    return {"max_duration_sec": longest, "estimated_peak_vram_gb": peak}


_AR_BRANCHES = {"ar", "stage1", "stage_1", "llm", "backbone", "text_lm", "lm", "ar_model"}


def apply_ar_branch_freeze(model, *, backend: str, enabled: bool) -> dict[str, int]:
    if type(enabled) is not bool or (enabled and backend not in ("yue2", "heartlib")):
        raise ConfigError("AR freezing requires a boolean switch and supports only yue2 and heartlib")
    targets = []
    remaining = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if enabled and _AR_BRANCHES.intersection(name.lower().split(".")):
            targets.append(param)
        else:
            remaining += param.numel()
    frozen = sum(p.numel() for p in targets)
    if enabled and (not frozen or not remaining):
        raise ConfigError("Expected trainable parameters both inside and outside the AR branch")
    for param in targets:
        param.requires_grad_(False)
        param.grad = None
    return {"frozen_params": frozen, "remaining_trainable_params": remaining}


def run_vocal_separation_prestep(audio_paths, *, separator_fn, enabled: bool):
    if type(enabled) is not bool:
        raise ConfigError("Vocal separation switch must be boolean")
    if not enabled:
        return []
    if not callable(separator_fn):
        raise ConfigError("Vocal separation requires a callable separator")
    stems = []
    for path in audio_paths:
        result = separator_fn(path)
        try:
            stem = Path(result)
            valid = stem.is_file()
        except (TypeError, ValueError, OSError) as exc:
            raise ConfigError("Invalid vocal stem path") from exc
        if not valid:
            raise ConfigError(f"Expected a vocal stem file at {stem}")
        stems.append(stem)
    return stems


def _spectral_metrics(delta, top_k):
    if delta.ndim != 2 or not delta.numel() or not torch.isfinite(delta).all():
        raise ConfigError("Expected a finite adapter delta matrix")
    singular = torch.linalg.svdvals(delta)
    nonzero = singular[singular > 0].double()
    effective_rank = ratio = 0.0
    if nonzero.numel():
        # Entropy of normalized singular values, energy from squared values.
        probabilities = nonzero / nonzero.sum()
        effective_rank = math.exp(-(probabilities * probabilities.log()).sum().item())
        energy = nonzero.square()
        ratio = (energy[:top_k].sum() / energy.sum()).item()
    return dict(spectral_norm=singular[0].item(), frobenius_norm=nonzero.norm().item(),
                effective_rank=effective_rank, top_k_energy_ratio=ratio)


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def compute_delta_w_spectral_diagnostics(model, *, top_k: int = 4):
    if type(top_k) is not int or top_k < 1:
        raise ConfigError("top_k must be a positive integer")
    layers = {}
    for name, module in model.named_modules():
        if callable(getattr(module, "compute_delta_weight", None)):
            delta = module.compute_delta_weight().to(device="cpu", dtype=torch.float32)
        elif hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            a, b, scale = active_lora_factors(module)
            delta = (b.cpu().float() @ a.cpu().float()) * scale
        else:
            continue
        layers[name] = _spectral_metrics(delta, top_k)
    metrics = layers.values()
    count = len(layers)
    return dict(
        layers=layers, layer_count=count,
        max_spectral_norm=max((m["spectral_norm"] for m in metrics), default=0.0),
        mean_effective_rank=sum(m["effective_rank"] for m in metrics) / max(count, 1),
        total_frobenius_norm=math.hypot(*(m["frobenius_norm"] for m in metrics)),
        mean_top_k_energy_ratio=sum(m["top_k_energy_ratio"] for m in metrics) / max(count, 1),
    )
