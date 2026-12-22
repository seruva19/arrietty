"""Directional concept slider training (-1 ... 0 ... +1) over native PEFT adapters."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F

from arrietty.config_base import ConfigError
from arrietty.training import flow_losses, peft_native


@dataclass(frozen=True, slots=True)
class SliderContrastPair:
    positive_prompt: str
    negative_prompt: str
    neutral_anchor: str = ""
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.positive_prompt.strip() or not self.negative_prompt.strip():
            raise ConfigError("Slider contrast pair requires non-empty positive and negative prompts")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ConfigError("Slider contrast pair weight must be finite and positive")


@dataclass(frozen=True, slots=True)
class SliderConfig:
    rank: int = 8
    alpha: float = 8.0
    adapter_kind: str = "lora"
    target_scale: float = 1.0
    dop_weight: float = 0.5
    learning_rate: float = 1.0
    weight_decay: float = 0.01
    optimizer_type: str = "prodigy"
    steps: int = 100
    min_snr_gamma: float = 0.0
    dropout: float = 0.0
    use_rslora: bool = True
    latent_source: str = "base_rollout"
    rollout_steps: int = 3
    min_delta_norm_check: float = 0.0

    def __post_init__(self) -> None:
        if type(self.rank) is not int or not 1 <= self.rank <= 64:
            raise ConfigError("Slider rank must be an integer in [1, 64]")
        if self.adapter_kind not in ("lora", "dora_rows"):
            raise ConfigError("Slider adapter_kind must be 'lora' or 'dora_rows'")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ConfigError("Slider alpha must be finite and positive")
        if not math.isfinite(self.target_scale) or not 0.0 < abs(self.target_scale) <= 4.0:
            raise ConfigError("Slider target_scale must be non-zero within [-4.0, 4.0]")
        if not math.isfinite(self.dop_weight) or self.dop_weight < 0:
            raise ConfigError("Slider dop_weight must be finite and non-negative")
        if self.optimizer_type not in ("adamw", "prodigy", "muon", "came"):
            raise ConfigError(f"Unsupported slider optimizer_type: {self.optimizer_type}")
        if type(self.steps) is not int or self.steps < 1:
            raise ConfigError("Slider steps must be >= 1")
        if type(self.use_rslora) is not bool:
            raise ConfigError("Slider use_rslora must be boolean")
        if self.latent_source not in ("paired_latents", "base_rollout", "noise_legacy"):
            raise ConfigError("Slider latent_source must be 'paired_latents', 'base_rollout', or 'noise_legacy'")
        if type(self.rollout_steps) is not int or not 1 <= self.rollout_steps <= 16:
            raise ConfigError("Slider rollout_steps must be an integer in [1, 16]")
        if not math.isfinite(self.min_delta_norm_check) or self.min_delta_norm_check < 0.0:
            raise ConfigError("Slider min_delta_norm_check must be finite and non-negative")


def sample_on_manifold_latent(
    model: nn.Module,
    predict_fn: Callable[[torch.Tensor, torch.Tensor, Any], torch.Tensor],
    *,
    latent_shape: tuple[int, ...],
    t: torch.Tensor,
    cond: Any,
    latent_source: str = "base_rollout",
    rollout_steps: int = 3,
    clean_latent: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample an on-manifold latent ``x_t`` for rectified-flow slider training.

    Avoids training on out-of-distribution pure Gaussian noise at intermediate ``t``:
    - ``paired_latents``: interpolates real audio latent ``(1 - t) * x_0 + t * eps``;
    - ``base_rollout``: integrates ``rollout_steps`` (2-4) frozen base ODE steps from ``t=1``
      down to the sampled ``t`` so ``x_t`` lies on the base model's music manifold;
    - ``noise_legacy``: legacy Gaussian noise fallback for ablation tests.
    """
    eps = torch.randn(latent_shape, device=device, generator=generator)
    t_view = t.to(device=device, dtype=eps.dtype).reshape((-1,) + (1,) * (eps.ndim - 1))

    if latent_source == "noise_legacy":
        return eps

    if latent_source == "paired_latents":
        if clean_latent is None:
            raise ConfigError("latent_source='paired_latents' requires paired_latents or base_latents")
        x0 = clean_latent.to(device=device, dtype=eps.dtype)
        if x0.shape != eps.shape:
            x0 = x0.expand_as(eps)
        return (1.0 - t_view) * x0 + t_view * eps

    if latent_source == "base_rollout":
        # Integrate from t=1.0 -> sampled target t using frozen base model ODE steps.
        x = eps
        n_steps = max(1, int(rollout_steps))
        t_cur = torch.ones_like(t, device=device, dtype=eps.dtype)
        t_target = t.to(device=device, dtype=eps.dtype)
        dt_vec = (t_target - t_cur) / float(n_steps)
        dt_view = dt_vec.reshape((-1,) + (1,) * (eps.ndim - 1))
        with torch.no_grad(), peft_native.adapters_disabled(model):
            for _ in range(n_steps):
                v = predict_fn(x, t_cur, cond).detach().to(dtype=eps.dtype)
                x = x + dt_view * v
                t_cur = t_cur + dt_vec
        return x.detach()

    raise ConfigError(f"Unsupported slider latent_source: {latent_source}")


def slider_velocity_loss(
    model: nn.Module,
    predict_fn: Callable[[torch.Tensor, torch.Tensor, Any], torch.Tensor],
    *,
    x_t: torch.Tensor,
    t: torch.Tensor,
    pos_cond: Any,
    neg_cond: Any,
    neutral_cond: Any,
    target_scale: float = 1.0,
    dop_weight: float = 0.5,
    min_snr_gamma: float = 0.0,
    neutral_anchor_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute directional slider loss with neutral DOP preservation anchor.

    Target velocity under the frozen base model:
        ``v_target = v_neutral + target_scale * (v_pos - v_neg)``
    Active adapter matches ``v_target`` at ``neutral_cond``, while an optional
    DOP anchor preserves base behavior when queried with opposite/neutral scale.
    """
    with torch.no_grad(), peft_native.adapters_disabled(model):
        v_pos = predict_fn(x_t, t, pos_cond).detach().float()
        v_neg = predict_fn(x_t, t, neg_cond).detach().float()
        v_neutral = predict_fn(x_t, t, neutral_cond).detach().float()

    v_target = v_neutral + float(target_scale) * (v_pos - v_neg)
    v_pred = predict_fn(x_t, t, neutral_cond).float()
    dir_loss = F.mse_loss(v_pred, v_target)
    if min_snr_gamma > 0:
        dir_loss = flow_losses.apply_min_snr_weight(dir_loss, t, min_snr_gamma)

    dop_loss = dir_loss.new_zeros(())
    if dop_weight > 0 and neutral_anchor_weight > 0 and neg_cond is not neutral_cond:
        # Preserve opposite-side behavior without contradicting dir_loss when neutral==neg.
        v_neg_active = predict_fn(x_t, t, neg_cond).float()
        dop_loss = F.mse_loss(v_neg_active, v_neg)

    total = dir_loss + float(dop_weight) * float(neutral_anchor_weight) * dop_loss
    delta_norm = float((v_pred.detach() - v_neutral).norm().cpu())
    target_delta_norm = float((v_target - v_neutral).norm().cpu())
    metrics = {
        "slider_dir_loss": float(dir_loss.detach().cpu()),
        "slider_dop_loss": float(dop_loss.detach().cpu()),
        "slider_total_loss": float(total.detach().cpu()),
        "slider_delta_norm": delta_norm,
        "slider_target_delta_norm": target_delta_norm,
    }
    return total, metrics


def train_slider_adapter(
    model: nn.Module,
    predict_fn: Callable[[torch.Tensor, torch.Tensor, Any], torch.Tensor],
    pairs: list[SliderContrastPair],
    config: SliderConfig,
    *,
    encode_prompt: Callable[[str], Any],
    latent_shape: tuple[int, ...],
    target_modules: list[str],
    paired_latents: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    base_latents: list[torch.Tensor] | None = None,
    output_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a compact bidirectional slider adapter over contrastive prompt pairs and on-manifold latents."""
    from arrietty.training import lora_utils

    if not pairs:
        raise ConfigError("train_slider_adapter requires at least one SliderContrastPair")
    effective_source = config.latent_source
    if paired_latents or base_latents:
        if effective_source == "base_rollout":
            effective_source = "paired_latents"
    elif effective_source == "paired_latents":
        raise ConfigError("SliderConfig(latent_source='paired_latents') requires paired_latents or base_latents")

    model.requires_grad_(False)
    lora_spec = type(
        "_SliderLora",
        (),
        {
            "rank": config.rank,
            "alpha": config.alpha,
            "dropout": config.dropout,
            "bias": "none",
            "adapter_kind": "dora" if config.adapter_kind == "dora_rows" else "lora",
            "use_rslora": config.use_rslora,
            "init_mode": "default",
            "block_scope": "all",
        },
    )()
    matched = peft_native.apply_adapters(
        model,
        lora_spec,
        peft_native.AdapterPolicy(adapter_type=config.adapter_kind, b_lora_preset="full"),
        target_modules,
    )
    if not matched:
        raise ConfigError("No modules matched target_modules for slider training")

    opt_kwargs: dict[str, Any] = {}
    if config.optimizer_type == "prodigy":
        target_step = 0.025 if config.steps <= 60 else 0.005
        opt_kwargs["d0"] = max(1e-4, min(1.0, target_step / max(float(config.learning_rate), 1e-4)))
        opt_kwargs["use_bias_correction"] = True
        opt_kwargs["safeguard_warmup"] = True
    opt = lora_utils.build_sota_optimizer(
        model,
        config.optimizer_type,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        **opt_kwargs,
    )
    decay_start = max(1, int(config.steps * 0.7))
    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: 1.0
            if s < decay_start
            else max(0.2, 1.0 - 0.8 * ((s - decay_start) / max(1, config.steps - decay_start))),
        )
        if config.optimizer_type == "prodigy" and config.steps > 4
        else None
    )
    encoded = [
        (
            encode_prompt(p.positive_prompt),
            encode_prompt(p.negative_prompt),
            encode_prompt(p.neutral_anchor or p.negative_prompt),
            float(p.weight),
        )
        for p in pairs
    ]

    gen = torch.Generator(device=device).manual_seed(seed)
    history: list[dict[str, float]] = []
    for step in range(config.steps):
        pos_c, neg_c, neu_c, weight = encoded[step % len(encoded)]
        t = torch.rand((latent_shape[0],), device=device, generator=gen).clamp(0.05, 0.95)
        clean_x0: torch.Tensor | None = None
        pair_dir_loss = None
        if paired_latents:
            x_pos, x_neg = paired_latents[step % len(paired_latents)]
            clean_x0 = 0.5 * (x_pos.to(device=device, dtype=torch.float32) + x_neg.to(device=device, dtype=torch.float32))
            if clean_x0.ndim < len(latent_shape):
                clean_x0 = clean_x0.unsqueeze(0)
        elif base_latents:
            clean_x0 = base_latents[step % len(base_latents)].to(device=device, dtype=torch.float32)
            if clean_x0.ndim < len(latent_shape):
                clean_x0 = clean_x0.unsqueeze(0)

        x_t = sample_on_manifold_latent(
            model,
            predict_fn,
            latent_shape=latent_shape,
            t=t,
            cond=neu_c,
            latent_source=effective_source,
            rollout_steps=config.rollout_steps,
            clean_latent=clean_x0,
            device=device,
            generator=gen,
        )
        opt.zero_grad()
        loss, metrics = slider_velocity_loss(
            model,
            predict_fn,
            x_t=x_t,
            t=t,
            pos_cond=pos_c,
            neg_cond=neg_c,
            neutral_cond=neu_c,
            target_scale=config.target_scale,
            dop_weight=config.dop_weight,
            min_snr_gamma=config.min_snr_gamma,
        )
        if paired_latents:
            # Explicit paired real-latent contrastive steering: v(x_t, neu) -> v_base + target_scale * (x_neg - x_pos)
            # (rectified flow target velocity points from x_0 to noise: v = eps - x_0 => delta_v = -(x_pos - x_neg)).
            x_pos, x_neg = paired_latents[step % len(paired_latents)]
            xp = x_pos.to(device=device, dtype=torch.float32)
            xn = x_neg.to(device=device, dtype=torch.float32)
            if xp.ndim < len(latent_shape):
                xp = xp.unsqueeze(0)
            if xn.ndim < len(latent_shape):
                xn = xn.unsqueeze(0)
            with torch.no_grad(), peft_native.adapters_disabled(model):
                v_base_pair = predict_fn(x_t, t, neu_c).detach().float()
            v_pair_target = v_base_pair + float(config.target_scale) * (xn - xp)
            v_pair_pred = predict_fn(x_t, t, neu_c).float()
            pair_dir_loss = F.mse_loss(v_pair_pred, v_pair_target)
            loss = 0.5 * loss + 0.5 * pair_dir_loss
            metrics["slider_paired_latent_loss"] = float(pair_dir_loss.detach().cpu())
            metrics["slider_total_loss"] = float(loss.detach().cpu())
        (loss * weight).backward()
        torch.nn.utils.clip_grad_norm_(lora_utils.iter_trainable_parameters(model), 5.0)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        history.append(metrics)

    # Remeasure the trained adapter post-optimization on fixed calibration inputs so even 1-step runs
    # evaluate the actual updated weights rather than pre-update step predictions.
    cal_gen = torch.Generator(device=device).manual_seed(seed + 7919)
    cal_deltas: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for idx in range(min(3, len(encoded))):
                _pos_c, _neg_c, neu_c, _w = encoded[idx]
                t_cal = torch.full((latent_shape[0],), 0.5, device=device)
                clean_cal: torch.Tensor | None = None
                if paired_latents:
                    xp, xn = paired_latents[idx % len(paired_latents)]
                    clean_cal = 0.5 * (xp.to(device=device, dtype=torch.float32) + xn.to(device=device, dtype=torch.float32))
                elif base_latents:
                    clean_cal = base_latents[idx % len(base_latents)].to(device=device, dtype=torch.float32)
                if clean_cal is not None and clean_cal.ndim < len(latent_shape):
                    clean_cal = clean_cal.unsqueeze(0)
                x_cal = sample_on_manifold_latent(
                    model,
                    predict_fn,
                    latent_shape=latent_shape,
                    t=t_cal,
                    cond=neu_c,
                    latent_source=effective_source,
                    rollout_steps=config.rollout_steps,
                    clean_latent=clean_cal,
                    device=device,
                    generator=cal_gen,
                )
                with peft_native.adapters_disabled(model):
                    v_base_cal = predict_fn(x_cal, t_cal, neu_c).float()
                v_adapted_cal = predict_fn(x_cal, t_cal, neu_c).float()
                cal_deltas.append(float((v_adapted_cal - v_base_cal).pow(2).mean().sqrt().item()))
    finally:
        model.train(was_training)
    final_delta_norm = float(sum(cal_deltas) / max(1, len(cal_deltas)))
    calibration_ok = (
        True if config.min_delta_norm_check <= 0.0 else (final_delta_norm >= config.min_delta_norm_check)
    )
    metadata = {
        "format": "arrietty-native-v1",
        "slider_directional": True,
        "scale_range": [-4.0, 4.0],
        "rank": config.rank,
        "alpha": config.alpha,
        "use_rslora": config.use_rslora,
        "latent_source": effective_source,
        "adapter_kind": config.adapter_kind,
        "target_modules": matched,
        "final_delta_norm": final_delta_norm,
        "amplitude_calibration_ok": calibration_ok,
        "config": asdict(config),
    }
    saved_dir: str | None = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(lora_utils.lora_state_dict(model), out / "lora.pt")
        (out / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        saved_dir = str(out)

    return {
        "matched_modules": matched,
        "history": history,
        "initial_loss": history[0]["slider_total_loss"],
        "final_loss": history[-1]["slider_total_loss"],
        "final_delta_norm": final_delta_norm,
        "amplitude_calibration_ok": calibration_ok,
        "latent_source": effective_source,
        "metadata": metadata,
        "output_dir": saved_dir,
    }
