"""On-policy Flow-GRPO, MixGRPO and TempFlow-GRPO steps for rectified-flow audio/music denoisers."""

from __future__ import annotations

import inspect
import math
from contextlib import nullcontext
from typing import Any, Callable

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from arrietty.config_base import ConfigError
from arrietty.training.peft_native import adapters_disabled
from arrietty.training.preference_io import score_for_preference
from arrietty.training.preference_losses import clipped_policy_loss, group_advantages


def _default_sde_drift(x: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return x + (2 - t) * v


def _default_sde_shift(dt: torch.Tensor, t: torch.Tensor, delta_v: torch.Tensor) -> torch.Tensor:
    return dt * (2 - t) * delta_v


def _default_sde_variance(t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    return -2 * t * dt


def _hybrid_mix_rollout(
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: torch.Tensor,
    *,
    steps: int,
    window_start: int,
    window_end: int,
    ode_solver: str = "euler",
    drift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_drift,
    variance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_variance,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Run deterministic ODE outside [window_start, window_end) and stochastic SDE inside the window."""
    if ode_solver not in ("euler", "midpoint"):
        raise ConfigError(f"MixGRPO ode_solver must be 'euler' or 'midpoint', got {ode_solver!r}")
    x = noise.float()
    ts = torch.linspace(1.0, 0.0, steps + 1, device=noise.device, dtype=torch.float32)
    window_transitions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx in range(steps):
        t = ts[idx]
        u = ts[idx + 1]
        dt = u - t
        v = velocity(x, t).float()
        in_window = window_start <= idx < window_end and float(u) > 0.0
        if in_window:
            var = variance_fn(t, dt).clamp_min(1e-8)
            eps = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
            nxt = x + dt * drift_fn(x, t, v) + torch.sqrt(var) * eps
            window_transitions.append((x.detach(), t.detach(), v.detach(), nxt.detach(), dt.detach()))
            x = nxt
        else:
            if ode_solver == "midpoint":
                v_mid = velocity(x + 0.5 * dt * v, t + 0.5 * dt).float()
                x = x + dt * v_mid
            else:
                x = x + dt * v
    return x, window_transitions


def _group_diversity_penalty(embeddings: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Differentiable cosine dispersion penalty discouraging group diversity collapse."""
    if embeddings.shape[0] < 2:
        zero = embeddings.sum() * 0.0
        return zero, 0.0
    flat = F.normalize(embeddings.float().reshape(embeddings.shape[0], -1), dim=-1, eps=1e-8)
    sim = flat @ flat.T
    n = flat.shape[0]
    off_diag_mask = ~torch.eye(n, dtype=torch.bool, device=flat.device)
    mean_cos = sim[off_diag_mask].mean()
    # Penalize positive redundant similarity (clamped >= 0 so orthogonal/diverse groups incur 0 penalty).
    penalty = mean_cos.clamp_min(0.0).square()
    return penalty, float(mean_cos.detach().cpu())


def _validate_temporal_weights(decay: float, min_weight: float) -> None:
    if type(decay) not in (int, float) or not 0 < decay < math.inf:
        raise ConfigError("Temporal decay must be finite and positive")
    if type(min_weight) not in (int, float) or not 0 <= min_weight < 1:
        raise ConfigError("Minimum temporal weight must be in [0, 1)")


def temporal_noise_weights(
    timesteps: torch.Tensor, *, decay: float = 2.0, min_weight: float = 0.1
) -> torch.Tensor:
    """Normalize the noise schedule to unit mean over the replayed steps."""
    _validate_temporal_weights(decay, min_weight)
    if (not torch.is_tensor(timesteps) or timesteps.dtype == torch.bool or timesteps.is_complex()
            or not timesteps.numel() or not torch.isfinite(timesteps).all()):
        raise ConfigError("Expected nonempty finite real timesteps")
    t = timesteps if timesteps.dtype == torch.float64 else timesteps.float()
    raw = min_weight + (1 - min_weight) * t.clamp(0, 1).pow(decay)
    if raw.sum() <= 0:
        raise ConfigError("Temporal weights must have positive mass")
    return raw / raw.mean()


def mix_grpo_step(
    model: Any,
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    decoder: Callable[[torch.Tensor], torch.Tensor],
    scorer: Any,
    *,
    sampler: Callable[..., torch.Tensor] | None = None,
    prompt: str = "",
    lyrics: str = "",
    group_size: int = 4,
    max_seconds: float = 15.0,
    steps: int = 15,
    sde_window_size: int = 4,
    window_start: int | None = None,
    ode_solver: str = "euler",
    clip: float = 0.2,
    kl_weight: float = 0.1,
    target_kl: float | None = None,
    diversity_penalty_weight: float = 0.05,
    generator: torch.Generator | None = None,
    sample_rate: int = 48000,
    latent_fps: float = 25.0,
    drift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_drift,
    shift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_shift,
    variance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_variance,
    disable_adapters_fn: Callable[[Any], Any] | None = None,
    clipped_policy_loss_fn: Callable[..., torch.Tensor] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """MixGRPO: sliding SDE window (3-5 steps) with ODE outside + full window replay + diversity penalty."""
    return _hybrid_grpo_step(
        model, velocity, initial, decoder, scorer, sampler=sampler, prompt=prompt, lyrics=lyrics,
        group_size=group_size, max_seconds=max_seconds, steps=steps,
        sde_window_size=sde_window_size, window_start=window_start,
        ode_solver=ode_solver, clip=clip, kl_weight=kl_weight, target_kl=target_kl,
        diversity_penalty_weight=diversity_penalty_weight, generator=generator,
        sample_rate=sample_rate, latent_fps=latent_fps, drift_fn=drift_fn, shift_fn=shift_fn,
        variance_fn=variance_fn, disable_adapters_fn=disable_adapters_fn,
        clipped_policy_loss_fn=clipped_policy_loss_fn, return_metrics=return_metrics,
    )


def tempflow_grpo_step(
    model: Any,
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    decoder: Callable[[torch.Tensor], torch.Tensor],
    scorer: Any,
    *,
    sampler: Callable[..., torch.Tensor] | None = None,
    prompt: str = "",
    lyrics: str = "",
    group_size: int = 4,
    max_seconds: float = 15.0,
    steps: int = 15,
    branch_steps: int = 4,
    temporal_decay: float = 2.0,
    min_temporal_weight: float = 0.1,
    ode_solver: str = "euler",
    clip: float = 0.2,
    kl_weight: float = 0.1,
    target_kl: float | None = None,
    diversity_penalty_weight: float = 0.05,
    generator: torch.Generator | None = None,
    sample_rate: int = 48000,
    latent_fps: float = 25.0,
    drift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_drift,
    shift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_shift,
    variance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_variance,
    disable_adapters_fn: Callable[[Any], Any] | None = None,
    clipped_policy_loss_fn: Callable[..., torch.Tensor] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Replay the earliest stochastic transitions with noise-dependent policy weights."""
    _validate_temporal_weights(temporal_decay, min_temporal_weight)
    if type(group_size) is not int or group_size < 2 or type(steps) is not int or steps < 2:
        raise ConfigError("TempFlow-GRPO requires a group size and step count of at least two")
    if type(branch_steps) is not int or branch_steps < 1:
        raise ConfigError("branch_steps must be a positive integer")
    if type(max_seconds) not in (int, float) or not 0 < max_seconds <= 30:
        raise ConfigError("max_seconds must be in (0, 30]")
    if ode_solver not in ("euler", "midpoint"):
        raise ConfigError("TempFlow-GRPO requires euler or midpoint")
    if type(diversity_penalty_weight) not in (int, float) or not 0 <= diversity_penalty_weight < math.inf:
        raise ConfigError("diversity_penalty_weight must be finite and non-negative")
    if target_kl is not None and (type(target_kl) not in (int, float) or not 0 < target_kl < math.inf):
        raise ConfigError("target_kl must be finite and positive")
    return _hybrid_grpo_step(
        model, velocity, initial, decoder, scorer, sampler=sampler, prompt=prompt, lyrics=lyrics,
        group_size=group_size, max_seconds=max_seconds, steps=steps,
        sde_window_size=branch_steps, window_start=0, temporal=(temporal_decay, min_temporal_weight),
        ode_solver=ode_solver, clip=clip, kl_weight=kl_weight, target_kl=target_kl,
        diversity_penalty_weight=diversity_penalty_weight, generator=generator,
        sample_rate=sample_rate, latent_fps=latent_fps, drift_fn=drift_fn, shift_fn=shift_fn,
        variance_fn=variance_fn, disable_adapters_fn=disable_adapters_fn,
        clipped_policy_loss_fn=clipped_policy_loss_fn, return_metrics=return_metrics,
    )


def _hybrid_grpo_step(
    model: Any,
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    decoder: Callable[[torch.Tensor], torch.Tensor],
    scorer: Any,
    *,
    sampler: Callable[..., torch.Tensor] | None = None,
    prompt: str = "",
    lyrics: str = "",
    group_size: int = 4,
    max_seconds: float = 15.0,
    steps: int = 15,
    sde_window_size: int = 4,
    window_start: int | None = None,
    temporal: tuple[float, float] | None = None,
    ode_solver: str = "euler",
    clip: float = 0.2,
    kl_weight: float = 0.1,
    target_kl: float | None = None,
    diversity_penalty_weight: float = 0.05,
    generator: torch.Generator | None = None,
    sample_rate: int = 48000,
    latent_fps: float = 25.0,
    drift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_drift,
    shift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_shift,
    variance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_variance,
    disable_adapters_fn: Callable[[Any], Any] | None = None,
    clipped_policy_loss_fn: Callable[..., torch.Tensor] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    if not 0 < max_seconds <= 30 or group_size < 2 or steps < 2:
        raise ConfigError("MixGRPO requires 0<max_seconds<=30, group size >=2 and at least two steps")
    if latent_fps > 0 and len(initial) > int(max_seconds * latent_fps):
        raise ConfigError("MixGRPO input exceeds the clip limit")
    if type(sde_window_size) is not int or sde_window_size < 1:
        raise ConfigError("MixGRPO sde_window_size must be a positive integer")
    if not math.isfinite(diversity_penalty_weight) or diversity_penalty_weight < 0.0:
        raise ConfigError("MixGRPO diversity_penalty_weight must be finite and non-negative")
    if target_kl is not None and (not math.isfinite(target_kl) or target_kl <= 0.0):
        raise ConfigError("MixGRPO target_kl must be finite and positive")

    disable_ctx = disable_adapters_fn or (adapters_disabled if model is not None else lambda _m: nullcontext())
    eff_window = min(sde_window_size, steps - 1)
    max_start = max(0, (steps - 1) - eff_window)
    if window_start is None:
        win_start = int(torch.randint(max_start + 1, (), device=initial.device, generator=generator)) if max_start > 0 else 0
    else:
        win_start = max(0, min(int(window_start), max_start))
    win_end = win_start + eff_window

    clip_windows: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    clips: list[torch.Tensor] = []
    actual_sde_steps_per_clip: list[int] = []
    actual_ode_steps_per_clip: list[int] = []

    sampler_params: dict[str, inspect.Parameter] = {}
    if sampler is not None:
        sampler_params = dict(inspect.signature(sampler).parameters)
        if "sde_window" not in sampler_params or "step_trace" not in sampler_params:
            raise ConfigError(
                "MixGRPO requires a hybrid-capable sampler accepting 'sde_window' and 'step_trace' "
                "(or sampler=None for built-in hybrid rollout)"
            )

    with torch.no_grad():
        for _ in range(group_size):
            noise = torch.randn(initial.shape, device=initial.device, generator=generator)
            if sampler is None:
                audio, transitions = _hybrid_mix_rollout(
                    velocity,
                    noise,
                    steps=steps,
                    window_start=win_start,
                    window_end=win_end,
                    ode_solver=ode_solver,
                    drift_fn=drift_fn,
                    variance_fn=variance_fn,
                    generator=generator,
                )
                actual_sde_steps_per_clip.append(len(transitions))
                actual_ode_steps_per_clip.append(steps - len(transitions))
            else:
                trace: list[tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, float, bool]] = []
                kwargs: dict[str, Any] = {
                    "steps": steps,
                    "solver": "mix_sde",
                    "sde_window": (win_start, win_end),
                    "step_trace": trace,
                    "generator": generator,
                }
                if "ode_solver" in sampler_params:
                    kwargs["ode_solver"] = ode_solver
                audio = sampler(velocity, noise, **kwargs)
                if len(trace) != steps:
                    raise ConfigError(
                        f"MixGRPO hybrid sampler recorded {len(trace)} transition trace entries, expected {steps}"
                    )
                prev_t: float | None = None
                for step_idx, entry in enumerate(trace):
                    if not isinstance(entry, tuple) or len(entry) != 6 or not isinstance(entry[5], bool):
                        raise ConfigError(
                            "MixGRPO hybrid sampler step_trace entries must be 6-tuples "
                            "(x, t, v, x_next, dt, is_stochastic: bool)"
                        )
                    x_s, t_raw, old_v, nxt_s, dt_raw, is_stoch = entry
                    expected_stoch = win_start <= step_idx < win_end
                    if is_stoch != expected_stoch:
                        raise ConfigError(
                            f"MixGRPO hybrid sampler stochastic flag mismatch at step {step_idx}: "
                            f"got {is_stoch}, expected {expected_stoch} for window [{win_start}, {win_end})"
                        )
                    for label, tensor_val in (("x", x_s), ("v", old_v), ("x_next", nxt_s)):
                        if not torch.is_tensor(tensor_val) or tuple(tensor_val.shape) != tuple(initial.shape):
                            raise ConfigError(
                                f"MixGRPO hybrid sampler step_trace {label} must be a tensor of shape {tuple(initial.shape)}"
                            )
                        if not torch.isfinite(tensor_val).all():
                            raise ConfigError(f"MixGRPO hybrid sampler step_trace {label} contains non-finite values")
                    t_val = float(t_raw)
                    dt_val = float(dt_raw)
                    if not (math.isfinite(t_val) and math.isfinite(dt_val)) or dt_val >= 0.0:
                        raise ConfigError(
                            "MixGRPO hybrid sampler step_trace requires finite descending schedule (dt < 0)"
                        )
                    if not (0.0 < t_val <= 1.0 + 1e-6) or (t_val + dt_val) < -1e-6:
                        raise ConfigError(
                            f"MixGRPO hybrid sampler step_trace has out-of-range timestep t={t_val}, dt={dt_val}"
                        )
                    if prev_t is not None and t_val >= prev_t:
                        raise ConfigError(
                            f"MixGRPO hybrid sampler step_trace timesteps must strictly decrease ({t_val} >= {prev_t})"
                        )
                    prev_t = t_val
                    if is_stoch:
                        if step_idx >= steps - 1 or (t_val + dt_val) <= 1e-8:
                            raise ConfigError("MixGRPO hybrid sampler cannot mark terminal step as stochastic")
                        t_chk = torch.tensor(t_val, device=initial.device, dtype=torch.float32)
                        dt_chk = torch.tensor(dt_val, device=initial.device, dtype=torch.float32)
                        var_chk = variance_fn(t_chk, dt_chk)
                        var_scalar = float(var_chk.detach().cpu().item()) if torch.is_tensor(var_chk) else float(var_chk)
                        if not math.isfinite(var_scalar) or var_scalar <= 0.0:
                            raise ConfigError(
                                f"MixGRPO stochastic step {step_idx} has non-positive or non-finite variance ({var_scalar})"
                            )
                stochastic_entries = [entry for entry in trace if entry[5]]
                deterministic_entries = [entry for entry in trace if not entry[5]]
                if len(stochastic_entries) != eff_window:
                    raise ConfigError(
                        f"MixGRPO hybrid sampler executed {len(stochastic_entries)} stochastic steps, expected {eff_window}"
                    )
                transitions = [
                    (
                        x_s,
                        torch.tensor(float(t_s), device=initial.device, dtype=torch.float32),
                        old_v,
                        nxt_s,
                        torch.tensor(float(dt_s), device=initial.device, dtype=torch.float32),
                    )
                    for x_s, t_s, old_v, nxt_s, dt_s, _ in stochastic_entries
                ]
                actual_sde_steps_per_clip.append(len(stochastic_entries))
                actual_ode_steps_per_clip.append(len(deterministic_entries))
            decoded = decoder(audio).reshape(2, -1)[:, : int(sample_rate * max_seconds)].float().cpu()
            clips.append(decoded)
            clip_windows.append(transitions)

        scores = score_for_preference(scorer, clips, prompt=prompt, lyrics=lyrics)
        weights = None
        if temporal is None:
            advantages = group_advantages(initial.new_tensor([r.score for r in scores], dtype=torch.float32))
        else:
            rewards = initial.new_tensor([r.score for r in scores], dtype=torch.float64)
            std = rewards.std(unbiased=False)
            advantages = (torch.zeros_like(rewards) if std <= 1e-6 else (rewards - rewards.mean()) / std).float()
            branch_times = torch.stack([step[1] for step in clip_windows[0]])
            weights = temporal_noise_weights(branch_times, decay=temporal[0], min_weight=temporal[1])

    policy_loss_fn = clipped_policy_loss_fn or clipped_policy_loss
    step_policy_losses: list[torch.Tensor] = []
    penalties: list[torch.Tensor] = []
    window_preds: list[torch.Tensor] = []

    for step_offset in range(eff_window):
        ratios_step: list[torch.Tensor] = []
        preds_step: list[torch.Tensor] = []
        for clip_idx in range(group_size):
            x, t, old, nxt, dt = clip_windows[clip_idx][step_offset]
            with torch.no_grad(), disable_ctx(model):
                ref = velocity(x, t).detach().float()
            pred = checkpoint(velocity, x, t, use_reentrant=False).float()
            preds_step.append(pred.reshape(-1))
            residual = nxt - x - dt * drift_fn(x, t, old)
            shift = shift_fn(dt, t, pred - old)
            raw_var = variance_fn(t, dt)
            var_scalar = float(raw_var.detach().cpu().item()) if torch.is_tensor(raw_var) else float(raw_var)
            if not math.isfinite(var_scalar) or var_scalar <= 0.0:
                raise ConfigError(f"MixGRPO replay encountered non-positive or non-finite variance ({var_scalar})")
            variance = raw_var.clamp_min(1e-8) if torch.is_tensor(raw_var) else max(float(raw_var), 1e-8)
            ratios_step.append(((2 * residual - shift) * shift).sum() / (2 * variance))
            reference_shift = shift_fn(dt, t, pred - ref)
            penalties.append(reference_shift.square().sum() / (2 * variance))
        step_loss = policy_loss_fn(torch.stack(ratios_step), advantages, clip)
        step_policy_losses.append(step_loss if weights is None else step_loss * weights[step_offset])
        window_preds.append(torch.stack(preds_step, dim=0))

    mean_policy_loss = torch.stack(step_policy_losses).mean()
    mean_kl = torch.stack(penalties).mean()

    eff_kl_weight = float(kl_weight)
    if target_kl is not None:
        kl_val = float(mean_kl.detach().cpu())
        eff_kl_weight = float(kl_weight) * max(0.5, min(2.0, kl_val / float(target_kl)))

    div_pen, mean_cos = _group_diversity_penalty(window_preds[-1])
    total_loss = mean_policy_loss + eff_kl_weight * mean_kl + float(diversity_penalty_weight) * div_pen

    if not return_metrics:
        return total_loss
    if weights is not None:
        return total_loss, {
            "tempflow_grpo_loss": float(total_loss.detach()),
            "policy_loss": float(mean_policy_loss.detach()),
            "mean_kl": float(mean_kl.detach()),
            "effective_kl_weight": eff_kl_weight,
            "diversity_penalty": float(div_pen.detach()),
            "mean_group_cosine": mean_cos,
            "early_step_weight": float(weights[0]),
            "late_step_weight": float(weights[-1]),
            "advantage_mean": float(advantages.mean()),
            "advantage_std": float(advantages.std(unbiased=False)),
            "branch_steps": float(eff_window),
            "replayed_transitions": float(eff_window * group_size),
        }
    mean_sde_steps = sum(actual_sde_steps_per_clip) / float(max(1, len(actual_sde_steps_per_clip)))
    mean_ode_steps = sum(actual_ode_steps_per_clip) / float(max(1, len(actual_ode_steps_per_clip)))
    total_traced_steps = max(1.0, mean_sde_steps + mean_ode_steps)
    metrics = {
        "mix_grpo_loss": float(total_loss.detach().cpu()),
        "policy_loss": float(mean_policy_loss.detach().cpu()),
        "mean_kl": float(mean_kl.detach().cpu()),
        "effective_kl_weight": float(eff_kl_weight),
        "diversity_penalty": float(div_pen.detach().cpu()),
        "mean_group_cosine": float(mean_cos),
        "sde_window_size": float(eff_window),
        "sde_window_start": float(win_start),
        "sde_steps": float(mean_sde_steps),
        "ode_steps": float(mean_ode_steps),
        "replayed_transitions": float(eff_window * group_size),
        "sde_step_reduction_pct": float(round(mean_ode_steps / total_traced_steps * 100.0, 2)),
    }
    return total_loss, metrics


def generalized_flow_grpo_step(
    model: Any,
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    decoder: Callable[[torch.Tensor], torch.Tensor],
    scorer: Any,
    *,
    sampler: Callable[..., torch.Tensor] | None = None,
    prompt: str = "",
    lyrics: str = "",
    group_size: int = 4,
    max_seconds: float = 15.0,
    steps: int = 15,
    clip: float = 0.2,
    kl_weight: float = 0.1,
    mode: str = "legacy_single_step",
    sde_window_size: int = 4,
    branch_steps: int = 4,
    temporal_decay: float = 2.0,
    min_temporal_weight: float = 0.1,
    ode_solver: str = "euler",
    diversity_penalty_weight: float | None = None,
    target_kl: float | None = None,
    return_metrics: bool = False,
    generator: torch.Generator | None = None,
    sample_rate: int = 48000,
    latent_fps: float = 25.0,
    drift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_drift,
    shift_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_shift,
    variance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _default_sde_variance,
    disable_adapters_fn: Callable[[Any], Any] | None = None,
    clipped_policy_loss_fn: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Run single-step replay (default), MixGRPO or TempFlow-GRPO."""
    if mode not in ("mix_grpo", "tempflow_grpo", "legacy_single_step"):
        raise ConfigError(f"Unsupported Flow-GRPO mode: {mode!r}")
    if diversity_penalty_weight is None:
        diversity_penalty_weight = 0.05 if mode == "tempflow_grpo" else 0.0
    if mode != "legacy_single_step":
        if mode == "tempflow_grpo":
            hybrid_step = tempflow_grpo_step
            options = dict(branch_steps=branch_steps, temporal_decay=temporal_decay, min_temporal_weight=min_temporal_weight)
        else:
            hybrid_step = mix_grpo_step
            options = dict(sde_window_size=sde_window_size)
        return hybrid_step(
            model,
            velocity,
            initial,
            decoder,
            scorer,
            sampler=sampler,
            prompt=prompt,
            lyrics=lyrics,
            group_size=group_size,
            max_seconds=max_seconds,
            steps=steps,
            **options,
            ode_solver=ode_solver,
            clip=clip,
            kl_weight=kl_weight,
            target_kl=target_kl,
            diversity_penalty_weight=diversity_penalty_weight,
            generator=generator,
            sample_rate=sample_rate,
            latent_fps=latent_fps,
            drift_fn=drift_fn,
            shift_fn=shift_fn,
            variance_fn=variance_fn,
            disable_adapters_fn=disable_adapters_fn,
            clipped_policy_loss_fn=clipped_policy_loss_fn,
            return_metrics=return_metrics,
        )

    if sampler is None:
        raise ConfigError("legacy_single_step mode requires an explicit sampler")
    if not 0 < max_seconds <= 30 or group_size < 2 or steps < 2:
        raise ConfigError("Flow GRPO requires 0<max_seconds<=30, group size >=2 and at least two steps")
    if latent_fps > 0 and len(initial) > int(max_seconds * latent_fps):
        raise ConfigError("Flow GRPO input exceeds the clip limit")

    disable_ctx = disable_adapters_fn or (adapters_disabled if model is not None else lambda _m: nullcontext())
    transitions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    clips: list[torch.Tensor] = []
    selected = int(torch.randint(steps - 1, (), device=initial.device, generator=generator))

    with torch.no_grad():
        for _ in range(group_size):
            history: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

            def rollout(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                v = velocity(x, t)
                history.append((x, t, v.float()))
                return v

            noise = torch.randn(initial.shape, device=initial.device, generator=generator)
            audio = sampler(rollout, noise, steps=steps, solver="sde", generator=generator)
            decoded = decoder(audio).reshape(2, -1)[:, : int(sample_rate * max_seconds)].float().cpu()
            clips.append(decoded)
            if len(history) <= selected + 1:
                raise ConfigError("Flow GRPO sampler produced fewer transitions than requested steps")
            x, t, old = history[selected]
            nxt, u, _ = history[selected + 1]
            transitions.append((x, t, old, nxt, u - t))

        scores = score_for_preference(scorer, clips, prompt=prompt, lyrics=lyrics)
        advantages = group_advantages(initial.new_tensor([r.score for r in scores], dtype=torch.float32))

    ratios: list[torch.Tensor] = []
    penalties: list[torch.Tensor] = []
    for x, t, old, nxt, dt in transitions:
        with torch.no_grad(), disable_ctx(model):
            ref = velocity(x, t).detach().float()
        pred = checkpoint(velocity, x, t, use_reentrant=False).float()
        residual = nxt - x - dt * drift_fn(x, t, old)
        shift = shift_fn(dt, t, pred - old)
        variance = variance_fn(t, dt)
        ratios.append(((2 * residual - shift) * shift).sum() / (2 * variance))
        reference_shift = shift_fn(dt, t, pred - ref)
        penalties.append(reference_shift.square().sum() / (2 * variance))

    policy_loss = clipped_policy_loss_fn or clipped_policy_loss
    loss = policy_loss(torch.stack(ratios), advantages, clip) + kl_weight * torch.stack(penalties).mean()
    if return_metrics:
        return loss, {
            "mix_grpo_loss": float(loss.detach().cpu()),
            "replayed_transitions": float(group_size),
            "sde_window_size": 1.0,
            "sde_step_reduction_pct": 0.0,
        }
    return loss
