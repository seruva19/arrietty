"""Three-phase decoupled Iterative Multi-Reward DPO for AR and Flow Matching DiT models.

Enforces three core contracts:
1. Strict 3-phase execution (`rollout -> offline_score -> dpo_update`) so reward models
   never share training VRAM with active generator weights or autograd graphs.
2. Commercial license firewall (`commercial_profile=True`) that hard-vetoes `CC-BY-NC*`
   and unverified-backbone scorers (`songeval`, `muq_mulan`, `openmuq`, `tunejury_full`,
   `musecritic`) even if `allow_non_commercial_rewards=True` was toggled elsewhere.
3. Anti-circularity guard (`train_families & eval_families == set()`) preventing
   held-out evaluation from reusing the optimized training reward proxies.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.nn import functional as F

from arrietty.config_base import ConfigError
from arrietty.configs.reward_validation import (
    NON_COMMERCIAL_SCORER_IDS as NON_COMMERCIAL_SCORER_IDS,
    _normalize_scorer_names,
    is_non_commercial_scorer as is_non_commercial_scorer,
    validate_anti_circularity,
    validate_commercial_license_firewall,
    validate_iterative_dpo_policy_pair as validate_iterative_dpo_policy_pair,
)


AR_DPO_ALGOS: tuple[str, ...] = ("dpo", "simpo", "orpo")
FLOW_DPO_ALGOS: tuple[str, ...] = ("flow_dpo", "mr_flow_dpo")
ITERATIVE_DPO_PHASES: tuple[str, ...] = ("idle", "rollout", "offline_score", "dpo_update", "completed")


def _is_real_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _reduce_token_logps(
    logps: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    lengths: torch.Tensor | Sequence[int] | int | None = None,
    label: str = "logps",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce token or sequence log-probabilities to 1D ``[B]`` ``(sums, means, counts)``."""
    if not isinstance(logps, torch.Tensor) or not logps.numel():
        raise ConfigError(f"{label} must be a non-empty Tensor")
    if not torch.isfinite(logps).all():
        raise ConfigError(f"{label} contains non-finite values")

    vals = logps.float()
    if mask is not None:
        mask_t = torch.as_tensor(mask, device=vals.device, dtype=torch.float32)
        if mask_t.shape != vals.shape:
            raise ConfigError(f"{label} mask shape {tuple(mask_t.shape)} must match {tuple(vals.shape)}")
        if (mask_t < 0).any() or not torch.isfinite(mask_t).all():
            raise ConfigError(f"{label} mask must be finite and non-negative")
        if vals.ndim == 1:
            vals = vals.unsqueeze(0)
            mask_t = mask_t.unsqueeze(0)
        elif vals.ndim != 2:
            raise ConfigError(f"{label} with mask must have shape [T] or [B, T]")
        counts = mask_t.sum(dim=-1)
        if (counts <= 0).any():
            raise ConfigError(f"No active supervised tokens in {label} mask")
        sums = (vals * mask_t).sum(dim=-1)
        return sums, sums / counts, counts

    if vals.ndim == 2:
        batch_size, seq_len = vals.shape
        if seq_len <= 0:
            raise ConfigError(f"{label} sequence dimension must be positive")
        sums = vals.sum(dim=-1)
        if lengths is None:
            counts = torch.full((batch_size,), float(seq_len), device=vals.device, dtype=torch.float32)
        else:
            counts = torch.as_tensor(lengths, device=vals.device, dtype=torch.float32).reshape(-1)
            if counts.numel() == 1 and batch_size > 1:
                counts = counts.expand(batch_size)
            if counts.shape != (batch_size,) or not torch.isfinite(counts).all() or (counts <= 0).any():
                raise ConfigError(f"{label} lengths must be positive finite counts matching batch size {batch_size}")
        return sums, sums / counts, counts

    if vals.ndim == 1:
        if lengths is None:
            counts = torch.ones_like(vals)
            return vals, vals, counts
        len_t = torch.as_tensor(lengths, device=vals.device, dtype=torch.float32)
        if not torch.isfinite(len_t).all() or (len_t <= 0).any():
            raise ConfigError(f"{label} lengths must be positive and finite")
        if len_t.ndim == 0:
            counts = len_t.expand_as(vals)
            return vals, vals / counts, counts
        len_flat = len_t.reshape(-1)
        if len_flat.shape != vals.shape:
            raise ConfigError(f"{label} lengths shape {tuple(len_flat.shape)} must match {tuple(vals.shape)}")
        return vals, vals / len_flat, len_flat

    if vals.ndim == 0:
        sums = vals.unsqueeze(0)
        if lengths is None:
            counts = torch.ones(1, device=vals.device, dtype=torch.float32)
        else:
            counts = torch.as_tensor(lengths, device=vals.device, dtype=torch.float32).reshape(-1)
            if counts.numel() != 1 or not torch.isfinite(counts).all() or (counts <= 0).any():
                raise ConfigError(f"Scalar {label} requires a single positive finite length")
        return sums, sums / counts, counts

    raise ConfigError(f"{label} must be 0D, 1D, or 2D tensor, got {vals.ndim}D")


def _weighted_mean(values: torch.Tensor, sample_weights: torch.Tensor | Sequence[float] | None) -> torch.Tensor:
    if sample_weights is None:
        return values.mean()
    weights = torch.as_tensor(sample_weights, device=values.device, dtype=torch.float32).reshape(-1)
    if weights.numel() == 1 and values.numel() > 1:
        weights = weights.expand_as(values)
    if weights.shape != values.shape:
        raise ConfigError(f"sample_weights shape {tuple(weights.shape)} must match batch shape {tuple(values.shape)}")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ConfigError("sample_weights must be finite and non-negative")
    denom = weights.sum()
    if float(denom.detach()) <= 0.0:
        raise ConfigError("sample_weights must have a positive sum")
    return (values * weights).sum() / denom


def ar_preference_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    *,
    ref_chosen_logps: torch.Tensor | None = None,
    ref_rejected_logps: torch.Tensor | None = None,
    chosen_mask: torch.Tensor | None = None,
    rejected_mask: torch.Tensor | None = None,
    chosen_lengths: torch.Tensor | Sequence[int] | int | None = None,
    rejected_lengths: torch.Tensor | Sequence[int] | int | None = None,
    algo: str = "dpo",
    beta: float = 0.1,
    gamma: float = 0.0,
    orpo_lambda: float = 0.1,
    sft_weight: float = 0.0,
    kl_anchor_weight: float = 0.0,
    length_normalize: bool | None = None,
    sample_weights: torch.Tensor | Sequence[float] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute autoregressive token preference loss (`dpo`, `simpo`, `orpo`) with optional KL anchor."""
    if algo not in AR_DPO_ALGOS:
        raise ConfigError(f"Unsupported AR preference algorithm {algo!r}; expected one of {AR_DPO_ALGOS}")
    if not _is_real_number(beta) or float(beta) <= 0.0:
        raise ConfigError("beta must be finite and positive")
    if not _is_real_number(gamma) or float(gamma) < 0.0:
        raise ConfigError("gamma must be finite and non-negative")
    if not _is_real_number(orpo_lambda) or float(orpo_lambda) <= 0.0:
        raise ConfigError("orpo_lambda must be finite and positive")
    if not _is_real_number(sft_weight) or float(sft_weight) < 0.0:
        raise ConfigError("sft_weight must be finite and non-negative")
    if not _is_real_number(kl_anchor_weight) or float(kl_anchor_weight) < 0.0:
        raise ConfigError("kl_anchor_weight must be finite and non-negative")
    if length_normalize is not None and type(length_normalize) is not bool:
        raise ConfigError("length_normalize must be None or a boolean")

    w_sums, w_means, _ = _reduce_token_logps(
        policy_chosen_logps, mask=chosen_mask, lengths=chosen_lengths, label="policy_chosen_logps"
    )
    l_sums, l_means, _ = _reduce_token_logps(
        policy_rejected_logps, mask=rejected_mask, lengths=rejected_lengths, label="policy_rejected_logps"
    )
    if w_sums.shape != l_sums.shape:
        raise ConfigError(
            f"Chosen and rejected batch sizes differ: {w_sums.shape[0]} vs {l_sums.shape[0]}"
        )

    need_ref = algo == "dpo" or float(kl_anchor_weight) > 0.0
    rw_sums = rw_means = rl_sums = rl_means = None
    if need_ref:
        if ref_chosen_logps is None or ref_rejected_logps is None:
            raise ConfigError(
                f"AR preference loss (algo={algo!r}, kl_anchor_weight={kl_anchor_weight}) requires "
                "ref_chosen_logps and ref_rejected_logps"
            )
        rw_sums, rw_means, _ = _reduce_token_logps(
            ref_chosen_logps.detach(), mask=chosen_mask, lengths=chosen_lengths, label="ref_chosen_logps"
        )
        rl_sums, rl_means, _ = _reduce_token_logps(
            ref_rejected_logps.detach(), mask=rejected_mask, lengths=rejected_lengths, label="ref_rejected_logps"
        )
        if rw_sums.shape != w_sums.shape or rl_sums.shape != l_sums.shape:
            raise ConfigError("Reference logps batch size must match policy logps")

    beta_f = float(beta)
    gamma_f = float(gamma)
    if algo == "dpo":
        assert rw_sums is not None and rw_means is not None and rl_sums is not None and rl_means is not None
        use_norm = False if length_normalize is None else length_normalize
        delta_w = (w_means - rw_means) if use_norm else (w_sums - rw_sums)
        delta_l = (l_means - rl_means) if use_norm else (l_sums - rl_sums)
        margins = beta_f * (delta_w - delta_l)
        pref_terms = F.softplus(gamma_f - margins)
    elif algo == "simpo":
        use_norm = True if length_normalize is None else length_normalize
        chosen_score = w_means if use_norm else w_sums
        rejected_score = l_means if use_norm else l_sums
        margins = beta_f * (chosen_score - rejected_score)
        pref_terms = F.softplus(gamma_f - margins)
    else:
        if (w_means > 1e-5).any() or (l_means > 1e-5).any():
            raise ConfigError("ORPO requires valid negative log-probabilities (mean token logp <= 0)")

        def _log_odds(mean_logp: torch.Tensor) -> torch.Tensor:
            clamped = mean_logp.clamp_max(-1e-7)
            return clamped - torch.log(-torch.expm1(clamped))

        margins = _log_odds(w_means) - _log_odds(l_means)
        pref_terms = -w_means + float(orpo_lambda) * F.softplus(-margins)

    sft_terms = -float(sft_weight) * w_means if float(sft_weight) > 0.0 else torch.zeros_like(pref_terms)
    if float(kl_anchor_weight) > 0.0:
        assert rw_means is not None and rl_means is not None
        kl_terms = 0.5 * ((w_means - rw_means).square() + (l_means - rl_means).square())
    else:
        kl_terms = torch.zeros_like(pref_terms)

    total_terms = pref_terms + sft_terms + float(kl_anchor_weight) * kl_terms
    loss = _weighted_mean(total_terms, sample_weights)
    if not return_metrics:
        return loss

    metrics = {
        "loss": float(loss.detach().cpu()),
        "preference_loss": float(_weighted_mean(pref_terms, sample_weights).detach().cpu()),
        "kl_anchor": float(_weighted_mean(kl_terms, sample_weights).detach().cpu()),
        "sft_term": float(_weighted_mean(sft_terms, sample_weights).detach().cpu()),
        "implicit_margin": float(_weighted_mean(margins, sample_weights).detach().cpu()),
        "implicit_accuracy": float((margins.detach() > gamma_f).float().mean().cpu()),
    }
    return loss, metrics


def _normalize_velocity_tensor(tensor: Any, label: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or not tensor.numel():
        raise ConfigError(f"{label} must be a non-empty Tensor")
    if tensor.ndim == 0:
        raise ConfigError(f"{label} must have at least 1 dimension")
    if not torch.isfinite(tensor).all():
        raise ConfigError(f"{label} contains non-finite values")
    if tensor.ndim == 1:
        return tensor.unsqueeze(0).unsqueeze(0)
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    return tensor


def _masked_sample_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    label: str,
) -> torch.Tensor:
    diff_sq = (prediction.float() - target.float()).square()
    batch_size = diff_sq.shape[0]
    if mask is None:
        return diff_sq.reshape(batch_size, -1).mean(dim=-1)

    mask_t = torch.as_tensor(mask, device=diff_sq.device, dtype=torch.float32)
    if not torch.isfinite(mask_t).all() or (mask_t < 0).any():
        raise ConfigError(f"{label} mask must be finite and non-negative")
    if mask_t.ndim == 1:
        if batch_size == 1 and mask_t.shape[0] == diff_sq.shape[1]:
            mask_t = mask_t.unsqueeze(0)
        elif mask_t.shape[0] == batch_size:
            mask_t = mask_t.unsqueeze(1)
        else:
            raise ConfigError(f"{label} 1D mask length {mask_t.shape[0]} is incompatible with {tuple(diff_sq.shape)}")
    while mask_t.ndim < diff_sq.ndim:
        mask_t = mask_t.unsqueeze(-1)
    try:
        expanded = mask_t.expand_as(diff_sq)
    except RuntimeError as exc:
        raise ConfigError(f"{label} mask shape {tuple(mask.shape)} cannot broadcast to {tuple(diff_sq.shape)}") from exc
    denom = expanded.reshape(batch_size, -1).sum(dim=-1)
    if (denom <= 0).any():
        raise ConfigError(f"No active frames in {label} mask")
    return (diff_sq * expanded).reshape(batch_size, -1).sum(dim=-1) / denom


def flow_dpo_loss(
    v_pred_chosen: torch.Tensor,
    v_pred_rejected: torch.Tensor,
    v_target_chosen: torch.Tensor,
    v_target_rejected: torch.Tensor,
    *,
    v_ref_chosen: torch.Tensor | None = None,
    v_ref_rejected: torch.Tensor | None = None,
    mask_chosen: torch.Tensor | None = None,
    mask_rejected: torch.Tensor | None = None,
    beta: float = 500.0,
    margin: float = 0.0,
    sft_weight: float = 0.0,
    kl_anchor_weight: float = 0.1,
    timestep_weights: torch.Tensor | Sequence[float] | None = None,
    sample_weights: torch.Tensor | Sequence[float] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Rectified-flow / Flow-Matching DiT DPO velocity-margin objective with reference anchor."""
    if v_ref_chosen is None or v_ref_rejected is None:
        raise ConfigError(
            "flow_dpo_loss requires explicit or cached v_ref_chosen and v_ref_rejected tensors"
        )
    if not _is_real_number(beta) or float(beta) <= 0.0:
        raise ConfigError("beta must be finite and positive")
    if not _is_real_number(margin) or float(margin) < 0.0:
        raise ConfigError("margin must be finite and non-negative")
    if not _is_real_number(sft_weight) or float(sft_weight) < 0.0:
        raise ConfigError("sft_weight must be finite and non-negative")
    if not _is_real_number(kl_anchor_weight) or float(kl_anchor_weight) < 0.0:
        raise ConfigError("kl_anchor_weight must be finite and non-negative")

    pred_w = _normalize_velocity_tensor(v_pred_chosen, "v_pred_chosen")
    pred_l = _normalize_velocity_tensor(v_pred_rejected, "v_pred_rejected")
    targ_w = _normalize_velocity_tensor(v_target_chosen, "v_target_chosen")
    targ_l = _normalize_velocity_tensor(v_target_rejected, "v_target_rejected")
    ref_w = _normalize_velocity_tensor(v_ref_chosen.detach(), "v_ref_chosen")
    ref_l = _normalize_velocity_tensor(v_ref_rejected.detach(), "v_ref_rejected")

    if pred_w.shape != targ_w.shape or pred_w.shape != ref_w.shape:
        raise ConfigError("Chosen velocity prediction, target, and reference shapes must match")
    if pred_l.shape != targ_l.shape or pred_l.shape != ref_l.shape:
        raise ConfigError("Rejected velocity prediction, target, and reference shapes must match")
    if pred_w.shape[0] != pred_l.shape[0]:
        raise ConfigError(
            f"Chosen and rejected batch sizes differ: {pred_w.shape[0]} vs {pred_l.shape[0]}"
        )

    err_w = _masked_sample_mse(pred_w, targ_w, mask_chosen, label="chosen")
    err_rw = _masked_sample_mse(ref_w, targ_w, mask_chosen, label="ref_chosen")
    err_l = _masked_sample_mse(pred_l, targ_l, mask_rejected, label="rejected")
    err_rl = _masked_sample_mse(ref_l, targ_l, mask_rejected, label="ref_rejected")

    velocity_gap = (err_w - err_rw) - (err_l - err_rl)
    eff_beta: torch.Tensor | float = float(beta)
    if timestep_weights is not None:
        tw = torch.as_tensor(timestep_weights, device=pred_w.device, dtype=torch.float32).reshape(-1)
        if tw.numel() == 1 and pred_w.shape[0] > 1:
            tw = tw.expand(pred_w.shape[0])
        if tw.shape != (pred_w.shape[0],) or not torch.isfinite(tw).all() or (tw <= 0).any():
            raise ConfigError("timestep_weights must be positive finite scalars matching batch size")
        eff_beta = float(beta) * tw

    dpo_terms = F.softplus(float(margin) + eff_beta * velocity_gap)
    anchor_w = _masked_sample_mse(pred_w, ref_w, mask_chosen, label="anchor_chosen")
    anchor_l = _masked_sample_mse(pred_l, ref_l, mask_rejected, label="anchor_rejected")
    anchor_terms = 0.5 * (anchor_w + anchor_l)
    sft_terms = float(sft_weight) * err_w

    total_terms = dpo_terms + sft_terms + float(kl_anchor_weight) * anchor_terms
    loss = _weighted_mean(total_terms, sample_weights)
    if not return_metrics:
        return loss

    metrics = {
        "loss": float(loss.detach().cpu()),
        "dpo_loss": float(_weighted_mean(dpo_terms, sample_weights).detach().cpu()),
        "kl_anchor": float(_weighted_mean(anchor_terms, sample_weights).detach().cpu()),
        "sft_loss": float(_weighted_mean(err_w, sample_weights).detach().cpu()),
        "velocity_gap": float(_weighted_mean(velocity_gap, sample_weights).detach().cpu()),
        "implicit_accuracy": float((velocity_gap.detach() < 0.0).float().mean().cpu()),
    }
    return loss, metrics


def _compute_multi_reward_gaps(
    chosen_rewards: Mapping[str, Any] | torch.Tensor | Sequence[Any],
    rejected_rewards: Mapping[str, Any] | torch.Tensor | Sequence[Any],
    *,
    batch_size: int,
    device: torch.device,
    reward_weights: Mapping[str, float] | Sequence[float] | None = None,
    commercial_profile: bool = True,
    allow_non_commercial_rewards: bool = False,
) -> torch.Tensor:
    if isinstance(chosen_rewards, Mapping) or isinstance(rejected_rewards, Mapping):
        if not isinstance(chosen_rewards, Mapping) or not isinstance(rejected_rewards, Mapping):
            raise ConfigError("chosen_rewards and rejected_rewards must both be mappings or both be tensors")
        keys = tuple(chosen_rewards.keys())
        if set(keys) != set(rejected_rewards.keys()) or not keys:
            raise ConfigError("chosen_rewards and rejected_rewards must have identical non-empty reward keys")
        validate_commercial_license_firewall(
            keys,
            commercial_profile=commercial_profile,
            allow_non_commercial_rewards=allow_non_commercial_rewards,
        )
        weight_list: list[float] = []
        cols_w: list[torch.Tensor] = []
        cols_l: list[torch.Tensor] = []
        for key in keys:
            w_val = 1.0 if reward_weights is None else (
                reward_weights.get(key, 1.0) if isinstance(reward_weights, Mapping) else None
            )
            if w_val is None or not _is_real_number(w_val) or float(w_val) <= 0.0:
                raise ConfigError(f"Reward weight for {key!r} must be a positive finite number")
            weight_list.append(float(w_val))
            cw = torch.as_tensor(chosen_rewards[key], device=device, dtype=torch.float32).reshape(-1)
            cl = torch.as_tensor(rejected_rewards[key], device=device, dtype=torch.float32).reshape(-1)
            if cw.numel() == 1 and batch_size > 1:
                cw = cw.expand(batch_size)
            if cl.numel() == 1 and batch_size > 1:
                cl = cl.expand(batch_size)
            if cw.shape != (batch_size,) or cl.shape != (batch_size,):
                raise ConfigError(f"Reward component {key!r} shape must match batch size {batch_size}")
            cols_w.append(cw)
            cols_l.append(cl)
        mat_w = torch.stack(cols_w, dim=-1)
        mat_l = torch.stack(cols_l, dim=-1)
        weights_t = torch.tensor(weight_list, device=device, dtype=torch.float32)
    else:
        mat_w = torch.as_tensor(chosen_rewards, device=device, dtype=torch.float32)
        mat_l = torch.as_tensor(rejected_rewards, device=device, dtype=torch.float32)
        if mat_w.ndim == 1:
            mat_w = mat_w.unsqueeze(0) if batch_size == 1 else mat_w.unsqueeze(-1)
        if mat_l.ndim == 1:
            mat_l = mat_l.unsqueeze(0) if batch_size == 1 else mat_l.unsqueeze(-1)
        if mat_w.ndim != 2 or mat_w.shape != mat_l.shape or mat_w.shape[0] != batch_size or mat_w.shape[1] == 0:
            raise ConfigError(f"Multi-reward tensors must have matching shape [{batch_size}, num_rewards]")
        num_rewards = mat_w.shape[1]
        if reward_weights is None:
            weights_t = torch.ones(num_rewards, device=device, dtype=torch.float32)
        else:
            if isinstance(reward_weights, Mapping):
                raise ConfigError("Mapping reward_weights requires mapping chosen_rewards/rejected_rewards")
            weights_t = torch.as_tensor(list(reward_weights), device=device, dtype=torch.float32).reshape(-1)
            if weights_t.shape != (num_rewards,) or not torch.isfinite(weights_t).all() or (weights_t <= 0).any():
                raise ConfigError("reward_weights must contain positive finite weights for each reward dimension")

    if not torch.isfinite(mat_w).all() or not torch.isfinite(mat_l).all():
        raise ConfigError("Multi-reward values must be finite")
    norm_weights = weights_t / weights_t.sum()
    return ((mat_w - mat_l) * norm_weights.unsqueeze(0)).sum(dim=-1)


def mr_flow_dpo_loss(
    v_pred_chosen: torch.Tensor,
    v_pred_rejected: torch.Tensor,
    v_target_chosen: torch.Tensor,
    v_target_rejected: torch.Tensor,
    *,
    v_ref_chosen: torch.Tensor | None = None,
    v_ref_rejected: torch.Tensor | None = None,
    chosen_rewards: Mapping[str, Any] | torch.Tensor | Sequence[Any] | None = None,
    rejected_rewards: Mapping[str, Any] | torch.Tensor | Sequence[Any] | None = None,
    reward_weights: Mapping[str, float] | Sequence[float] | None = None,
    min_reward_gap: float = 0.0,
    gap_temperature: float = 1.0,
    margin_scale: float = 0.0,
    commercial_profile: bool = True,
    allow_non_commercial_rewards: bool = False,
    mask_chosen: torch.Tensor | None = None,
    mask_rejected: torch.Tensor | None = None,
    beta: float = 500.0,
    margin: float = 0.0,
    sft_weight: float = 0.0,
    kl_anchor_weight: float = 0.1,
    timestep_weights: torch.Tensor | Sequence[float] | None = None,
    sample_weights: torch.Tensor | Sequence[float] | None = None,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Multi-Reward Flow-DPO objective weighting velocity margins by composite reward confidence."""
    if not _is_real_number(min_reward_gap) or float(min_reward_gap) < 0.0:
        raise ConfigError("min_reward_gap must be finite and non-negative")
    if not _is_real_number(gap_temperature) or float(gap_temperature) <= 0.0:
        raise ConfigError("gap_temperature must be finite and positive")
    if not _is_real_number(margin_scale) or float(margin_scale) < 0.0:
        raise ConfigError("margin_scale must be finite and non-negative")

    pred_w = _normalize_velocity_tensor(v_pred_chosen, "v_pred_chosen")
    batch_size = pred_w.shape[0]
    if chosen_rewards is None or rejected_rewards is None:
        return flow_dpo_loss(
            v_pred_chosen,
            v_pred_rejected,
            v_target_chosen,
            v_target_rejected,
            v_ref_chosen=v_ref_chosen,
            v_ref_rejected=v_ref_rejected,
            mask_chosen=mask_chosen,
            mask_rejected=mask_rejected,
            beta=beta,
            margin=margin,
            sft_weight=sft_weight,
            kl_anchor_weight=kl_anchor_weight,
            timestep_weights=timestep_weights,
            sample_weights=sample_weights,
            return_metrics=return_metrics,
        )

    reward_gaps = _compute_multi_reward_gaps(
        chosen_rewards,
        rejected_rewards,
        batch_size=batch_size,
        device=pred_w.device,
        reward_weights=reward_weights,
        commercial_profile=commercial_profile,
        allow_non_commercial_rewards=allow_non_commercial_rewards,
    )
    active = reward_gaps >= float(min_reward_gap)
    if float(min_reward_gap) == 0.0:
        active = reward_gaps > 0.0
    if not bool(active.any()):
        raise ConfigError("No preference pairs exceed min_reward_gap in mr_flow_dpo_loss")

    confidence = torch.where(
        active,
        torch.tanh(reward_gaps.clamp_min(1e-6) / float(gap_temperature)),
        torch.zeros_like(reward_gaps),
    )
    if sample_weights is not None:
        base_sw = torch.as_tensor(sample_weights, device=pred_w.device, dtype=torch.float32).reshape(-1)
        if base_sw.numel() == 1 and batch_size > 1:
            base_sw = base_sw.expand(batch_size)
        if base_sw.shape != (batch_size,) or not torch.isfinite(base_sw).all() or (base_sw < 0).any():
            raise ConfigError("sample_weights must be finite and non-negative matching batch size")
        combined_weights = confidence * base_sw
    else:
        combined_weights = confidence

    if float(combined_weights.sum().detach()) <= 0.0:
        raise ConfigError("Combined multi-reward pair weights collapsed to zero")

    eff_margin = float(margin) + float(margin_scale) * float(reward_gaps[active].mean().detach().cpu())
    result = flow_dpo_loss(
        v_pred_chosen,
        v_pred_rejected,
        v_target_chosen,
        v_target_rejected,
        v_ref_chosen=v_ref_chosen,
        v_ref_rejected=v_ref_rejected,
        mask_chosen=mask_chosen,
        mask_rejected=mask_rejected,
        beta=beta,
        margin=eff_margin,
        sft_weight=sft_weight,
        kl_anchor_weight=kl_anchor_weight,
        timestep_weights=timestep_weights,
        sample_weights=combined_weights,
        return_metrics=return_metrics,
    )
    if not return_metrics:
        return result
    loss, metrics = result
    metrics["mean_reward_gap"] = float(reward_gaps.detach().mean().cpu())
    metrics["active_pair_fraction"] = float(active.float().mean().cpu())
    return loss, metrics


def _detach_to_cpu(value: Any) -> Any:
    """Recursively detach tensors to CPU so no autograd graph or GPU tensor crosses phase boundaries."""
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ConfigError("Rollout produced a non-finite tensor")
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _detach_to_cpu(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_detach_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [_detach_to_cpu(v) for v in value]
    return value


def _flush_accelerator_memory() -> None:
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _has_cuda_parameters(module_or_obj: Any) -> bool:
    if module_or_obj is None:
        return False
    params_fn = getattr(module_or_obj, "parameters", None)
    if callable(params_fn):
        return any(getattr(p, "is_cuda", False) for p in params_fn())
    if isinstance(module_or_obj, torch.Tensor):
        return bool(module_or_obj.is_cuda)
    return False


@dataclass(frozen=True, slots=True)
class RolloutCandidate:
    prompt_id: str
    prompt: str
    candidate_id: str
    payload: dict[str, Any]
    lyrics: str = ""
    cached_reference: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoredPreferencePair:
    prompt_id: str
    prompt: str
    lyrics: str
    chosen: RolloutCandidate
    rejected: RolloutCandidate
    chosen_score: float
    rejected_score: float
    reward_gap: float
    chosen_breakdown: dict[str, float]
    rejected_breakdown: dict[str, float]


@dataclass(frozen=True, slots=True)
class IterativeDpoConfig:
    train_scorers: tuple[str, ...] = ("dsp_loudness", "dsp_stereo", "dsp_structure")
    eval_scorers: tuple[str, ...] = ()
    reward_weights: dict[str, float] = field(default_factory=dict)
    candidates_per_prompt: int = 4
    min_margin: float = 0.05
    commercial_profile: bool = True
    allow_non_commercial_rewards: bool = False
    allow_circular_eval: bool = False
    require_eval_scorers: bool = False
    strict_phase_isolation: bool = True
    cache_reference_predictions: bool = True
    normalize_rewards: bool = True
    reward_clip_value: float = 3.0

    def __post_init__(self) -> None:
        names = validate_commercial_license_firewall(
            self.train_scorers,
            commercial_profile=self.commercial_profile,
            allow_non_commercial_rewards=self.allow_non_commercial_rewards,
        )
        object.__setattr__(self, "train_scorers", names)
        if self.eval_scorers:
            eval_names = _normalize_scorer_names(self.eval_scorers)
            if self.commercial_profile:
                validate_commercial_license_firewall(
                    eval_names,
                    commercial_profile=True,
                    allow_non_commercial_rewards=self.allow_non_commercial_rewards,
                )
            object.__setattr__(self, "eval_scorers", eval_names)
        validate_anti_circularity(
            self.train_scorers,
            self.eval_scorers,
            allow_circular_eval=self.allow_circular_eval,
            require_eval_scorers=self.require_eval_scorers,
        )
        if type(self.candidates_per_prompt) is not int or self.candidates_per_prompt < 2:
            raise ConfigError("candidates_per_prompt must be an integer >= 2")
        if not _is_real_number(self.min_margin) or float(self.min_margin) < 0.0:
            raise ConfigError("min_margin must be finite and non-negative")
        if not _is_real_number(self.reward_clip_value) or float(self.reward_clip_value) <= 0.0:
            raise ConfigError("reward_clip_value must be finite and positive")
        for flag_name in ("strict_phase_isolation", "cache_reference_predictions", "normalize_rewards"):
            if type(getattr(self, flag_name)) is not bool:
                raise ConfigError(f"{flag_name} must be a boolean")
        for key, val in self.reward_weights.items():
            if key not in self.train_scorers or not _is_real_number(val) or float(val) <= 0.0:
                raise ConfigError(f"Invalid reward_weights entry {key!r}={val!r}")


class IterativeDpoEngine:
    """Enforces decoupled 3-phase execution (`rollout -> offline_score -> dpo_update`)."""

    def __init__(self, config: IterativeDpoConfig | None = None) -> None:
        self.config = config or IterativeDpoConfig()
        self.phase: str = "idle"
        self.round_index: int = 0
        self._candidates_by_prompt: dict[str, list[RolloutCandidate]] = {}
        self._scored_pairs: list[ScoredPreferencePair] = []
        self.phase_trace: list[str] = []

    def run_rollout(
        self,
        prompts: Sequence[Mapping[str, Any] | str],
        rollout_fn: Callable[[str, str, int], Sequence[Mapping[str, Any]]],
        *,
        active_scorer: Any = None,
    ) -> list[RolloutCandidate]:
        """Phase 1: Generate detached CPU candidates without any resident reward scorer."""
        if self.phase not in ("idle", "completed"):
            raise ConfigError(f"Cannot start rollout from phase {self.phase!r}")
        if self.config.strict_phase_isolation and active_scorer is not None:
            raise ConfigError("Phase isolation violation: reward scorer must not be active during rollout")
        if not prompts:
            raise ConfigError("prompts must not be empty for rollout")

        self.phase = "rollout"
        self.phase_trace.append("rollout")
        self._candidates_by_prompt = {}
        self._scored_pairs = []
        all_candidates: list[RolloutCandidate] = []

        with torch.no_grad():
            for idx, item in enumerate(prompts):
                if isinstance(item, str):
                    prompt_id = f"prompt_{idx}"
                    prompt_text = item
                    lyrics = ""
                elif isinstance(item, Mapping):
                    prompt_id = str(item.get("prompt_id", f"prompt_{idx}"))
                    prompt_text = str(item.get("prompt", ""))
                    lyrics = str(item.get("lyrics", ""))
                else:
                    raise ConfigError("Each prompt item must be a string or mapping")

                raw_group = rollout_fn(prompt_text, lyrics, self.config.candidates_per_prompt)
                if len(raw_group) < 2:
                    raise ConfigError(f"Rollout for {prompt_id!r} must return at least 2 candidates")
                bucket: list[RolloutCandidate] = []
                for c_idx, raw_cand in enumerate(raw_group):
                    if not isinstance(raw_cand, Mapping):
                        raise ConfigError("Rollout candidate must be a mapping")
                    cpu_payload = _detach_to_cpu(dict(raw_cand))
                    ref_cache = cpu_payload.pop("cached_reference", {}) if self.config.cache_reference_predictions else {}
                    if not isinstance(ref_cache, dict):
                        raise ConfigError("cached_reference must be a dict when provided")
                    cand = RolloutCandidate(
                        prompt_id=prompt_id,
                        prompt=prompt_text,
                        lyrics=lyrics,
                        candidate_id=str(cpu_payload.pop("candidate_id", f"{prompt_id}_c{c_idx}")),
                        payload=cpu_payload,
                        cached_reference=ref_cache,
                    )
                    bucket.append(cand)
                    all_candidates.append(cand)
                self._candidates_by_prompt[prompt_id] = bucket

        _flush_accelerator_memory()
        self.phase = "offline_score"
        return all_candidates

    def run_offline_score(
        self,
        scorers: Mapping[str, Callable[[RolloutCandidate], float]] | Any,
        *,
        active_generator: Any = None,
        scorer_licenses: Mapping[str, str] | None = None,
    ) -> list[ScoredPreferencePair]:
        """Phase 2: Score CPU rollout candidates with generator offloaded / absent."""
        if self.phase != "offline_score" or not self._candidates_by_prompt:
            raise ConfigError(f"offline_score requires completed rollout first (current phase: {self.phase!r})")
        if self.config.strict_phase_isolation and active_generator is not None:
            if _has_cuda_parameters(active_generator) or active_generator is not None:
                raise ConfigError(
                    "Phase isolation violation: active_generator must be offloaded/released before offline_score"
                )

        self.phase_trace.append("offline_score")
        pairs: list[ScoredPreferencePair] = []

        if isinstance(scorers, Mapping):
            validate_commercial_license_firewall(
                scorers,
                commercial_profile=self.config.commercial_profile,
                allow_non_commercial_rewards=self.config.allow_non_commercial_rewards,
                scorer_licenses=scorer_licenses,
            )
            missing = [name for name in self.config.train_scorers if name not in scorers]
            if missing:
                raise ConfigError(f"Missing configured train_scorers in offline_score: {', '.join(missing)}")
            validate_anti_circularity(
                self.config.train_scorers,
                self.config.eval_scorers,
                allow_circular_eval=self.config.allow_circular_eval,
                require_eval_scorers=self.config.require_eval_scorers,
            )
            with torch.no_grad():
                for prompt_id, group in self._candidates_by_prompt.items():
                    breakdowns: list[dict[str, float]] = []
                    for cand in group:
                        row: dict[str, float] = {}
                        for name in self.config.train_scorers:
                            val = float(scorers[name](cand))
                            if not math.isfinite(val):
                                raise ConfigError(f"Scorer {name!r} returned non-finite score {val!r}")
                            row[name] = val
                        breakdowns.append(row)
                    totals = self._aggregate_group_scores(breakdowns)
                    pair = self._select_best_worst_pair(prompt_id, group, totals, breakdowns)
                    if pair is not None:
                        pairs.append(pair)
        elif hasattr(scorers, "score") and callable(scorers.score):
            scorer_cfg = getattr(scorers, "config", None)
            comp_names = tuple(getattr(scorer_cfg, "reward_components", self.config.train_scorers))
            validate_commercial_license_firewall(
                comp_names,
                commercial_profile=self.config.commercial_profile,
                allow_non_commercial_rewards=self.config.allow_non_commercial_rewards,
                scorer_licenses=scorer_licenses,
            )
            validate_anti_circularity(
                comp_names,
                self.config.eval_scorers,
                allow_circular_eval=self.config.allow_circular_eval,
                require_eval_scorers=self.config.require_eval_scorers,
            )
            with torch.no_grad():
                for prompt_id, group in self._candidates_by_prompt.items():
                    audio_items = [cand.payload["audio"] for cand in group]
                    results = scorers.score(
                        audio_items,
                        prompt=group[0].prompt,
                        lyrics=group[0].lyrics,
                    )
                    totals = [float(r.score) for r in results]
                    breakdowns = [dict(r.breakdown) for r in results]
                    pair = self._select_best_worst_pair(prompt_id, group, totals, breakdowns)
                    if pair is not None:
                        pairs.append(pair)
        else:
            raise ConfigError("scorers must be a mapping of {name: callable} or a CompositeRewardScorer")

        del scorers
        _flush_accelerator_memory()
        if not pairs:
            raise ConfigError("No candidate pairs met min_margin during offline_score")
        self._scored_pairs = pairs
        self.phase = "dpo_update"
        return list(pairs)

    def run_dpo_update(
        self,
        update_fn: Callable[[list[ScoredPreferencePair]], Any],
        *,
        active_scorer: Any = None,
    ) -> Any:
        """Phase 3: Optimize generator/LoRA parameters strictly on offline-scored pairs."""
        if self.phase != "dpo_update" or not self._scored_pairs:
            raise ConfigError(f"dpo_update requires completed offline_score first (current phase: {self.phase!r})")
        if self.config.strict_phase_isolation and active_scorer is not None:
            raise ConfigError("Phase isolation violation: reward scorer must not be resident during dpo_update")

        self.phase_trace.append("dpo_update")
        result = update_fn(list(self._scored_pairs))
        self.round_index += 1
        self.phase = "completed"
        return result

    def run_round(
        self,
        prompts: Sequence[Mapping[str, Any] | str],
        *,
        rollout_fn: Callable[[str, str, int], Sequence[Mapping[str, Any]]],
        scorer_factory: Callable[[], Mapping[str, Callable[[RolloutCandidate], float]] | Any],
        update_fn: Callable[[list[ScoredPreferencePair]], Any],
    ) -> tuple[list[ScoredPreferencePair], Any]:
        """Execute one full `rollout -> offline_score -> dpo_update` round with scoped scorer lifetime."""
        self.run_rollout(prompts, rollout_fn)
        scorers = scorer_factory()
        try:
            pairs = self.run_offline_score(scorers)
        finally:
            del scorers
            _flush_accelerator_memory()
        update_result = self.run_dpo_update(update_fn)
        return pairs, update_result

    def _aggregate_group_scores(self, breakdowns: list[dict[str, float]]) -> list[float]:
        names = self.config.train_scorers
        weights = [float(self.config.reward_weights.get(k, 1.0)) for k in names]
        w_sum = sum(weights)
        mat = torch.tensor([[row[k] for k in names] for row in breakdowns], dtype=torch.float64)
        if self.config.normalize_rewards and mat.shape[0] >= 2:
            med = mat.median(dim=0).values
            centered = mat - med
            mad = 1.4826 * centered.abs().median(dim=0).values
            std = mat.std(dim=0, unbiased=False)
            scale = torch.where(mad > 1e-9, mad, torch.clamp_min(std, 1e-9))
            mat = (centered / scale).clamp(-self.config.reward_clip_value, self.config.reward_clip_value)
        w_t = torch.tensor(weights, dtype=torch.float64) / w_sum
        totals = (mat * w_t.unsqueeze(0)).sum(dim=-1)
        return [float(x) for x in totals.tolist()]

    def _select_best_worst_pair(
        self,
        prompt_id: str,
        group: list[RolloutCandidate],
        totals: list[float],
        breakdowns: list[dict[str, float]],
    ) -> ScoredPreferencePair | None:
        best_idx = max(range(len(totals)), key=totals.__getitem__)
        worst_idx = min(range(len(totals)), key=totals.__getitem__)
        gap = totals[best_idx] - totals[worst_idx]
        if best_idx == worst_idx or gap < float(self.config.min_margin) or gap <= 0.0:
            return None
        return ScoredPreferencePair(
            prompt_id=prompt_id,
            prompt=group[best_idx].prompt,
            lyrics=group[best_idx].lyrics,
            chosen=group[best_idx],
            rejected=group[worst_idx],
            chosen_score=totals[best_idx],
            rejected_score=totals[worst_idx],
            reward_gap=gap,
            chosen_breakdown=dict(breakdowns[best_idx]),
            rejected_breakdown=dict(breakdowns[worst_idx]),
        )
