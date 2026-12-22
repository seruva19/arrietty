"""Token and rectified-flow preference objectives."""

import torch
from torch.nn import functional as F

from arrietty.config_base import ConfigError


def _means(logps, lens):
    values = logps.float()
    if values.ndim > 1:
        values = values.sum(-1)
    lens = torch.as_tensor(lens, device=values.device).float()
    return values / torch.where(lens > 0, lens, torch.ones_like(lens))


def simpo_loss(chosen_logps, rejected_logps, chosen_lens, rejected_lens, *, beta=2.0, gamma=1.0, sft_weight=0.0):
    chosen = _means(chosen_logps, chosen_lens)
    rejected = _means(rejected_logps, rejected_lens)
    return (F.softplus(gamma - beta * (chosen - rejected)) - sft_weight * chosen).mean()


def orpo_loss(chosen_logps, rejected_logps, chosen_lens, rejected_lens, *, lam=0.1):
    def odds(x):
        x = x.clamp_max(-1e-7)
        return x - torch.log(-torch.expm1(x))

    chosen = _means(chosen_logps, chosen_lens)
    rejected = _means(rejected_logps, rejected_lens)
    return (-chosen + lam * F.softplus(odds(rejected) - odds(chosen))).mean()


class _KTOBaseline:
    """Detached EMA of prior microbatch log ratios, scoped to one training run."""

    def __init__(self):
        self.value = None

    @torch.no_grad()
    def observe(self, scores, valid):
        previous = scores.new_zeros(()) if self.value is None else self.value.to(scores)
        count = valid.sum()
        mean = (scores * valid).sum() / count.clamp_min(1)
        self.value = torch.where(count > 0, previous.lerp(mean, 0.1), previous)
        return previous.clamp_min(0)


def _normalized_token_mask(token_mask, logps):
    # Normalize before casting. A tiny positive weight or its reciprocal
    # can otherwise underflow or overflow during FP32 forward/backward.
    mask = torch.as_tensor(token_mask, dtype=torch.float64)
    if mask.shape != logps.shape:
        raise ConfigError("TKTO token_mask requires one weight per supervised completion token")
    totals = mask.sum(-1, keepdim=True)
    if (mask < 0).any() or not totals.isfinite().all() or not (totals > 0).any():
        raise ConfigError("TKTO token_mask requires nonnegative weights with a finite positive sum")
    # A padded batch can include inactive rows. Individual records cannot.
    mask = mask / torch.where(totals > 0, totals, 1)
    if not mask.isfinite().all():
        raise ConfigError("Normalized TKTO token_mask must be finite")
    return mask.to(logps.device, torch.float32)


def kto_loss(
    logps,
    lens,
    is_desirable,
    *,
    beta=0.1,
    token_mask=None,
    desirable_weight=1.0,
    undesirable_weight=1.0,
    sample_weights=None,
    running_baseline=None,
):
    """Compare policy log ratios to the prior EMA, starting at the frozen policy's zero KL."""
    if token_mask is not None:
        mask = _normalized_token_mask(token_mask, logps)
        lens = mask.sum(-1)
        logps = logps.float() * mask
    scores = _means(logps, lens)
    valid = (torch.as_tensor(lens, device=scores.device) > 0).float()
    count = valid.sum().clamp_min(1)
    baseline = running_baseline.observe(scores, valid) if running_baseline is not None else 0.0
    desirable = torch.as_tensor(is_desirable, device=scores.device, dtype=torch.bool)
    value = (beta * (scores - baseline)).sigmoid()
    terms = torch.where(desirable, desirable_weight * (1 - value), undesirable_weight * value)
    if sample_weights is not None:
        terms = terms * sample_weights
    return (terms * valid).sum() / count


def _mse(v, target, mask):
    error = (v.float() - target.float()).square()
    if error.ndim <= 2:
        error = error.unsqueeze(0)
    if mask is None:
        return error.flatten(1).mean(1)
    weights = mask.float().reshape(error.shape[:-1])
    if (weights.sum(-1) <= 0).any():
        raise ConfigError("No active preference frames")
    return (error.mean(-1) * weights).sum(-1) / weights.sum(-1)


def crpo_flow_dpo_loss(
    v_pred_w,
    v_ref_w,
    v_target_w,
    v_pred_l,
    v_ref_l,
    v_target_l,
    *,
    beta=500.0,
    sft_weight=0.25,
    anchor_alpha=0.1,
    mask_w=None,
    mask_l=None,
):
    if sft_weight <= 0:
        raise ConfigError("CRPO requires positive SFT weight")
    rw, rl = v_ref_w.detach(), v_ref_l.detach()
    chosen = _mse(v_pred_w, v_target_w, mask_w)
    rejected = _mse(v_pred_l, v_target_l, mask_l)
    gap = (chosen - _mse(rw, v_target_w, mask_w)) - (rejected - _mse(rl, v_target_l, mask_l))
    anchor = (_mse(v_pred_w, rw, mask_w) + _mse(v_pred_l, rl, mask_l)) / 2
    return (F.softplus(beta * gap) + sft_weight * chosen + anchor_alpha * anchor).mean()


def spo_flow_loss(*args, t, beta=500.0, step_power=1.0, **kwargs):
    """Focus preference gradients on structural steps while preserving the SFT term."""
    return crpo_flow_dpo_loss(*args, beta=beta * (4 * t * (1 - t)) ** step_power, **kwargs)


def group_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)


def clipped_policy_loss(log_ratio, advantages, clip=0.2):
    ratio = log_ratio.float().clamp(-20, 20).exp()
    return -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages).mean()
