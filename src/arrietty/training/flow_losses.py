"""Timestep sampling, masked objectives and CPU power-function averages."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import SELF_FLOW_MIN_T
from arrietty.training.peft_native import adapter_parts, ADAPTER_TYPES


class RepaSchedule:
    def __init__(self, total_steps, *, mode="constant", max_weight=0.0, stop_fraction=0.5, min_weight=0.0):
        from arrietty.configs.music_policies import validate_repa_schedule_fields

        if type(total_steps) is not int or total_steps <= 0:
            raise ConfigError("REPA requires a positive integer total_steps")
        validate_repa_schedule_fields(mode, max_weight, stop_fraction, min_weight)
        self.total_steps = total_steps
        self.mode = mode
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.stop_fraction = stop_fraction

    def weight_at(self, step):
        if not self.max_weight:
            return 0.0
        progress = min(1.0, max(0.0, step / self.total_steps))
        if self.mode == "constant" or progress < self.stop_fraction:
            return self.max_weight
        if self.mode == "haste_stop":
            return 0.0
        if self.stop_fraction == 1:
            return self.min_weight
        phase = (progress - self.stop_fraction) / (1 - self.stop_fraction)
        return self.min_weight + (self.max_weight - self.min_weight) * 0.5 * (1 + math.cos(math.pi * phase))

    def is_active(self, step):
        return self.weight_at(step) > 0


def compute_repa_grad_cosine(vel_loss, repa_loss, params):
    active = [p for p in params if p.requires_grad]
    if not active or vel_loss.grad_fn is None or repa_loss.grad_fn is None:
        return 0.0
    v, r = (torch.autograd.grad(loss, active, retain_graph=True, allow_unused=True)
            for loss in (vel_loss, repa_loss))

    scale = max((float(g.detach().abs().max()) for g in (*v, *r) if g is not None and g.numel()), default=0.0)
    if not math.isfinite(scale) or scale == 0:
        return 0.0

    # Missing coordinates contribute zero to the dot product, but keep both full norms.
    def dot(left, right):
        return sum(float(((a.detach().float() / scale) * (b.detach().float() / scale)).sum())
                   for a, b in zip(left, right) if a is not None and b is not None)

    nv, nr = math.sqrt(dot(v, v)), math.sqrt(dot(r, r))
    if min(nv, nr) * scale <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot(v, r) / (nv * nr)))


def flow_shift(t, shift):
    return shift * t / (1 + (shift - 1) * t)


_shift_time = flow_shift


def sample_timestep(section=None, device="cpu", index=0, *, timestep_sampling=None, flow_shift=None):
    """Sample a time with optional stratification and a monotonic flow shift."""
    sampling = timestep_sampling or getattr(section, "timestep_sampling", getattr(section, "dit_timestep_sampling", "uniform"))
    shift = getattr(section, "flow_shift", 1.0) if flow_shift is None else flow_shift
    if sampling not in {"uniform", "logit_normal", "mode"} or not math.isfinite(shift) or shift <= 0:
        raise ConfigError("Invalid timestep sampling or flow shift")
    buckets = getattr(section, "num_timestep_buckets", 0)
    if buckets:
        u = (torch.rand(1, device=device) + index % buckets) / buckets
        if sampling == "logit_normal":
            u = torch.special.ndtri(u.clamp(1e-7, 1 - 1e-7)).sigmoid()
    elif sampling != "logit_normal":
        u = torch.rand(1, device=device, dtype=torch.float32)
    else:
        u = torch.randn(1, device=device, dtype=torch.float32).sigmoid()
    if sampling == "mode":
        u = 1 - u - getattr(section, "mode_scale", 1.29) * (torch.cos(math.pi * u / 2).square() - 1 + u)
    t = _shift_time(u, shift)
    if getattr(section, "timestep_mode", "continuous") == "discrete":
        t = (t * 1000).round().clamp(1, 999) / 1000
    return t.clamp(1e-4, 1 - 1e-4)


def duration_bucket_order(lengths, batch_size):
    order = sorted(torch.randperm(len(lengths)).tolist(), key=lengths.__getitem__)
    full = len(order) // batch_size
    starts = [i * batch_size for i in torch.randperm(full).tolist()]
    return [idx for start in starts for idx in order[start:start + batch_size]] + order[full * batch_size:]


def masked_velocity_loss(prediction, target, mask, *, sample_weight=None):
    diff_sq = (prediction.float() - target.float()).square()
    if sample_weight is None:
        active = diff_sq[mask]
        if not active.numel():
            raise ConfigError("No active DiT velocity frames")
        return active.mean()

    weight = torch.as_tensor(sample_weight, device=prediction.device, dtype=torch.float32)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ConfigError("sample_weight must be finite and non-negative")
    mask_f = mask.to(device=prediction.device, dtype=torch.float32)
    while mask_f.ndim < diff_sq.ndim:
        mask_f = mask_f.unsqueeze(-1)
    if weight.ndim == 0:
        w = weight
    elif weight.ndim == 1 and weight.shape[0] == diff_sq.shape[0]:
        w = weight.reshape(diff_sq.shape[0], *([1] * (diff_sq.ndim - 1)))
    else:
        w = weight
        while w.ndim < diff_sq.ndim:
            w = w.unsqueeze(-1)
    combined = mask_f * w
    denom = combined.expand_as(diff_sq).sum()
    if float(denom.detach()) <= 0.0:
        raise ConfigError("No active weighted DiT velocity frames")
    return (diff_sq * combined).sum() / denom


def compute_stem_energy_mask(
    stem_waveform,
    num_frames: int,
    *,
    min_weight: float = 0.1,
    power: float = 1.0,
    active_threshold_db: float = -45.0,
) -> torch.Tensor:
    """Compute a normalized [num_frames] temporal energy mask for a target stem."""
    if num_frames <= 0:
        raise ConfigError("num_frames must be positive")
    if not (0.0 <= min_weight <= 1.0) or not math.isfinite(power) or power <= 0:
        raise ConfigError("Invalid min_weight or power for stem energy mask")
    wave = torch.as_tensor(stem_waveform, dtype=torch.float32)
    if wave.ndim == 1:
        wave = wave.unsqueeze(0)
    if wave.ndim == 3:
        energy = wave.square().mean(dim=1)  # [B, T]
    elif wave.ndim == 2:
        energy = wave.square().mean(dim=0, keepdim=True)  # [1, T]
    else:
        raise ConfigError("Expected stem_waveform of shape [T], [C, T], or [B, C, T]")
    pooled = F.adaptive_avg_pool1d(energy.unsqueeze(1), num_frames).squeeze(1).sqrt()
    threshold = 10.0 ** (active_threshold_db / 20.0)
    peak = pooled.amax(dim=-1, keepdim=True).clamp_min(1e-8)
    norm = ((pooled - threshold).clamp_min(0.0) / (peak - threshold).clamp_min(1e-8)).clamp(0.0, 1.0)
    mask = min_weight + (1.0 - min_weight) * norm.pow(power)
    return mask.squeeze(0) if wave.ndim <= 2 else mask


def stem_masked_velocity_loss(
    prediction,
    target,
    mask,
    stem_energy_mask,
    *,
    min_stem_weight: float = 0.1,
    sample_weight=None,
):
    """Weight flow-matching velocity MSE by temporal energy of the target stem."""
    diff_sq = (prediction.float() - target.float()).square()
    stem_w = torch.as_tensor(stem_energy_mask, device=prediction.device, dtype=torch.float32)
    if not torch.isfinite(stem_w).all() or (stem_w < 0).any():
        raise ConfigError("stem_energy_mask must be finite and non-negative")
    stem_w = stem_w.clamp(min=float(min_stem_weight), max=1.0)

    # Align temporal dimension of stem_w to prediction's frame dimension.
    frame_dim = 1 if diff_sq.ndim >= 3 else 0
    target_frames = diff_sq.shape[frame_dim]
    if stem_w.ndim == 1 and stem_w.shape[0] != target_frames:
        stem_w = F.interpolate(stem_w[None, None], size=target_frames, mode="linear", align_corners=False)[0, 0]
    elif stem_w.ndim == 2 and stem_w.shape[1] != target_frames:
        stem_w = F.interpolate(stem_w.unsqueeze(1), size=target_frames, mode="linear", align_corners=False).squeeze(1)

    if diff_sq.ndim == 3:
        if stem_w.ndim == 1:
            stem_w = stem_w.view(1, target_frames, 1)
        elif stem_w.ndim == 2:
            stem_w = stem_w.unsqueeze(-1)
    elif diff_sq.ndim == 2 and stem_w.ndim == 1:
        stem_w = stem_w.unsqueeze(-1)

    mask_f = mask.to(device=prediction.device, dtype=torch.float32)
    while mask_f.ndim < diff_sq.ndim:
        mask_f = mask_f.unsqueeze(-1)
    weights = mask_f * stem_w
    if sample_weight is not None:
        sw = torch.as_tensor(sample_weight, device=prediction.device, dtype=torch.float32)
        if not torch.isfinite(sw).all() or (sw < 0).any():
            raise ConfigError("sample_weight must be finite and non-negative")
        if sw.ndim == 1 and sw.shape[0] == diff_sq.shape[0]:
            sw = sw.reshape(diff_sq.shape[0], *([1] * (diff_sq.ndim - 1)))
        weights = weights * sw
    denom = weights.expand_as(diff_sq).sum()
    if float(denom.detach()) <= 0.0:
        raise ConfigError("No active stem-masked DiT velocity frames")
    return (diff_sq * weights).sum() / denom


class PhasedLyricMusicalityScheduler:
    """Two-phase training scheduler: Phase 1 strong AG-REPA, Phase 2 cosine REPA decay + MR-STFT (t < 0.25)."""

    def __init__(
        self,
        total_steps: int,
        *,
        phase1_fraction: float = 0.38,
        repa_max_weight: float = 1.0,
        repa_min_weight: float = 0.05,
        mrstft_max_weight: float = 0.25,
        mrstft_t_max: float = 0.25,
    ):
        if total_steps <= 0:
            raise ConfigError("total_steps must be positive")
        if not (0.1 <= phase1_fraction <= 0.8):
            raise ConfigError("phase1_fraction must be within [0.1, 0.8]")
        if any(not math.isfinite(x) or x < 0 for x in (repa_max_weight, repa_min_weight, mrstft_max_weight)):
            raise ConfigError("Scheduler weights must be finite and non-negative")
        if not (0.0 < mrstft_t_max <= 1.0):
            raise ConfigError("mrstft_t_max must be within (0, 1]")
        self.total_steps = int(total_steps)
        self.phase1_fraction = float(phase1_fraction)
        self.repa_max_weight = float(repa_max_weight)
        self.repa_min_weight = float(repa_min_weight)
        self.mrstft_max_weight = float(mrstft_max_weight)
        self.mrstft_t_max = float(mrstft_t_max)

    def weights_at(self, step: int) -> dict[str, float | str]:
        progress = min(1.0, max(0.0, float(step) / float(self.total_steps)))
        if progress <= self.phase1_fraction:
            return {
                "phase": "phase1_repa",
                "progress": progress,
                "repa_weight": self.repa_max_weight,
                "mrstft_weight": 0.0,
                "mrstft_t_max": self.mrstft_t_max,
            }
        span = max(1e-8, 1.0 - self.phase1_fraction)
        phase2_progress = min(1.0, (progress - self.phase1_fraction) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * phase2_progress))
        repa_w = self.repa_min_weight + (self.repa_max_weight - self.repa_min_weight) * cosine
        mrstft_w = self.mrstft_max_weight * (1.0 - cosine)
        return {
            "phase": "phase2_mrstft",
            "progress": progress,
            "repa_weight": float(repa_w),
            "mrstft_weight": float(mrstft_w),
            "mrstft_t_max": self.mrstft_t_max,
        }

    def compute_phased_loss(
        self,
        step: int,
        *,
        velocity_loss: torch.Tensor,
        repa_loss: torch.Tensor | None = None,
        mrstft_pred: torch.Tensor | None = None,
        mrstft_target: torch.Tensor | None = None,
        t=None,
        decoder=None,
        resolutions=None,
    ) -> tuple[torch.Tensor, dict[str, float | str]]:
        schedule = self.weights_at(step)
        total = velocity_loss
        repa_val = 0.0
        mrstft_val = 0.0
        if repa_loss is not None and float(schedule["repa_weight"]) > 0.0:
            total = total + float(schedule["repa_weight"]) * repa_loss
            repa_val = float(repa_loss.detach().item())
        if (
            mrstft_pred is not None
            and mrstft_target is not None
            and t is not None
            and float(schedule["mrstft_weight"]) > 0.0
        ):
            stft_term = stereo_mrstft_loss(
                mrstft_pred,
                mrstft_target,
                t,
                t_max=float(schedule["mrstft_t_max"]),
                decoder=decoder,
                resolutions=resolutions,
            )
            total = total + float(schedule["mrstft_weight"]) * stft_term
            mrstft_val = float(stft_term.detach().item())
        telemetry = {
            **schedule,
            "velocity_loss": float(velocity_loss.detach().item()),
            "repa_loss": repa_val,
            "mrstft_loss": mrstft_val,
            "total_loss": float(total.detach().item()),
        }
        return total, telemetry


def apply_min_snr_weight(loss, t, gamma: float):
    """Weight a flow-matching loss by Min-SNR-gamma: min(SNR, gamma) / SNR.

    For rectified flow x_t = (1 - t) * x_0 + t * noise, SNR(t) = ((1 - t) / t)^2.
    Returns ``loss`` unchanged when ``gamma`` is zero or disabled.
    """
    if not gamma:
        return loss
    if not math.isfinite(gamma) or gamma < 0:
        raise ConfigError("min_snr_gamma must be finite and non-negative")
    t_tensor = torch.as_tensor(t, device=loss.device, dtype=torch.float32)
    snr = ((1.0 - t_tensor) / t_tensor.clamp_min(1e-6)).square()
    weight = (snr.clamp_max(float(gamma)) / snr.clamp_min(1e-12))
    if weight.ndim == 0 or loss.ndim == 0:
        return loss * weight.mean()
    return loss * weight.reshape(loss.shape[0], *([1] * (loss.ndim - 1)))


def dispersive_loss(pooled):
    if len(pooled) < 2:
        return pooled.sum() * 0.0
    features = F.normalize(pooled.float(), dim=-1)
    distances = torch.pdist(features).square()
    return torch.logsumexp(-2 * distances, dim=0) - math.log(distances.numel())


class TimestepMetrics:
    def __init__(self):
        self.sums = [0.0] * 4
        self.counts = [0] * 4

    def add(self, t, mse):
        index = min(int(float(t.detach()) * 4), 3)
        self.sums[index] += float(mse.detach())
        self.counts[index] += 1

    def values(self):
        return {f"dit_loss_t_bin_{i}": total / max(1, self.counts[i]) for i, total in enumerate(self.sums)}


class PowerEMA:
    """CPU FP32 average. Sigma is EDM2 relative deviation or the exponential update weight."""

    def __init__(self, model, sigma, *, mode="power"):
        if mode not in ("power", "exp") or not 0 < sigma <= (1 if mode == "exp" else 1 / math.sqrt(12)):
            raise ConfigError("Invalid EMA mode or profile parameter")
        self.mode = mode
        self.sigma = sigma
        self.params = {f"{name}.{key}": p for name, m in model.named_modules() if isinstance(m, ADAPTER_TYPES)
                       for key, p in adapter_parts(m).items() if p.requires_grad}
        self.params.update({k: v for k, v in model.named_parameters() if k.endswith(".visit_gates")})
        self.shadow = {}
        self.step = 0
        if mode == "exp":
            return
        # The variance of the normalized power profile falls monotonically for gamma >= 0.
        lo, hi = 0.0, 1 / sigma
        for _ in range(64):
            mid = (lo + hi) / 2
            if (mid + 1) / ((mid + 2) ** 2 * (mid + 3)) > sigma ** 2:
                lo = mid
            else:
                hi = mid
        self.gamma = (lo + hi) / 2

    @torch.no_grad()
    def update(self):
        self.step += 1
        beta = 1 - self.sigma if self.mode == "exp" else (1 - 1 / self.step) ** (self.gamma + 1)
        for key, param in self.params.items():
            value = param.detach().to(device="cpu", dtype=torch.float32)
            if key not in self.shadow:
                self.shadow[key] = value.clone()
            else:
                self.shadow[key].lerp_(value, 1 - beta)

    def state_dict(self):
        return {**({"mode": self.mode} if self.mode != "power" else {}), "sigma": self.sigma, "step": self.step, "shadow": self.shadow}

    def load_state_dict(self, state):
        if state.get("mode", "power") != self.mode or state["sigma"] != self.sigma or state["shadow"].keys() != self.params.keys():
            raise ConfigError("Incompatible EMA state")
        self.step = state["step"]
        self.shadow = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in state["shadow"].items()}


def contrastive_fm_loss(predictions, targets, mask=None):
    """Repel cyclic mismatches over the common valid duration of each pair."""
    if len(predictions) < 2:
        return predictions[0].reshape(-1)[:0].float().sum()
    terms = []
    for i, pred in enumerate(predictions):
        other = targets[i - 1]
        if mask is not None:
            common = mask[i] & mask[i - 1]
            pred, other = pred[common], other[common]
        n = min(len(pred), len(other))
        if n:
            distance = (pred[:n].float() - other[:n].float()).square().mean()
            terms.append(torch.exp(-distance))
    return torch.stack(terms).mean() if terms else predictions[0].reshape(-1)[:0].float().sum()


def temporal_perturbation(value, probability):
    if not probability or len(value) < 2 or torch.rand(()) >= probability:
        return value
    span = min(len(value), max(2, len(value) // 8))
    start = torch.randint(len(value) - span + 1, ()).item()
    result = value.clone()
    result[start:start + span] = value[start:start + span].flip(0)
    return result


def stereo_mrstft_loss(pred, target, t, t_max=0.35, *, decoder=None, resolutions=None):
    """Accept [frames, 128] latent pairs or [batch, 2, samples] stereo waveforms."""
    if torch.as_tensor(t).float().item() >= torch.as_tensor(t_max).float().item():
        return pred.reshape(-1)[:0].float().sum()

    def channels(x):
        if decoder is not None:
            x = decoder(x)
        if x.ndim == 2 and x.shape[0] == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.size(1) != 2:
            raise ConfigError("Stereo MR-STFT requires decoded [batch, 2, samples] audio")
        x = x.float()
        left, right = x.chunk(2, dim=-2)
        return torch.cat((left, right, (left + right) / 2, (left - right) / 2), -2).reshape(-1, x.size(-1))

    with torch.no_grad():
        b = channels(target)
    a = channels(pred)
    terms = []
    for size in resolutions or ((16, 32, 64) if a.size(-1) < 4096 else (512, 1024, 2048)):
        window = torch.hann_window(size, device=a.device)
        x, y = torch.stft(torch.cat((a, b)), size, size // 4, window=window,
                          pad_mode="constant", return_complex=True).abs().chunk(2)
        convergence = (x - y).norm() / y.norm().clamp_min(1e-5)
        terms.append(convergence + (x.clamp_min(1e-5).log() - y.clamp_min(1e-5).log()).abs().mean())
    return torch.stack(terms).mean()


class AGProjector(torch.nn.Sequential):
    def __init__(self, hidden, width):
        super().__init__(torch.nn.Linear(hidden, width), torch.nn.SiLU(), torch.nn.Linear(width, width))


def teacher_features(sample, section, callback=None):
    if section.ag_repa_teacher == "muq" and not section.allow_non_commercial_teachers:
        raise ConfigError("MuQ requires allow_non_commercial_teachers=True")
    with torch.no_grad():
        features = sample.get("teacher_features")
        if features is None and callback is not None:
            features = callback(section.ag_repa_teacher, sample)
        if features is None or features.ndim != 2 or not features.numel() or not torch.isfinite(features).all():
            raise ConfigError(f"Provide cached {section.ag_repa_teacher} teacher_features [frames, width] "
                              "via teacher_features_path or a teacher callback")
        return features.detach().float()


def ag_repa_loss(projector, hidden, features):
    aligned = F.interpolate(features.T[None].float(), size=len(hidden), mode="linear", align_corners=False)[0].T
    return 1 - F.cosine_similarity(projector(hidden.float()), aligned.to(hidden.device), dim=-1).mean()


class MidiRepaProjector(AGProjector):
    def __init__(self, hidden_dim: int, target_dim: int = 384):
        if any(type(dim) is not int or dim <= 0 for dim in (hidden_dim, target_dim)):
            raise ConfigError("MIDI projector dimensions must be positive integers")
        super().__init__(hidden_dim, target_dim)


def _require_finite(**tensors):
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor) or not value.numel() or value.is_complex() or not torch.isfinite(value).all():
            raise ConfigError(f"{name} must be a nonempty finite real tensor")


def _project(projector, value, shape):
    if not callable(projector):
        raise ConfigError("Expected a callable projector")
    try:
        projected = projector(value)
    except (RuntimeError, ValueError) as exc:
        raise ConfigError("Incompatible projector input") from exc
    _require_finite(projected=projected)
    if projected.shape != shape:
        raise ConfigError("Projected features must match target dimensions")
    return projected.float()


def _frame_mask(mask, shape, device):
    _require_finite(mask=mask)
    if mask.shape == (*shape, 1):
        mask = mask.squeeze(-1)
    if mask.shape != shape:
        raise ConfigError("Expected one mask value per frame")
    return mask.to(device=device, dtype=torch.bool)


def midi_repa_loss(projector, hidden, midi_targets, *, mask=None, schedule: RepaSchedule | None = None,
                   step: int = 0) -> torch.Tensor:
    _require_finite(hidden=hidden, midi_targets=midi_targets)
    if hidden.ndim not in (2, 3):
        raise ConfigError("Expected hidden [T,H] or [B,T,H]")
    if midi_targets.ndim == hidden.ndim + 1 and midi_targets.shape[-2:] == (3, 128):
        midi_targets = midi_targets.flatten(-2)
    if (midi_targets.ndim != hidden.ndim or midi_targets.shape[:-2] != hidden.shape[:-2]
            or midi_targets.size(-1) != 384):
        raise ConfigError("Expected matching MIDI batches with 384 features or a 3 by 128 roll")
    frames = hidden.size(-2)
    if mask is not None:
        mask = _frame_mask(mask, midi_targets.shape[:-1], hidden.device)
    weight = schedule.weight_at(step) if schedule is not None else 1.0
    if weight == 0 or (mask is not None and not mask.any()):
        return (hidden.float() * 0.0).sum()
    target = midi_targets.detach().to(device=hidden.device, dtype=torch.float32)
    if target.size(-2) != frames:
        channels = target.reshape(-1, target.size(-2), 384).transpose(1, 2)
        if frames < target.size(-2):
            if mask is None:
                aligned = F.interpolate(channels, size=frames, mode="area")
            else:
                valid = mask.reshape(-1, 1, mask.size(-1)).float()
                pooled = F.interpolate(valid, size=frames, mode="area")
                aligned = F.interpolate(channels * valid, size=frames, mode="area")
                aligned = aligned / pooled.masked_fill(pooled == 0, 1)
                mask = pooled.reshape(hidden.shape[:-1]) > 0
        else:
            aligned = F.interpolate(channels, size=frames, mode="linear", align_corners=False)
            if mask is not None:
                valid = mask.reshape(-1, 1, mask.size(-1)).float()
                mask = F.interpolate(valid, size=frames, mode="nearest").reshape(hidden.shape[:-1]).bool()
        target = aligned.transpose(1, 2).reshape(*hidden.shape[:-1], 384)
    nonzero = target.square().sum(dim=-1) > 0
    mask = nonzero if mask is None else mask & nonzero
    if not mask.any():
        return (hidden.float() * 0.0).sum()
    projected = _project(projector, hidden.float(), target.shape)
    error = 1 - F.cosine_similarity(projected, target, dim=-1)
    return weight * error[mask].mean()


def sample_self_flow_timestep_pair(t_high: torch.Tensor, *, t_gap: float = 0.15,
                                   min_t: float = SELF_FLOW_MIN_T) -> tuple[torch.Tensor, torch.Tensor]:
    if (type(min_t) not in (int, float) or not 0 < min_t < 0.5
            or type(t_gap) not in (int, float) or not 0 < t_gap < 1 - 2 * min_t):
        raise ConfigError("Self-Flow requires 0 < min_t < 0.5 and 0 < t_gap < 1 - 2 * min_t")
    _require_finite(t_high=t_high)
    # Half precision can round the upper endpoint to 1.
    times = t_high if t_high.dtype == torch.float64 else t_high.float()
    high = times.clamp(min_t + t_gap, 1 - min_t)
    low = (high - t_gap).clamp_min(min_t)
    if not ((low > 0) & (low < high) & (high < 1)).all():
        raise ConfigError("Self-Flow timestep bounds cannot be represented at this precision")
    return high, low


def self_flow_consistency_loss(pred_high, pred_low, t_high, t_low, *, mask=None, mode="cosine",
                               projector=None, return_metrics=False):
    _require_finite(pred_high=pred_high, pred_low=pred_low, t_high=t_high, t_low=t_low)
    if mode not in ("cosine", "mse"):
        raise ConfigError("Self-Flow requires cosine or mse")
    if pred_high.ndim < 2 or pred_high.shape != pred_low.shape or pred_high.device != pred_low.device:
        raise ConfigError("Self-Flow predictions must have matching shapes and devices")
    if (t_high.shape != t_low.shape or t_high.device != t_low.device or t_high.numel() != len(pred_high)
            or not ((t_high > t_low) & (t_low > 0) & (t_high < 1)).all()):
        raise ConfigError("Expected one pair 0 < t_low < t_high < 1 per sample")
    target = pred_low.detach().float()
    student = pred_high.float()
    if projector is not None:
        student = _project(projector, student, target.shape)
    if mask is not None:
        _require_finite(mask=mask)
        if mask.shape == student.shape[:-1]:
            mask = mask.unsqueeze(-1)
        try:
            active = mask.to(device=student.device, dtype=torch.bool).expand_as(student)
        except RuntimeError as exc:
            raise ConfigError("Mask must broadcast to Self-Flow predictions") from exc
    if mode == "cosine":
        if mask is not None:
            student = student.masked_fill(~active, 0)
            target = target.masked_fill(~active, 0)
        error = 1 - F.cosine_similarity(student, target, dim=-1)
        if mask is not None:
            error = error[active.any(dim=-1)]
    else:
        error = (student - target).square()
        if mask is not None:
            error = error[active]
    loss = error.mean() if error.numel() else (student * 0.0).sum()
    if return_metrics:
        return loss, dict(self_flow_loss=loss.detach().item(), t_gap_mean=(t_high - t_low).mean().item(),
                          extra_forward_pass=True, mode=mode)
    return loss
