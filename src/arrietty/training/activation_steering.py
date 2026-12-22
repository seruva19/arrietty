"""MusicRFM forward-only activation steering engine.

Implements zero-train concept steering via:
- ``rfm_agop``: iterative Recursive Feature Machine (Average Gradient Outer Product)
  in economy-SVD subspace (strictly ``torch.no_grad()``, zero backward passes).
- ``mean_diff_pca``: fast contrast direction + top contrast singular vector fallback
  for small paired samples (``<= 4`` pairs).
- Width-invariant RMS scaling so ``RMS(delta_h) / RMS(h) == |alpha|`` regardless of
  transformer hidden width ``D``.
- Multi-slot modified Gram-Schmidt orthogonalization preserving each slot's L2 norm.
- Safe ``.safetensors`` serialization/deserialization with canonical containment checks.
- Unified layer discovery and transactional ``SteeringHookSession`` across all 5 Tier-1
  DiT/Transformer backends (``acestep``, ``acemusic_flash``, ``diffrhythm2``,
  ``stable_audio3``, ``open_qwen_music``).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.audio_metrics import audible_delta_report
from arrietty.upstream_prepare import validate_project_contained_path

STEERING_SCHEMA_VERSION = "arrietty.steering.v1"
SUPPORTED_STEERING_BACKENDS = (
    "acestep",
    "acemusic_flash",
    "diffrhythm2",
    "stable_audio3",
    "open_qwen_music",
)

_BACKEND_LAYER_ATTR_PATHS: dict[str, tuple[str, ...]] = {
    "acestep": (
        "decoder.layers",
        "transformer.layers",
        "transformer.blocks",
        "dit.blocks",
        "blocks",
        "layers",
    ),
    "acemusic_flash": (
        "dit.blocks",
        "transformer.blocks",
        "model.layers",
        "blocks",
        "layers",
    ),
    "diffrhythm2": (
        "transformer.transformer_blocks",
        "transformer.blocks",
        "transformer_blocks",
        "blocks",
        "layers",
    ),
    "stable_audio3": (
        "transformer.blocks",
        "model.model.transformer.layers",
        "transformer.layers",
        "dit.blocks",
        "blocks",
        "layers",
    ),
    "open_qwen_music": (
        "model.layers",
        "transformer.layers",
        "transformer.blocks",
        "layers",
        "blocks",
    ),
}


def _validate_scale(scale: float) -> float:
    try:
        value = float(scale)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Steering scale must be a finite number, got {scale!r}") from exc
    if not math.isfinite(value) or value < -2.0 or value > 2.0:
        raise ConfigError(f"Steering scale must be finite and within [-2.0, 2.0], got {value}")
    return value


def _validate_time_envelope(
    envelope: Sequence[tuple[float, float]] | None,
) -> tuple[tuple[float, float], ...] | None:
    if envelope is None:
        return None
    if isinstance(envelope, (str, bytes)) or not isinstance(envelope, Sequence) or len(envelope) == 0:
        raise ConfigError("SteeringSlot time_envelope must be a non-empty sequence of (t_norm, env_scale) pairs")
    normalized: list[tuple[float, float]] = []
    prev_t = -1.0
    for idx, pt in enumerate(envelope):
        if not isinstance(pt, (tuple, list)) or len(pt) != 2:
            raise ConfigError(f"time_envelope[{idx}] must be a (t_norm, env_scale) pair")
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            raise ConfigError(f"time_envelope[{idx}] entries must be finite floats, not bool")
        try:
            t_norm = float(pt[0])
            env_scale = float(pt[1])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"time_envelope[{idx}] entries must be numeric") from exc
        if not math.isfinite(t_norm) or not (0.0 <= t_norm <= 1.0):
            raise ConfigError(f"time_envelope[{idx}].t_norm must be finite in [0.0, 1.0], got {t_norm}")
        if not math.isfinite(env_scale) or not (-2.0 <= env_scale <= 2.0):
            raise ConfigError(f"time_envelope[{idx}].env_scale must be finite in [-2.0, 2.0], got {env_scale}")
        if t_norm < prev_t:
            raise ConfigError(
                f"time_envelope timestamps must be non-decreasing: {t_norm} < {prev_t}"
            )
        prev_t = t_norm
        normalized.append((t_norm, env_scale))
    return tuple(normalized)


def _collapse_envelope_tensors(
    envelope: tuple[tuple[float, float], ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Build immutable CPU lookup tensors (t_uniq, v_first, v_last) + is_constant flag."""
    uniq_t: list[float] = []
    first_v: list[float] = []
    last_v: list[float] = []
    for t_val, v_val in envelope:
        if uniq_t and t_val == uniq_t[-1]:
            last_v[-1] = v_val
        else:
            uniq_t.append(t_val)
            first_v.append(v_val)
            last_v.append(v_val)
    all_vals = first_v + last_v
    is_const = all(v == all_vals[0] for v in all_vals)
    return (
        torch.tensor(uniq_t, dtype=torch.float32),
        torch.tensor(first_v, dtype=torch.float32),
        torch.tensor(last_v, dtype=torch.float32),
        is_const,
    )


def _eval_envelope_torch(
    u: torch.Tensor,
    t_uniq: torch.Tensor,
    v_first: torch.Tensor,
    v_last: torch.Tensor,
) -> torch.Tensor:
    """Pure-torch piecewise linear + step discontinuity envelope evaluation."""
    n_u = int(t_uniq.numel())
    if n_u == 1:
        return torch.where(u < t_uniq[0], v_first[0], v_last[0])
    idx = torch.searchsorted(t_uniq, u, right=True)
    i_left = (idx - 1).clamp(0, n_u - 2)
    i_right = idx.clamp(1, n_u - 1)
    t0 = t_uniq[i_left]
    t1 = t_uniq[i_right]
    v0 = v_last[i_left]
    v1 = v_first[i_right]
    alpha = ((u - t0) / (t1 - t0).clamp_min(1e-12)).clamp(0.0, 1.0)
    interp = torch.lerp(v0, v1, alpha)
    return torch.where(idx == 0, v_first[0], torch.where(idx >= n_u, v_last[-1], interp))


@dataclass(frozen=True, slots=True)
class SteeringTimeMap:
    token_slice: slice | None = None
    u_start: float = 0.0
    u_end: float = 1.0
    layout: Literal["btd", "bdt"] = "btd"
    ar_token_pos: int | None = None
    ar_total_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.layout not in ("btd", "bdt"):
            raise ConfigError(f"SteeringTimeMap.layout must be 'btd' or 'bdt', got {self.layout!r}")
        if not (math.isfinite(self.u_start) and math.isfinite(self.u_end)):
            raise ConfigError("SteeringTimeMap u_start and u_end must be finite")
        if not (0.0 <= self.u_start <= self.u_end <= 1.0):
            raise ConfigError(f"SteeringTimeMap requires 0.0 <= u_start <= u_end <= 1.0, got [{self.u_start}, {self.u_end}]")
        if self.token_slice is not None and not isinstance(self.token_slice, slice):
            raise ConfigError("SteeringTimeMap.token_slice must be a slice or None")
        if self.ar_token_pos is not None:
            if isinstance(self.ar_token_pos, bool) or not isinstance(self.ar_token_pos, int) or self.ar_token_pos < 0:
                raise ConfigError(f"SteeringTimeMap.ar_token_pos must be a non-negative int, got {self.ar_token_pos!r}")
        if self.ar_total_tokens is not None:
            if isinstance(self.ar_total_tokens, bool) or not isinstance(self.ar_total_tokens, int) or self.ar_total_tokens < 1:
                raise ConfigError(
                    f"SteeringTimeMap.ar_total_tokens must be an int >= 1, got {self.ar_total_tokens!r}"
                )


@dataclass(frozen=True, slots=True)
class SteeringSlot:
    vector_path: str | Path
    scale: float = 1.0
    slot_id: str = ""
    label: str = ""
    layers: tuple[int, ...] | None = None
    time_envelope: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        _validate_scale(self.scale)
        raw_path = str(self.vector_path).strip()
        if not raw_path or "\x00" in raw_path:
            raise ConfigError("SteeringSlot vector_path must be a non-empty valid path")
        if self.layers is not None:
            for layer_idx in self.layers:
                if not isinstance(layer_idx, int) or isinstance(layer_idx, bool) or layer_idx < 0:
                    raise ConfigError(f"Invalid layer index in SteeringSlot: {layer_idx!r}")
        validated_env = _validate_time_envelope(self.time_envelope)
        object.__setattr__(self, "time_envelope", validated_env)


@dataclass(frozen=True, slots=True)
class SteeringArtifactMetadata:
    backend_id: str
    method: Literal["rfm_agop", "mean_diff_pca"]
    concept_name: str
    layers: tuple[int, ...]
    layer_importance: Mapping[str, float]
    hidden_dims: Mapping[str, int]
    recommended_scale: float = 1.0
    calibrated_delta_db: float | None = None
    schema_version: str = STEERING_SCHEMA_VERSION


@dataclass(slots=True)
class SteeringVectorBundle:
    vectors: dict[int, torch.Tensor]
    rms_scales: dict[int, float]
    metadata: SteeringArtifactMetadata


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    recommended_scale: float
    audible_delta_db: float
    peak_after_db: float
    passed: bool
    trials: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _to_2d_tensor(value: Any, *, label: str) -> torch.Tensor:
    tensor = value.detach().cpu() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim >= 3:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    elif tensor.ndim != 2:
        raise ConfigError(f"{label} must have 1D, 2D, or 3D+ shape, got ndim={tensor.ndim}")
    if tensor.shape[0] < 1 or tensor.shape[1] < 1:
        raise ConfigError(f"{label} must be non-empty, got shape={tuple(tensor.shape)}")
    tensor = tensor.to(dtype=torch.float64)
    if not bool(torch.isfinite(tensor).all().item()):
        raise ConfigError(f"{label} contains NaN or Inf values")
    return tensor


def _compute_fisher_importance(pos: torch.Tensor, neg: torch.Tensor, direction: torch.Tensor) -> float:
    proj_pos = pos @ direction
    proj_neg = neg @ direction
    mean_gap = abs(float(proj_pos.mean().item()) - float(proj_neg.mean().item()))
    var_pos = float(proj_pos.var(unbiased=False).item()) if proj_pos.numel() > 1 else 0.0
    var_neg = float(proj_neg.var(unbiased=False).item()) if proj_neg.numel() > 1 else 0.0
    pooled_std = math.sqrt(0.5 * (var_pos + var_neg))
    if pooled_std <= 1e-9:
        return mean_gap
    return mean_gap / (pooled_std + 1e-6)


_MAX_AGOP_ROWS_PER_SIDE = 512


def _raw_example_count(value: Any) -> int:
    tensor = value.detach().cpu() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim <= 1:
        return 1
    return int(tensor.shape[0])


def _subsample_rows(tensor: torch.Tensor, max_rows: int) -> torch.Tensor:
    if tensor.shape[0] <= max_rows:
        return tensor
    indices = torch.linspace(0, tensor.shape[0] - 1, steps=max_rows, dtype=torch.float64).round().to(torch.long)
    return tensor.index_select(0, indices)


def _extract_layer_rfm_agop(
    pos: torch.Tensor,
    neg: torch.Tensor,
    *,
    rfm_iters: int,
    ridge: float,
) -> tuple[torch.Tensor, float]:
    """Forward-only Recursive Feature Machine (AGOP) principal direction in SVD subspace."""
    pos = _subsample_rows(pos, _MAX_AGOP_ROWS_PER_SIDE)
    neg = _subsample_rows(neg, _MAX_AGOP_ROWS_PER_SIDE)
    x_all = torch.cat([pos, neg], dim=0)
    n_total, dim = x_all.shape
    y = torch.cat(
        [
            torch.ones(pos.shape[0], dtype=torch.float64),
            -torch.ones(neg.shape[0], dtype=torch.float64),
        ],
        dim=0,
    )
    mean_diff = pos.mean(dim=0) - neg.mean(dim=0)
    xc = x_all - x_all.mean(dim=0, keepdim=True)

    # Economy SVD keeps AGOP matrix (r x r) where r <= min(N, D), avoiding O(D^2) blowups
    _, s_vals, vh = torch.linalg.svd(xc, full_matrices=False)
    rank = int((s_vals > 1e-10).sum().item())
    if rank == 0:
        norm = float(mean_diff.norm().item())
        if norm <= 1e-12:
            unit = torch.zeros(dim, dtype=torch.float64)
            unit[0] = 1.0
            return unit, 0.0
        unit = mean_diff / norm
        return unit, _compute_fisher_importance(pos, neg, unit)

    vh_r = vh[:rank]  # (r, D)
    z = xc @ vh_r.T  # (n, r)
    m_mat = torch.eye(rank, dtype=torch.float64)
    eye_n = torch.eye(n_total, dtype=torch.float64)
    reg = max(float(ridge) * float(n_total), 0.05)

    r2_score = 0.0
    for _ in range(max(1, int(rfm_iters))):
        zm = z @ m_mat  # (n, r)
        quad = (z * zm).sum(dim=1)  # (n,)
        dist2 = (quad.unsqueeze(1) + quad.unsqueeze(0) - 2.0 * (z @ zm.T)).clamp_min(0.0)
        mean_d2 = float(dist2.mean().item())
        sigma2 = max(mean_d2 * 2.0, 1e-6)

        k_mat = torch.exp(-dist2 / (2.0 * sigma2))
        alpha = torch.linalg.solve(k_mat + reg * eye_n, y)

        preds = k_mat @ alpha
        y_var = float(y.var(unbiased=False).item())
        mse = float(torch.mean((preds - y) ** 2).item())
        r2_score = max(0.0, 1.0 - mse / max(y_var, 1e-12))

        # Analytical gradient of Gaussian kernel ridge predictor w.r.t. z_i
        w_mat = k_mat * alpha.unsqueeze(0)  # (n, n)
        w_sum = w_mat.sum(dim=1, keepdim=True)  # (n, 1)
        diff_term = w_sum * z - (w_mat @ z)  # (n, r)
        grads = -(1.0 / sigma2) * (diff_term @ m_mat)  # (n, r)
        agop = (grads.T @ grads) / float(n_total)
        agop = 0.5 * (agop + agop.T)

        trace_scale = float(torch.trace(agop).item()) / float(rank)
        if not math.isfinite(trace_scale) or trace_scale <= 1e-14:
            break
        m_mat = agop / trace_scale

    _, evecs = torch.linalg.eigh(0.5 * (m_mat + m_mat.T))
    u_sub = evecs[:, -1]
    direction = vh_r.T @ u_sub
    dir_norm = float(direction.norm().item())
    if not math.isfinite(dir_norm) or dir_norm <= 1e-12:
        direction = mean_diff
        dir_norm = float(direction.norm().item())
    if dir_norm <= 1e-12:
        unit = torch.zeros(dim, dtype=torch.float64)
        unit[0] = 1.0
        return unit, 0.0

    unit = direction / dir_norm
    if float(torch.dot(unit, mean_diff).item()) < 0.0:
        unit = -unit

    fisher = _compute_fisher_importance(pos, neg, unit)
    importance = fisher * (0.5 + 0.5 * r2_score)
    return unit, float(importance)


def _extract_layer_mean_diff_pca(pos: torch.Tensor, neg: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Contrast direction from mean(pos) - mean(neg) reinforced by top contrast SVD axis."""
    dim = pos.shape[1]
    mean_diff = pos.mean(dim=0) - neg.mean(dim=0)
    x_mean = torch.cat([pos, neg], dim=0).mean(dim=0, keepdim=True)
    contrast_mat = torch.cat([pos - x_mean, -(neg - x_mean)], dim=0)

    _, s_vals, vh = torch.linalg.svd(contrast_mat, full_matrices=False)
    pca_dir = vh[0] if s_vals.numel() > 0 and float(s_vals[0].item()) > 1e-12 else mean_diff
    if float(torch.dot(pca_dir, mean_diff).item()) < 0.0:
        pca_dir = -pca_dir

    md_norm = float(mean_diff.norm().item())
    if md_norm > 1e-12:
        combined = (mean_diff / md_norm) + 0.35 * pca_dir
    else:
        combined = pca_dir

    comb_norm = float(combined.norm().item())
    if not math.isfinite(comb_norm) or comb_norm <= 1e-12:
        unit = torch.zeros(dim, dtype=torch.float64)
        unit[0] = 1.0
        return unit, 0.0

    unit = combined / comb_norm
    if float(torch.dot(unit, mean_diff).item()) < 0.0:
        unit = -unit
    importance = _compute_fisher_importance(pos, neg, unit)
    return unit, float(importance)


@torch.no_grad()
def extract_activation_steering(
    pos_activations: Mapping[int, Any],
    neg_activations: Mapping[int, Any],
    *,
    method: Literal["auto", "rfm_agop", "mean_diff_pca"] = "auto",
    top_k_layers: int = 8,
    rfm_iters: int = 3,
    ridge: float = 1e-3,
    concept_name: str = "concept",
    backend_id: str = "acestep",
) -> SteeringVectorBundle:
    """Extract forward-only concept steering vectors from positive/negative activations."""
    if method not in ("auto", "rfm_agop", "mean_diff_pca"):
        raise ConfigError(f"Unsupported steering extraction method: {method!r}")
    if top_k_layers < 1:
        raise ConfigError(f"top_k_layers must be >= 1, got {top_k_layers}")

    shared_layers = sorted(set(pos_activations.keys()) & set(neg_activations.keys()))
    if not shared_layers:
        raise ConfigError("pos_activations and neg_activations share no layer indices")

    parsed_pos: dict[int, torch.Tensor] = {}
    parsed_neg: dict[int, torch.Tensor] = {}
    for layer_idx in shared_layers:
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool) or layer_idx < 0:
            raise ConfigError(f"Invalid layer index: {layer_idx!r}")
        p_t = _to_2d_tensor(pos_activations[layer_idx], label=f"pos_activations[{layer_idx}]")
        n_t = _to_2d_tensor(neg_activations[layer_idx], label=f"neg_activations[{layer_idx}]")
        if p_t.shape[1] != n_t.shape[1]:
            raise ConfigError(
                f"Layer {layer_idx} hidden dim mismatch: pos={p_t.shape[1]} vs neg={n_t.shape[1]}"
            )
        parsed_pos[layer_idx] = p_t
        parsed_neg[layer_idx] = n_t

    min_samples = min(
        min(_raw_example_count(pos_activations[l]), _raw_example_count(neg_activations[l]))
        for l in shared_layers
    )
    resolved_method: Literal["rfm_agop", "mean_diff_pca"]
    if method == "auto":
        resolved_method = "mean_diff_pca" if min_samples <= 4 else "rfm_agop"
    else:
        resolved_method = method

    layer_results: dict[int, tuple[torch.Tensor, float, float, int]] = {}
    for layer_idx in shared_layers:
        p_t = parsed_pos[layer_idx]
        n_t = parsed_neg[layer_idx]
        combined = torch.cat([p_t, n_t], dim=0)
        rms_scale = float(torch.sqrt(torch.mean(combined ** 2)).item())
        if not math.isfinite(rms_scale) or rms_scale <= 1e-12:
            rms_scale = 1.0

        if resolved_method == "rfm_agop":
            unit_vec, importance = _extract_layer_rfm_agop(
                p_t, n_t, rfm_iters=rfm_iters, ridge=ridge
            )
        else:
            unit_vec, importance = _extract_layer_mean_diff_pca(p_t, n_t)

        layer_results[layer_idx] = (unit_vec.to(torch.float32), rms_scale, importance, int(p_t.shape[1]))

    ranked = sorted(shared_layers, key=lambda idx: (-layer_results[idx][2], idx))
    selected = sorted(ranked[: min(top_k_layers, len(ranked))])

    vectors = {idx: layer_results[idx][0] for idx in selected}
    rms_scales = {idx: layer_results[idx][1] for idx in selected}
    layer_importance = {str(idx): round(float(layer_results[idx][2]), 6) for idx in selected}
    hidden_dims = {str(idx): int(layer_results[idx][3]) for idx in selected}

    metadata = SteeringArtifactMetadata(
        backend_id=str(backend_id),
        method=resolved_method,
        concept_name=str(concept_name),
        layers=tuple(selected),
        layer_importance=layer_importance,
        hidden_dims=hidden_dims,
        recommended_scale=1.0,
        calibrated_delta_db=None,
        schema_version=STEERING_SCHEMA_VERSION,
    )
    return SteeringVectorBundle(vectors=vectors, rms_scales=rms_scales, metadata=metadata)


def calibrate_steering_scale(
    render_fn: Callable[[float], Any],
    bundle: SteeringVectorBundle,
    *,
    candidate_scales: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    target_delta_db: float = 1.5,
    peak_ceiling_db: float = -1.0,
    sample_rate: int = 48000,
) -> CalibrationResult:
    """Select the smallest steering scale meeting the audible delta & peak ceiling gate."""
    del bundle  # Reserved for future per-bundle scale metadata updates
    if not candidate_scales:
        raise ConfigError("candidate_scales must be non-empty")

    ref_audio = render_fn(0.0)
    trials: list[dict[str, Any]] = []
    passing_trials: list[dict[str, Any]] = []

    for raw_scale in candidate_scales:
        scale = _validate_scale(raw_scale)
        cand_audio = ref_audio if scale == 0.0 else render_fn(scale)
        report = audible_delta_report(
            ref_audio,
            cand_audio,
            sr=sample_rate,
            target_lufs=-18.0,
            peak_ceiling_db=peak_ceiling_db,
            band_threshold_db=target_delta_db,
        )
        delta_db = float(report["max_abs_band_delta_db"])
        peak_after_db = float(report["cand_peak_after_db"])
        passed = bool(
            scale != 0.0
            and delta_db >= float(target_delta_db)
            and peak_after_db <= float(peak_ceiling_db) + 0.1
        )
        trial = {
            "scale": scale,
            "audible_delta_db": delta_db,
            "peak_after_db": peak_after_db,
            "passed": passed,
            "band_delta_db": report["band_delta_db"],
        }
        trials.append(trial)
        if passed:
            passing_trials.append(trial)

    if passing_trials:
        best = min(passing_trials, key=lambda item: (abs(item["scale"]), item["scale"]))
        return CalibrationResult(
            recommended_scale=float(best["scale"]),
            audible_delta_db=float(best["audible_delta_db"]),
            peak_after_db=float(best["peak_after_db"]),
            passed=True,
            trials=tuple(trials),
        )

    best_fallback = max(trials, key=lambda item: float(item["audible_delta_db"]))
    return CalibrationResult(
        recommended_scale=float(best_fallback["scale"]),
        audible_delta_db=float(best_fallback["audible_delta_db"]),
        peak_after_db=float(best_fallback["peak_after_db"]),
        passed=False,
        trials=tuple(trials),
    )


def orthogonalize_steering_slots(
    layer_vectors: Sequence[Mapping[int, Any]],
) -> list[dict[int, torch.Tensor]]:
    """Modified Gram-Schmidt orthogonalization per layer preserving each slot's L2 norm."""
    out: list[dict[int, torch.Tensor]] = [{} for _ in layer_vectors]
    all_layers = sorted({layer_idx for slot in layer_vectors for layer_idx in slot.keys()})

    for layer_idx in all_layers:
        basis: list[torch.Tensor] = []
        for slot_i, slot in enumerate(layer_vectors):
            if layer_idx not in slot:
                continue
            vec = torch.as_tensor(slot[layer_idx], dtype=torch.float64).reshape(-1)
            if not bool(torch.isfinite(vec).all().item()):
                raise ConfigError(f"Non-finite vector in slot {slot_i} layer {layer_idx}")
            orig_norm = float(vec.norm().item())
            if orig_norm <= 1e-12:
                out[slot_i][layer_idx] = torch.zeros_like(vec, dtype=torch.float32)
                continue

            residual = vec.clone()
            # Two-pass modified Gram-Schmidt for numerical orthogonality
            for _ in range(2):
                for basis_vec in basis:
                    if basis_vec.shape != residual.shape:
                        raise ConfigError(
                            f"Dimension mismatch on layer {layer_idx}: {residual.shape[0]} vs {basis_vec.shape[0]}"
                        )
                    residual = residual - torch.dot(residual, basis_vec) * basis_vec

            res_norm = float(residual.norm().item())
            if not math.isfinite(res_norm) or res_norm <= max(1e-8, 1e-8 * orig_norm):
                out[slot_i][layer_idx] = torch.zeros_like(vec, dtype=torch.float32)
                continue

            unit_new = residual / res_norm
            basis.append(unit_new)
            out[slot_i][layer_idx] = (unit_new * orig_norm).to(torch.float32)

    return out


def save_steering_bundle(
    bundle: SteeringVectorBundle,
    path: str | Path,
    *,
    project_root: Path | None = None,
) -> Path:
    """Persist a SteeringVectorBundle to a compact .safetensors file."""
    from safetensors.torch import save_file

    if bundle.metadata.schema_version != STEERING_SCHEMA_VERSION:
        raise ConfigError(f"Unsupported steering schema_version: {bundle.metadata.schema_version!r}")

    target = (
        validate_project_contained_path(path, project_root, label="Steering bundle path")
        if project_root is not None
        else Path(path).resolve()
    )
    if not bundle.vectors:
        raise ConfigError("Cannot save an empty SteeringVectorBundle")

    tensors: dict[str, torch.Tensor] = {}
    layers_sorted = sorted(bundle.vectors.keys())
    hidden_dims: dict[str, int] = {}

    for layer_idx in layers_sorted:
        vec = torch.as_tensor(bundle.vectors[layer_idx], dtype=torch.float32).detach().cpu().reshape(-1).contiguous()
        if vec.numel() == 0 or not bool(torch.isfinite(vec).all().item()):
            raise ConfigError(f"Layer {layer_idx} steering vector is empty or contains NaN/Inf")
        rms = float(bundle.rms_scales.get(layer_idx, 1.0))
        if not math.isfinite(rms) or rms <= 0.0:
            raise ConfigError(f"Layer {layer_idx} rms_scale must be finite and positive, got {rms}")
        tensors[f"layer.{layer_idx}.vector"] = vec
        tensors[f"layer.{layer_idx}.rms_scale"] = torch.tensor([rms], dtype=torch.float32)
        hidden_dims[str(layer_idx)] = int(vec.numel())

    meta_payload = {
        "schema_version": STEERING_SCHEMA_VERSION,
        "backend_id": str(bundle.metadata.backend_id),
        "method": str(bundle.metadata.method),
        "concept_name": str(bundle.metadata.concept_name),
        "layers": layers_sorted,
        "layer_importance": {str(k): float(v) for k, v in bundle.metadata.layer_importance.items()},
        "hidden_dims": hidden_dims,
        "recommended_scale": float(bundle.metadata.recommended_scale),
        "calibrated_delta_db": (
            None if bundle.metadata.calibrated_delta_db is None else float(bundle.metadata.calibrated_delta_db)
        ),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(target),
        metadata={
            "schema_version": STEERING_SCHEMA_VERSION,
            "metadata_json": json.dumps(meta_payload, ensure_ascii=False, sort_keys=True),
        },
    )
    return target


def load_steering_bundle(
    path: str | Path,
    *,
    project_root: Path | None = None,
) -> SteeringVectorBundle:
    """Load and validate a SteeringVectorBundle from .safetensors."""
    from safetensors import safe_open

    source = (
        validate_project_contained_path(path, project_root, label="Steering bundle path")
        if project_root is not None
        else Path(path).resolve()
    )
    if not source.is_file():
        raise ConfigError(f"Steering bundle not found: {source}")

    with safe_open(str(source), framework="pt", device="cpu") as handle:
        raw_meta = handle.metadata() or {}
        schema_version = raw_meta.get("schema_version")
        if schema_version != STEERING_SCHEMA_VERSION:
            raise ConfigError(f"Unsupported steering schema_version: {schema_version!r}")
        meta_json = raw_meta.get("metadata_json")
        if not meta_json:
            raise ConfigError("Steering bundle missing metadata_json header")
        try:
            payload = json.loads(meta_json)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Corrupted steering metadata_json: {exc}") from exc

        layers_raw = payload.get("layers")
        if not isinstance(layers_raw, list) or not layers_raw:
            raise ConfigError("Steering bundle metadata has empty or invalid layers list")

        keys = set(handle.keys())
        vectors: dict[int, torch.Tensor] = {}
        rms_scales: dict[int, float] = {}
        hidden_dims_meta = payload.get("hidden_dims") or {}

        for raw_idx in layers_raw:
            if not isinstance(raw_idx, int) or isinstance(raw_idx, bool) or raw_idx < 0:
                raise ConfigError(f"Invalid layer index in steering metadata: {raw_idx!r}")
            vec_key = f"layer.{raw_idx}.vector"
            rms_key = f"layer.{raw_idx}.rms_scale"
            if vec_key not in keys or rms_key not in keys:
                raise ConfigError(f"Steering bundle missing required tensor pair for layer {raw_idx}")
            vec = handle.get_tensor(vec_key).detach().cpu().to(torch.float32).reshape(-1)
            rms_tensor = handle.get_tensor(rms_key).detach().cpu().to(torch.float32).reshape(-1)
            if vec.numel() == 0 or not bool(torch.isfinite(vec).all().item()):
                raise ConfigError(f"Layer {raw_idx} steering vector is empty or non-finite")
            if rms_tensor.numel() != 1:
                raise ConfigError(f"Layer {raw_idx} rms_scale must be a scalar tensor")
            rms_val = float(rms_tensor[0].item())
            if not math.isfinite(rms_val) or rms_val <= 0.0:
                raise ConfigError(f"Layer {raw_idx} rms_scale is non-finite or non-positive: {rms_val}")
            expected_dim = hidden_dims_meta.get(str(raw_idx))
            if expected_dim is not None and int(expected_dim) != int(vec.numel()):
                raise ConfigError(
                    f"Layer {raw_idx} hidden_dim mismatch: metadata={expected_dim} vs tensor={vec.numel()}"
                )
            vectors[raw_idx] = vec
            rms_scales[raw_idx] = rms_val

    method = str(payload.get("method", "rfm_agop"))
    if method not in ("rfm_agop", "mean_diff_pca"):
        raise ConfigError(f"Unsupported steering method in bundle metadata: {method!r}")

    metadata = SteeringArtifactMetadata(
        backend_id=str(payload.get("backend_id", "")),
        method=method,  # type: ignore[arg-type]
        concept_name=str(payload.get("concept_name", "concept")),
        layers=tuple(int(i) for i in layers_raw),
        layer_importance={str(k): float(v) for k, v in (payload.get("layer_importance") or {}).items()},
        hidden_dims={str(k): int(v) for k, v in (payload.get("hidden_dims") or {}).items()},
        recommended_scale=float(payload.get("recommended_scale", 1.0)),
        calibrated_delta_db=(
            None if payload.get("calibrated_delta_db") is None else float(payload["calibrated_delta_db"])
        ),
        schema_version=STEERING_SCHEMA_VERSION,
    )
    return SteeringVectorBundle(vectors=vectors, rms_scales=rms_scales, metadata=metadata)


def _resolve_attr_path(root: Any, attr_path: str) -> Any | None:
    cur = root
    for part in attr_path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def resolve_steering_layer_modules(model: nn.Module, backend_id: str) -> dict[int, nn.Module]:
    """Discover ordered transformer/DiT block modules for a Tier-1 backend."""
    candidate_paths = _BACKEND_LAYER_ATTR_PATHS.get(
        backend_id,
        ("transformer.blocks", "decoder.layers", "dit.blocks", "model.layers", "blocks", "layers"),
    )
    for path in candidate_paths:
        obj = _resolve_attr_path(model, path)
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return {idx: mod for idx, mod in enumerate(obj)}

    # Generic fallback: pick the longest ModuleList whose name hints layers/blocks
    preferred: list[tuple[int, int, nn.ModuleList]] = []
    fallback: list[tuple[int, nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            lowered = name.lower()
            is_layer_like = 1 if ("layer" in lowered or "block" in lowered) else 0
            preferred.append((is_layer_like, len(mod), mod))
            fallback.append((len(mod), mod))

    if preferred:
        preferred.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = preferred[0][2]
        return {idx: mod for idx, mod in enumerate(chosen)}
    if fallback:
        fallback.sort(key=lambda item: item[0], reverse=True)
        chosen = fallback[0][1]
        return {idx: mod for idx, mod in enumerate(chosen)}

    raise ConfigError(f"Could not resolve transformer/DiT layer modules for backend {backend_id!r}")


class SteeringHookSession:
    """Transactional forward-hook context manager for multi-slot MusicRFM steering."""

    def __init__(
        self,
        model: nn.Module,
        slots: Sequence[
            SteeringSlot
            | tuple[SteeringVectorBundle, float]
            | tuple[SteeringVectorBundle, float, tuple[tuple[float, float], ...] | None]
        ],
        *,
        backend_id: str = "acestep",
        orthogonalize: bool = True,
        strict_backend: bool = True,
        strict_time_map: bool = True,
        project_root: Path | None = None,
    ) -> None:
        self.model = model
        self.backend_id = str(backend_id)
        self.orthogonalize = bool(orthogonalize)
        self.strict_backend = bool(strict_backend)
        self.strict_time_map = bool(strict_time_map)
        self.project_root = project_root
        self._raw_slots = list(slots)
        self._handles: list[Any] = []
        self._layer_deltas: dict[int, torch.Tensor] = {}
        self._layer_terms: dict[
            int,
            list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]],
        ] = {}
        self._time_map: SteeringTimeMap = SteeringTimeMap()
        self.time_map_degraded: bool = False

    def set_time_map(self, time_map: SteeringTimeMap | None) -> None:
        """Configure explicit temporal/layout mapping for forward-hook evaluation."""
        if time_map is None:
            self._time_map = SteeringTimeMap()
        elif isinstance(time_map, SteeringTimeMap):
            self._time_map = time_map
        else:
            raise ConfigError(f"Expected SteeringTimeMap or None, got {type(time_map).__name__}")

    def _prepare_terms(
        self,
    ) -> dict[
        int,
        list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]],
    ]:
        if not self._raw_slots:
            return {}

        loaded: list[
            tuple[SteeringVectorBundle, float, tuple[int, ...] | None, tuple[tuple[float, float], ...] | None]
        ] = []
        for entry in self._raw_slots:
            if isinstance(entry, SteeringSlot):
                bundle = load_steering_bundle(entry.vector_path, project_root=self.project_root)
                scale = _validate_scale(entry.scale)
                layer_filter = entry.layers
                time_env = entry.time_envelope
            elif isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], SteeringVectorBundle):
                bundle = entry[0]
                scale = _validate_scale(entry[1])
                layer_filter = None
                time_env = None
            elif isinstance(entry, tuple) and len(entry) == 3 and isinstance(entry[0], SteeringVectorBundle):
                bundle = entry[0]
                scale = _validate_scale(entry[1])
                layer_filter = None
                time_env = _validate_time_envelope(entry[2])
            else:
                raise ConfigError(f"Unsupported steering slot entry: {type(entry).__name__}")

            if self.strict_backend and bundle.metadata.backend_id != self.backend_id:
                raise ConfigError(
                    f"Steering bundle backend {bundle.metadata.backend_id!r} does not match "
                    f"target backend {self.backend_id!r}"
                )
            loaded.append((bundle, scale, layer_filter, time_env))

        # Exclude disabled/zero-scale or identically-zero-envelope slots before orthogonalization
        active_loaded = [
            entry
            for entry in loaded
            if entry[1] != 0.0 and not (entry[3] is not None and all(v == 0.0 for _, v in entry[3]))
        ]
        if not active_loaded:
            return {}

        raw_slot_vectors: list[dict[int, torch.Tensor]] = []
        for bundle, _scale, layer_filter, _time_env in active_loaded:
            allowed = set(layer_filter) if layer_filter is not None else set(bundle.vectors.keys())
            slot_map: dict[int, torch.Tensor] = {}
            for layer_idx, vec in bundle.vectors.items():
                if layer_idx in allowed:
                    t = torch.as_tensor(vec, dtype=torch.float32).detach().cpu().reshape(-1)
                    if not bool(torch.isfinite(t).all().item()):
                        raise ConfigError(f"Non-finite vector on layer {layer_idx}")
                    slot_map[layer_idx] = t
            raw_slot_vectors.append(slot_map)

        if self.orthogonalize and len(raw_slot_vectors) > 1:
            active_vectors = orthogonalize_steering_slots(raw_slot_vectors)
        else:
            active_vectors = raw_slot_vectors

        # Separate static terms (combined into one delta for bitwise legacy parity) & dynamic envelope terms
        static_deltas: dict[int, torch.Tensor] = {}
        dynamic_terms: dict[
            int,
            list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]],
        ] = {}

        for (bundle, scale, _layer_filter, time_env), slot_vecs in zip(active_loaded, active_vectors):
            collapsed = _collapse_envelope_tensors(time_env) if time_env is not None else None
            # Check if envelope is identically constant (e.g. ((0.0, 1.0),))
            const_env_val: float | None = None
            if collapsed is None:
                const_env_val = 1.0
            elif collapsed[3]:
                const_env_val = float(collapsed[1][0].item())

            for layer_idx, unit_vec in slot_vecs.items():
                dim = int(unit_vec.numel())
                if dim <= 0:
                    continue
                rms_scale = float(bundle.rms_scales.get(layer_idx, 1.0))
                if const_env_val is not None:
                    # Exact legacy expression when const_env_val == 1.0 (guarantees bitwise parity)
                    eff_scale = scale if const_env_val == 1.0 else (scale * const_env_val)
                    delta = unit_vec.to(torch.float32) * (math.sqrt(float(dim)) * rms_scale * eff_scale)
                    if layer_idx in static_deltas:
                        if static_deltas[layer_idx].shape != delta.shape:
                            raise ConfigError(
                                f"Hidden dimension mismatch across steering slots on layer {layer_idx}: "
                                f"{static_deltas[layer_idx].shape[0]} vs {delta.shape[0]}"
                            )
                        static_deltas[layer_idx] = static_deltas[layer_idx] + delta
                    else:
                        static_deltas[layer_idx] = delta
                else:
                    delta = unit_vec.to(torch.float32) * (math.sqrt(float(dim)) * rms_scale * scale)
                    dynamic_terms.setdefault(layer_idx, []).append((delta, collapsed))

        all_layers = sorted(set(static_deltas.keys()) | set(dynamic_terms.keys()))
        terms_by_layer: dict[
            int,
            list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]],
        ] = {}
        for layer_idx in all_layers:
            entries: list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]] = []
            if layer_idx in static_deltas:
                entries.append((static_deltas[layer_idx], None))
            for delta, collapsed in dynamic_terms.get(layer_idx, ()):
                if entries and entries[0][0].shape != delta.shape:
                    raise ConfigError(
                        f"Hidden dimension mismatch across steering slots on layer {layer_idx}: "
                        f"{entries[0][0].shape[0]} vs {delta.shape[0]}"
                    )
                entries.append((delta, collapsed))
            terms_by_layer[layer_idx] = entries

        self._layer_deltas = static_deltas
        return terms_by_layer

    def _prepare_deltas(self) -> dict[int, torch.Tensor]:
        self._prepare_terms()
        return self._layer_deltas

    def _make_hook(
        self,
        layer_idx: int,
        terms: list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None]],
    ) -> Callable[[nn.Module, Any, Any], Any]:
        expected_dim = int(terms[0][0].shape[0])
        has_dynamic = any(env is not None for _delta, env in terms)

        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            is_list = isinstance(output, list)
            hidden = output[0] if (is_tuple or is_list) and len(output) > 0 else output
            if not isinstance(hidden, torch.Tensor):
                return output

            tmap = self._time_map
            is_bdt = tmap.layout == "bdt"
            if is_bdt:
                if hidden.ndim < 3:
                    raise ConfigError(
                        f"SteeringTimeMap layout='bdt' requires >=3D tensor (B, D, T), got shape {tuple(hidden.shape)}"
                    )
                act_dim = int(hidden.shape[-2])
                t_len = int(hidden.shape[-1])
            else:
                act_dim = int(hidden.shape[-1])
                t_len = int(hidden.shape[-2]) if hidden.ndim >= 2 else 1

            if act_dim != expected_dim:
                raise ConfigError(
                    f"Steering hidden dim mismatch on layer {layer_idx}: "
                    f"activation dim={act_dim} vs steering dim={expected_dim}"
                )

            # Fast legacy path: single static delta, default BTD layout, no token_slice -> bitwise identical
            if not has_dynamic and not is_bdt and tmap.token_slice is None and len(terms) == 1:
                delta = terms[0][0].to(device=hidden.device, dtype=hidden.dtype)
                if not bool(torch.isfinite(delta).all().item()):
                    raise ConfigError(
                        f"Steering delta overflowed target dtype {hidden.dtype} on layer {layer_idx}; "
                        "reduce scale or rms_scale."
                    )
                steered = hidden + delta
                if not bool(torch.isfinite(steered).all().item()):
                    raise ConfigError(
                        f"Steered activation became non-finite in dtype {hidden.dtype} on layer {layer_idx}; "
                        "reduce steering scale."
                    )
                if is_tuple:
                    return (steered, *output[1:])
                if is_list:
                    return [steered, *output[1:]]
                return steered

            # Resolve active time slice
            if tmap.token_slice is not None:
                if tmap.token_slice.step not in (None, 1):
                    raise ConfigError("SteeringTimeMap.token_slice step must be 1")
                start_i, stop_i, _step_i = tmap.token_slice.indices(t_len)
                active_len = max(0, stop_i - start_i)
                if active_len == 0:
                    return output
            else:
                start_i, stop_i = 0, t_len
                active_len = t_len

            # Compute normalized temporal coordinates u in [u_start, u_end]
            if active_len == 1 and t_len == 1:
                if tmap.ar_token_pos is not None and tmap.ar_total_tokens is not None:
                    frac = float(tmap.ar_token_pos) / float(max(1, tmap.ar_total_tokens - 1))
                    frac = max(0.0, min(1.0, frac))
                    u_val = tmap.u_start + (tmap.u_end - tmap.u_start) * frac
                    u_coords = torch.tensor([u_val], device=hidden.device, dtype=torch.float32)
                elif has_dynamic:
                    if self.strict_time_map:
                        raise ConfigError(
                            "AR decode (T=1) with non-constant time_envelope requires "
                            "SteeringTimeMap(ar_token_pos=..., ar_total_tokens=...)"
                        )
                    self.time_map_degraded = True
                    u_val = 0.5 * (tmap.u_start + tmap.u_end)
                    u_coords = torch.tensor([u_val], device=hidden.device, dtype=torch.float32)
                else:
                    u_coords = torch.tensor([0.5 * (tmap.u_start + tmap.u_end)], device=hidden.device, dtype=torch.float32)
            else:
                u_coords = torch.linspace(
                    tmap.u_start, tmap.u_end, steps=active_len, device=hidden.device, dtype=torch.float32
                )

            # Accumulate per-position delta on device in float32, then cast to hidden.dtype
            if is_bdt:
                total_delta = torch.zeros((1, expected_dim, active_len), device=hidden.device, dtype=torch.float32)
            else:
                total_delta = torch.zeros((1, active_len, expected_dim), device=hidden.device, dtype=torch.float32)

            for delta_cpu, env_pack in terms:
                d_dev = delta_cpu.to(device=hidden.device, dtype=torch.float32)
                if env_pack is None:
                    if is_bdt:
                        total_delta = total_delta + d_dev.view(1, expected_dim, 1)
                    else:
                        total_delta = total_delta + d_dev.view(1, 1, expected_dim)
                else:
                    t_u = env_pack[0].to(device=hidden.device)
                    v_f = env_pack[1].to(device=hidden.device)
                    v_l = env_pack[2].to(device=hidden.device)
                    env_scale = _eval_envelope_torch(u_coords, t_u, v_f, v_l)
                    if is_bdt:
                        total_delta = total_delta + d_dev.view(1, expected_dim, 1) * env_scale.view(1, 1, active_len)
                    else:
                        total_delta = total_delta + d_dev.view(1, 1, expected_dim) * env_scale.view(1, active_len, 1)

            delta_cast = total_delta.to(dtype=hidden.dtype)
            if not bool(torch.isfinite(delta_cast).all().item()):
                raise ConfigError(
                    f"Steering delta overflowed target dtype {hidden.dtype} on layer {layer_idx}; "
                    "reduce scale or rms_scale."
                )

            if hidden.ndim == 1 and not is_bdt:
                delta_cast = delta_cast.reshape(expected_dim)
            elif hidden.ndim == 2 and not is_bdt:
                delta_cast = delta_cast.squeeze(0)

            if tmap.token_slice is None or hidden.ndim == 1:
                steered = hidden + delta_cast
            else:
                steered = hidden.clone()
                if is_bdt:
                    steered[..., :, start_i:stop_i] = steered[..., :, start_i:stop_i] + delta_cast
                else:
                    steered[..., start_i:stop_i, :] = steered[..., start_i:stop_i, :] + delta_cast

            if not bool(torch.isfinite(steered).all().item()):
                raise ConfigError(
                    f"Steered activation became non-finite in dtype {hidden.dtype} on layer {layer_idx}; "
                    "reduce steering scale."
                )
            if is_tuple:
                return (steered, *output[1:])
            if is_list:
                return [steered, *output[1:]]
            return steered

        return _hook

    def __enter__(self) -> "SteeringHookSession":
        if getattr(self, "_active", False) or self._handles:
            raise RuntimeError("SteeringHookSession is already active; nested re-entry is not allowed.")
        self._layer_terms = self._prepare_terms()
        self._active = True
        if not self._layer_terms:
            return self
        modules = resolve_steering_layer_modules(self.model, self.backend_id)
        self._handles = []
        try:
            for layer_idx, terms in self._layer_terms.items():
                if layer_idx not in modules:
                    raise ConfigError(
                        f"Steering layer index {layer_idx} out of range for backend {self.backend_id!r} "
                        f"(available: 0..{max(modules.keys())})"
                    )
                handle = modules[layer_idx].register_forward_hook(self._make_hook(layer_idx, terms))
                self._handles.append(handle)
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            try:
                handle.remove()
            except Exception:
                pass
        self._active = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def parse_steering_slots_json(raw_json: str | None) -> list[SteeringSlot]:
    """Parse JSON list of SteeringSlot descriptors from CLI or env vars."""
    text = (raw_json or "").strip()
    if not text:
        return []
    try:
        items = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid steering slots JSON: {exc}") from exc
    if not isinstance(items, list):
        raise ConfigError("Steering slots JSON must be a JSON array")
    slots: list[SteeringSlot] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ConfigError(f"Steering slot at index {idx} must be an object")
        vector_path = item.get("vector_path")
        if not vector_path:
            continue
        layers_raw = item.get("layers")
        layers = tuple(int(v) for v in layers_raw) if isinstance(layers_raw, list) and layers_raw else None
        raw_env = item.get("time_envelope")
        time_env = (
            tuple((float(p[0]), float(p[1])) for p in raw_env)
            if isinstance(raw_env, list) and raw_env
            else None
        )
        slots.append(
            SteeringSlot(
                vector_path=str(vector_path),
                scale=float(item.get("scale", 1.0)),
                slot_id=str(item.get("slot_id", f"slot_{idx + 1}")),
                label=str(item.get("label", "")),
                layers=layers,
                time_envelope=time_env,
            )
        )
    return slots


def serialize_steering_slots(slots: Sequence[SteeringSlot]) -> str:
    """Serialize SteeringSlot list to JSON for subprocess/env forwarding."""
    serialized: list[dict[str, Any]] = []
    for slot in slots:
        entry: dict[str, Any] = {
            "vector_path": str(slot.vector_path),
            "scale": float(slot.scale),
            "slot_id": slot.slot_id,
            "label": slot.label,
            "layers": list(slot.layers) if slot.layers is not None else None,
        }
        if slot.time_envelope is not None:
            entry["time_envelope"] = [[float(t), float(v)] for t, v in slot.time_envelope]
        serialized.append(entry)
    return json.dumps(serialized, ensure_ascii=False)


def steering_session_or_noop(
    model: nn.Module | None,
    slots: Sequence[SteeringSlot | tuple[SteeringVectorBundle, float]] | None,
    *,
    backend_id: str,
    orthogonalize: bool = True,
    strict_backend: bool = True,
    project_root: Path | None = None,
) -> Any:
    """Return a SteeringHookSession when slots & model are provided, else nullcontext."""
    if model is None or not slots:
        return nullcontext()
    return SteeringHookSession(
        model,
        slots,
        backend_id=backend_id,
        orthogonalize=orthogonalize,
        strict_backend=strict_backend,
        project_root=project_root,
    )
