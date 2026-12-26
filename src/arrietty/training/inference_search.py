"""Sequential verifier and zero-order inference search with equal-NFE accounting.

Implements gradient-free inference-time search (`sequential_best_of_n` and
`zero_order_search`) under strict NFE parity against single-pass or parallel
candidate baselines, isolated `torch.Generator` seeding, O(1) peak candidate
retention (only `best` and in-flight `current` states live simultaneously), and
graceful verifier-error fallback.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from arrietty.config_base import ConfigError

SEARCH_MODES: tuple[str, ...] = ("none", "sequential_best_of_n", "zero_order")
PROPOSAL_MODES: tuple[str, ...] = ("variance_preserving", "slerp", "antithetic")


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer (got {value!r})")
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum} (got {value})")
    return value


def _require_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be numeric (got {value!r})")
    coerced = float(value)
    if not math.isfinite(coerced):
        raise ConfigError(f"{name} must be finite (got {value!r})")
    return coerced


@dataclass(frozen=True, slots=True)
class NFEBudget:
    """Equal-NFE allocation plan across sequential search evaluations."""

    total_nfe_budget: int
    search_candidates: int
    candidate_steps: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_nfe_budget": self.total_nfe_budget,
            "search_candidates": self.search_candidates,
            "candidate_steps": list(self.candidate_steps),
        }


def resolve_equal_nfe_budget(
    *,
    baseline_steps: int = 16,
    baseline_candidates: int = 1,
    search_candidates: int = 1,
    total_nfe_budget: int = 0,
    require_exact_division: bool = False,
) -> NFEBudget:
    """Partition an equal-NFE budget across `search_candidates` evaluations.

    When `total_nfe_budget == 0`, the budget is matched directly to the
    baseline cost `baseline_steps * baseline_candidates`. The returned per-step
    allocation always satisfies `sum(candidate_steps) == total_nfe_budget` with
    at least 1 NFE per candidate.
    """
    b_steps = _require_int(baseline_steps, "baseline_steps", minimum=1)
    b_cands = _require_int(baseline_candidates, "baseline_candidates", minimum=1)
    s_cands = _require_int(search_candidates, "search_candidates", minimum=1)
    explicit_budget = _require_int(total_nfe_budget, "total_nfe_budget", minimum=0)

    budget = explicit_budget if explicit_budget > 0 else (b_steps * b_cands)
    if budget < s_cands:
        raise ConfigError(
            f"total_nfe_budget ({budget}) must be >= search_candidates ({s_cands}) "
            "so every candidate receives at least 1 NFE step"
        )
    if require_exact_division and (budget % s_cands) != 0:
        raise ConfigError(
            f"total_nfe_budget ({budget}) is not evenly divisible by search_candidates ({s_cands})"
        )
    base, remainder = divmod(budget, s_cands)
    steps = tuple(base + (1 if idx < remainder else 0) for idx in range(s_cands))
    return NFEBudget(
        total_nfe_budget=budget,
        search_candidates=s_cands,
        candidate_steps=steps,
    )


@dataclass(frozen=True, slots=True)
class SearchStepRecord:
    """Scalar telemetry for one sequential candidate evaluation (zero tensors kept)."""

    step_index: int
    candidate_seed: int
    allocated_nfe: int
    consumed_nfe: int
    cumulative_nfe: int
    score: float | None
    accepted_as_best: bool
    verifier_status: str
    verifier_error: str | None = None
    breakdown: dict[str, float] = field(default_factory=dict)
    proposal_direction: str = "independent"

    def as_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "candidate_seed": self.candidate_seed,
            "allocated_nfe": self.allocated_nfe,
            "consumed_nfe": self.consumed_nfe,
            "cumulative_nfe": self.cumulative_nfe,
            "score": self.score,
            "accepted_as_best": self.accepted_as_best,
            "verifier_status": self.verifier_status,
            "verifier_error": self.verifier_error,
            "breakdown": dict(self.breakdown),
            "proposal_direction": self.proposal_direction,
        }


@dataclass(frozen=True, slots=True)
class InferenceSearchResult:
    """Outcome and equal-NFE audit receipt for sequential inference search."""

    mode: str
    status: str
    best_candidate: Any
    best_score: float | None
    best_index: int
    best_seed: int
    target_nfe_budget: int
    consumed_nfe: int
    nfe_parity: bool
    evaluated_candidates: int
    verifier_failures: int
    fallback_used: bool
    peak_retained_candidates: int
    final_retained_candidates: int
    history: tuple[SearchStepRecord, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "status": self.status,
            "best_score": self.best_score,
            "best_index": self.best_index,
            "best_seed": self.best_seed,
            "target_nfe_budget": self.target_nfe_budget,
            "consumed_nfe": self.consumed_nfe,
            "nfe_parity": self.nfe_parity,
            "evaluated_candidates": self.evaluated_candidates,
            "verifier_failures": self.verifier_failures,
            "fallback_used": self.fallback_used,
            "peak_retained_candidates": self.peak_retained_candidates,
            "final_retained_candidates": self.final_retained_candidates,
            "history": [entry.as_dict() for entry in self.history],
        }


def _make_cpu_generator(seed: int):
    import torch

    clean_seed = _require_int(seed, "seed", minimum=-(2**63)) & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator(device="cpu")
    gen.manual_seed(clean_seed)
    return gen


def _next_child_seed(gen) -> int:
    import torch

    return int(torch.randint(0, 2**62, (1,), generator=gen, device="cpu").item())


def _extract_verifier_score(raw: Any) -> tuple[float, dict[str, float]]:
    breakdown: dict[str, float] = {}
    if isinstance(raw, Mapping):
        if "score" not in raw:
            raise ValueError("Verifier mapping output is missing 'score'")
        raw_score = raw["score"]
        raw_breakdown = raw.get("breakdown")
        if isinstance(raw_breakdown, Mapping):
            breakdown = {
                str(k): float(v)
                for k, v in raw_breakdown.items()
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            }
    elif hasattr(raw, "score"):
        raw_score = getattr(raw, "score")
        raw_breakdown = getattr(raw, "breakdown", None)
        if isinstance(raw_breakdown, Mapping):
            breakdown = {
                str(k): float(v)
                for k, v in raw_breakdown.items()
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            }
    else:
        raw_score = raw

    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise TypeError(f"Verifier score must be numeric (got {type(raw_score).__name__})")
    score = float(raw_score)
    if not math.isfinite(score):
        raise ArithmeticError(f"Verifier returned non-finite score: {raw_score!r}")
    return score, breakdown


def _evaluate_verifier(
    verify_fn: Callable[[Any], Any],
    candidate: Any,
    *,
    verifier_fallback: bool,
) -> tuple[float | None, dict[str, float], str, str | None]:
    try:
        raw = verify_fn(candidate)
        score, breakdown = _extract_verifier_score(raw)
        return score, breakdown, "ok", None
    except ArithmeticError as exc:
        if not verifier_fallback:
            raise
        return None, {}, "non_finite", f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        if not verifier_fallback:
            raise
        return None, {}, "error", f"{type(exc).__name__}: {exc}"


def _spherical_geodesic_step(z_anchor, z_noise, step_scale: float):
    """Move along an exact great circle on the anchor's Euclidean sphere."""
    import torch

    flat_anchor = z_anchor.reshape(-1).to(dtype=torch.float64)
    flat_noise = z_noise.reshape(-1).to(dtype=torch.float64)
    anchor_norm = torch.linalg.vector_norm(flat_anchor)
    if float(anchor_norm.item()) <= 1e-12:
        return z_noise.to(device=z_anchor.device, dtype=z_anchor.dtype)

    proj = torch.dot(flat_anchor, flat_noise) / (anchor_norm * anchor_norm)
    tangent = flat_noise - proj * flat_anchor
    tangent_norm = torch.linalg.vector_norm(tangent)
    theta = step_scale * (math.pi * 0.5)
    if float(tangent_norm.item()) <= 1e-12:
        blended = math.cos(theta) * flat_anchor + math.sin(theta) * flat_noise
    else:
        unit_tangent = tangent * (anchor_norm / tangent_norm)
        blended = math.cos(theta) * flat_anchor + math.sin(theta) * unit_tangent
    return blended.reshape(z_anchor.shape).to(device=z_anchor.device, dtype=z_anchor.dtype)


def _variance_preserving_step(z_anchor, z_noise, step_scale: float):
    """Variance-preserving Gaussian proposal: sqrt(1 - s^2) * z_anchor + s * eps."""
    keep = math.sqrt(max(0.0, 1.0 - step_scale * step_scale))
    return (z_anchor * keep) + (z_noise * step_scale)


def sequential_best_of_n(
    generate_fn: Callable[[int, int], Any],
    verify_fn: Callable[[Any], Any],
    *,
    seed: int = 0,
    search_candidates: int = 4,
    baseline_steps: int = 16,
    baseline_candidates: int = 1,
    total_nfe_budget: int = 0,
    require_exact_division: bool = False,
    verifier_fallback: bool = True,
    unpack_nfe: bool = False,
    on_discard: Callable[[Any], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> InferenceSearchResult:
    """Sequentially generate and verify `search_candidates` under an equal-NFE cap.

    At most two candidate payloads (`best_candidate` and the single in-flight
    `current_candidate`) are retained simultaneously; losing payloads are
    dereferenced before the next `generate_fn` call.
    """
    if not callable(generate_fn):
        raise ConfigError("generate_fn must be callable")
    if not callable(verify_fn):
        raise ConfigError("verify_fn must be callable")

    budget = resolve_equal_nfe_budget(
        baseline_steps=baseline_steps,
        baseline_candidates=baseline_candidates,
        search_candidates=search_candidates,
        total_nfe_budget=total_nfe_budget,
        require_exact_division=require_exact_division,
    )
    gen = _make_cpu_generator(seed)

    has_best_payload = False
    best_candidate: Any = None
    best_score: float | None = None
    best_index = -1
    best_seed = 0

    consumed_nfe = 0
    verifier_failures = 0
    fallback_used = False
    peak_retained = 0
    history: list[SearchStepRecord] = []

    cancelled = False
    for idx, step_budget in enumerate(budget.candidate_steps):
        if should_stop is not None and should_stop():
            cancelled = True
            break
        if consumed_nfe + step_budget > budget.total_nfe_budget:
            break
        cand_seed = _next_child_seed(gen)
        produced = generate_fn(cand_seed, step_budget)
        if unpack_nfe:
            if not isinstance(produced, tuple) or len(produced) != 2:
                raise ConfigError("unpack_nfe=True requires generate_fn to return (candidate, actual_nfe)")
            current_candidate, raw_nfe = produced
            produced = None
            step_nfe = _require_int(raw_nfe, "actual_nfe", minimum=1)
        else:
            current_candidate = produced
            produced = None
            step_nfe = step_budget

        if consumed_nfe + step_nfe > budget.total_nfe_budget:
            if on_discard is not None:
                on_discard(current_candidate)
            current_candidate = None
            raise ConfigError(
                f"Candidate {idx} consumed {step_nfe} NFEs, exceeding remaining budget "
                f"({budget.total_nfe_budget - consumed_nfe} of {budget.total_nfe_budget})"
            )
        consumed_nfe += step_nfe

        live_now = 1 + (1 if has_best_payload else 0)
        if live_now > peak_retained:
            peak_retained = live_now

        score, breakdown, v_status, v_error = _evaluate_verifier(
            verify_fn,
            current_candidate,
            verifier_fallback=verifier_fallback,
        )

        accepted = False
        superseded: Any = None
        had_superseded = False
        if v_status == "ok" and score is not None:
            if best_score is None or score > best_score:
                if has_best_payload and best_candidate is not current_candidate:
                    superseded = best_candidate
                    had_superseded = True
                best_candidate = current_candidate
                has_best_payload = True
                best_score = score
                best_index = idx
                best_seed = cand_seed
                accepted = True
        else:
            verifier_failures += 1
            fallback_used = True
            if not has_best_payload:
                best_candidate = current_candidate
                has_best_payload = True
                best_index = idx
                best_seed = cand_seed
                accepted = True

        # Drop in-flight or superseded reference immediately before the next candidate is allocated.
        if had_superseded and on_discard is not None:
            on_discard(superseded)
        superseded = None
        if not accepted and on_discard is not None and (not has_best_payload or current_candidate is not best_candidate):
            on_discard(current_candidate)
        current_candidate = None

        history.append(
            SearchStepRecord(
                step_index=idx,
                candidate_seed=cand_seed,
                allocated_nfe=step_budget,
                consumed_nfe=step_nfe,
                cumulative_nfe=consumed_nfe,
                score=score,
                accepted_as_best=accepted,
                verifier_status=v_status,
                verifier_error=v_error,
                breakdown=breakdown,
                proposal_direction="independent",
            )
        )

    if cancelled:
        status = "cancelled"
    elif best_score is None:
        status = "fallback_unverified"
    elif verifier_failures > 0:
        status = "ok_partial_verifier_fallback"
    else:
        status = "ok"

    return InferenceSearchResult(
        mode="sequential_best_of_n",
        status=status,
        best_candidate=best_candidate,
        best_score=best_score,
        best_index=best_index,
        best_seed=best_seed,
        target_nfe_budget=budget.total_nfe_budget,
        consumed_nfe=consumed_nfe,
        nfe_parity=(consumed_nfe == budget.total_nfe_budget),
        evaluated_candidates=len(history),
        verifier_failures=verifier_failures,
        fallback_used=fallback_used,
        peak_retained_candidates=peak_retained,
        final_retained_candidates=1 if has_best_payload else 0,
        history=tuple(history),
    )


def zero_order_search(
    generate_fn: Callable[[Any, int], Any],
    verify_fn: Callable[[Any], Any],
    *,
    noise_shape: tuple[int, ...],
    seed: int = 0,
    search_candidates: int = 4,
    baseline_steps: int = 16,
    baseline_candidates: int = 1,
    total_nfe_budget: int = 0,
    require_exact_division: bool = False,
    step_scale: float = 0.35,
    step_scale_decay: float = 1.0,
    min_step_scale: float = 0.05,
    proposal_mode: str = "variance_preserving",
    verifier_fallback: bool = True,
    device: str | Any = "cpu",
    dtype: Any = None,
    unpack_nfe: bool = False,
    on_discard: Callable[[Any], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> InferenceSearchResult:
    """Gradient-free zero-order latent noise search around the incumbent best latent.

    Maintains O(1) candidate buffer memory (`best_candidate` + `current_candidate`)
    and strict equal-NFE accounting across initial and perturbed noise proposals.
    """
    import torch

    if not callable(generate_fn):
        raise ConfigError("generate_fn must be callable")
    if not callable(verify_fn):
        raise ConfigError("verify_fn must be callable")
    if not isinstance(noise_shape, tuple) or not noise_shape:
        raise ConfigError("noise_shape must be a non-empty tuple of positive integers")
    for dim in noise_shape:
        _require_int(dim, "noise_shape dimension", minimum=1)

    if proposal_mode not in PROPOSAL_MODES:
        raise ConfigError(f"Unsupported proposal_mode {proposal_mode!r}; expected one of {PROPOSAL_MODES}")
    scale = _require_float(step_scale, "step_scale")
    if not (0.0 < scale <= 1.0):
        raise ConfigError(f"step_scale must be in (0.0, 1.0] (got {scale})")
    decay = _require_float(step_scale_decay, "step_scale_decay")
    if not (0.0 < decay <= 1.0):
        raise ConfigError(f"step_scale_decay must be in (0.0, 1.0] (got {decay})")
    min_scale = _require_float(min_step_scale, "min_step_scale")
    if not (0.0 < min_scale <= scale):
        raise ConfigError(f"min_step_scale must be in (0.0, step_scale] (got {min_scale})")

    budget = resolve_equal_nfe_budget(
        baseline_steps=baseline_steps,
        baseline_candidates=baseline_candidates,
        search_candidates=search_candidates,
        total_nfe_budget=total_nfe_budget,
        require_exact_division=require_exact_division,
    )

    target_device = torch.device(device)
    target_dtype = torch.float32 if dtype is None else dtype
    gen = _make_cpu_generator(seed)

    def _draw_standard_normal() -> tuple[int, Any]:
        child_seed = _next_child_seed(gen)
        noise_cpu = torch.randn(noise_shape, generator=gen, dtype=torch.float32, device="cpu")
        return child_seed, noise_cpu.to(device=target_device, dtype=target_dtype)

    has_best_payload = False
    best_candidate: Any = None
    best_latent: Any = None
    best_score: float | None = None
    best_index = -1
    best_seed = 0

    antithetic_anchor: Any = None
    antithetic_eps: Any = None
    antithetic_seed: int = 0

    current_scale = scale
    consumed_nfe = 0
    verifier_failures = 0
    fallback_used = False
    peak_retained = 0
    history: list[SearchStepRecord] = []

    cancelled = False
    for idx, step_budget in enumerate(budget.candidate_steps):
        if should_stop is not None and should_stop():
            cancelled = True
            break
        if consumed_nfe + step_budget > budget.total_nfe_budget:
            break

        if idx == 0 or best_latent is None:
            cand_seed, proposal_latent = _draw_standard_normal()
            direction = "initial"
        elif proposal_mode == "variance_preserving":
            cand_seed, eps = _draw_standard_normal()
            proposal_latent = _variance_preserving_step(best_latent, eps, current_scale)
            eps = None
            direction = "variance_preserving"
        elif proposal_mode == "slerp":
            cand_seed, eps = _draw_standard_normal()
            proposal_latent = _spherical_geodesic_step(best_latent, eps, current_scale)
            eps = None
            direction = "slerp"
        else:
            # Antithetic 2-point zero-order probe (+eps, -eps) around the pair anchor.
            if idx % 2 == 1:
                cand_seed, antithetic_eps = _draw_standard_normal()
                antithetic_anchor = best_latent
                antithetic_seed = cand_seed
                proposal_latent = _variance_preserving_step(antithetic_anchor, antithetic_eps, current_scale)
                direction = "antithetic_plus"
            else:
                cand_seed = antithetic_seed ^ 0x5A5A_5A5A
                anchor = antithetic_anchor if antithetic_anchor is not None else best_latent
                neg_eps = -antithetic_eps if antithetic_eps is not None else _draw_standard_normal()[1]
                proposal_latent = _variance_preserving_step(anchor, neg_eps, current_scale)
                antithetic_anchor = None
                antithetic_eps = None
                neg_eps = None
                direction = "antithetic_minus"

        produced = generate_fn(proposal_latent, step_budget)
        if unpack_nfe:
            if not isinstance(produced, tuple) or len(produced) != 2:
                proposal_latent = None
                raise ConfigError("unpack_nfe=True requires generate_fn to return (candidate, actual_nfe)")
            current_candidate, raw_nfe = produced
            produced = None
            step_nfe = _require_int(raw_nfe, "actual_nfe", minimum=1)
        else:
            current_candidate = produced
            produced = None
            step_nfe = step_budget

        if consumed_nfe + step_nfe > budget.total_nfe_budget:
            if on_discard is not None:
                on_discard(current_candidate)
            current_candidate = None
            proposal_latent = None
            raise ConfigError(
                f"Zero-order step {idx} consumed {step_nfe} NFEs, exceeding remaining budget "
                f"({budget.total_nfe_budget - consumed_nfe} of {budget.total_nfe_budget})"
            )
        consumed_nfe += step_nfe

        live_now = 1 + (1 if has_best_payload else 0)
        if live_now > peak_retained:
            peak_retained = live_now

        score, breakdown, v_status, v_error = _evaluate_verifier(
            verify_fn,
            current_candidate,
            verifier_fallback=verifier_fallback,
        )

        accepted = False
        superseded: Any = None
        had_superseded = False
        if v_status == "ok" and score is not None:
            if best_score is None or score > best_score:
                if has_best_payload and best_candidate is not current_candidate:
                    superseded = best_candidate
                    had_superseded = True
                best_candidate = current_candidate
                best_latent = proposal_latent
                has_best_payload = True
                best_score = score
                best_index = idx
                best_seed = cand_seed
                accepted = True
            elif idx > 0:
                current_scale = max(min_scale, current_scale * decay)
        else:
            verifier_failures += 1
            fallback_used = True
            if not has_best_payload:
                best_candidate = current_candidate
                best_latent = proposal_latent
                has_best_payload = True
                best_index = idx
                best_seed = cand_seed
                accepted = True

        # Drop losing candidate & latent references immediately for O(1) retention.
        if had_superseded and on_discard is not None:
            on_discard(superseded)
        superseded = None
        if not accepted and on_discard is not None and (not has_best_payload or current_candidate is not best_candidate):
            on_discard(current_candidate)
        current_candidate = None
        proposal_latent = None

        history.append(
            SearchStepRecord(
                step_index=idx,
                candidate_seed=cand_seed,
                allocated_nfe=step_budget,
                consumed_nfe=step_nfe,
                cumulative_nfe=consumed_nfe,
                score=score,
                accepted_as_best=accepted,
                verifier_status=v_status,
                verifier_error=v_error,
                breakdown=breakdown,
                proposal_direction=direction,
            )
        )

    antithetic_anchor = None
    antithetic_eps = None
    best_latent = None

    if cancelled:
        status = "cancelled"
    elif best_score is None:
        status = "fallback_unverified"
    elif verifier_failures > 0:
        status = "ok_partial_verifier_fallback"
    else:
        status = "ok"

    return InferenceSearchResult(
        mode="zero_order",
        status=status,
        best_candidate=best_candidate,
        best_score=best_score,
        best_index=best_index,
        best_seed=best_seed,
        target_nfe_budget=budget.total_nfe_budget,
        consumed_nfe=consumed_nfe,
        nfe_parity=(consumed_nfe == budget.total_nfe_budget),
        evaluated_candidates=len(history),
        verifier_failures=verifier_failures,
        fallback_used=fallback_used,
        peak_retained_candidates=peak_retained,
        final_retained_candidates=1 if has_best_payload else 0,
        history=tuple(history),
    )


__all__ = [
    "InferenceSearchResult",
    "NFEBudget",
    "PROPOSAL_MODES",
    "SEARCH_MODES",
    "SearchStepRecord",
    "resolve_equal_nfe_budget",
    "sequential_best_of_n",
    "zero_order_search",
]
