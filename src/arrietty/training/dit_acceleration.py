"""PyTorch-Native DiT Acceleration Stack for Arrietty v0.6.0.

Implements:
- StepCacheSession (`first_block_cache`, `teacache`, `taylorseer`) with fail-closed
  training/grad, turbo/unknown-schedule, and explicit branch/step guards, tuple-stream
  support, and transactional forward patching/restore.
- RuntimeQuantSession (`nvfp4`, `fp8_per_row`, `fp8_scaled`, `int8`, `nf4`) with
  exact-segment sensitive-layer protection, hardware capability gating, and
  deterministic fallback chains.
- CompileRuntimeSession, canonical duration bucketing, and the sequential 7-rule
  acceleration conflict resolution matrix (`resolve_acceleration_plan`).
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import nn
from torch.nn.utils import parametrize

from arrietty.config_base import ConfigError

CANONICAL_DURATION_BUCKETS_SEC: tuple[float, ...] = (15.0, 30.0, 60.0, 120.0)
VALID_STEP_CACHE_MODES: tuple[str, ...] = ("none", "first_block_cache", "teacache", "taylorseer")
VALID_QUANT_MODES: tuple[str, ...] = ("none", "fp8_per_row", "nvfp4", "fp8_scaled", "int8", "nf4")
VALID_COMPILE_MODES: tuple[str, ...] = (
    "none",
    "regional",
    "cudagraphs",
    "reduce_overhead",
    "max_autotune_no_cudagraphs",
)
VALID_COMPILE_SCOPES: tuple[str, ...] = ("none", "regional", "whole")

PROTECTED_AUDIO_SEGMENTS: frozenset[str] = frozenset(
    {
        "timestep",
        "timestep_embedder",
        "time_embed",
        "time_embedding",
        "tembed",
        "t_embed",
        "t_embedder",
        "t_block",
        "flow_head",
        "flowhead",
        "final_proj",
        "final_projection",
        "final_layer",
        "ada_ln",
        "adaln_modulation",
        "adaln_single",
        "modulation",
        "scale_shift_table",
        "x_embedder",
        "proj_in",
        "pos_embed",
        "lm_head",
        "lmhead",
        "vae",
        "vocoder",
        "lora_a",
        "lora_b",
        "lora_magnitude_vector",
        "modules_to_save",
    }
)
PROTECTED_AUDIO_SEGMENT_PREFIXES: tuple[str, ...] = ("norm", "ln_")


# ---------------------------------------------------------------------------
# Sensitive-layer filter & duration bucketing
# ---------------------------------------------------------------------------


def is_sensitive_audio_layer(
    fqn: str,
    *,
    extra_segments: Sequence[str] = (),
) -> bool:
    """Return True if any path segment in ``fqn`` is a protected audio/adapter layer.

    Uses exact segment membership and exact segment prefixes (never arbitrary
    substring matching) so transformer body projections like ``text_embed`` or
    ``blocks.0.attn.proj_out`` are never falsely excluded, while any descendant
    under a sensitive ancestor (e.g. ``vae.decoder.conv_out``) is protected.
    """
    if not fqn:
        return False
    extra = {seg.strip().lower() for seg in extra_segments if seg and seg.strip()}
    segments = [seg for seg in fqn.lower().split(".") if seg]
    for segment in segments:
        if segment in PROTECTED_AUDIO_SEGMENTS or segment in extra:
            return True
        if segment.startswith(PROTECTED_AUDIO_SEGMENT_PREFIXES):
            return True
    if segments and segments[-1] == "proj_out":
        body_containers = {
            "blocks",
            "layers",
            "transformer_blocks",
            "single_transformer_blocks",
            "attn",
            "self_attn",
            "cross_attn",
        }
        if not any(seg in body_containers for seg in segments[:-1]):
            return True
    return False


def snap_duration_bucket(duration_sec: float) -> float:
    """Snap a requested duration in seconds to a canonical compile bucket.

    Canonical buckets are ``(15.0, 30.0, 60.0, 120.0)``; durations above
    ``120.0`` round up to the next ``30.0``-second multiple.
    """
    if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)):
        raise ConfigError(f"duration_sec must be a finite positive number, got {duration_sec!r}")
    val = float(duration_sec)
    if not math.isfinite(val) or val <= 0.0:
        raise ConfigError(f"duration_sec must be a finite positive number, got {duration_sec!r}")
    for bucket in CANONICAL_DURATION_BUCKETS_SEC:
        if val <= bucket:
            return bucket
    return float(math.ceil(val / 30.0) * 30.0)


# ---------------------------------------------------------------------------
# StepCache: First-Block Cache, TeaCache, TaylorSeer
# ---------------------------------------------------------------------------


def _resolve_strict(strict: bool, fail_if_unsupported: bool | None) -> bool:
    if fail_if_unsupported is not None:
        return bool(strict or fail_if_unsupported)
    return bool(strict)


def _extract_stream_tensors(output: Any) -> tuple[str, tuple[torch.Tensor, ...]] | None:
    if isinstance(output, torch.Tensor):
        return "tensor", (output,)
    if isinstance(output, tuple) and output and all(isinstance(item, torch.Tensor) for item in output):
        return "tuple", output
    if isinstance(output, list) and output and all(isinstance(item, torch.Tensor) for item in output):
        return "list", tuple(output)
    return None


def _subtract_streams(final_out: Any, base_out: Any) -> tuple[str, tuple[torch.Tensor, ...]] | None:
    a = _extract_stream_tensors(final_out)
    b = _extract_stream_tensors(base_out)
    if a is None or b is None or a[0] != b[0] or len(a[1]) != len(b[1]):
        return None
    diffs = tuple((fa - ba).detach().clone() for fa, ba in zip(a[1], b[1]))
    return a[0], diffs


def _add_streams(base_out: Any, residual: tuple[str, tuple[torch.Tensor, ...]]) -> Any:
    extracted = _extract_stream_tensors(base_out)
    if extracted is None or extracted[0] != residual[0] or len(extracted[1]) != len(residual[1]):
        raise ConfigError("StepCache stream structure mismatch between block-0 output and cached residual")
    added = tuple(b + r.to(device=b.device, dtype=b.dtype) for b, r in zip(extracted[1], residual[1]))
    if residual[0] == "tuple":
        return added
    if residual[0] == "list":
        return list(added)
    return added[0]


def _relative_l1(current: torch.Tensor, reference: torch.Tensor) -> float:
    with torch.no_grad():
        cur = current.detach().float()
        ref = reference.detach().float()
        denom = float(ref.abs().mean().item())
        diff = float((cur - ref).abs().mean().item())
        if denom < 1e-8:
            return 0.0 if diff < 1e-8 else float("inf")
        return diff / denom


def _eval_poly(coeffs: tuple[float, ...] | None, value: float) -> float:
    if not coeffs:
        return value
    acc = 0.0
    for c in coeffs:
        acc = acc * value + float(c)
    return max(0.0, acc)


def _extrapolate_taylor_residual(
    history: list[tuple[float, tuple[bool, tuple[torch.Tensor, ...]]]],
    target_coord: float,
    order: int,
) -> tuple[bool, tuple[torch.Tensor, ...]] | None:
    if order == 2 and len(history) >= 3:
        (t0, r0), (t1, r1), (t2, r2) = history[-3], history[-2], history[-1]
        dt1 = t2 - t1
        dt0 = t1 - t0
        dt2 = t2 - t0
        if abs(dt1) < 1e-8 or abs(dt0) < 1e-8 or abs(dt2) < 1e-8:
            return None
        is_tuple = r2[0]
        extrap: list[torch.Tensor] = []
        step_a = target_coord - t2
        step_b = target_coord - t1
        for s0, s1, s2 in zip(r0[1], r1[1], r2[1]):
            d1 = (s2 - s1) / dt1
            d1_prev = (s1 - s0) / dt0
            d2 = (d1 - d1_prev) / dt2
            extrap.append(s2 + d1 * step_a + d2 * step_a * step_b)
        return is_tuple, tuple(extrap)

    if len(history) >= 2:
        (t1, r1), (t2, r2) = history[-2], history[-1]
        dt1 = t2 - t1
        if abs(dt1) < 1e-8:
            return None
        is_tuple = r2[0]
        step_a = target_coord - t2
        extrap = [s2 + ((s2 - s1) / dt1) * step_a for s1, s2 in zip(r1[1], r2[1])]
        return is_tuple, tuple(extrap)

    return None


@dataclass(frozen=True)
class StepCacheConfig:
    mode: str = "none"
    num_inference_steps: int | None = None
    rel_l1_thresh: float = 0.08
    warmup_steps: int = 2
    tail_steps: int = 1
    max_consecutive_skips: int = 3
    taylor_order: int = 1
    taylor_interval: int = 2
    poly_coeffs: tuple[float, ...] | None = None
    block_attr_candidates: tuple[str, ...] = (
        "blocks",
        "transformer_blocks",
        "layers",
        "single_transformer_blocks",
    )
    strict: bool = False
    fail_if_unsupported: bool | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_STEP_CACHE_MODES:
            raise ConfigError(f"Unsupported StepCache mode: {self.mode!r}")
        if self.num_inference_steps is not None and (
            isinstance(self.num_inference_steps, bool)
            or not isinstance(self.num_inference_steps, int)
            or self.num_inference_steps <= 0
        ):
            raise ConfigError(f"num_inference_steps must be a positive int or None, got {self.num_inference_steps!r}")
        if not math.isfinite(self.rel_l1_thresh) or self.rel_l1_thresh < 0.0:
            raise ConfigError(f"rel_l1_thresh must be finite and >= 0, got {self.rel_l1_thresh!r}")
        if self.warmup_steps < 0 or self.tail_steps < 0 or self.max_consecutive_skips < 0:
            raise ConfigError("warmup_steps, tail_steps, and max_consecutive_skips must be >= 0")
        if self.taylor_order not in (1, 2):
            raise ConfigError(f"taylor_order must be 1 or 2, got {self.taylor_order!r}")
        if self.taylor_interval < 1:
            raise ConfigError(f"taylor_interval must be >= 1, got {self.taylor_interval!r}")
        if self.poly_coeffs is not None and not all(math.isfinite(float(c)) for c in self.poly_coeffs):
            raise ConfigError("poly_coeffs must contain only finite floats")

    @property
    def is_strict(self) -> bool:
        return _resolve_strict(self.strict, self.fail_if_unsupported)


@dataclass
class StepCacheStats:
    mode: str = "none"
    total_steps: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    bypassed: bool = False
    bypass_reason: str | None = None
    branch_hits: dict[str, int] = field(default_factory=dict)
    branch_misses: dict[str, int] = field(default_factory=dict)


@dataclass
class _BranchCacheState:
    signature: tuple[Any, ...] | None = None
    anchor_b0: torch.Tensor | None = None
    prev_b0: torch.Tensor | None = None
    accumulated_dist: float = 0.0
    cached_residual: tuple[bool, tuple[torch.Tensor, ...]] | None = None
    consecutive_skips: int = 0
    taylor_history: list[tuple[float, tuple[bool, tuple[torch.Tensor, ...]]]] = field(default_factory=list)


@dataclass
class _StepContext:
    step_idx: int
    branch: str
    sigma: float | None = None
    cond_hash: str | None = None


@dataclass
class _PassState:
    decision: str  # "hit" | "miss" | "bypass"
    branch: str | None
    coord: float
    b0_out: Any
    extrapolated_residual: tuple[bool, tuple[torch.Tensor, ...]] | None = None


class StepCacheSession:
    """Context manager that attaches PyTorch-native step caching to a DiT block list."""

    def __init__(
        self,
        model: nn.Module,
        config: StepCacheConfig,
        *,
        blocks: Sequence[nn.Module] | None = None,
    ) -> None:
        self._model = model
        self.config = config
        self._explicit_blocks = list(blocks) if blocks is not None else None
        self.stats = StepCacheStats(mode=config.mode)
        self._blocks: list[nn.Module] = []
        self._patched: list[tuple[nn.Module, Callable[..., Any]]] = []
        self._branch_states: dict[str, _BranchCacheState] = {}
        self._active_ctx: _StepContext | None = None
        self._active_pass: _PassState | None = None

    def _discover_blocks(self) -> list[nn.Module]:
        if self._explicit_blocks is not None:
            return list(self._explicit_blocks)
        for attr in self.config.block_attr_candidates:
            candidate = getattr(self._model, attr, None)
            if isinstance(candidate, (nn.ModuleList, list, tuple)) and len(candidate) >= 2:
                return list(candidate)
        for module in self._model.modules():
            if isinstance(module, nn.ModuleList) and len(module) >= 2:
                return list(module)
        return []

    def reset(self) -> None:
        """Clear all per-branch cached tensors and Taylor histories."""
        self._branch_states.clear()
        self._active_pass = None

    def begin_step(
        self,
        step_idx: int,
        *,
        branch: str = "cond",
        sigma: float | None = None,
        cond_hash: str | None = None,
    ) -> None:
        if not branch or not isinstance(branch, str):
            raise ConfigError(f"StepCache branch must be a non-empty string, got {branch!r}")
        if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0:
            raise ConfigError(f"StepCache step_idx must be a non-negative int, got {step_idx!r}")
        self._active_ctx = _StepContext(step_idx=step_idx, branch=branch, sigma=sigma, cond_hash=cond_hash)

    def end_step(self) -> None:
        self._active_ctx = None
        self._active_pass = None

    @contextlib.contextmanager
    def step_context(
        self,
        step_idx: int,
        *,
        branch: str = "cond",
        sigma: float | None = None,
        cond_hash: str | None = None,
    ) -> Iterator[StepCacheSession]:
        prev = self._active_ctx
        self.begin_step(step_idx, branch=branch, sigma=sigma, cond_hash=cond_hash)
        try:
            yield self
        finally:
            self._active_ctx = prev
            self._active_pass = None

    def _restore(self) -> None:
        for blk, orig_forward in reversed(self._patched):
            blk.forward = orig_forward  # type: ignore[method-assign]
        self._patched.clear()
        self._active_pass = None

    def _handle_guard(self, reason: str, message: str) -> None:
        if self.config.is_strict:
            raise ConfigError(message)
        self.stats.bypassed = True
        self.stats.bypass_reason = reason

    def __enter__(self) -> StepCacheSession:
        if self.config.mode == "none":
            self.stats.bypassed = True
            self.stats.bypass_reason = "disabled"
            return self

        if self._model.training:
            self._handle_guard(
                "training_or_grad_enabled",
                "StepCacheSession cannot be entered while model.training is True",
            )
            return self

        if self.config.num_inference_steps is None:
            self._handle_guard(
                "unknown_schedule",
                "StepCacheSession requires explicit num_inference_steps (unknown schedule fails closed)",
            )
            return self

        if self.config.num_inference_steps <= 8:
            self._handle_guard(
                "turbo_steps_guard",
                f"StepCacheSession refuses turbo/distilled schedules with <= 8 steps (got {self.config.num_inference_steps})",
            )
            return self

        blocks = self._discover_blocks()
        if len(blocks) < 2:
            self._handle_guard(
                "insufficient_blocks",
                f"StepCacheSession requires at least 2 transformer blocks, found {len(blocks)}",
            )
            return self

        self._blocks = blocks
        last_idx = len(blocks) - 1
        try:
            for idx, blk in enumerate(blocks):
                orig_forward = blk.forward
                if idx == 0:
                    wrapped = self._make_block0_wrapper(orig_forward)
                elif idx == last_idx:
                    wrapped = self._make_last_block_wrapper(orig_forward)
                else:
                    wrapped = self._make_mid_block_wrapper(orig_forward)
                blk.forward = wrapped  # type: ignore[method-assign]
                self._patched.append((blk, orig_forward))
        except Exception:
            self._restore()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._restore()
        return False

    def _make_block0_wrapper(self, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self._model.training or torch.is_grad_enabled():
                if self.config.is_strict:
                    raise ConfigError("StepCache cannot execute while model.training or torch.is_grad_enabled() is True")
                self.stats.bypassed = True
                self.stats.bypass_reason = "training_or_grad_enabled"
                out0 = orig_forward(*args, **kwargs)
                self._active_pass = _PassState(decision="bypass", branch=None, coord=0.0, b0_out=out0)
                return out0

            ctx = self._active_ctx
            if ctx is None:
                if self.config.is_strict:
                    raise ConfigError("StepCache forward invoked without an active step_context(step_idx, branch=...)")
                self.stats.bypass_reason = "missing_branch_context"
                out0 = orig_forward(*args, **kwargs)
                self._active_pass = _PassState(decision="bypass", branch=None, coord=0.0, b0_out=out0)
                return out0

            out0 = orig_forward(*args, **kwargs)
            extracted = _extract_stream_tensors(out0)
            if extracted is None:
                if self.config.is_strict:
                    raise ConfigError("StepCache only supports Tensor, tuple[Tensor, ...], or list[Tensor] block outputs")
                self._active_pass = _PassState(decision="bypass", branch=ctx.branch, coord=float(ctx.step_idx), b0_out=out0)
                return out0

            container_kind, tensors = extracted
            primary = tensors[0]
            sig = (container_kind, tuple((tuple(t.shape), t.dtype, t.device) for t in tensors), ctx.cond_hash)
            bstate = self._branch_states.setdefault(ctx.branch, _BranchCacheState())
            if bstate.signature is not None and bstate.signature != sig:
                bstate = _BranchCacheState(signature=sig)
                self._branch_states[ctx.branch] = bstate
            else:
                bstate.signature = sig

            total_steps = self.config.num_inference_steps or 0
            in_warmup = ctx.step_idx < self.config.warmup_steps
            in_tail = ctx.step_idx >= max(0, total_steps - self.config.tail_steps)
            can_skip_budget = bstate.consecutive_skips < self.config.max_consecutive_skips
            coord = float(ctx.sigma) if ctx.sigma is not None else float(ctx.step_idx)

            decision = "miss"
            extrap_res: tuple[str, tuple[torch.Tensor, ...]] | None = None

            if not in_warmup and not in_tail and can_skip_budget:
                mode = self.config.mode
                if mode == "first_block_cache":
                    if bstate.anchor_b0 is not None and bstate.cached_residual is not None:
                        rel_l1 = _relative_l1(primary, bstate.anchor_b0)
                        if rel_l1 <= self.config.rel_l1_thresh:
                            decision = "hit"
                elif mode == "teacache":
                    if bstate.prev_b0 is not None and bstate.cached_residual is not None:
                        raw_l1 = _relative_l1(primary, bstate.prev_b0)
                        scaled = _eval_poly(self.config.poly_coeffs, raw_l1)
                        bstate.accumulated_dist += scaled
                        if bstate.accumulated_dist < self.config.rel_l1_thresh:
                            decision = "hit"
                        else:
                            bstate.accumulated_dist = 0.0
                    else:
                        bstate.accumulated_dist = 0.0
                elif mode == "taylorseer":
                    min_samples = 3 if self.config.taylor_order == 2 else 2
                    is_skip_step = (ctx.step_idx % self.config.taylor_interval) != 0
                    if is_skip_step and len(bstate.taylor_history) >= min_samples:
                        extrap_res = _extrapolate_taylor_residual(
                            bstate.taylor_history,
                            coord,
                            self.config.taylor_order,
                        )
                        if extrap_res is not None:
                            decision = "hit"

            # Update per-step reference tensors for TeaCache / FBC
            bstate.prev_b0 = primary.detach().clone()
            if decision == "miss":
                bstate.anchor_b0 = primary.detach().clone()

            b0_saved = list(out0) if isinstance(out0, list) else out0
            self._active_pass = _PassState(
                decision=decision,
                branch=ctx.branch,
                coord=coord,
                b0_out=b0_saved,
                extrapolated_residual=extrap_res,
            )
            return out0

        return wrapped

    def _make_mid_block_wrapper(self, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            pstate = self._active_pass
            if pstate is not None and pstate.decision == "hit":
                return list(pstate.b0_out) if isinstance(pstate.b0_out, list) else pstate.b0_out
            return orig_forward(*args, **kwargs)

        return wrapped

    def _make_last_block_wrapper(self, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            pstate = self._active_pass
            try:
                if pstate is None or pstate.decision == "bypass" or pstate.branch is None:
                    return orig_forward(*args, **kwargs)

                bstate = self._branch_states[pstate.branch]
                self.stats.total_steps += 1

                if pstate.decision == "hit":
                    residual = (
                        pstate.extrapolated_residual
                        if pstate.extrapolated_residual is not None
                        else bstate.cached_residual
                    )
                    if residual is None:
                        return orig_forward(*args, **kwargs)
                    bstate.consecutive_skips += 1
                    self.stats.cache_hits += 1
                    self.stats.branch_hits[pstate.branch] = self.stats.branch_hits.get(pstate.branch, 0) + 1
                    return _add_streams(pstate.b0_out, residual)

                # Full compute miss path
                final_out = orig_forward(*args, **kwargs)
                residual = _subtract_streams(final_out, pstate.b0_out)
                if residual is not None:
                    bstate.cached_residual = residual
                    if self.config.mode == "taylorseer":
                        bstate.taylor_history.append((pstate.coord, residual))
                        if len(bstate.taylor_history) > 4:
                            bstate.taylor_history = bstate.taylor_history[-4:]
                bstate.consecutive_skips = 0
                self.stats.cache_misses += 1
                self.stats.branch_misses[pstate.branch] = self.stats.branch_misses.get(pstate.branch, 0) + 1
                return final_out
            finally:
                self._active_pass = None

        return wrapped


# ---------------------------------------------------------------------------
# Runtime Quantization: Capability Gate & RuntimeQuantSession
# ---------------------------------------------------------------------------


def _parse_version_pair(version_str: str | None) -> tuple[int, int] | None:
    if not version_str:
        return None
    parts: list[int] = []
    for raw in str(version_str).split(".")[:2]:
        digits = ""
        for ch in raw:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
    if len(parts) < 2:
        return None
    return (parts[0], parts[1])


def _probe_torchao_features() -> tuple[bool, bool, bool]:
    try:
        import torchao.quantization as tq  # type: ignore[import-not-found]
    except Exception:
        return False, False, False
    has_nvfp4 = hasattr(tq, "NVFP4DynamicActivationNVFP4WeightConfig")
    has_fp8 = hasattr(tq, "Float8DynamicActivationFloat8WeightConfig") and hasattr(tq, "PerRow")
    has_int8 = hasattr(tq, "Int8WeightOnlyConfig")
    return has_nvfp4, has_fp8, has_int8


def _probe_bitsandbytes() -> bool:
    try:
        import bitsandbytes.nn  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return False
    return True


@dataclass(frozen=True)
class QuantCapability:
    device_type: str
    sm: tuple[int, int] | None
    torch_version: tuple[int, int]
    cuda_version: tuple[int, int] | None
    supports_nvfp4: bool
    supports_fp8_per_row: bool
    supports_fp8_scaled: bool
    supports_int8: bool
    supports_nf4: bool
    reasons: dict[str, str] = field(default_factory=dict)


def probe_quant_capability(
    device: torch.device | str | None = None,
    *,
    capability_override: dict[str, Any] | None = None,
) -> QuantCapability:
    """Inspect hardware/software support for runtime quantization modes."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    device_type = dev.type
    override = capability_override or {}

    torch_ver = override.get("torch_version")
    if torch_ver is None:
        torch_ver = _parse_version_pair(torch.__version__) or (0, 0)
    else:
        torch_ver = (int(torch_ver[0]), int(torch_ver[1]))

    cuda_ver = override.get("cuda_version")
    if cuda_ver is not None:
        cuda_ver = (int(cuda_ver[0]), int(cuda_ver[1]))
    elif device_type == "cuda":
        cuda_ver = _parse_version_pair(torch.version.cuda)

    sm = override.get("sm")
    if sm is not None:
        sm = (int(sm[0]), int(sm[1]))
    elif device_type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        sm = tuple(int(v) for v in torch.cuda.get_device_capability(idx))  # type: ignore[assignment]

    if any(k in override for k in ("torchao_nvfp4", "torchao_fp8", "torchao_int8")):
        ao_nvfp4 = bool(override.get("torchao_nvfp4", False))
        ao_fp8 = bool(override.get("torchao_fp8", False))
        ao_int8 = bool(override.get("torchao_int8", ao_fp8 or ao_nvfp4))
    else:
        ao_nvfp4, ao_fp8, ao_int8 = _probe_torchao_features()

    bnb_ok = bool(override["bitsandbytes"]) if "bitsandbytes" in override else _probe_bitsandbytes()

    reasons: dict[str, str] = {}

    # NVFP4: CUDA sm >= (10, 0) (Blackwell sm_100 / RTX 5090 sm_120), PyTorch >= 2.7, CUDA >= 12.8, torchao NVFP4
    nvfp4_missing: list[str] = []
    if device_type != "cuda":
        nvfp4_missing.append(f"CUDA device required (got {device_type})")
    if sm is None or sm < (10, 0):
        nvfp4_missing.append(f"Blackwell sm >= (10, 0) required (got {sm})")
    if torch_ver < (2, 7):
        nvfp4_missing.append(f"PyTorch >= 2.7 required (got {torch_ver})")
    if cuda_ver is None or cuda_ver < (12, 8):
        nvfp4_missing.append(f"CUDA >= 12.8 required (got {cuda_ver})")
    if not ao_nvfp4:
        nvfp4_missing.append("torchao NVFP4DynamicActivationNVFP4WeightConfig unavailable")
    supports_nvfp4 = len(nvfp4_missing) == 0
    if nvfp4_missing:
        reasons["nvfp4"] = "; ".join(nvfp4_missing)

    # FP8 Per-Row: CUDA sm >= (9, 0) (Hopper/Blackwell) + torchao FP8 PerRow
    # (torchao PerRow enforces is_sm_at_least_90(); Ada sm_89 uses PerTensor FP8 via fp8_scaled)
    fp8_missing: list[str] = []
    if device_type != "cuda":
        fp8_missing.append(f"CUDA device required (got {device_type})")
    if sm is None or sm < (9, 0):
        fp8_missing.append(
            f"Hopper/Blackwell sm >= (9, 0) required for torchao PerRow FP8 (got {sm}); "
            "Ada sm_89 uses PerTensor FP8 via fp8_scaled"
        )
    if not ao_fp8:
        fp8_missing.append("torchao Float8DynamicActivationFloat8WeightConfig(PerRow) unavailable")
    supports_fp8_per_row = len(fp8_missing) == 0
    if fp8_missing:
        reasons["fp8_per_row"] = "; ".join(fp8_missing)

    # NF4: CUDA + bitsandbytes
    nf4_missing: list[str] = []
    if device_type != "cuda":
        nf4_missing.append(f"CUDA device required (got {device_type})")
    if not bnb_ok:
        nf4_missing.append("bitsandbytes unavailable")
    supports_nf4 = len(nf4_missing) == 0
    if nf4_missing:
        reasons["nf4"] = "; ".join(nf4_missing)

    # INT8: torchao Int8WeightOnlyConfig
    supports_int8 = ao_int8
    if not supports_int8:
        reasons["int8"] = "torchao Int8WeightOnlyConfig unavailable"

    return QuantCapability(
        device_type=device_type,
        sm=sm,
        torch_version=torch_ver,
        cuda_version=cuda_ver,
        supports_nvfp4=supports_nvfp4,
        supports_fp8_per_row=supports_fp8_per_row,
        supports_fp8_scaled=True,
        supports_int8=supports_int8,
        supports_nf4=supports_nf4,
        reasons=reasons,
    )


@dataclass(frozen=True)
class RuntimeQuantConfig:
    mode: str = "none"
    strict: bool = False
    fail_if_unsupported: bool | None = None
    frozen_only: bool = True
    extra_sensitive_segments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in VALID_QUANT_MODES:
            raise ConfigError(f"Unsupported runtime quantization mode: {self.mode!r}")

    @property
    def is_strict(self) -> bool:
        return _resolve_strict(self.strict, self.fail_if_unsupported)


@dataclass(frozen=True)
class RuntimeQuantReport:
    requested_mode: str
    effective_mode: str
    quantized_count: int
    skipped_sensitive_count: int
    fallback_reason: str | None = None


def _is_eligible_linear(module: nn.Module, *, frozen_only: bool) -> bool:
    if type(module) is not nn.Linear or parametrize.is_parametrized(module):
        return False
    if frozen_only and any(p.requires_grad for p in module.parameters(recurse=False)):
        return False
    return True


def _collect_protected_modules(model: nn.Module, extra_segments: Sequence[str] = ()) -> set[nn.Module]:
    """Identify all modules protected by sensitive FQN segments (including aliases & fp32 hints)."""
    protected: set[nn.Module] = set()
    for fqn, module in model.named_modules(remove_duplicate=False):
        if is_sensitive_audio_layer(fqn, extra_segments=extra_segments):
            protected.add(module)
    for module in model.modules():
        fp32_hints = (
            *(getattr(module, "_keep_in_fp32_modules", None) or ()),
            *(getattr(module, "_keep_in_fp32_modules_strict", None) or ()),
        )
        if fp32_hints:
            for name, child in module.named_modules(remove_duplicate=False):
                if any(f".{prefix}." in f".{name}." for prefix in fp32_hints):
                    protected.add(child)
    return protected


def _resolve_effective_quant_mode(
    requested: str,
    cap: QuantCapability,
    *,
    strict: bool,
) -> tuple[str, str | None]:
    if requested == "none":
        return "none", None

    supported_map = {
        "nvfp4": cap.supports_nvfp4,
        "fp8_per_row": cap.supports_fp8_per_row,
        "fp8_scaled": cap.supports_fp8_scaled,
        "int8": cap.supports_int8,
        "nf4": cap.supports_nf4,
    }
    if supported_map[requested]:
        return requested, None

    reason = cap.reasons.get(requested, f"{requested} unsupported on {cap.device_type}")
    if strict:
        raise ConfigError(f"Runtime quantization mode {requested!r} is unsupported: {reason}")

    if cap.device_type != "cuda":
        return "none", reason

    if requested == "nvfp4":
        if cap.supports_fp8_per_row:
            return "fp8_per_row", reason
        if cap.supports_fp8_scaled:
            return "fp8_scaled", reason
        return "none", reason
    if requested == "fp8_per_row":
        if cap.supports_fp8_scaled:
            return "fp8_scaled", reason
        return "none", reason
    return "none", reason


def _infer_model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def quantize_runtime_model(
    model: nn.Module,
    config: RuntimeQuantConfig,
    *,
    device: torch.device | str | None = None,
    capability_override: dict[str, Any] | None = None,
) -> RuntimeQuantReport:
    """Permanently quantize eligible Linear modules of ``model`` in-place.

    Sensitive audio/adapter layers (and any shared module aliased under a
    sensitive FQN) are always kept untouched in their original precision.
    """
    dev = torch.device(device) if device is not None else _infer_model_device(model)
    cap = probe_quant_capability(dev, capability_override=capability_override)
    effective, fallback_reason = _resolve_effective_quant_mode(
        config.mode,
        cap,
        strict=config.is_strict,
    )

    protected = _collect_protected_modules(model, config.extra_sensitive_segments)
    skipped_sensitive = len({m for m in protected if type(m) is nn.Linear})

    if effective == "none":
        return RuntimeQuantReport(
            requested_mode=config.mode,
            effective_mode="none",
            quantized_count=0,
            skipped_sensitive_count=skipped_sensitive,
            fallback_reason=fallback_reason,
        )

    if effective == "fp8_scaled":
        # On Ada/Hopper/Blackwell CUDA GPUs (sm >= 8.9) with torchao installed,
        # prefer hardware-accelerated FP8 PerTensor tensor-core GEMMs over
        # software dequantization, falling back cleanly to FP8ScaledLinear.
        use_torchao_pertensor = (
            dev.type == "cuda"
            and cap.sm is not None
            and cap.sm >= (8, 9)
            and (
                bool(capability_override.get("torchao_fp8", False))
                if capability_override is not None and "torchao_fp8" in capability_override
                else True
            )
        )
        if use_torchao_pertensor:
            try:
                import torchao.quantization as tq  # type: ignore[import-not-found]

                if hasattr(tq, "Float8DynamicActivationFloat8WeightConfig") and hasattr(tq, "PerTensor"):
                    ao_cfg = tq.Float8DynamicActivationFloat8WeightConfig(granularity=tq.PerTensor())
                    selected_pt: set[nn.Module] = set()

                    def _pt_filter_fn(module: nn.Module, fqn: str) -> bool:
                        if module in protected or is_sensitive_audio_layer(
                            fqn, extra_segments=config.extra_sensitive_segments
                        ):
                            return False
                        if not _is_eligible_linear(module, frozen_only=config.frozen_only):
                            return False
                        if module.in_features % 16 != 0 or module.out_features % 16 != 0:
                            return False
                        selected_pt.add(module)
                        return True

                    tq.quantize_(model, ao_cfg, filter_fn=_pt_filter_fn, device=dev)
                    return RuntimeQuantReport(
                        requested_mode=config.mode,
                        effective_mode=effective,
                        quantized_count=len(selected_pt),
                        skipped_sensitive_count=skipped_sensitive,
                        fallback_reason=fallback_reason,
                    )
            except Exception:
                pass

        from arrietty.training.peft_native import FP8ScaledLinear

        replacements: dict[nn.Module, nn.Module] = {}
        bindings: list[tuple[nn.Module, str, nn.Module]] = []
        for parent in model.modules():
            if isinstance(parent, (nn.MultiheadAttention, nn.TransformerEncoderLayer)):
                continue
            for name, child in parent._modules.items():
                if child is None or child in protected or not _is_eligible_linear(child, frozen_only=config.frozen_only):
                    continue
                if child not in replacements:
                    child_dev = child.weight.device if device is None else dev
                    replacements[child] = FP8ScaledLinear(child).to(child_dev).train(child.training)
                bindings.append((parent, name, replacements[child]))
        for parent, name, replacement in bindings:
            setattr(parent, name, replacement)
        return RuntimeQuantReport(
            requested_mode=config.mode,
            effective_mode=effective,
            quantized_count=len(replacements),
            skipped_sensitive_count=skipped_sensitive,
            fallback_reason=fallback_reason,
        )

    if effective == "nf4":
        from bitsandbytes.nn import Linear4bit, Params4bit  # type: ignore[import-not-found]

        replacements = {}
        biases: dict[nn.Parameter, nn.Parameter] = {}
        bindings = []
        for parent in model.modules():
            if isinstance(parent, (nn.MultiheadAttention, nn.TransformerEncoderLayer)):
                continue
            for name, child in parent._modules.items():
                if child is None or child in protected or not _is_eligible_linear(child, frozen_only=config.frozen_only):
                    continue
                if child not in replacements:
                    rep = Linear4bit(
                        child.in_features,
                        child.out_features,
                        bias=False,
                        compress_statistics=True,
                        quant_type="nf4",
                    )
                    rep.weight = Params4bit(
                        child.weight.detach(),
                        requires_grad=False,
                        quant_type="nf4",
                        compress_statistics=True,
                        module=rep,
                    )
                    replacements[child] = rep.to(dev).train(child.training)
                    if child.bias is not None:
                        bias_data = child.bias.detach().to(dev)
                        if child.bias not in biases:
                            biases[child.bias] = (
                                child.bias
                                if bias_data.device == child.bias.device
                                else nn.Parameter(bias_data, requires_grad=False)
                            )
                        replacements[child].bias = biases[child.bias]
                bindings.append((parent, name, replacements[child]))
        for parent, name, replacement in bindings:
            setattr(parent, name, replacement)
        return RuntimeQuantReport(
            requested_mode=config.mode,
            effective_mode=effective,
            quantized_count=len(replacements),
            skipped_sensitive_count=skipped_sensitive,
            fallback_reason=fallback_reason,
        )

    # torchao paths: nvfp4, fp8_per_row, int8
    import torchao.quantization as tq  # type: ignore[import-not-found]

    if effective == "nvfp4":
        ao_cfg = tq.NVFP4DynamicActivationNVFP4WeightConfig()
    elif effective == "fp8_per_row":
        ao_cfg = tq.Float8DynamicActivationFloat8WeightConfig(granularity=tq.PerRow())
    else:
        ao_cfg = tq.Int8WeightOnlyConfig()

    selected: set[nn.Module] = set()

    def _filter_fn(module: nn.Module, fqn: str) -> bool:
        if module in protected or is_sensitive_audio_layer(fqn, extra_segments=config.extra_sensitive_segments):
            return False
        if not _is_eligible_linear(module, frozen_only=config.frozen_only):
            return False
        if effective in {"nvfp4", "fp8_per_row"} and (
            module.in_features % 16 != 0 or module.out_features % 16 != 0
        ):
            return False
        selected.add(module)
        return True

    tq.quantize_(model, ao_cfg, filter_fn=_filter_fn, device=dev)
    return RuntimeQuantReport(
        requested_mode=config.mode,
        effective_mode=effective,
        quantized_count=len(selected),
        skipped_sensitive_count=skipped_sensitive,
        fallback_reason=fallback_reason,
    )


class RuntimeQuantSession:
    """Context manager applying permanent in-place runtime quantization on ``__enter__``.

    Returns a :class:`RuntimeQuantReport`. Module conversion is intentionally
    permanent (models are not dequantized on ``__exit__``).
    """

    def __init__(
        self,
        model: nn.Module,
        config: RuntimeQuantConfig,
        *,
        device: torch.device | str | None = None,
        capability_override: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self.config = config
        self._device = device
        self._capability_override = capability_override
        self.report: RuntimeQuantReport | None = None

    def __enter__(self) -> RuntimeQuantReport:
        self.report = quantize_runtime_model(
            self._model,
            self.config,
            device=self._device,
            capability_override=self._capability_override,
        )
        return self.report

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


# ---------------------------------------------------------------------------
# CompileRuntimeSession & Sequential Conflict Matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccelerationPlan:
    compile_requested: str
    compile_effective: str
    compile_scope: str
    step_cache_requested: str
    step_cache_effective: str
    quant_requested: str
    quant_effective: str
    steering_static_buffers: bool
    conflicts: tuple[str, ...] = ()


def resolve_acceleration_plan(
    *,
    compile_mode: str = "none",
    step_cache_mode: str = "none",
    num_inference_steps: int | None = None,
    block_swap_active: bool = False,
    steering_active: bool = False,
    quant_mode: str = "none",
    device_type: str = "cuda",
    strict: bool = False,
) -> AccelerationPlan:
    """Resolve conflicts across StepCache, BlockSwap, Compile, Steering, and Quantization.

    Evaluates rules 1..7 strictly in deterministic precedence order. When
    ``strict=True``, any unsupported interaction raises :class:`ConfigError`.
    """
    if compile_mode not in VALID_COMPILE_MODES:
        raise ConfigError(f"Unsupported compile_mode: {compile_mode!r}")
    if step_cache_mode not in VALID_STEP_CACHE_MODES:
        raise ConfigError(f"Unsupported step_cache_mode: {step_cache_mode!r}")
    if quant_mode not in VALID_QUANT_MODES:
        raise ConfigError(f"Unsupported quant_mode: {quant_mode!r}")

    compile_eff = compile_mode
    compile_scope = "none" if compile_mode == "none" else ("regional" if compile_mode == "regional" else "whole")
    step_cache_eff = step_cache_mode
    quant_eff = quant_mode
    steering_static = bool(steering_active)
    conflicts: list[str] = []

    # Rule 1: Turbo / Unknown Schedule
    if step_cache_eff != "none" and (num_inference_steps is None or num_inference_steps <= 8):
        if strict:
            raise ConfigError("StepCache requires num_inference_steps > 8 (turbo_or_unknown_steps)")
        step_cache_eff = "none"
        conflicts.append("turbo_or_unknown_steps")

    # Rule 2: BlockSwap x StepCache
    if block_swap_active and step_cache_eff != "none":
        if strict:
            raise ConfigError("BlockSwap is incompatible with StepCache (block_swap_incompatible_with_step_cache)")
        step_cache_eff = "none"
        conflicts.append("block_swap_incompatible_with_step_cache")

    # Rule 3: Non-CUDA x CUDA Graphs
    if device_type != "cuda" and compile_eff in ("cudagraphs", "reduce_overhead"):
        if strict:
            raise ConfigError(f"Compile mode {compile_eff!r} requires CUDA (cudagraphs_requires_cuda)")
        compile_eff = "regional"
        compile_scope = "regional"
        conflicts.append("cudagraphs_requires_cuda")

    # Rule 4: BlockSwap x Compile
    if block_swap_active and compile_eff != "none":
        if compile_eff in ("cudagraphs", "reduce_overhead", "max_autotune_no_cudagraphs") and strict:
            raise ConfigError(
                f"BlockSwap requires regional compilation, incompatible with {compile_eff!r} "
                "(block_swap_requires_regional_compile)"
            )
        if compile_eff != "regional" or compile_scope != "regional":
            conflicts.append("block_swap_requires_regional_compile")
        compile_eff = "regional"
        compile_scope = "regional"

    # Rule 5: StepCache x Compile
    if step_cache_eff != "none" and compile_eff != "none":
        if compile_eff in ("cudagraphs", "reduce_overhead"):
            if strict:
                raise ConfigError(
                    f"StepCache is incompatible with {compile_eff!r} "
                    "(step_cache_incompatible_with_cudagraphs)"
                )
            compile_eff = "max_autotune_no_cudagraphs"
            conflicts.append("step_cache_incompatible_with_cudagraphs")
        compile_scope = "regional"

    # Rule 6: Steering x CUDA Graphs
    if steering_active and compile_eff in ("cudagraphs", "reduce_overhead"):
        if strict:
            raise ConfigError(
                f"Activation steering hooks are incompatible with {compile_eff!r} "
                "(steering_hooks_downgrade_cudagraphs)"
            )
        compile_eff = "max_autotune_no_cudagraphs"
        conflicts.append("steering_hooks_downgrade_cudagraphs")

    # Rule 7: Quant x BlockSwap
    if block_swap_active and quant_eff in ("fp8_per_row", "nvfp4"):
        if strict:
            raise ConfigError(
                f"torchao tensor-subclass mode {quant_eff!r} is incompatible with BlockSwap "
                "(torchao_subclass_incompatible_with_block_swap)"
            )
        quant_eff = "fp8_scaled"
        conflicts.append("torchao_subclass_incompatible_with_block_swap")

    return AccelerationPlan(
        compile_requested=compile_mode,
        compile_effective=compile_eff,
        compile_scope=compile_scope,
        step_cache_requested=step_cache_mode,
        step_cache_effective=step_cache_eff,
        quant_requested=quant_mode,
        quant_effective=quant_eff,
        steering_static_buffers=steering_static,
        conflicts=tuple(conflicts),
    )


@dataclass(frozen=True)
class CompileRuntimeConfig:
    mode: str = "none"
    scope: str = "whole"
    duration_sec: float | None = None
    strict: bool = False
    fail_if_unsupported: bool | None = None
    block_attr_candidates: tuple[str, ...] = (
        "blocks",
        "transformer_blocks",
        "layers",
        "single_transformer_blocks",
    )

    def __post_init__(self) -> None:
        if self.mode not in VALID_COMPILE_MODES:
            raise ConfigError(f"Unsupported compile mode: {self.mode!r}")
        if self.scope not in VALID_COMPILE_SCOPES:
            raise ConfigError(f"Unsupported compile scope: {self.scope!r}")
        if self.duration_sec is not None:
            snap_duration_bucket(self.duration_sec)

    @property
    def is_strict(self) -> bool:
        return _resolve_strict(self.strict, self.fail_if_unsupported)


@dataclass
class CompileRuntimeReport:
    requested_mode: str
    effective_mode: str
    scope: str
    bucket_duration_sec: float | None
    compiled_modules: int
    fallback_reason: str | None = None


def _torch_compile_kwargs(mode: str) -> dict[str, Any]:
    if mode == "cudagraphs":
        return {"mode": "reduce-overhead"}
    if mode == "reduce_overhead":
        return {"mode": "reduce-overhead"}
    if mode == "max_autotune_no_cudagraphs":
        return {"mode": "max-autotune-no-cudagraphs"}
    return {"mode": "default"}


class CompileRuntimeSession:
    """Transactional context manager applying ``torch.compile`` regionally or whole-model."""

    def __init__(
        self,
        model: nn.Module,
        config: CompileRuntimeConfig,
        *,
        blocks: Sequence[nn.Module] | None = None,
        compiler_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._model = model
        self.config = config
        self._explicit_blocks = list(blocks) if blocks is not None else None
        self._compiler_fn = compiler_fn or getattr(torch, "compile", None)
        self._patched: list[tuple[nn.Module, Callable[..., Any]]] = []
        self.report: CompileRuntimeReport | None = None

    def _discover_blocks(self) -> list[nn.Module]:
        if self._explicit_blocks is not None:
            return list(self._explicit_blocks)
        for attr in self.config.block_attr_candidates:
            candidate = getattr(self._model, attr, None)
            if isinstance(candidate, (nn.ModuleList, list, tuple)) and len(candidate) >= 1:
                return list(candidate)
        return []

    def _restore(self) -> None:
        for mod, orig_forward in reversed(self._patched):
            mod.forward = orig_forward  # type: ignore[method-assign]
        self._patched.clear()

    def __enter__(self) -> CompileRuntimeReport:
        bucket = snap_duration_bucket(self.config.duration_sec) if self.config.duration_sec is not None else None
        if self.config.mode == "none" or self.config.scope == "none":
            self.report = CompileRuntimeReport(
                requested_mode=self.config.mode,
                effective_mode="none",
                scope="none",
                bucket_duration_sec=bucket,
                compiled_modules=0,
                fallback_reason="disabled",
            )
            return self.report

        if self._compiler_fn is None:
            reason = "torch.compile unavailable in current PyTorch build"
            if self.config.is_strict:
                raise ConfigError(reason)
            self.report = CompileRuntimeReport(
                requested_mode=self.config.mode,
                effective_mode="none",
                scope="none",
                bucket_duration_sec=bucket,
                compiled_modules=0,
                fallback_reason=reason,
            )
            return self.report

        kwargs = _torch_compile_kwargs(self.config.mode)
        effective_scope = "regional" if self.config.mode == "regional" else self.config.scope
        targets = self._discover_blocks() if effective_scope == "regional" else [self._model]
        if not targets:
            targets = [self._model]
            effective_scope = "whole"

        self.report = CompileRuntimeReport(
            requested_mode=self.config.mode,
            effective_mode=self.config.mode,
            scope=effective_scope,
            bucket_duration_sec=bucket,
            compiled_modules=0,
            fallback_reason=None,
        )

        try:
            for mod in targets:
                orig_forward = mod.forward
                compiled = self._compiler_fn(orig_forward, **kwargs)
                if self.config.is_strict:
                    mod.forward = compiled  # type: ignore[method-assign]
                else:
                    mod_state = [False]

                    def _lazy_guarded_forward(
                        *args: Any,
                        _compiled: Callable[..., Any] = compiled,
                        _orig: Callable[..., Any] = orig_forward,
                        _state: list[bool] = mod_state,
                        **call_kwargs: Any,
                    ) -> Any:
                        if _state[0]:
                            return _compiled(*args, **call_kwargs)
                        try:
                            out = _compiled(*args, **call_kwargs)
                        except Exception as exc:
                            self._restore()
                            if self.report is not None:
                                self.report.effective_mode = "none"
                                self.report.scope = "none"
                                self.report.compiled_modules = 0
                                self.report.fallback_reason = f"compile_failed: {exc}"
                            return _orig(*args, **call_kwargs)
                        _state[0] = True
                        return out

                    mod.forward = _lazy_guarded_forward  # type: ignore[method-assign]
                self._patched.append((mod, orig_forward))
        except Exception as exc:
            self._restore()
            if self.config.is_strict:
                raise ConfigError(f"torch.compile failed for mode {self.config.mode!r}: {exc}") from exc
            self.report = CompileRuntimeReport(
                requested_mode=self.config.mode,
                effective_mode="none",
                scope="none",
                bucket_duration_sec=bucket,
                compiled_modules=0,
                fallback_reason=f"compile_failed: {exc}",
            )
            return self.report

        self.report.compiled_modules = len(self._patched)
        return self.report

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._restore()
        return False


__all__ = [
    "AccelerationPlan",
    "CANONICAL_DURATION_BUCKETS_SEC",
    "CompileRuntimeConfig",
    "CompileRuntimeReport",
    "CompileRuntimeSession",
    "PROTECTED_AUDIO_SEGMENTS",
    "PROTECTED_AUDIO_SEGMENT_PREFIXES",
    "QuantCapability",
    "RuntimeQuantConfig",
    "RuntimeQuantReport",
    "RuntimeQuantSession",
    "StepCacheConfig",
    "StepCacheSession",
    "StepCacheStats",
    "VALID_COMPILE_MODES",
    "VALID_COMPILE_SCOPES",
    "VALID_QUANT_MODES",
    "VALID_STEP_CACHE_MODES",
    "is_sensitive_audio_layer",
    "probe_quant_capability",
    "quantize_runtime_model",
    "resolve_acceleration_plan",
    "snap_duration_bucket",
]
