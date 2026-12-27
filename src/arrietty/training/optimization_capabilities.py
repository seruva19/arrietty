from __future__ import annotations

from typing import Any

from arrietty.backend_manifest import BACKEND_MANIFESTS, OptimizationCapabilities

__all__ = [
    "PRECOMPUTE_COHORT_GROUPS",
    "BACKEND_PRECOMPUTE_EXCLUSIONS",
    "precompute_exclusion_reason",
    "audit_precompute_cohort",
    "BACKEND_OPTIMIZATIONS",
    "BACKEND_OPTIMIZATION_EXCLUSIONS",
    "OptimizationCapabilities",
    "auto_fit_vram_profile",
    "optimization_capabilities",
    "optimization_exclusion_reason",
    "optimization_hidden_fields",
    "precompute_hidden_fields",
    "supports_encoder_offload",
    "supports_frozen_quantization",
    "supports_phase_cpu_offload",
    "supports_precompute",
    "supports_transformer_block_swap",
]

BACKEND_OPTIMIZATIONS: dict[str, OptimizationCapabilities] = {
    backend: manifest.optimization_capabilities
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.optimization_capabilities is not None
}

BACKEND_OPTIMIZATION_EXCLUSIONS: dict[str, str] = {
    backend: manifest.optimization_exclusion
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.optimization_exclusion is not None
}


def optimization_exclusion_reason(backend: str) -> str | None:
    """Return the explicit exclusion category when a backend cannot host in-process PyTorch optimization."""
    return BACKEND_OPTIMIZATION_EXCLUSIONS.get(backend)


def optimization_capabilities(backend: str) -> OptimizationCapabilities:
    manifest = BACKEND_MANIFESTS.get(backend)
    if manifest is not None:
        return manifest.optimization_capabilities or OptimizationCapabilities()

    # Fallback only for unregistered/dynamic backends outside BACKEND_MANIFESTS.
    from arrietty.backend_facts import backend_attribute

    declared: Any = backend_attribute(backend, "OPTIMIZATION_CAPABILITIES")
    if isinstance(declared, OptimizationCapabilities):
        return declared
    if isinstance(declared, dict):
        inherited = OptimizationCapabilities()
        values = {
            "frozen_int8": inherited.frozen_int8,
            "frozen_nf4": inherited.frozen_nf4,
            "frozen_convrot8": inherited.frozen_convrot8,
            "frozen_fp8_scaled": inherited.frozen_fp8_scaled,
            "frozen_quantization_modes": inherited.frozen_quantization_modes,
            "gradient_checkpointing": inherited.gradient_checkpointing,
            "phase_cpu_offload_modes": inherited.phase_cpu_offload_modes,
            "transformer_block_swap_modes": inherited.transformer_block_swap_modes,
            "precompute_vae_latents": inherited.precompute_vae_latents,
            "precompute_conditioning_embeddings": inherited.precompute_conditioning_embeddings,
            "offload_encoder": inherited.offload_encoder,
            "offload_encoder_modes": inherited.offload_encoder_modes,
            "supported_optimizers": inherited.supported_optimizers,
        }
        values.update(declared)
        if "frozen_int8" in declared and "frozen_convrot8" not in declared:
            values["frozen_convrot8"] = values["frozen_int8"]
        if ("frozen_quantization_modes" not in declared
                and any(key in declared for key in ("frozen_int8", "frozen_nf4", "frozen_convrot8", "frozen_fp8_scaled"))):
            values["frozen_quantization_modes"] = None
        if "offload_encoder" in declared and "offload_encoder_modes" not in declared:
            values["offload_encoder_modes"] = None
        return OptimizationCapabilities(**values)
    return OptimizationCapabilities()


def optimization_hidden_fields(backend: str, run_mode: str = "train") -> list[str]:
    """Hide controls that a starter graph's backend cannot execute."""
    capabilities = optimization_capabilities(backend)
    supports_checkpointing = run_mode == "train" and capabilities.gradient_checkpointing
    supports_phase_offload = run_mode in capabilities.phase_cpu_offload_modes
    supports_swap = run_mode in capabilities.transformer_block_swap_modes
    supports_encoder = run_mode in (capabilities.offload_encoder_modes or ())
    supports_quantization = (
        run_mode in (capabilities.frozen_quantization_modes or ())
        and (
            capabilities.frozen_int8
            or capabilities.frozen_nf4
            or capabilities.frozen_convrot8
            or capabilities.frozen_fp8_scaled
        )
    )
    hidden: list[str] = []
    if not supports_quantization:
        hidden.extend(("quantization_mode", "quantize_frozen_only"))
    if not supports_checkpointing:
        hidden.append("gradient_checkpointing")
    if not supports_phase_offload:
        hidden.append("phase_offload_mode")
    if not supports_swap:
        hidden.extend((
            "block_swap_count",
            "block_swap_resident_blocks",
            "block_swap_resident_fraction",
            "block_swap_pin_memory",
            "block_swap_async_prefetch",
            "block_swap_ring_size",
            "block_swap_stream_encoder",
        ))
    if not supports_encoder:
        hidden.append("offload_encoder")
    if not any((supports_quantization, supports_checkpointing, supports_encoder, supports_phase_offload, supports_swap)):
        hidden.append("fail_if_unsupported")
    return hidden


def supports_frozen_quantization(backend: str, mode: str, run_mode: str = "train") -> bool:
    capabilities = optimization_capabilities(backend)
    if mode == "none":
        return True
    if run_mode not in (capabilities.frozen_quantization_modes or ()):
        return False
    if mode == "int8":
        return capabilities.frozen_int8
    if mode == "nf4":
        return capabilities.frozen_nf4
    if mode == "convrot8":
        return bool(capabilities.frozen_convrot8)
    if mode == "fp8_scaled":
        return bool(capabilities.frozen_fp8_scaled)
    return False


def _pick_backend_optimizer(caps: OptimizationCapabilities, preferred: tuple[str, ...]) -> str:
    allowed = caps.supported_optimizers or ("adamw",)
    for cand in preferred:
        if cand in allowed:
            return cand
    return allowed[0]


def auto_fit_vram_profile(
    backend: str,
    vram_gb: float,
    *,
    run_mode: str = "train",
    target_component: str | None = None,
) -> dict[str, Any]:
    """Compute a capability-verified Golden VRAM Stack profile for a target GPU memory budget."""
    import math
    from arrietty.config_base import ConfigError

    if type(vram_gb) not in (int, float) or not math.isfinite(vram_gb) or float(vram_gb) <= 0.0:
        raise ConfigError("vram_gb must be a finite positive number")
    if run_mode not in ("train", "generate"):
        raise ConfigError(f"Unsupported run_mode for Auto-Fit VRAM Wizard: {run_mode!r}")

    vram = float(vram_gb)
    caps = optimization_capabilities(backend)
    if vram <= 12.0:
        tier = "12gb"
    elif vram <= 16.0:
        tier = "16gb"
    elif vram <= 24.0:
        tier = "24gb"
    elif vram <= 32.0:
        tier = "32gb"
    else:
        tier = "40gb+"

    effective_target = (
        str(target_component).strip().lower()
        if target_component is not None and str(target_component).strip()
        else ("lm" if backend == "acemusic_flash" and run_mode == "train" else None)
    )

    def _pick_quant(order: tuple[str, ...]) -> str:
        for mode in order:
            if backend == "acemusic_flash" and mode == "fp8_scaled" and run_mode == "train" and effective_target != "dit":
                continue
            if supports_frozen_quantization(backend, mode, run_mode):
                return mode
        return "none"

    can_gc = run_mode == "train" and bool(caps.gradient_checkpointing)
    can_phase = supports_phase_cpu_offload(backend, run_mode)
    can_enc = supports_encoder_offload(backend, run_mode)
    can_swap = supports_transformer_block_swap(backend, run_mode)
    can_pre_vae = run_mode == "train" and bool(caps.precompute_vae_latents)
    can_pre_cond = run_mode == "train" and bool(caps.precompute_conditioning_embeddings)

    if tier == "12gb":
        quant = _pick_quant(("fp8_scaled", "nf4", "convrot8", "int8"))
        profile = {
            "quantization_mode": quant,
            "quantize_frozen_only": True,
            "gradient_checkpointing": can_gc,
            "phase_offload_mode": "cpu" if can_phase else "none",
            "offload_encoder": can_enc,
            "block_swap_resident_fraction": 0.4 if can_swap else 1.0,
            "block_swap_pin_memory": True,
            "block_swap_async_prefetch": bool(can_swap),
            "block_swap_ring_size": 2 if can_swap else 0,
            "block_swap_stream_encoder": bool(can_enc),
            "precompute_vae_latents": can_pre_vae,
            "precompute_conditioning_embeddings": can_pre_cond,
            "batch_size": 1,
            "grad_accum": 8,
            "lora_rank": 16,
            "optimizer_type": _pick_backend_optimizer(caps, ("adafactor", "came", "adamw8bit", "adamw")),
        }
    elif tier == "16gb":
        quant = _pick_quant(("fp8_scaled", "convrot8", "int8", "nf4"))
        profile = {
            "quantization_mode": quant,
            "quantize_frozen_only": True,
            "gradient_checkpointing": can_gc,
            "phase_offload_mode": "cpu" if can_phase else "none",
            "offload_encoder": can_enc,
            "block_swap_resident_fraction": 0.65 if can_swap else 1.0,
            "block_swap_pin_memory": True,
            "block_swap_async_prefetch": bool(can_swap),
            "block_swap_ring_size": 2 if can_swap else 0,
            "block_swap_stream_encoder": bool(can_enc),
            "precompute_vae_latents": can_pre_vae,
            "precompute_conditioning_embeddings": can_pre_cond,
            "batch_size": 1,
            "grad_accum": 4,
            "lora_rank": 16,
            "optimizer_type": _pick_backend_optimizer(caps, ("adamw8bit", "came", "adafactor", "adamw")),
        }
    elif tier == "24gb":
        quant = _pick_quant(("fp8_scaled", "int8", "convrot8"))
        profile = {
            "quantization_mode": quant,
            "quantize_frozen_only": True,
            "gradient_checkpointing": can_gc,
            "phase_offload_mode": "none",
            "offload_encoder": can_enc,
            "block_swap_resident_fraction": 1.0,
            "block_swap_pin_memory": True,
            "block_swap_async_prefetch": True,
            "block_swap_ring_size": 2,
            "block_swap_stream_encoder": bool(can_enc),
            "precompute_vae_latents": can_pre_vae,
            "precompute_conditioning_embeddings": can_pre_cond,
            "batch_size": 2,
            "grad_accum": 4,
            "lora_rank": 32,
            "optimizer_type": _pick_backend_optimizer(caps, ("adamw8bit", "came", "adamw")),
        }
    elif tier == "32gb":
        profile = {
            "quantization_mode": "none",
            "quantize_frozen_only": True,
            "gradient_checkpointing": can_gc,
            "phase_offload_mode": "none",
            "offload_encoder": False,
            "block_swap_resident_fraction": 1.0,
            "block_swap_pin_memory": True,
            "block_swap_async_prefetch": True,
            "block_swap_ring_size": 2,
            "block_swap_stream_encoder": False,
            "precompute_vae_latents": can_pre_vae,
            "precompute_conditioning_embeddings": can_pre_cond,
            "batch_size": 2,
            "grad_accum": 2,
            "lora_rank": 32,
            "optimizer_type": _pick_backend_optimizer(caps, ("adamw",)),
        }
    else:
        profile = {
            "quantization_mode": "none",
            "quantize_frozen_only": True,
            "gradient_checkpointing": False,
            "phase_offload_mode": "none",
            "offload_encoder": False,
            "block_swap_resident_fraction": 1.0,
            "block_swap_pin_memory": True,
            "block_swap_async_prefetch": True,
            "block_swap_ring_size": 2,
            "block_swap_stream_encoder": False,
            "precompute_vae_latents": can_pre_vae,
            "precompute_conditioning_embeddings": can_pre_cond,
            "batch_size": 4,
            "grad_accum": 2,
            "lora_rank": 64,
            "optimizer_type": _pick_backend_optimizer(caps, ("adamw",)),
        }

    notes: list[str] = []
    if tier in ("12gb", "16gb") and profile["quantization_mode"] == "none":
        notes.append(f"{backend} does not declare frozen-weight quantization for {run_mode}; keeping full precision.")
    if tier in ("12gb", "16gb") and not can_gc and run_mode == "train":
        notes.append(f"{backend} does not declare gradient checkpointing.")

    return {
        "backend": backend,
        "vram_gb": vram,
        "tier": tier,
        "run_mode": run_mode,
        "profile": profile,
        "capabilities_summary": {
            "quantization": bool(
                caps.frozen_int8 or caps.frozen_nf4 or caps.frozen_convrot8 or caps.frozen_fp8_scaled
            ),
            "fp8_scaled": bool(caps.frozen_fp8_scaled),
            "gradient_checkpointing": bool(caps.gradient_checkpointing),
            "phase_cpu_offload": bool(caps.phase_cpu_offload_modes),
            "transformer_block_swap": bool(caps.transformer_block_swap_modes),
            "precompute_or_encoder_offload": bool(
                caps.precompute_vae_latents or caps.precompute_conditioning_embeddings or caps.offload_encoder
            ),
        },
        "notes": notes,
    }


def supports_phase_cpu_offload(backend: str, run_mode: str) -> bool:
    return run_mode in optimization_capabilities(backend).phase_cpu_offload_modes


def supports_encoder_offload(backend: str, run_mode: str) -> bool:
    return run_mode in (optimization_capabilities(backend).offload_encoder_modes or ())


def supports_transformer_block_swap(backend: str, run_mode: str) -> bool:
    return run_mode in optimization_capabilities(backend).transformer_block_swap_modes


PRECOMPUTE_COHORT_GROUPS = ("Music & Song Generation", "Sound Effects & Foley")
BACKEND_PRECOMPUTE_EXCLUSIONS: dict[str, str] = {
    backend: manifest.precompute_exclusion
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.precompute_exclusion is not None
}


def precompute_exclusion_reason(backend: str) -> str | None:
    return BACKEND_PRECOMPUTE_EXCLUSIONS.get(backend)


def audit_precompute_cohort() -> dict[str, Any]:
    cohort = {
        backend for backend, manifest in BACKEND_MANIFESTS.items()
        if manifest.card["task"]["group"] in PRECOMPUTE_COHORT_GROUPS
    }
    supported = {backend for backend in BACKEND_MANIFESTS if supports_precompute(backend)}
    excluded = {k: v for k, v in BACKEND_PRECOMPUTE_EXCLUSIONS.items() if k in cohort}
    return {
        "cohort_total": len(cohort),
        "supported": sorted(cohort & supported),
        "excluded": excluded,
        "unaccounted": sorted(cohort - supported - excluded.keys()),
        "overlap": sorted(supported & excluded.keys()),
        "total_precompute_all_groups": len(supported),
    }


def precompute_hidden_fields(backend: str) -> list[str]:
    capabilities = optimization_capabilities(backend)
    hidden = []
    if not capabilities.precompute_vae_latents:
        hidden.append("vae_latents")
    if not capabilities.precompute_conditioning_embeddings:
        hidden.append("conditioning_embeddings")
    return hidden


def supports_precompute(backend: str) -> bool:
    capabilities = optimization_capabilities(backend)
    return capabilities.precompute_vae_latents or capabilities.precompute_conditioning_embeddings
