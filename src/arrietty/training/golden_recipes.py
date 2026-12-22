"""Golden Recipes 1-click training workflows integrated with Auto-Fit VRAM Wizard."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training.optimization_capabilities import (
    auto_fit_vram_profile,
    optimization_capabilities,
)

RECIPE_IDS = ("style_genre", "artist_vocal", "instrument_stem", "rl_polish")
TIER1_RECIPE_BACKENDS = (
    "acestep",
    "acemusic_flash",
    "open_qwen_music",
    "diffrhythm2",
    "yue2",
    "stable_audio3",
)
TIER1_RECIPE_ALIASES = {"yue": "yue2"}
VRAM_TIERS_GB = (12.0, 16.0, 24.0, 32.0, 40.0)


@dataclass(frozen=True, slots=True)
class GoldenRecipeSpec:
    id: str
    title: str
    description: str
    recommended_clips: str
    requires_checkpoint: bool = False
    defaults: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ResolvedGoldenRecipe:
    recipe: GoldenRecipeSpec
    backend_id: str
    canonical_backend_id: str
    vram_gb: float
    target_component: str | None
    vram_result: dict[str, Any]
    training_config: dict[str, Any]
    compatibility_notes: tuple[str, ...] = ()


_GOLDEN_RECIPES: dict[str, GoldenRecipeSpec] = {
    "style_genre": GoldenRecipeSpec(
        id="style_genre",
        title="Style / Genre",
        description=(
            "15-50 tracks with bar-slicer segmentation, metadata-synced augmentations, "
            "Prodigy/Muon optimization, Min-SNR weighting, and Memorization Radar."
        ),
        recommended_clips="15-50 tracks",
        requires_checkpoint=False,
        defaults={
            "bar_slicer": True,
            "metadata_synced_augs": True,
            "preferred_optimizers": ("prodigy", "muon", "adamw8bit", "adamw"),
            "min_snr_gamma": 5.0,
            "memorization_radar": True,
            "learning_rate": 1e-4,
            "lora_rank": 32,
            "write_ab_report": True,
        },
    ),
    "artist_vocal": GoldenRecipeSpec(
        id="artist_vocal",
        title="Artist Vocal",
        description=(
            "5-15 vocal clips with stem-masked vocal loss, Phased REPA -> stereo MR-STFT, "
            "Whisper WER + F0 checks, and AMG anti-memorization guidance at inference."
        ),
        recommended_clips="5-15 clips",
        requires_checkpoint=False,
        defaults={
            "stem_masked_vocal_loss": True,
            "phased_repa_to_stereo_mrstft": True,
            "whisper_wer_f0": True,
            "amg_inference": True,
            "preferred_optimizers": ("adamw8bit", "muon", "adamw"),
            "learning_rate": 8e-5,
            "lora_rank": 32,
            "write_ab_report": True,
        },
    ),
    "instrument_stem": GoldenRecipeSpec(
        id="instrument_stem",
        title="Instrument / Stem",
        description=(
            "8-30 stem tracks with stem-dropout augmentation, Model EQ v2 causal probing, "
            "and svd_orthogonal-ready LoRA adapters for clean multi-adapter composition."
        ),
        recommended_clips="8-30 tracks",
        requires_checkpoint=False,
        defaults={
            "stem_dropout": True,
            "model_eq_v2_probe": True,
            "svd_orthogonal_ready": True,
            "preferred_optimizers": ("muon", "adamw8bit", "adamw"),
            "learning_rate": 1e-4,
            "lora_rank": 32,
            "write_ab_report": True,
        },
    ),
    "rl_polish": GoldenRecipeSpec(
        id="rl_polish",
        title="RL Artifact Polish",
        description=(
            "Post-training polish on top of an existing checkpoint using 4-step MixGRPO "
            "sliding window, diversity dispersion, and On-Manifold Anti-Artifact Slider."
        ),
        recommended_clips="Base/LoRA checkpoint + 8-20 eval prompts",
        requires_checkpoint=True,
        defaults={
            "mixgrpo_window_steps": 4,
            "diversity_dispersion": True,
            "on_manifold_anti_artifact_slider": True,
            "preferred_optimizers": ("adamw8bit", "adamw"),
            "learning_rate": 2e-5,
            "lora_rank": 16,
            "write_ab_report": True,
        },
    ),
}


def canonicalize_recipe_backend(backend_id: str) -> str:
    raw = str(backend_id).strip().lower()
    canonical = TIER1_RECIPE_ALIASES.get(raw, raw)
    if canonical not in TIER1_RECIPE_BACKENDS:
        raise ConfigError(
            f"Unsupported Golden Recipe backend {backend_id!r}; expected one of "
            f"{(*TIER1_RECIPE_BACKENDS, *TIER1_RECIPE_ALIASES.keys())}"
        )
    return canonical


def list_golden_recipes() -> list[dict[str, Any]]:
    """Return metadata for all 4 Golden Recipes."""
    return [
        {
            "id": spec.id,
            "title": spec.title,
            "description": spec.description,
            "recommended_clips": spec.recommended_clips,
            "requires_checkpoint": spec.requires_checkpoint,
            "supported_backends": list(TIER1_RECIPE_BACKENDS),
            "backend_aliases": dict(TIER1_RECIPE_ALIASES),
            "defaults": {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in spec.defaults.items()
            },
        }
        for spec in (_GOLDEN_RECIPES[rid] for rid in RECIPE_IDS)
    ]


def resolve_golden_recipe(
    recipe_id: str,
    backend_id: str,
    *,
    vram_gb: float = 24.0,
    target_component: str | None = None,
) -> ResolvedGoldenRecipe:
    """Resolve a Golden Recipe for a Tier-1 backend with strict capability > VRAM > recipe precedence."""
    rid = str(recipe_id).strip().lower()
    if rid not in _GOLDEN_RECIPES:
        raise ConfigError(f"Unknown Golden Recipe {recipe_id!r}; expected one of {RECIPE_IDS}")

    spec = _GOLDEN_RECIPES[rid]
    canonical_backend = canonicalize_recipe_backend(backend_id)

    if target_component is not None and str(target_component).strip():
        resolved_target: str | None = str(target_component).strip().lower()
    elif canonical_backend == "acemusic_flash":
        # DiT-focused recipes target DiT so fp8_scaled is enabled on 12/16 GB GPUs
        resolved_target = "lm" if rid == "artist_vocal" else "dit"
    else:
        resolved_target = None

    vram_result = auto_fit_vram_profile(
        canonical_backend,
        float(vram_gb),
        run_mode="train",
        target_component=resolved_target,
    )
    profile = dict(vram_result["profile"])
    caps = optimization_capabilities(canonical_backend)
    supported_opts = tuple(caps.supported_optimizers or ("adamw",))

    notes: list[str] = []
    if str(backend_id).strip().lower() != canonical_backend:
        notes.append(f"Backend alias {backend_id!r} resolved to canonical backend {canonical_backend!r}.")

    # Merge precedence: backend capability constraints > auto_fit_vram_profile["profile"] > recipe defaults
    merged: dict[str, Any] = dict(spec.defaults)
    preferred_opts = tuple(spec.defaults.get("preferred_optimizers", ("adamw",)))
    merged.pop("preferred_optimizers", None)

    for key, val in profile.items():
        merged[key] = val

    # Resolve optimizer respecting capability constraints & low-VRAM Auto-Fit choice
    vram_opt = str(profile.get("optimizer_type", supported_opts[0]))
    if float(vram_gb) <= 16.0:
        chosen_opt = vram_opt if vram_opt in supported_opts else supported_opts[0]
        if preferred_opts and chosen_opt != preferred_opts[0]:
            notes.append(
                f"Auto-Fit VRAM ({float(vram_gb):.0f} GB) selected optimizer {chosen_opt!r} "
                f"(recipe preference: {preferred_opts[0]!r})."
            )
    else:
        chosen_opt = next((opt for opt in preferred_opts if opt in supported_opts), vram_opt)
        if chosen_opt not in supported_opts:
            chosen_opt = supported_opts[0]
        if preferred_opts and chosen_opt != preferred_opts[0]:
            notes.append(
                f"Optimizer downgraded from {preferred_opts[0]!r} to {chosen_opt!r} "
                f"for backend {canonical_backend!r} (supported: {', '.join(supported_opts)})."
            )
    merged["optimizer_type"] = chosen_opt

    # Record quantization / component notes when capability limits apply
    if merged.get("quantization_mode") == "none" and float(vram_gb) <= 16.0:
        notes.append(
            f"Frozen quantization unavailable for {canonical_backend!r}"
            + (f" ({resolved_target})" if resolved_target else "")
            + "; relying on gradient checkpointing/batch scaling."
        )
    if spec.requires_checkpoint:
        notes.append("Requires an existing base or LoRA checkpoint path before execution.")

    return ResolvedGoldenRecipe(
        recipe=spec,
        backend_id=str(backend_id),
        canonical_backend_id=canonical_backend,
        vram_gb=float(vram_gb),
        target_component=resolved_target,
        vram_result=vram_result,
        training_config=merged,
        compatibility_notes=tuple(notes),
    )


def instantiate_golden_recipe_graph(
    recipe_id: str,
    backend_id: str,
    *,
    vram_gb: float = 24.0,
    target_component: str | None = None,
    dataset_path: str = "",
    checkpoint_path: str = "",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Build a valid, compilable Studio graph JSON for a resolved Golden Recipe."""
    from arrietty.graph_templates import _template_graph

    resolved = resolve_golden_recipe(
        recipe_id,
        backend_id,
        vram_gb=vram_gb,
        target_component=target_component,
    )
    root = (project_root or Path.cwd()).resolve()
    graph = _template_graph(root, resolved.canonical_backend_id)
    cfg = resolved.training_config

    for node in graph.get("nodes", []):
        ntype = str(node.get("type", ""))
        params = node.get("params")
        if not isinstance(params, dict):
            continue

        if ntype == "dataset_source" and dataset_path:
            for key in ("manifest_path", "source_path", "dataset_path", "path"):
                if key in params:
                    params[key] = str(dataset_path)
                    break
        elif ntype == "lora_adapter":
            if "rank" in params and "lora_rank" in cfg:
                params["rank"] = int(cfg["lora_rank"])
            if "alpha" in params and "lora_rank" in cfg:
                params["alpha"] = int(cfg["lora_rank"]) * 2
        elif ntype == "optimizer":
            if "optimizer_type" in params:
                params["optimizer_type"] = str(cfg["optimizer_type"])
            if "learning_rate" in params and "learning_rate" in cfg:
                params["learning_rate"] = float(cfg["learning_rate"])
        elif ntype == "model_optimization":
            for key in (
                "quantization_mode",
                "quantize_frozen_only",
                "gradient_checkpointing",
                "phase_offload_mode",
                "offload_encoder",
                "block_swap_resident_fraction",
                "block_swap_pin_memory",
                "block_swap_async_prefetch",
                "block_swap_ring_size",
                "block_swap_stream_encoder",
            ):
                if key in params and key in cfg:
                    params[key] = cfg[key]
        elif ntype == "block_swap":
            for key in (
                "block_swap_count",
                "block_swap_resident_blocks",
                "block_swap_resident_fraction",
                "block_swap_pin_memory",
                "block_swap_async_prefetch",
                "block_swap_ring_size",
                "block_swap_stream_encoder",
            ):
                if key in params and key in cfg:
                    params[key] = cfg[key]
        elif ntype == "precompute_cache":
            for key in ("precompute_vae_latents", "precompute_conditioning_embeddings"):
                if key in params and key in cfg:
                    params[key] = bool(cfg[key])
        elif ntype == "checkpointing" and checkpoint_path:
            if "resume_from" in params:
                params["resume_from"] = str(checkpoint_path)
        elif ntype == "acemusic_flash_policy" and resolved.target_component:
            if "training_target" in params:
                params["training_target"] = str(resolved.target_component)

    graph["name"] = f"{resolved.recipe.title} — {resolved.canonical_backend_id}"
    graph["metadata"] = {
        "golden_recipe_id": resolved.recipe.id,
        "backend_id": resolved.canonical_backend_id,
        "requested_backend_id": resolved.backend_id,
        "vram_gb": resolved.vram_gb,
        "target_component": resolved.target_component,
        "compatibility_notes": list(resolved.compatibility_notes),
        "training_config": dict(cfg),
    }
    return graph


def resolved_recipe_to_dict(resolved: ResolvedGoldenRecipe) -> dict[str, Any]:
    return {
        "recipe": {
            **asdict(resolved.recipe),
            "defaults": {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in resolved.recipe.defaults.items()
            },
        },
        "backend_id": resolved.backend_id,
        "canonical_backend_id": resolved.canonical_backend_id,
        "vram_gb": resolved.vram_gb,
        "target_component": resolved.target_component,
        "vram_result": resolved.vram_result,
        "training_config": resolved.training_config,
        "compatibility_notes": list(resolved.compatibility_notes),
    }
