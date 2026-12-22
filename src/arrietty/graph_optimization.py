"""Validation and editor diagnostics for connected optimization requests."""

from __future__ import annotations

from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training.optimization_capabilities import optimization_capabilities, supports_encoder_offload


def validate_optimization_requests(
    backend: str, run_mode: str, params: dict[str, Any], payload: dict[str, Any],
) -> None:
    strict = bool(params.get("fail_if_unsupported", True))
    capabilities = optimization_capabilities(backend)
    for key, label, supported in (
        ("gradient_checkpointing", "gradient checkpointing", run_mode == "train" and capabilities.gradient_checkpointing),
        ("offload_encoder", "encoder offload", supports_encoder_offload(backend, run_mode)),
    ):
        if strict and params.get(key, False) and not supported:
            raise ConfigError(f"{backend} does not implement {label} for {run_mode} runs")
    # These backends also expose an unrelated NumPy CPU engine. Its legacy
    # configs contained an ignored checkpointing flag, so only reject an
    # explicit request from the connected optimization node here.
    engine_section = payload.get("music_captioning") if "music_captioning" in payload else payload.get("audio_midi")
    if (run_mode == "train" and capabilities.gradient_checkpointing
            and params.get("gradient_checkpointing", False) and engine_section is not None
            and engine_section.get("engine", "cpu") == "cpu"):
        message = f"{backend} CPU engine does not support gradient checkpointing"
        if strict:
            raise ConfigError(message)
        import warnings

        warnings.warn(f"{message}; skipping it", UserWarning, stacklevel=2)
        payload["trainer"]["gradient_checkpointing"] = False


def resolve_block_swap_trainer_fields(
    optimization_params: dict[str, Any],
    block_swap_params: dict[str, Any] | None,
    *,
    has_block_swap_node: bool = False,
) -> dict[str, Any]:
    """Merge block-swap settings with explicit standalone node precedence over model_optimization."""
    source = block_swap_params if (has_block_swap_node and block_swap_params is not None) else optimization_params
    return {
        "block_swap_count": int(source.get("block_swap_count", 0)),
        "block_swap_resident_blocks": int(source.get("block_swap_resident_blocks", -1)),
        "block_swap_resident_fraction": float(source.get("block_swap_resident_fraction", 1.0)),
        "block_swap_pin_memory": bool(source.get("block_swap_pin_memory", True)),
        "block_swap_async_prefetch": bool(source.get("block_swap_async_prefetch", True)),
        "block_swap_ring_size": int(source.get("block_swap_ring_size", 2)),
        "block_swap_stream_encoder": bool(source.get("block_swap_stream_encoder", False)),
        "block_swap_fail_if_unsupported": bool(source.get("fail_if_unsupported", True)),
    }


def optimization_skip_diagnostics(
    before: dict[str, Any],
    trainer: Any,
    node: dict[str, Any] | None,
    *,
    block_swap_node: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Report controls disabled by non-strict config validation in Studio."""
    fields = (
        ("gradient_checkpointing", "gradient_checkpointing", False, "gradient checkpointing", node),
        ("offload_encoder", "offload_encoder", False, "encoder offload", node),
        ("quantization_mode", "quantization_mode", "none", "frozen-weight quantization", node),
        ("phase_offload_mode", "phase_offload_mode", "none", "phase CPU offload", node),
        ("block_swap_count", "block_swap_count", 0, "transformer block swapping", block_swap_node or node),
        ("block_swap_resident_blocks", "block_swap_resident_blocks", -1, "transformer block swapping", block_swap_node or node),
        ("block_swap_resident_fraction", "block_swap_resident_fraction", 1.0, "transformer block swapping", block_swap_node or node),
    )
    diagnostics = []
    emitted: set[str] = set()
    for key, attr, default, label, source_node in fields:
        if label in emitted or before.get(key, default) == getattr(trainer, attr):
            continue
        emitted.add(label)
        diagnostics.append({
            "code": "optimization_unsupported_skipped", "severity": "warning",
            "message": f"{trainer.backend} does not support {label} for this run; it was skipped.",
            "backend": trainer.backend, "node_id": (source_node or {}).get("id"),
            "node_type": (source_node or {}).get("type"), "field": key, "config_path": f"trainer.{attr}",
        })
    return diagnostics
