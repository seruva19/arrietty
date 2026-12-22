from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


BuildRow = Callable[[dict[str, str]], dict[str, Any]]


def build_audiocraft_cache(
    config: RunConfig,
    rows: list[dict[str, str]],
    build_row: BuildRow,
) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    store = PrecomputeStore(config, f"{config.trainer.backend}_encoded")
    output: list[dict[str, Any]] = []
    for row in rows:
        sources = {}
        for key in ("audio_path", "reference_audio_path", "drums_audio_path"):
            raw = row.get(key)
            if raw:
                sources[key] = source_signature(Path(raw))
        identity = {
            "backend": config.trainer.backend,
            "variant": config.trainer.model_variant,
            "caption": row["caption"],
            "sources": sources,
            "duration": config.audiocraft.duration_seconds,
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }
        cached, _ = store.get(identity, lambda row=row: build_row(row))
        output.append(cached)
    return output


def tree_to(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: tree_to(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(tree_to(item, device) for item in value)
    if isinstance(value, list):
        return [tree_to(item, device) for item in value]
    return value
