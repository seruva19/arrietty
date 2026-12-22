from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


BuildRow = Callable[[dict[str, str]], dict[str, Any]]


def build_diffrhythm_cache(
    config: RunConfig,
    rows: list[dict[str, str]],
    build_row: BuildRow,
) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    store = PrecomputeStore(config, "diffrhythm_encoded")
    output: list[dict[str, Any]] = []
    for row in rows:
        identity = {
            "variant": config.trainer.model_variant,
            "audio": source_signature(Path(row["audio_path"])),
            "lyrics": row["lyrics"],
            "style": row["style"],
            "duration": config.diffrhythm.duration_seconds,
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
            "latent_lengths": 1,
        }
        cached, _ = store.get(identity, lambda row=row: build_row(row))
        output.append(cached)
    return output


def tensors_to(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: tensors_to(item, device) for key, item in value.items()}
    return value
