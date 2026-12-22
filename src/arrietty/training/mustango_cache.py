from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature


def build_mustango_cache(
    config: RunConfig,
    rows: list[dict[str, Any]],
    encode_latents: Callable[[dict[str, Any]], Any],
    encode_conditions: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]] | None:
    if not precompute_requested(config):
        return None
    store = PrecomputeStore(config, "mustango_encoded")
    model_root = config.trainer.checkpoints_dir / config.trainer.model_variant
    model_identity = [source_signature(path) for path in sorted(model_root.rglob("*"))
                      if path.is_file() and ".cache" not in path.relative_to(model_root).parts]
    output: list[dict[str, Any]] = []
    for row in rows:
        identity = {
            "format": 2, "model": model_identity, "precision": config.trainer.precision,
            "audio": source_signature(Path(row["audio"])),
            "caption": row["caption"], "beats": row["beats"],
            "chords": row["chords"], "chord_times": row["chord_times"],
            "duration": config.mustango.duration_seconds,
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }

        def build(row: dict[str, Any] = row) -> dict[str, Any]:
            payload: dict[str, Any] = dict(row)
            if config.trainer.precompute_vae_latents:
                payload["latents"] = encode_latents(row).detach().cpu()
            if config.trainer.precompute_conditioning_embeddings:
                payload.update({key: value.detach().cpu() for key, value in encode_conditions(row).items()})
            return payload

        cached, _ = store.get(identity, build)
        output.append(cached)
    return output


def offload_mustango_encoders(config: RunConfig, model: Any, vae: Any, stft: Any) -> None:
    if not config.trainer.offload_after_precompute:
        return
    if config.trainer.precompute_vae_latents:
        vae.to("cpu"); stft.to("cpu")
    if config.trainer.precompute_conditioning_embeddings:
        for name in ("text_encoder", "beat_embedding_layer", "chord_embedding_layer", "FME", "PE"):
            module = getattr(model, name, None)
            if module is not None and hasattr(module, "to"):
                module.to("cpu")
    import gc
    import torch
    gc.collect()
    if str(config.trainer.device).startswith("cuda"):
        torch.cuda.empty_cache()
