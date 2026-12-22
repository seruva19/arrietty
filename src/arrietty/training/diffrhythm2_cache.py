from __future__ import annotations

from typing import Any, Callable

import torch

from arrietty.config import RunConfig
from arrietty.training.precompute_store import PrecomputeStore, source_signature


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]


def materialize_diffrhythm2_cache(
    config: RunConfig,
    rows: list[Any],
    *,
    tokenizer: Any,
    mulan: Any,
    mel_dim: int,
    load_waveform: Callable[..., torch.Tensor],
    latent_target: Callable[..., torch.Tensor],
    parse_lyrics: Callable[..., torch.Tensor],
    style_embedding: Callable[..., torch.Tensor],
    log_event: LogFn,
) -> dict[str, dict[str, Any]]:
    store = PrecomputeStore(config, "diffrhythm2")
    if not store.enabled:
        return {}
    device = torch.device(config.trainer.device)
    cached: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        identity = {
            "audio": source_signature(row.audio_path), "lyrics": row.lyrics,
            "style_prompt": row.style_prompt, "sample_rate": 24000, "mel_dim": mel_dim,
            "max_seconds": min(config.dataset.max_duration, config.diffrhythm2.max_secs),
            "vae_latents": config.trainer.precompute_vae_latents,
            "conditioning_embeddings": config.trainer.precompute_conditioning_embeddings,
        }

        encoder_path = getattr(config.diffrhythm2, "music_vae_encoder_path", None)
        if encoder_path:
            identity["music_vae_encoder"] = source_signature(encoder_path)

        def build() -> dict[str, Any]:
            payload: dict[str, Any] = {}
            if config.trainer.precompute_vae_latents:
                waveform = load_waveform(
                    row.audio_path, sample_rate=24000,
                    max_seconds=min(config.dataset.max_duration, config.diffrhythm2.max_secs),
                ).to(device)
                payload["target_latent"] = latent_target(waveform, sample_rate=24000, mel_dim=mel_dim).cpu()
            if config.trainer.precompute_conditioning_embeddings:
                payload["text_tokens"] = parse_lyrics(tokenizer, row.lyrics).unsqueeze(0).cpu()
                payload["style_prompt"] = style_embedding(mulan, row.style_prompt, device).cpu()
            return payload

        payload, reused = store.get(identity, build)
        cached[row.example_id] = payload
        log_event(
            "info", "cache", f"{'Reused' if reused else 'Built'} DiffRhythm2 cache {index}/{len(rows)}.",
            {"completed": index, "total": len(rows), "reused": reused},
        )
    return cached
