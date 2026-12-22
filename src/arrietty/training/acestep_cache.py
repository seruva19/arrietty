from __future__ import annotations

from arrietty.config import RunConfig


def acestep_cache_requested(config: RunConfig) -> bool:
    return config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings
