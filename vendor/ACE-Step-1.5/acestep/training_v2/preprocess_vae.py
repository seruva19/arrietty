"""
Tiled VAE encoding for long audio during preprocessing.

Processes audio in overlapping chunks to avoid OOM on large inputs,
then reassembles the latent representation with overlap-discard.

Extracted from ``preprocess.py`` to keep that module under the LOC limit.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

# Arrietty modification: optional explicit posterior generator and tile observer.
# Calls without these arguments retain the upstream sampling and tiling behavior.

import torch

# Target sample rate for ACE-Step models
TARGET_SR = 48000


def tiled_vae_encode(
    vae: Any,
    audio: torch.Tensor,
    dtype: torch.dtype,
    chunk_size: Optional[int] = None,
    overlap: int = 96000,
    generator: Optional[torch.Generator] = None,
    tile_observer: Optional[Callable[[dict], None]] = None,
    boundary_observer: Optional[Callable] = None,
    sampling_observer: Optional[Callable] = None,
) -> torch.Tensor:
    """Encode audio through the VAE using overlap-discard tiling.

    Long audio uses overlap-discard chunks to limit peak allocation.
    This standalone helper follows ``handler.tiled_encode`` without a handler dependency.

    Args:
        vae: The ``AutoencoderOobleck`` VAE model (on device, in eval mode).
        audio: Audio tensor ``[B, C, S]`` (batch, channels, samples).
        dtype: Target dtype for the output latents.
        chunk_size: Audio samples per chunk.  ``None`` = auto-select
            based on available GPU memory (30 s for >=8 GB, 15 s otherwise).
        overlap: Overlap in audio samples between adjacent chunks
            (default 2 s at 48 kHz = 96 000).

    Returns:
        Latent tensor ``[B, T, 64]`` (same format as upstream
        ``vae_encode``), cast to *dtype*.
    """
    vae_device = next(vae.parameters()).device
    vae_dtype = vae.dtype

    def encode_chunk(chunk, start, end):
        guard = None
        if boundary_observer is not None:
            chunk, guard = boundary_observer(chunk, start, end)
        if guard is not None:
            guard.assert_unchanged()
        try:
            with torch.inference_mode():
                posterior = vae.encode(chunk).latent_dist
                if sampling_observer is not None:
                    sampling_observer('before', generator, posterior)
                latents = posterior.sample() if generator is None else posterior.sample(generator=generator)
                if sampling_observer is not None:
                    sampling_observer('after', generator, posterior)
            return latents
        finally:
            if guard is not None:
                guard.assert_unchanged()

    # Auto-select chunk size based on GPU VRAM
    if chunk_size is None:
        gpu_mem_gb = 0.0
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(vae_device)
                gpu_mem_gb = props.total_mem / (1024 ** 3)
            except Exception:
                pass
        chunk_size = TARGET_SR * 15 if gpu_mem_gb <= 8 else TARGET_SR * 30

    B, C, S = audio.shape
    if tile_observer is not None:
        tile_observer({
            "chunk_samples": int(chunk_size),
            "overlap_samples": int(overlap),
            "mode": "direct" if S <= chunk_size else "tiled",
        })

    # Short audio -- direct encode (no tiling needed)
    if S <= chunk_size:
        vae_input = audio.to(vae_device, dtype=vae_dtype)
        latents = encode_chunk(vae_input, 0, S)
        return latents.transpose(1, 2).to(dtype)

    # Calculate stride (core region per chunk, excluding overlap)
    stride = chunk_size - 2 * overlap
    if stride <= 0:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be > 2 * overlap ({overlap})"
        )

    num_steps = math.ceil(S / stride)
    downsample_factor: Optional[float] = None
    latent_write_pos = 0
    final_latents: Optional[torch.Tensor] = None

    for i in range(num_steps):
        core_start = i * stride
        core_end = min(core_start + stride, S)

        # Window with overlap on both sides
        win_start = max(0, core_start - overlap)
        win_end = min(S, core_end + overlap)

        chunk = audio[:, :, win_start:win_end].to(vae_device, dtype=vae_dtype)
        latent_chunk = encode_chunk(chunk, win_start, win_end)

        # Determine downsample factor from the first chunk
        if downsample_factor is None:
            downsample_factor = chunk.shape[-1] / latent_chunk.shape[-1]
            total_latent_len = int(round(S / downsample_factor))
            final_latents = torch.zeros(
                B, latent_chunk.shape[1], total_latent_len,
                dtype=latent_chunk.dtype, device="cpu",
            )

        # Trim the overlap regions from the latent
        added_start = core_start - win_start
        trim_start = int(round(added_start / downsample_factor))

        added_end = win_end - core_end
        trim_end = int(round(added_end / downsample_factor))

        lat_len = latent_chunk.shape[-1]
        end_idx = lat_len - trim_end if trim_end > 0 else lat_len
        latent_core = latent_chunk[:, :, trim_start:end_idx]

        # Copy to pre-allocated CPU tensor
        core_len = latent_core.shape[-1]
        assert final_latents is not None
        final_latents[:, :, latent_write_pos:latent_write_pos + core_len] = latent_core.cpu()
        latent_write_pos += core_len

        del chunk, latent_chunk, latent_core

    # Trim to actual written length
    assert final_latents is not None
    final_latents = final_latents[:, :, :latent_write_pos]

    # Transpose to (B, T, 64) and cast -- matches vae_encode output format
    return final_latents.transpose(1, 2).to(dtype)
