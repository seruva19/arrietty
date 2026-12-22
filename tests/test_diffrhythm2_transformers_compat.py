from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


def test_block_flow_cache_initializes_with_current_transformers() -> None:
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "DiffRhythm2"
    sys.path.insert(0, str(vendor))
    try:
        from diffrhythm2.cache_utils import BlockFlowMatchingCache

        cache = BlockFlowMatchingCache(text_lengths=torch.tensor([2]))
        assert cache.get_seq_length() == 0
    finally:
        sys.path.remove(str(vendor))


def test_bigvgan_short_latent_uses_single_decode_chunk() -> None:
    vendor = Path(__file__).resolve().parents[1] / "vendor" / "DiffRhythm2"
    sys.path.insert(0, str(vendor))
    try:
        from bigvgan.model import Generator

        generator = Generator.__new__(Generator)
        nn.Module.__init__(generator)
        generator.decoder = nn.Identity()
        latents = torch.randn(1, 4, 10)
        assert torch.equal(generator.decode_audio(latents), latents)
    finally:
        sys.path.remove(str(vendor))
