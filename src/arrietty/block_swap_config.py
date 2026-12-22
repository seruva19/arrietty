"""Dependency-free transformer block residency and async streaming controls."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH = True
DEFAULT_BLOCK_SWAP_RING_SIZE = 2
DEFAULT_BLOCK_SWAP_STREAM_ENCODER = False


@dataclass(frozen=True, slots=True)
class BlockSwapSettings:
    """Resolved block-swap configuration fields shared across trainers and graph nodes."""

    block_swap_count: int = 0
    block_swap_resident_blocks: int = -1
    block_swap_resident_fraction: float = 1.0
    block_swap_pin_memory: bool = True
    block_swap_async_prefetch: bool = DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH
    block_swap_ring_size: int = DEFAULT_BLOCK_SWAP_RING_SIZE
    block_swap_stream_encoder: bool = DEFAULT_BLOCK_SWAP_STREAM_ENCODER
    block_swap_fail_if_unsupported: bool = True


def block_swap_settings(config: Any) -> BlockSwapSettings:
    """Extract normalized block-swap settings from a RunConfig or trainer namespace."""
    trainer = getattr(config, "trainer", config)
    return BlockSwapSettings(
        block_swap_count=int(getattr(trainer, "block_swap_count", 0)),
        block_swap_resident_blocks=int(getattr(trainer, "block_swap_resident_blocks", -1)),
        block_swap_resident_fraction=float(getattr(trainer, "block_swap_resident_fraction", 1.0)),
        block_swap_pin_memory=bool(getattr(trainer, "block_swap_pin_memory", True)),
        block_swap_async_prefetch=bool(
            getattr(trainer, "block_swap_async_prefetch", DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH)
        ),
        block_swap_ring_size=int(getattr(trainer, "block_swap_ring_size", DEFAULT_BLOCK_SWAP_RING_SIZE)),
        block_swap_stream_encoder=bool(
            getattr(trainer, "block_swap_stream_encoder", DEFAULT_BLOCK_SWAP_STREAM_ENCODER)
        ),
        block_swap_fail_if_unsupported=bool(getattr(trainer, "block_swap_fail_if_unsupported", True)),
    )


def block_swap_requested(config: Any) -> bool:
    trainer = getattr(config, "trainer", config)
    return (
        int(getattr(trainer, "block_swap_count", 0)) > 0
        or int(getattr(trainer, "block_swap_resident_blocks", -1)) >= 0
        or float(getattr(trainer, "block_swap_resident_fraction", 1.0)) < 1.0
    )
