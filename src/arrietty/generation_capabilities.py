"""Pure-data contracts for adapter use during generation.

Projected directly from ``arrietty.backend_manifest.BACKEND_MANIFESTS``.
"""
from __future__ import annotations

from arrietty.backend_manifest import BACKEND_MANIFESTS, GenerationAdapterPolicy

__all__ = ["GENERATION_ADAPTER_POLICIES", "GenerationAdapterPolicy", "generation_adapter_policy"]

GENERATION_ADAPTER_POLICIES: dict[str, GenerationAdapterPolicy] = {
    backend: manifest.generation_capabilities
    for backend, manifest in BACKEND_MANIFESTS.items()
}


def generation_adapter_policy(backend: str) -> GenerationAdapterPolicy:
    """Return the explicit adapter contract for a registered backend."""
    return GENERATION_ADAPTER_POLICIES[backend]
