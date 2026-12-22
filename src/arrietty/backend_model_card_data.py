"""Private, packaged model-card facts projected from ``arrietty.backend_manifest``.

All backend metadata is maintained once inside ``src/arrietty/manifests/``.
This module preserves historical internal symbols (``_CARDS``, ``_PLATFORM_BACKENDS``,
``_PLATFORMS``, ``_TRITON_LOCKS``, and builder helpers) as thin read-only projections.
"""
from __future__ import annotations

from typing import Any

from arrietty.backend_manifest import (
    BACKEND_MANIFESTS,
    build_platform_entry,
    card_alternative as _a,
    card_conditional as _c,
    card_dataset as _d,
    card_preset as _p,
    card_record as _r,
    card_smoke as _s,
    card_smoke_t4 as _st,
    card_training as _t,
    card_variant as _v,
    platform_record as _platform_record,
    thaw_metadata,
)

__all__ = [
    "_CARDS",
    "_PLATFORMS",
    "_PLATFORM_BACKENDS",
    "_TRITON_LOCKS",
    "_a",
    "_c",
    "_d",
    "_p",
    "_platform_record",
    "_r",
    "_s",
    "_st",
    "_t",
    "_v",
]

_CARDS: dict[str, dict[str, Any]] = {
    backend: thaw_metadata(manifest.card) for backend, manifest in BACKEND_MANIFESTS.items()
}

_PLATFORM_BACKENDS: list[str] = list(BACKEND_MANIFESTS)

_PLATFORMS: dict[str, dict[str, dict[str, Any]]] = {
    backend: build_platform_entry(backend, manifest.platform)
    for backend, manifest in BACKEND_MANIFESTS.items()
}

_TRITON_LOCKS: dict[str, str] = {
    backend: manifest.platform.triton_lock_version
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.platform.triton_lock_version is not None
}
