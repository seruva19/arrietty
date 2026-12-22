"""Packaged weight and related-asset facts projected from ``arrietty.backend_manifest``.

All backend weight sources are maintained once inside ``src/arrietty/manifests/``.
This module preserves ``_WEIGHT_SOURCES`` and builder helpers for compatibility.
"""
from __future__ import annotations

from typing import Any

from arrietty.backend_manifest import (
    BACKEND_MANIFESTS,
    GH_BASE as _G,
    GH_MEDIA as _MEDIA,
    GH_RAW as _R,
    HF_BASE as _H,
    thaw_metadata,
    weight_aux as _a,
    weight_config as _c,
    weight_dataset as _d,
    weight_main as _m,
    weight_record as _r,
    weight_refs as _refs,
    weight_source as _s,
)

__all__ = [
    "_G",
    "_H",
    "_MEDIA",
    "_R",
    "_WEIGHT_SOURCES",
    "_a",
    "_c",
    "_d",
    "_m",
    "_r",
    "_refs",
    "_s",
]

_WEIGHT_SOURCES: dict[str, dict[str, Any]] = {
    backend: thaw_metadata(manifest.weights) for backend, manifest in BACKEND_MANIFESTS.items()
}
