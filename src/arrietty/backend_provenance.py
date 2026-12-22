"""Reviewed backend source links and provenance projected from ``arrietty.backend_manifest``.

A {bundled}/ source reference resolves through BUNDLED_VENDOR_DIRS at rendering
time. VendorSource revisions and directory mappings are deliberately not copied
here. Source references are repository-relative; links identify upstreams and do
not establish rights for separately supplied local artifacts.
"""
from __future__ import annotations

from arrietty.backend_manifest import (
    BACKEND_MANIFESTS,
    Provenance,
    provenance_row as _row,
)

__all__ = ["PROVENANCE", "Provenance", "_row"]

PROVENANCE: tuple[Provenance, ...] = tuple(
    manifest.provenance for manifest in BACKEND_MANIFESTS.values()
)
