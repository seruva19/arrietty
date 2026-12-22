"""Declared license metadata projected from ``arrietty.backend_manifest``.

Standard denotes a license declaration, not a rights guarantee. Non-commercial
and gated are independent flags and do not block execution. References identify
repository declarations or primary publisher material; pinned URLs concern only
those revisions and do not establish a complete rights chain.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from arrietty.backend_manifest import (
    BACKEND_MANIFESTS,
    BackendLicense,
    LicenseStatus,
    license_row as _row,
)

__all__ = ["BACKEND_LICENSES", "BackendLicense", "LicenseStatus", "_row"]

BACKEND_LICENSES: Mapping[str, BackendLicense] = MappingProxyType({
    backend: manifest.license for backend, manifest in BACKEND_MANIFESTS.items()
})
