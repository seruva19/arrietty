"""Declarative backend manifest modules grouped by backend family.

Every submodule in this package exports ``MANIFESTS: tuple[BackendManifest, ...]``.
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arrietty.backend_manifest import BackendManifest


def load_all_manifests() -> dict[str, "BackendManifest"]:
    """Discover and validate all ``BackendManifest`` instances across submodules."""
    manifests: dict[str, BackendManifest] = {}
    for module_info in sorted(pkgutil.iter_modules(__path__), key=lambda info: info.name):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        items = getattr(module, "MANIFESTS", ())
        for manifest in items:
            if manifest.id in manifests:
                raise ValueError(
                    f"Duplicate BackendManifest id {manifest.id!r} in {__name__}.{module_info.name}"
                )
            manifests[manifest.id] = manifest
    return dict(sorted(manifests.items()))
