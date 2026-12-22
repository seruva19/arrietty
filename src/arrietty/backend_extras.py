from __future__ import annotations

from arrietty.backend_manifest import BACKEND_MANIFESTS

# Backends whose runtime dependencies are installed through a shared family
# extra. Every backend not listed here uses an extra with the same name as its
# registry id. Projected directly from BackendManifest declarations.
FAMILY_EXTRAS: dict[str, str] = {
    backend: manifest.extras
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.extras is not None
}


def extra_for_backend(backend: str) -> str:
    """Return the optional-dependency extra that installs ``backend``."""
    return FAMILY_EXTRAS.get(backend, backend)
