from __future__ import annotations

from arrietty.backend_manifest import (
    AUDIO_MIDI_IMPORTS as _AUDIO_MIDI,
    BACKEND_MANIFESTS,
    PROJECTION_IMPORTS as _PROJECTION,
    BackendProductionSpec,
    audio_production_spec as _audio_profile,
)

__all__ = [
    "BACKEND_PRODUCTION_SPECS",
    "BackendProductionSpec",
    "_AUDIO_MIDI",
    "_PROJECTION",
    "_audio_profile",
    "production_spec",
]

# Projected directly from BackendManifest declarations.
BACKEND_PRODUCTION_SPECS: dict[str, BackendProductionSpec] = {
    backend: manifest.production_spec
    for backend, manifest in BACKEND_MANIFESTS.items()
}


def production_spec(backend: str) -> BackendProductionSpec:
    try:
        return BACKEND_PRODUCTION_SPECS[backend]
    except KeyError as exc:
        raise ValueError(f"No production profile registered for backend: {backend}") from exc
