from __future__ import annotations

from typing import TypedDict

from arrietty.backend_licenses import BACKEND_LICENSES, LicenseStatus
from arrietty.backend_manifest import BACKEND_MANIFESTS, SupportLevel


class _DeclaredReadiness(TypedDict):
    support: SupportLevel
    gated: bool
    non_commercial: bool
    note: str
    terms: str


class ReleaseReadiness(_DeclaredReadiness):
    license_status: LicenseStatus
    license_note: str


_IMPLEMENTED: dict[str, str] = {
    backend: manifest.readiness.note
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.readiness is not None and manifest.readiness.support == "implemented"
}

_EXPERIMENTAL: set[str] = {
    backend
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.readiness is not None and manifest.readiness.support == "experimental"
}

_LIMITED: dict[str, str] = {
    backend: manifest.readiness.note
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.readiness is not None and manifest.readiness.support == "limited"
}

_TERMS: dict[str, str] = {
    backend: manifest.readiness.terms
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.readiness is not None
}


def _declared(backend: str) -> _DeclaredReadiness | None:
    """A backend module may carry its own READINESS instead of editing this file.

    Expected shape: {"support": ..., "note": ..., "terms": ...} plus optional
    "gated" and "non_commercial" booleans.
    """
    from arrietty.backend_facts import backend_attribute

    declared = backend_attribute(backend, "READINESS")
    if not isinstance(declared, dict):
        return None
    missing = {"support", "note", "terms"} - set(declared)
    if missing:
        raise ValueError(f"{backend}: READINESS is missing {sorted(missing)}")
    support = declared["support"]
    if support not in {"implemented", "limited", "experimental"}:
        raise ValueError(f"{backend}: READINESS has unsupported support classification {support!r}")
    return {
        "support": support,
        "gated": bool(declared.get("gated", False)),
        "non_commercial": bool(declared.get("non_commercial", False)),
        "note": declared["note"],
        "terms": declared["terms"],
    }


def _descriptor(backend: str) -> ReleaseReadiness:
    legal = BACKEND_LICENSES[backend]
    manifest = BACKEND_MANIFESTS.get(backend)
    manifest_readiness = manifest.readiness if manifest is not None else None
    support: SupportLevel
    if manifest_readiness is not None:
        support = manifest_readiness.support
        note = manifest_readiness.note
        terms = manifest_readiness.terms
    else:
        declared = _declared(backend)
        if declared is not None:
            support = declared["support"]
            note = declared["note"]
            terms = declared["terms"]
        elif backend in _IMPLEMENTED:
            support = "implemented"
            note = _IMPLEMENTED[backend]
            terms = _TERMS[backend]
        elif backend in _LIMITED:
            support = "limited"
            note = _LIMITED[backend]
            terms = _TERMS[backend]
        elif backend in _EXPERIMENTAL:
            support = "experimental"
            note = "Exposes the backend's declared graph and runtime contract; supported operations are limited to that contract."
            terms = _TERMS[backend]
        else:
            raise KeyError(f"No release-readiness descriptor for backend: {backend}")
    if legal.terms_correction is not None:
        terms = legal.terms_correction
    return {
        "support": support,
        "gated": legal.gated,
        "non_commercial": legal.non_commercial,
        "note": note,
        "terms": terms,
        "license_status": legal.status,
        "license_note": legal.note,
    }


class _ReadinessRegistry(dict):
    """Descriptors for every registered backend, built on demand."""

    def __missing__(self, backend: str) -> ReleaseReadiness:
        descriptor = _descriptor(backend)  # raises KeyError for an unknown backend
        self[backend] = descriptor
        return descriptor

    def get(self, backend, default=None):  # type: ignore[override]
        try:
            return self[backend]
        except KeyError:
            return default

    def __contains__(self, backend: object) -> bool:  # type: ignore[override]
        try:
            self[str(backend)]
        except KeyError:
            return False
        return True

    def resolved(self) -> dict[str, ReleaseReadiness]:
        """Every registered backend, for callers that need the whole table."""
        from arrietty.model_backends.registry import iter_backend_modules

        return {str(module.BACKEND): self[str(module.BACKEND)] for module in iter_backend_modules()}

    def keys(self):  # type: ignore[override]
        return self.resolved().keys()

    def values(self):  # type: ignore[override]
        return self.resolved().values()

    def items(self):  # type: ignore[override]
        return self.resolved().items()

    def __iter__(self):
        return iter(self.resolved())

    def __len__(self) -> int:
        return len(self.resolved())


BACKEND_RELEASE_READINESS: dict[str, ReleaseReadiness] = _ReadinessRegistry()


def backend_release_readiness(backend: str) -> ReleaseReadiness:
    """Return a fresh JSON-ready descriptor so callers cannot mutate the registry."""
    return dict(BACKEND_RELEASE_READINESS[backend])  # type: ignore[return-value]
