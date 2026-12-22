"""Read a per-backend fact from the backend's own module.

Backend modules declare facts such as readiness notes, inference controls, and
dataset rules. This module looks up the backend-local declaration first and falls
back to the corresponding central table when the module does not declare that fact.

Every lookup imports the registry INSIDE the function. The registry imports the
backend modules, which import `node_specs`, which imports `graph_layout` and
`runtime_capabilities` - a module-level import here would close that cycle.
"""

from __future__ import annotations

from typing import Any, TypeVar

T = TypeVar("T")

_MISSING = object()


def backend_attribute(backend: str, attribute: str, default: Any = None) -> Any:
    """The attribute declared by this backend's module, or `default`."""
    from arrietty.model_backends.registry import get_backend_module

    try:
        module = get_backend_module(backend)
    except KeyError:
        return default
    value = getattr(module, attribute, _MISSING)
    return default if value is _MISSING else value


def declared_backends(attribute: str) -> dict[str, Any]:
    """Every backend that declares `attribute`, as {backend: value}."""
    from arrietty.model_backends.registry import iter_backend_modules

    found: dict[str, Any] = {}
    for module in iter_backend_modules():
        value = getattr(module, attribute, _MISSING)
        if value is not _MISSING:
            found[str(module.BACKEND)] = value
    return found


class DeclaredFirst(dict):
    """A central table whose misses are answered by the backend modules.

    Existing table entries take precedence; missing keys use the backend module's `attribute`.
    `dict.get` does not consult `__missing__`, and callers use both forms, so both
    are overridden.
    """

    def __init__(self, values: dict[str, Any], attribute: str):
        super().__init__(values)
        self._attribute = attribute

    def __missing__(self, backend: str) -> Any:
        value = backend_attribute(backend, self._attribute, _MISSING)
        if value is _MISSING:
            raise KeyError(backend)
        return value

    def get(self, backend, default=None):  # type: ignore[override]
        if super().__contains__(backend):
            return super().__getitem__(backend)
        value = backend_attribute(backend, self._attribute, _MISSING)
        return default if value is _MISSING else value

    def __contains__(self, backend: object) -> bool:  # type: ignore[override]
        if super().__contains__(backend):
            return True
        return backend_attribute(str(backend), self._attribute, _MISSING) is not _MISSING

    def resolved(self) -> dict[str, Any]:
        """The full table: declared entries merged over the central ones."""
        merged = dict(self)
        merged.update(declared_backends(self._attribute))
        return merged
