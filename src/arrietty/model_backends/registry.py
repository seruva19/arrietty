from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from types import ModuleType

import arrietty.model_backends as backend_package


@lru_cache(maxsize=1)
def iter_backend_modules() -> tuple[ModuleType, ...]:
    modules: list[ModuleType] = []
    for module_info in pkgutil.iter_modules(backend_package.__path__):
        if module_info.name in {"registry", "template_helpers"}:
            continue
        module = importlib.import_module(f"{backend_package.__name__}.{module_info.name}")
        if hasattr(module, "BACKEND"):
            modules.append(module)
    modules.sort(key=lambda module: str(getattr(module, "BACKEND", "")))
    return tuple(modules)


def get_backend_module(backend: str) -> ModuleType:
    for module in iter_backend_modules():
        if str(getattr(module, "BACKEND", "")).strip() == backend:
            return module
    raise KeyError(backend)


@lru_cache(maxsize=1)
def all_backend_ids() -> frozenset[str]:
    """Every registered backend id.

    Derived from the modules themselves so a new backend never has to be listed
    again in a central table. Import this lazily inside a function: the backend
    package reaches graph_layout and arrietty.config at import time, so a
    module-level import from those modules would close a cycle.
    """
    return frozenset(str(module.BACKEND) for module in iter_backend_modules())
