"""Lazy PEP 451 import-compatibility shim for moved config and asset modules.

Maps legacy top-level module paths onto their new package locations without
keeping 205 wrapper files in ``src/arrietty/``:

- ``arrietty.config_<name>`` -> ``arrietty.configs.<name>``
- ``arrietty.<name>_assets`` -> ``arrietty.assets.<name>``

Both names bind to the exact same module object in ``sys.modules``, preserving
class identity, ``isinstance`` checks, ``pickle``, and ``mock.patch`` targets
while leaving the canonical module's ``__name__`` and ``__spec__`` untouched.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import pkgutil
import sys
from functools import lru_cache
from types import CodeType, ModuleType
from typing import Sequence

_PARENT = "arrietty"
_PREFIX = f"{_PARENT}."


@lru_cache(maxsize=4)
def _package_submodules(package_name: str) -> frozenset[str]:
    pkg = importlib.import_module(package_name)
    pkg_path = getattr(pkg, "__path__", None)
    if not pkg_path:
        return frozenset()
    return frozenset(
        info.name
        for info in pkgutil.iter_modules(pkg_path)
        if not info.name.startswith("_")
    )


def resolve_legacy_target(leaf: str) -> str | None:
    """Return canonical submodule path for a legacy ``arrietty.<leaf>`` name, if any."""
    if leaf.startswith("config_"):
        stem = leaf[len("config_"):]
        if stem and stem in _package_submodules("arrietty.configs"):
            return f"arrietty.configs.{stem}"
    if leaf.endswith("_assets"):
        stem = leaf[:-len("_assets")]
        if stem and stem in _package_submodules("arrietty.assets"):
            return f"arrietty.assets.{stem}"
    return None


class _AliasModuleLoader(importlib.abc.InspectLoader):
    def __init__(
        self,
        target_name: str,
        leaf: str,
        target_loader: importlib.abc.Loader | None = None,
    ) -> None:
        self._target_name = target_name
        self._leaf = leaf
        self._target_loader = target_loader

    def _resolve_loader(self) -> importlib.abc.Loader:
        if self._target_loader is not None:
            return self._target_loader
        spec = importlib.util.find_spec(self._target_name)
        if spec is None or spec.loader is None:
            raise ModuleNotFoundError(f"No module named {self._target_name!r}", name=self._target_name)
        self._target_loader = spec.loader
        return self._target_loader

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        target = importlib.import_module(self._target_name)
        sys.modules[module.__name__] = target
        parent = sys.modules.get(_PARENT)
        if parent is not None:
            setattr(parent, self._leaf, target)

    def get_code(self, fullname: str) -> CodeType | None:
        loader = self._resolve_loader()
        get_code = getattr(loader, "get_code", None)
        if get_code is None:
            return None
        return get_code(self._target_name)

    def get_source(self, fullname: str) -> str | None:
        loader = self._resolve_loader()
        get_source = getattr(loader, "get_source", None)
        if get_source is None:
            return None
        return get_source(self._target_name)

    def is_package(self, fullname: str) -> bool:
        loader = self._resolve_loader()
        is_pkg = getattr(loader, "is_package", None)
        return bool(is_pkg(self._target_name)) if is_pkg is not None else False

    def get_filename(self, fullname: str) -> str:
        loader = self._resolve_loader()
        get_fn = getattr(loader, "get_filename", None)
        if get_fn is None:
            raise ImportError(f"Cannot determine filename for {fullname!r}")
        return get_fn(self._target_name)


class _LegacySubmoduleFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(_PREFIX):
            return None
        leaf = fullname[len(_PREFIX):]
        if "." in leaf:
            return None
        canonical = resolve_legacy_target(leaf)
        if canonical is None:
            return None
        target_spec = importlib.util.find_spec(canonical)
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _AliasModuleLoader(
                canonical,
                leaf,
                target_spec.loader if target_spec is not None else None,
            ),
            origin=target_spec.origin if target_spec is not None else None,
        )
        if target_spec is not None and target_spec.has_location:
            spec.has_location = True
        return spec


def install_compat_import_hook() -> None:
    """Register ``_LegacySubmoduleFinder`` once at the end of ``sys.meta_path``."""
    if not any(isinstance(finder, _LegacySubmoduleFinder) for finder in sys.meta_path):
        sys.meta_path.append(_LegacySubmoduleFinder())


def resolve_package_attr(name: str) -> ModuleType:
    """Support ``from arrietty import config_<x>`` and ``getattr(arrietty, '<x>_assets')``."""
    canonical = resolve_legacy_target(name)
    if canonical is None:
        raise AttributeError(f"module {_PARENT!r} has no attribute {name!r}")
    target = importlib.import_module(canonical)
    sys.modules[f"{_PREFIX}{name}"] = target
    parent = sys.modules.get(_PARENT)
    if parent is not None:
        setattr(parent, name, target)
    return target
