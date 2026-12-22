"""Arrietty music LoRA trainer."""

from importlib.metadata import PackageNotFoundError, version as _distribution_version

from ._compat_imports import install_compat_import_hook as _install_compat_import_hook
from ._compat_imports import resolve_package_attr as _resolve_package_attr

_install_compat_import_hook()

from .config import DatasetConfig, LoraConfig, RunConfig, TrainerConfig, YueConfig  # noqa: E402

try:
    __version__ = _distribution_version("arrietty")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

__all__ = [
    "DatasetConfig",
    "LoraConfig",
    "RunConfig",
    "TrainerConfig",
    "YueConfig",
    "__version__",
]


def __getattr__(name: str):
    return _resolve_package_attr(name)
