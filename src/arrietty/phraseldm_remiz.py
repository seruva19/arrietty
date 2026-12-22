"""Provide the exact upstream REMI-z time-signature resource when its wheel omits it."""
from __future__ import annotations

import hashlib
import importlib
from importlib import metadata, resources
import os
from pathlib import Path
import stat
import threading
from typing import Any

from arrietty.config_base import ConfigError

RESOURCE_PACKAGE = "arrietty.vendors.remiz_resources"
# Unmodified REMI-z 0.7.4 data from upstream commit f5213c2d878bd5cd43099205741f258686cf0173.
RESOURCE_SHA256 = "f3f7b6745d3955436332e710f7ae4a03d1c2004312184020d841ce44c22ceba6"
RESOURCE_SIZE = 3903
CONSUMER_PINS = {
    "remi_z.multitrack": "9da737c46480dffd0d9decfd9198a6b9636da5ff188f1fe3897ef86549049dfb",
    "remi_z.time_signature_utils": "99b6af9554dcc600e847cdd803bfba2d91b2f3b53df815f10072e47d67737aac",
}
_LOCK = threading.RLock()


def _verified_yaml(content: bytes) -> dict[str, str]:
    import yaml

    if len(content) != RESOURCE_SIZE or hashlib.sha256(content).hexdigest() != RESOURCE_SHA256:
        raise ConfigError("PhraseLDM REMI-z resource integrity verification failed")
    value = yaml.safe_load(content)
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise ConfigError("PhraseLDM REMI-z time-signature resource has an invalid schema")
    return value


def _bundled_yaml() -> dict[str, str]:
    try:
        content = resources.files(RESOURCE_PACKAGE).joinpath("dict_time_signature.yaml").read_bytes()
    except (ImportError, FileNotFoundError) as exc:
        raise ConfigError("PhraseLDM packaged REMI-z time-signature resource is missing") from exc
    return _verified_yaml(content)


def _installed_resource(canonical: Path) -> bool:
    try:
        state = canonical.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(state.st_mode):
        raise ConfigError("PhraseLDM REMI-z canonical resource must be a regular file")
    _verified_yaml(canonical.read_bytes())
    return True


def _reader(original: Any, canonical: Path) -> Any:
    def read_yaml(path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            requested = Path(os.path.abspath(os.fspath(path)))
        except TypeError:
            return original(path, *args, **kwargs)
        if requested != canonical or args or kwargs:
            return original(path, *args, **kwargs)
        if _installed_resource(canonical):
            return original(path)
        return _bundled_yaml()

    read_yaml._arrietty_remiz_original = original
    read_yaml._arrietty_remiz_canonical = canonical
    return read_yaml


def prepare_remiz_resources() -> dict[str, Any]:
    """Configure only verified 0.7.4 readers; never modify dependency files."""
    with _LOCK:
        try:
            version = metadata.version("remi-z")
        except metadata.PackageNotFoundError as exc:
            raise ConfigError("PhraseLDM requires the declared REMI-z 0.7.4 dependency") from exc
        if version != "0.7.4":
            raise ConfigError("PhraseLDM requires the reviewed REMI-z 0.7.4 resource contract")
        _bundled_yaml()
        checked = []
        for name, expected in CONSUMER_PINS.items():
            module = importlib.import_module(name)
            source = Path(module.__file__)
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ConfigError("PhraseLDM REMI-z consumer source integrity verification failed: " + name)
            canonical = Path(os.path.abspath(source.parent / "dict_time_signature.yaml"))
            present = _installed_resource(canonical)
            reader = module.read_yaml
            original = getattr(reader, "_arrietty_remiz_original", reader)
            checked.append((name, module, canonical, present, reader, original))
        # Validate both consumers and the resource before changing either module.
        report = {"version": "0.7.4", "resource_sha256": RESOURCE_SHA256, "bundled": [], "installed": []}
        for name, module, canonical, present, reader, original in checked:
            if present:
                module.read_yaml = original
                report["installed"].append(name)
            else:
                if getattr(reader, "_arrietty_remiz_canonical", None) != canonical:
                    module.read_yaml = _reader(original, canonical)
                report["bundled"].append(name)
        return report
