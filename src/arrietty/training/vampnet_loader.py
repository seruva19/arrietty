"""Load exact bundled VampNet and Lyrebird Audio Codec source."""

from __future__ import annotations

import sys
import types
import hashlib
import importlib.machinery
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig

SOURCE_MANIFEST_SHA256 = "bc647befdfdd408357be41ce455d912bb8083fa84beaa60944383507d8ba5551"
SOURCE_REVISION = "72e2675790091fe28ecfd8391303a46b25a703db"
LAC_SOURCE_REVISION = "7761206878d1fba79aad314a38f975e9589af0a4"
SOURCE_PATHS = frozenset({
    "DEFAULT_HF_MODEL_REPO", "DEFAULT_MODEL", "LICENSE",
    "vampnet/__init__.py", "vampnet/beats.py", "vampnet/control.py",
    "vampnet/interface.py", "vampnet/mask.py", "vampnet/modules/__init__.py",
    "vampnet/modules/activations.py", "vampnet/modules/layers.py",
    "vampnet/modules/transformer.py", "vampnet/newmask.py",
    "vampnet/scheduler.py", "vampnet/util.py",
    "lac/__init__.py", "lac/LICENSE", "lac/model/__init__.py",
    "lac/model/base.py", "lac/model/lac.py", "lac/nn/__init__.py",
    "lac/nn/layers.py", "lac/nn/quantize.py",
})
_SOURCE_LOCK = threading.RLock()


class _VerifiedSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, root: Path, pins: dict[str, tuple[int, str]]):
        super().__init__(fullname, path)
        self.root = root
        self.pins = pins

    def get_code(self, fullname: str):
        path = Path(self.get_filename(fullname))
        try:
            _assert_unlinked(path, Path(path.absolute().anchor))
            relative = path.resolve(strict=True).relative_to(self.root).as_posix()
            size, digest = self.pins[relative]
            payload = path.read_bytes()
        except ConfigError:
            raise
        except (OSError, KeyError, ValueError) as exc:
            raise ImportError(f"VampNet source is outside the verified inventory: {path}") from exc
        if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
            raise ImportError(f"VampNet source changed after verification: {relative}")
        return self.source_to_code(payload, str(path))


def _assert_unlinked(path: Path, root: Path) -> None:
    current, boundary = path.absolute(), root.absolute()
    while True:
        if current.is_symlink():
            raise ConfigError(f"VampNet source path is linked: {current}")
        if current == boundary:
            return
        if current.parent == current:
            raise ConfigError("VampNet source path is outside its trusted root")
        current = current.parent


def verify_vampnet_source(root: Path) -> tuple[Path, dict[str, tuple[int, str]]]:
    supplied = Path(root)
    try:
        _assert_unlinked(supplied, Path(supplied.absolute().anchor))
        root = supplied.resolve(strict=True)
        manifest_path = root / "SOURCE_MANIFEST.json"
        manifest_bytes = manifest_path.read_bytes()
        if manifest_path.is_symlink() or hashlib.sha256(manifest_bytes).hexdigest() != SOURCE_MANIFEST_SHA256:
            raise ConfigError("VampNet source manifest digest does not match the reviewed release")
        manifest = json.loads(manifest_bytes)
        files = manifest["files"]
    except ConfigError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError("VampNet source requires its exact trusted source manifest") from exc
    if (not isinstance(files, list) or any(not isinstance(item, dict) for item in files)
            or any(not isinstance(item.get("path"), str) for item in files)):
        raise ConfigError("VampNet source manifest contains an invalid record")
    paths = [item["path"] for item in files]
    lac = manifest.get("lac")
    if (manifest.get("format") != "arrietty-vampnet-source-v2"
            or manifest.get("repository") != "https://github.com/hugofloresgarcia/vampnet"
            or manifest.get("license") != "MIT"
            or manifest.get("revision") != SOURCE_REVISION or len(files) != 23
            or set(paths) != SOURCE_PATHS or len(set(paths)) != 23
            or len({path.casefold() for path in paths if isinstance(path, str)}) != 23
            or not isinstance(lac, dict)
            or lac.get("repository") != "https://github.com/hugofloresgarcia/lac"
            or lac.get("revision") != LAC_SOURCE_REVISION
            or lac.get("license") != "MIT"):
        raise ConfigError("VampNet source manifest does not match the pinned source inventory")
    pins: dict[str, tuple[int, str]] = {}
    for item in files:
        try:
            relative_text = item["path"]; size = item["bytes"]; digest = item["sha256"]
        except (KeyError, TypeError) as exc:
            raise ConfigError("VampNet source manifest contains an invalid record") from exc
        if (not isinstance(relative_text, str) or "\\" in relative_text
                or not isinstance(size, int) or isinstance(size, bool) or size < 0
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ConfigError("VampNet source manifest contains an invalid record")
        posix = PurePosixPath(relative_text)
        if posix.is_absolute() or ".." in posix.parts or posix.as_posix() != relative_text:
            raise ConfigError("VampNet source manifest contains an unsafe path")
        relative = Path(*posix.parts)
        path = root / relative
        parent = path.parent
        while parent != root:
            if parent.is_symlink():
                raise ConfigError(f"VampNet source ancestor is linked: {relative.as_posix()}")
            parent = parent.parent
        try:
            stat_result = path.stat(follow_symlinks=False)
            payload = path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"VampNet source is missing {relative.as_posix()}") from exc
        if (path.is_symlink() or not os.path.isfile(path) or stat_result.st_size != size
                or hashlib.sha256(payload).hexdigest() != digest):
            raise ConfigError(f"VampNet source identity mismatch: {relative.as_posix()}")
        pins[relative.as_posix()] = (size, digest)
    allowed = set(pins) | {"SOURCE_MANIFEST.json", "UPSTREAM_NOTICE.md"}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ConfigError(f"VampNet source contains an unexpected link: {relative}")
        if not path.is_file():
            continue
        lowered = relative.lower()
        if lowered.endswith(".py") and relative not in allowed:
            raise ConfigError(f"VampNet source contains unexpected executable code: {relative}")
        if lowered.endswith(".pyc"):
            rel = Path(relative)
            source_name = rel.name.split(".", 1)[0] + ".py"
            source_rel = (rel.parent.parent / source_name).as_posix()
            if rel.parent.name != "__pycache__" or source_rel not in pins:
                raise ConfigError(f"VampNet source contains unexpected bytecode: {relative}")
        if lowered.endswith((".pyo", ".pyd", ".so")):
            raise ConfigError(f"VampNet source contains unexpected executable code: {relative}")
    return root, pins


def _vendor(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "vampnet" / "modules" / "transformer.py").is_file():
        raise ConfigError(
            "VampNet requires trainer.vendor_repo to point at the vendored source "
            "(vendor/VampNet)"
        )
    return vendor


def _namespace(name: str, path: Path) -> types.ModuleType:
    package = types.ModuleType(name)
    package.__package__ = name
    package.__path__ = [str(path)]
    package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    package.__spec__.submodule_search_locations = package.__path__
    return package


def _install_source_namespaces(vendor: Path) -> None:
    """Install package shells without running optional upstream initializers."""
    vampnet = _namespace("vampnet", vendor / "vampnet")
    modules = _namespace("vampnet.modules", vendor / "vampnet" / "modules")
    lac = _namespace("lac", vendor / "lac")
    model = _namespace("lac.model", vendor / "lac" / "model")
    nn = _namespace("lac.nn", vendor / "lac" / "nn")
    vampnet.modules = modules
    lac.model = model
    lac.nn = nn
    sys.modules.update({
        "vampnet": vampnet, "vampnet.modules": modules,
        "lac": lac, "lac.model": model, "lac.nn": nn,
    })


@contextmanager
def _source_context(config: RunConfig) -> Iterator[Any]:
    """Put the vendored tree on `sys.path` and yield its module namespace.

    Ambient modules with these top-level names are restored after the scoped import.
    """
    vendor, pins = verify_vampnet_source(_vendor(config))
    entry = str(vendor)
    prefixes = ("vampnet", "lac")
    existing = {name: module for name, module in sys.modules.items()
                if name.split(".", 1)[0] in prefixes}
    source_dirs = sorted({vendor} | {(vendor / rel).parent for rel in pins if rel.endswith(".py")},
                         key=lambda path: (len(path.parts), str(path)))
    saved = {str(path): sys.path_importer_cache.get(str(path)) for path in source_dirs}
    missing = {str(path) for path in source_dirs if str(path) not in sys.path_importer_cache}
    def loader(fullname: str, path: str):
        return _VerifiedSourceLoader(fullname, path, vendor, pins)
    path_inserted = False
    try:
        for name in existing:
            sys.modules.pop(name, None)
        _install_source_namespaces(vendor)
        for path in source_dirs:
            sys.path_importer_cache[str(path)] = importlib.machinery.FileFinder(
                str(path), (loader, importlib.machinery.SOURCE_SUFFIXES),
            )
        sys.path.insert(0, entry)
        path_inserted = True
        from vampnet import mask as mask_module
        from vampnet.modules.transformer import VampNet
        from lac.model.lac import LAC
        from arrietty.training.vampnet_weights import load_vampnet_codec

        yield types.SimpleNamespace(
            VampNet=VampNet,
            load_codec=lambda path: load_vampnet_codec(path, LAC),
            mask=mask_module,
        )
    finally:
        if path_inserted:
            sys.path.remove(entry)
        for name in tuple(sys.modules):
            if name.split(".", 1)[0] in prefixes:
                sys.modules.pop(name, None)
        sys.modules.update(existing)
        for path in source_dirs:
            key = str(path)
            if key in missing:
                sys.path_importer_cache.pop(key, None)
            else:
                sys.path_importer_cache[key] = saved[key]


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    """Yield the verified runtime modules under a serialized import context."""
    with _SOURCE_LOCK:
        with _source_context(config) as upstream:
            yield upstream


def encode_codes(codec: Any, waveform: Any) -> Any:
    """Encode audio with the released LAC call shape."""
    encoded = codec.encode(waveform, codec.sample_rate)
    return encoded["codes"]


def decode_audio(codec: Any, model: Any, codes: Any) -> Any:
    """Codes -> audio, following upstream's chain rather than shortcutting it.

    Codes become latents through the model embedding, then codec latents through the
    quantizer, and finally audio through the LAC decoder.
    """
    import torch

    with torch.no_grad():
        # Any mask token still standing would index past the codebook.
        codes = codes.masked_fill(codes == model.mask_token, 0)
        latents = model.embedding.from_codes(codes, codec)
        z = codec.quantizer.from_latents(latents)[0]
        decoded = codec.decode(z)
    return decoded["audio"] if isinstance(decoded, dict) else decoded
