"""Load the exact bundled Lumina-T2Music source without ambient package authority."""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import os
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from arrietty.config import ConfigError


SOURCE_MANIFEST_SHA256 = "4481f2ecd124c67dbc6ad48f07e87838677bbbe19bd621d0eee1bf71e8532a88"
SOURCE_REVISION = "1c606962f95899da711633ee3a333d21c753e2d9"
SOURCE_REPOSITORY = "https://github.com/Alpha-VLLM/Lumina-T2X"
SOURCE_SUBTREE = "lumina_music/"
SOURCE_LICENSE = "MIT"
VAE_CHECKPOINT_SHA256 = "7621db6654b1a96398cf20edd6bc783ba8b7d4bc074e2ac42d609f0426480f19"
VAE_RELEASED_TENSOR_COUNT = 764
VAE_RELEASED_SCHEMA_SHA256 = "61e691b47cadd06bda4e9c01f00597461941dd548d82c969b1075fc09c943ce3"
VAE_COMPONENT_PREFIX = "first_stage_model."
VAE_COMPONENT_TENSOR_COUNT = 200
VAE_COMPONENT_SCHEMA_SHA256 = "1cf343448b64124ecae5878763da33a85e7ed1c61626e69a7e055dad828d0c90"
VAE_NON_COMPONENT_TENSOR_COUNT = 564
VAE_NON_COMPONENT_SCHEMA_SHA256 = "beeab4e73de38e0f4ad694a6432675f47d7ca46fe528fc6a2f5933d3497c2ae4"
SOURCE_PATHS = frozenset({
    "LICENSE", "UPSTREAM_NOTICE", "configs/lumina-text2music.yaml", "demo_music.py",
    "models/__init__.py", "models/autoencoder1d.py", "models/diffusion/__init__.py",
    "models/diffusion/component.py", "models/diffusion/ddim.py",
    "models/diffusion/ddpm.py", "models/diffusion/ddpm_audio.py",
    "models/diffusion/distributions/__init__.py",
    "models/diffusion/distributions/distributions.py", "models/diffusion/ema.py",
    "models/diffusion/flag_large_dit.py", "models/diffusion/util.py",
    "models/encoders/__init__.py", "models/encoders/CLAP/__init__.py",
    "models/encoders/CLAP/CLAPWrapper.py", "models/encoders/CLAP/audio.py",
    "models/encoders/CLAP/clap.py", "models/encoders/CLAP/config.yml",
    "models/encoders/CLAP/utils.py", "models/encoders/modules.py",
    "models/lr_scheduler.py", "models/safe_load.py", "models/util.py",
    "models/vocoder/bigvgan/__init__.py", "models/vocoder/bigvgan/activations.py",
    "models/vocoder/bigvgan/alias_free_torch/__init__.py",
    "models/vocoder/bigvgan/alias_free_torch/act.py",
    "models/vocoder/bigvgan/alias_free_torch/filter.py",
    "models/vocoder/bigvgan/alias_free_torch/resample.py",
    "models/vocoder/bigvgan/models.py", "requirements.txt", "run_music.sh",
})
_SOURCE_LOCK = threading.RLock()
_PACKAGE_PATHS = {
    "models": "models",
    "models.diffusion": "models/diffusion",
    "models.diffusion.distributions": "models/diffusion/distributions",
    "models.encoders": "models/encoders",
    "models.encoders.CLAP": "models/encoders/CLAP",
    "models.vocoder": "models/vocoder",
    "models.vocoder.bigvgan": "models/vocoder/bigvgan",
}


def _assert_unlinked(path: Path, boundary: Path) -> None:
    current, stop = path.absolute(), boundary.absolute()
    while True:
        if current.is_symlink():
            raise ConfigError(f"Lumina-T2Music source path is linked: {current}")
        if current == stop:
            return
        if current.parent == current:
            raise ConfigError("Lumina-T2Music source path is outside its trusted root")
        current = current.parent


class _VerifiedSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, root: Path, pins: dict[str, tuple[int, str]]):
        super().__init__(fullname, path)
        self.root = root
        self.pins = pins

    def get_code(self, fullname: str):
        path = Path(self.get_filename(fullname))
        try:
            _assert_unlinked(path, self.root)
            relative = path.resolve(strict=True).relative_to(self.root).as_posix()
            size, digest = self.pins[relative]
            payload = path.read_bytes()
        except ConfigError:
            raise
        except (OSError, KeyError, ValueError) as exc:
            raise ImportError(f"Lumina-T2Music source is outside the verified inventory: {path}") from exc
        if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
            raise ImportError(f"Lumina-T2Music source changed after verification: {relative}")
        return self.source_to_code(payload, str(path))


def verify_lumina_t2music_source(root: Path) -> tuple[Path, dict[str, tuple[int, str]]]:
    supplied = Path(root)
    try:
        _assert_unlinked(supplied, Path(supplied.absolute().anchor))
        resolved = supplied.resolve(strict=True)
        manifest_path = resolved / "SOURCE_MANIFEST.json"
        _assert_unlinked(manifest_path, resolved)
        manifest_bytes = manifest_path.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != SOURCE_MANIFEST_SHA256:
            raise ConfigError("Lumina-T2Music source manifest digest does not match the reviewed release")
        manifest = json.loads(manifest_bytes)
        files = manifest["files"]
    except ConfigError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError("Lumina-T2Music source requires its exact trusted source manifest") from exc
    if (manifest.get("format") != "arrietty-lumina-t2music-source-v1"
            or manifest.get("repository") != SOURCE_REPOSITORY
            or manifest.get("revision") != SOURCE_REVISION
            or manifest.get("subtree") != SOURCE_SUBTREE
            or manifest.get("license") != SOURCE_LICENSE
            or not isinstance(files, list) or len(files) != len(SOURCE_PATHS)
            or any(not isinstance(item, dict) for item in files)):
        raise ConfigError("Lumina-T2Music source manifest does not match the reviewed release")
    paths = [item.get("path") for item in files]
    if (set(paths) != SOURCE_PATHS or len(set(paths)) != len(SOURCE_PATHS)
            or len({path.casefold() for path in paths if isinstance(path, str)}) != len(SOURCE_PATHS)):
        raise ConfigError("Lumina-T2Music source manifest path inventory changed")
    pins: dict[str, tuple[int, str]] = {}
    for item in files:
        relative_text, size, digest = item.get("path"), item.get("bytes"), item.get("sha256")
        if (not isinstance(relative_text, str) or "\\" in relative_text
                or not isinstance(size, int) or isinstance(size, bool) or size < 0
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ConfigError("Lumina-T2Music source manifest contains an invalid record")
        posix = PurePosixPath(relative_text)
        if posix.is_absolute() or ".." in posix.parts or posix.as_posix() != relative_text:
            raise ConfigError("Lumina-T2Music source manifest contains an unsafe path")
        path = resolved.joinpath(*posix.parts)
        _assert_unlinked(path, resolved)
        try:
            stat_result = path.stat(follow_symlinks=False)
            payload = path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"Lumina-T2Music source is missing {relative_text}") from exc
        if (not os.path.isfile(path) or stat_result.st_size != size
                or hashlib.sha256(payload).hexdigest() != digest):
            raise ConfigError(f"Lumina-T2Music source identity mismatch: {relative_text}")
        pins[relative_text] = (size, digest)
    allowed = set(pins) | {"SOURCE_MANIFEST.json"}
    for path in resolved.rglob("*"):
        relative = path.relative_to(resolved).as_posix()
        if path.is_symlink():
            raise ConfigError(f"Lumina-T2Music source contains an unexpected link: {relative}")
        if not path.is_file():
            continue
        lowered = relative.lower()
        if lowered.endswith((".py", ".pyo", ".pyd", ".so", ".dll", ".dylib")) and relative not in allowed:
            raise ConfigError(f"Lumina-T2Music source contains unexpected executable code: {relative}")
        if lowered.endswith(".pyc"):
            rel = Path(relative)
            source_name = rel.name.split(".", 1)[0] + ".py"
            source_rel = (rel.parent.parent / source_name).as_posix()
            if rel.parent.name != "__pycache__" or source_rel not in pins:
                raise ConfigError(f"Lumina-T2Music source contains unexpected bytecode: {relative}")
    return resolved, pins


def _namespace(name: str, path: Path) -> types.ModuleType:
    package = types.ModuleType(name)
    package.__package__ = name
    package.__path__ = [str(path)]
    package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    package.__spec__.submodule_search_locations = package.__path__
    return package


def _install_namespaces(root: Path) -> None:
    packages = {name: _namespace(name, root / relative) for name, relative in _PACKAGE_PATHS.items()}
    for name, package in packages.items():
        parent_name, _, child_name = name.rpartition(".")
        if parent_name:
            setattr(packages[parent_name], child_name, package)
    sys.modules.update(packages)


def _verified_text(root: Path, pins: dict[str, tuple[int, str]], relative: str) -> str:
    path = root / relative
    _assert_unlinked(path, root)
    size, digest = pins[relative]
    payload = path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
        raise ConfigError(f"Lumina-T2Music source changed after verification: {relative}")
    return payload.decode("utf-8")


def _tensor_schema(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    import torch

    schema: dict[str, dict[str, Any]] = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ConfigError(f"Lumina VAE checkpoint is not tensor-only at {name!r}")
        schema[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    return schema


def _schema_sha256(schema: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def load_verified_lumina_vae(model: Any, checkpoint: Any, *, asset_sha256: str) -> None:
    """Validate the released checkpoint and strictly initialize its VAE component."""
    import torch

    if asset_sha256 != VAE_CHECKPOINT_SHA256:
        raise ConfigError("Lumina VAE asset identity changed")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ConfigError("Lumina VAE checkpoint has no state_dict mapping")
    released = checkpoint["state_dict"]
    released_schema = _tensor_schema(released)
    component = {
        name.removeprefix(VAE_COMPONENT_PREFIX): value
        for name, value in released.items()
        if name.startswith(VAE_COMPONENT_PREFIX)
    }
    remainder = {
        name: value for name, value in released.items()
        if not name.startswith(VAE_COMPONENT_PREFIX)
    }
    component_schema = _tensor_schema(component)
    remainder_schema = _tensor_schema(remainder)
    if (len(released) != VAE_RELEASED_TENSOR_COUNT
            or _schema_sha256(released_schema) != VAE_RELEASED_SCHEMA_SHA256
            or len(component) != VAE_COMPONENT_TENSOR_COUNT
            or _schema_sha256(component_schema) != VAE_COMPONENT_SCHEMA_SHA256
            or len(remainder) != VAE_NON_COMPONENT_TENSOR_COUNT
            or _schema_sha256(remainder_schema) != VAE_NON_COMPONENT_SCHEMA_SHA256):
        raise ConfigError("Lumina VAE checkpoint tensor schema changed")
    constructor_schema = _tensor_schema(dict(model.state_dict()))
    if constructor_schema != component_schema:
        raise ConfigError("Lumina VAE constructor does not match the released component")
    if any(not torch.isfinite(value).all().item() for value in component.values()):
        raise ConfigError("Lumina VAE component contains non-finite tensors")
    try:
        model.load_state_dict(component, strict=True)
    except RuntimeError as exc:
        raise ConfigError("Lumina VAE component could not be loaded strictly") from exc


@contextmanager
def lumina_source_context(root: Path) -> Iterator[Any]:
    """Yield exact runtime symbols under an isolated, serialized import context."""
    with _SOURCE_LOCK:
        verified_root, pins = verify_lumina_t2music_source(root)
        entry = str(verified_root)
        existing = {name: module for name, module in sys.modules.items()
                    if name.split(".", 1)[0] == "models"}
        source_dirs = sorted(
            {verified_root} | {(verified_root / relative).parent for relative in pins
                               if relative.endswith(".py")},
            key=lambda path: (len(path.parts), str(path)),
        )
        saved_importers = {str(path): sys.path_importer_cache.get(str(path)) for path in source_dirs}
        missing_importers = {str(path) for path in source_dirs
                             if str(path) not in sys.path_importer_cache}
        offline = {name: os.environ.get(name) for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}

        def loader(fullname: str, path: str):
            return _VerifiedSourceLoader(fullname, path, verified_root, pins)

        inserted = False
        try:
            for name in existing:
                sys.modules.pop(name, None)
            _install_namespaces(verified_root)
            for path in source_dirs:
                sys.path_importer_cache[str(path)] = importlib.machinery.FileFinder(
                    str(path), (loader, importlib.machinery.SOURCE_SUFFIXES),
                )
            sys.path.insert(0, entry)
            inserted = True
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from models.safe_load import load_legacy_checkpoint
            from models.util import instantiate_from_config
            from models.vocoder.bigvgan.models import VocoderBigVGAN

            yield types.SimpleNamespace(
                config_text=_verified_text(
                    verified_root, pins, "configs/lumina-text2music.yaml",
                ),
                instantiate_from_config=instantiate_from_config,
                load_legacy_checkpoint=load_legacy_checkpoint,
                VocoderBigVGAN=VocoderBigVGAN,
                root=verified_root,
            )
        finally:
            if inserted:
                sys.path.remove(entry)
            for name in tuple(sys.modules):
                if name.split(".", 1)[0] == "models":
                    sys.modules.pop(name, None)
            sys.modules.update(existing)
            for path in source_dirs:
                key = str(path)
                if key in missing_importers:
                    sys.path_importer_cache.pop(key, None)
                else:
                    sys.path_importer_cache[key] = saved_importers[key]
            for name, value in offline.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
