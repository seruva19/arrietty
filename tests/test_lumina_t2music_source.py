from __future__ import annotations

import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.training import lumina_t2music as runtime
from arrietty.training import lumina_t2music_loader as loader


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor" / "LuminaT2X"


def _copy_source(tmp_path: Path) -> Path:
    target = tmp_path / "LuminaT2X"
    shutil.copytree(SOURCE, target)
    return target


def test_manifest_binds_the_complete_retained_source() -> None:
    root, pins = loader.verify_lumina_t2music_source(SOURCE)
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((root / "SOURCE_MANIFEST.json").read_bytes()).hexdigest() == loader.SOURCE_MANIFEST_SHA256
    assert manifest["revision"] == loader.SOURCE_REVISION
    assert manifest["repository"] == loader.SOURCE_REPOSITORY
    assert manifest["license"] == "MIT"
    assert set(pins) == loader.SOURCE_PATHS
    assert len(pins) == 36
    assert sum(name.endswith(".py") for name in pins) == 30


@pytest.mark.parametrize("relative", ["models/util.py", "configs/lumina-text2music.yaml"])
def test_manifest_rejects_same_length_tampering(tmp_path: Path, relative: str) -> None:
    source = _copy_source(tmp_path)
    path = source / relative
    payload = bytearray(path.read_bytes())
    payload[0] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ConfigError, match="identity mismatch"):
        loader.verify_lumina_t2music_source(source)


@pytest.mark.parametrize("relative", ["models/injected.py", "models/native.so", "models/cache.pyo"])
def test_source_rejects_unreviewed_executable_files(tmp_path: Path, relative: str) -> None:
    source = _copy_source(tmp_path)
    path = source / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"unreviewed")
    with pytest.raises(ConfigError, match="unexpected executable"):
        loader.verify_lumina_t2music_source(source)


def test_source_rejects_linked_files_and_ancestors(tmp_path: Path) -> None:
    source = _copy_source(tmp_path)
    original = source / "models" / "util.py"
    replacement = tmp_path / "outside.py"
    replacement.write_bytes(original.read_bytes())
    original.unlink()
    try:
        original.symlink_to(replacement)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ConfigError, match="linked"):
        loader.verify_lumina_t2music_source(source)


def test_only_canonical_bytecode_cache_is_tolerated(tmp_path: Path) -> None:
    source = _copy_source(tmp_path)
    cache = source / "models" / "__pycache__"
    cache.mkdir()
    (cache / "util.cpython-311.pyc").write_bytes(b"ignored by source-only loader")
    loader.verify_lumina_t2music_source(source)
    (cache / "unknown.cpython-311.pyc").write_bytes(b"unknown")
    with pytest.raises(ConfigError, match="unexpected bytecode"):
        loader.verify_lumina_t2music_source(source)


def test_verified_loader_rechecks_source_bytes_on_every_read(tmp_path: Path) -> None:
    source = _copy_source(tmp_path)
    root, pins = loader.verify_lumina_t2music_source(source)
    path = root / "models" / "util.py"
    source_loader = loader._VerifiedSourceLoader("models.util", str(path), root, pins)
    assert source_loader.get_code("models.util") is not None
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ImportError, match="changed after verification"):
        source_loader.get_code("models.util")


def test_context_uses_verified_source_and_restores_ambient_state(tmp_path: Path, monkeypatch) -> None:
    source = _copy_source(tmp_path)
    _root, pins = loader.verify_lumina_t2music_source(source)
    source_dirs = {str(source.resolve())} | {
        str((source / relative).parent.resolve()) for relative in pins if relative.endswith(".py")
    }
    missing_cache = {key for key in source_dirs if key not in sys.path_importer_cache}
    saved_cache = {key: sys.path_importer_cache.get(key) for key in source_dirs}
    ambient_models = types.ModuleType("models")
    ambient_child = types.ModuleType("models.safe_load")
    monkeypatch.setitem(sys.modules, "models", ambient_models)
    monkeypatch.setitem(sys.modules, "models.safe_load", ambient_child)
    original_path = list(sys.path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "ambient-hf")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    with loader.lumina_source_context(source) as upstream:
        assert upstream.root == source.resolve()
        assert upstream.instantiate_from_config.__module__ == "models.util"
        assert type(sys.modules["models.util"].__loader__) is loader._VerifiedSourceLoader
        assert type(sys.modules["models.vocoder.bigvgan.alias_free_torch"].__loader__) is loader._VerifiedSourceLoader
        assert "target: models.diffusion.ddpm_audio.CFM" in upstream.config_text
        assert sys.modules["models"] is not ambient_models
        assert sys.modules["models.safe_load"] is not ambient_child
        assert sys.path[0] == str(source.resolve())

    assert sys.modules["models"] is ambient_models
    assert sys.modules["models.safe_load"] is ambient_child
    assert sys.path == original_path
    assert all(key not in sys.path_importer_cache for key in missing_cache)
    assert all(sys.path_importer_cache.get(key) is value for key, value in saved_cache.items()
               if key not in missing_cache)
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "ambient-hf"
    assert "TRANSFORMERS_OFFLINE" not in __import__("os").environ


def test_context_restores_state_when_namespace_setup_fails(tmp_path: Path, monkeypatch) -> None:
    source = _copy_source(tmp_path)
    _root, pins = loader.verify_lumina_t2music_source(source)
    source_dirs = {str(source.resolve())} | {
        str((source / relative).parent.resolve()) for relative in pins if relative.endswith(".py")
    }
    missing_cache = {key for key in source_dirs if key not in sys.path_importer_cache}
    saved_cache = {key: sys.path_importer_cache.get(key) for key in source_dirs}
    ambient = types.ModuleType("models")
    monkeypatch.setitem(sys.modules, "models", ambient)
    existing_entry = str(source.resolve())
    monkeypatch.setattr(sys, "path", [existing_entry, *sys.path])
    original_path = list(sys.path)

    def fail(_root: Path) -> None:
        raise RuntimeError("namespace failure")

    monkeypatch.setattr(loader, "_install_namespaces", fail)
    with pytest.raises(RuntimeError, match="namespace failure"):
        with loader.lumina_source_context(source):
            pass
    assert sys.modules["models"] is ambient
    assert sys.path == original_path
    assert all(key not in sys.path_importer_cache for key in missing_cache)
    assert all(sys.path_importer_cache.get(key) is value for key, value in saved_cache.items()
               if key not in missing_cache)


def test_runtime_vendor_root_requires_the_exact_source(tmp_path: Path) -> None:
    source = _copy_source(tmp_path)
    config = types.SimpleNamespace(trainer=types.SimpleNamespace(vendor_repo=source))
    assert runtime._vendor_root(config) == source.resolve()
    path = source / "models" / "diffusion" / "flag_large_dit.py"
    payload = bytearray(path.read_bytes())
    payload[0] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ConfigError, match="identity mismatch"):
        runtime._vendor_root(config)
