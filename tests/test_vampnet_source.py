from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import types

import pytest

from arrietty.config import ConfigError
from arrietty.training.vampnet_loader import (
    LAC_SOURCE_REVISION,
    SOURCE_MANIFEST_SHA256,
    _VerifiedSourceLoader,
    verify_vampnet_source,
    upstream_context,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor" / "VampNet"


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "VampNet"
    shutil.copytree(SOURCE, target)
    return target


def test_manifest_is_externally_bound_and_exact() -> None:
    manifest = SOURCE / "SOURCE_MANIFEST.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == SOURCE_MANIFEST_SHA256
    root, pins = verify_vampnet_source(SOURCE)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["lac"] == {
        "license": "MIT",
        "repository": "https://github.com/hugofloresgarcia/lac",
        "revision": LAC_SOURCE_REVISION,
    }
    assert root == SOURCE.resolve()
    assert len(pins) == 23
    assert sum(name.endswith(".py") for name in pins) == 19
    assert not list(SOURCE.rglob("*.pyc"))
    modified = {row["path"]: row for row in payload["files"] if "upstream_sha256" in row}
    assert set(modified) == {"lac/nn/layers.py", "vampnet/control.py", "vampnet/modules/layers.py"}
    assert modified["lac/nn/layers.py"]["upstream_sha256"] == (
        "b9347610a6833dacc16dccac3c752b815eda3f2ed526fa5bf3afe9c166d5d0f8"
    )
    assert modified["vampnet/control.py"]["upstream_sha256"] == (
        "3601a962f7ddeab14783ba033c6f4249080505d3f73911fb1862586d042c480e"
    )
    assert modified["vampnet/modules/layers.py"]["upstream_sha256"] == (
        "eef5863ae24dd281201060ac32dbd26c60685c9bd91334adb8736e812d5d4097"
    )
    assert all(row["upstream_sha256"] != row["sha256"] for row in modified.values())


@pytest.mark.parametrize("relative", ["vampnet/mask.py", "lac/model/lac.py"])
def test_same_length_source_tamper_is_rejected(tmp_path: Path, relative: str) -> None:
    source = _copy(tmp_path)
    target = source / relative
    payload = bytearray(target.read_bytes()); payload[0] ^= 1; target.write_bytes(payload)
    with pytest.raises(ConfigError, match="identity mismatch"):
        verify_vampnet_source(source)


@pytest.mark.parametrize("relative", [
    "vampnet/extra.py", "vampnet/__pycache__/unknown.cpython-311.pyc",
    "vampnet/native.so", "vampnet/native.pyd", "vampnet/legacy.pyo",
    "lac/extra.py", "lac/native.SO",
])
def test_unknown_executable_or_cache_is_rejected(tmp_path: Path, relative: str) -> None:
    source = _copy(tmp_path)
    path = source / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"unknown")
    with pytest.raises(ConfigError, match="unexpected (executable|bytecode)"):
        verify_vampnet_source(source)


def test_canonical_compiled_cache_is_ignored_as_authority(tmp_path: Path) -> None:
    source = _copy(tmp_path)
    cache = source / "vampnet" / "__pycache__" / "mask.cpython-311.pyc"
    cache.parent.mkdir(exist_ok=True); cache.write_bytes(b"not trusted or executed")
    root, pins = verify_vampnet_source(source)
    assert root == source.resolve() and "vampnet/mask.py" in pins


def test_manifest_rewrite_cannot_self_sign_source(tmp_path: Path) -> None:
    source = _copy(tmp_path)
    manifest = json.loads((source / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = "0" * 64
    (source / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ConfigError, match="manifest digest"):
        verify_vampnet_source(source)


def test_source_only_loader_rehashes_bytes_at_read(tmp_path: Path) -> None:
    source = _copy(tmp_path)
    root, pins = verify_vampnet_source(source)
    loader = _VerifiedSourceLoader(
        "vampnet.mask", str(root / "vampnet" / "mask.py"), root, pins,
    )
    assert loader.get_code("vampnet.mask") is not None
    target = root / "vampnet" / "mask.py"
    payload = bytearray(target.read_bytes()); payload[-1] ^= 1; target.write_bytes(payload)
    with pytest.raises(ImportError, match="changed after verification"):
        loader.get_code("vampnet.mask")


def test_linked_source_entry_is_rejected(tmp_path: Path) -> None:
    source = _copy(tmp_path)
    target = source / "vampnet" / "mask.py"
    foreign = tmp_path / "foreign.py"; foreign.write_bytes(target.read_bytes()); target.unlink()
    try:
        target.symlink_to(foreign)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ConfigError, match="identity mismatch"):
        verify_vampnet_source(source)


def test_loader_rechecks_links_after_initial_verification(tmp_path: Path) -> None:
    source = _copy(tmp_path)
    root, pins = verify_vampnet_source(source)
    target = root / "vampnet" / "mask.py"
    foreign = tmp_path / "foreign.py"; foreign.write_bytes(target.read_bytes()); target.unlink()
    try:
        target.symlink_to(foreign)
    except OSError:
        pytest.skip("symlinks unavailable")
    loader = _VerifiedSourceLoader("vampnet.mask", str(target), root, pins)
    with pytest.raises(ConfigError, match="linked"):
        loader.get_code("vampnet.mask")


def test_loader_pins_are_instance_bound(tmp_path: Path) -> None:
    first = _copy(tmp_path / "first")
    second = _copy(tmp_path / "second")
    first_root, first_pins = verify_vampnet_source(first)
    second_root, second_pins = verify_vampnet_source(second)
    first_loader = _VerifiedSourceLoader(
        "vampnet.mask", str(first_root / "vampnet" / "mask.py"), first_root, first_pins,
    )
    second_loader = _VerifiedSourceLoader(
        "vampnet.mask", str(second_root / "vampnet" / "mask.py"), second_root, second_pins,
    )
    assert first_loader.root == first_root and second_loader.root == second_root
    assert first_loader.get_code("vampnet.mask") is not None
    assert second_loader.get_code("vampnet.mask") is not None


def test_namespace_setup_failure_restores_ambient_modules_and_import_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arrietty.training.vampnet_loader as module

    source = tmp_path / "VampNet"; (source / "vampnet/modules").mkdir(parents=True)
    (source / "vampnet/modules/transformer.py").write_text("", encoding="utf-8")
    ambient_vampnet, ambient_lac = types.ModuleType("vampnet"), types.ModuleType("lac")
    monkeypatch.setitem(sys.modules, "vampnet", ambient_vampnet)
    monkeypatch.setitem(sys.modules, "lac", ambient_lac)
    monkeypatch.setattr(module, "verify_vampnet_source", lambda _root: (source, {}))
    monkeypatch.setattr(
        module, "_install_source_namespaces",
        lambda _vendor: (_ for _ in ()).throw(RuntimeError("namespace failed")),
    )
    sys.path.append(str(source))
    before_path = list(sys.path); before_cache = dict(sys.path_importer_cache)

    config = types.SimpleNamespace(trainer=types.SimpleNamespace(vendor_repo=source))
    try:
        with pytest.raises(RuntimeError, match="namespace failed"):
            with upstream_context(config):
                pytest.fail("context yielded after namespace failure")
        assert sys.modules["vampnet"] is ambient_vampnet
        assert sys.modules["lac"] is ambient_lac
        assert sys.path == before_path
        assert sys.path_importer_cache == before_cache
    finally:
        sys.path.remove(str(source))


def test_source_namespaces_do_not_execute_optional_initializers() -> None:
    import arrietty.training.vampnet_loader as module

    names = (
        "vampnet", "vampnet.modules", "vampnet.mask",
        "lac", "lac.model", "lac.nn", "lac.model.lac",
    )
    ambient = {name: sys.modules[name] for name in names if name in sys.modules}
    for name in names:
        sys.modules.pop(name, None)
    try:
        module._install_source_namespaces(SOURCE)
        assert list(sys.modules["vampnet"].__path__) == [str(SOURCE / "vampnet")]
        assert list(sys.modules["vampnet.modules"].__path__) == [str(SOURCE / "vampnet/modules")]
        assert list(sys.modules["lac"].__path__) == [str(SOURCE / "lac")]
        assert list(sys.modules["lac.model"].__path__) == [str(SOURCE / "lac/model")]
        assert list(sys.modules["lac.nn"].__path__) == [str(SOURCE / "lac/nn")]
        assert "vampnet.mask" not in sys.modules and "lac.model.lac" not in sys.modules
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(ambient)
