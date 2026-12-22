from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

import arrietty.checkpoints as checkpoints
from arrietty.config import ConfigError
from arrietty.training import songgeneration_source as source


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "SongGeneration"


def _copy_source(tmp_path: Path) -> Path:
    target = tmp_path / "SongGeneration"
    shutil.copytree(
        VENDOR, target,
        ignore=shutil.ignore_patterns("new_auto_prompt.pt"),
    )
    return target


def _runtime_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    checkpoints = tmp_path / "checkpoints"
    runtime = checkpoints / "songgeneration_runtime"
    for relative in source._ASSET_PATHS:
        target = runtime / relative
        target.mkdir(parents=True, exist_ok=True)
        (target / "fixture.data").write_bytes(b"model data fixture")
    table = b"small pinned auto-prompt fixture"
    table_path = runtime / source._AUTO_PROMPT_PATH
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_bytes(table)
    monkeypatch.setattr(source, "_AUTO_PROMPT_SIZE", len(table))
    monkeypatch.setattr(source, "_AUTO_PROMPT_SHA256", hashlib.sha256(table).hexdigest())
    return checkpoints


def test_manifest_externally_binds_exact_published_vendor_tree(tmp_path: Path) -> None:
    manifest_path = VENDOR / "SOURCE_MANIFEST.json"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == source.SOURCE_MANIFEST_SHA256
    published = _copy_source(tmp_path)
    root, pins = source.verify_songgeneration_source(published)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert root == published.resolve()
    assert manifest["revision"] == source.SOURCE_REVISION
    assert manifest["repository"] == source.SOURCE_REPOSITORY
    assert len(pins) == source.SOURCE_FILE_COUNT == 292
    assert "SOURCE_MANIFEST.json" not in pins
    assert "tools/new_auto_prompt.pt" not in pins
    unwanted = published / "tools/new_auto_prompt.pt"
    unwanted.parent.mkdir(parents=True, exist_ok=True)
    unwanted.write_bytes(b"unmanifested model data")
    with pytest.raises(ConfigError, match="unexpected (file|directory)"):
        source.verify_songgeneration_source(published)


@pytest.mark.parametrize("relative", ["codeclm/models/levo.py", "third_party/demucs/models/apply.py"])
def test_same_length_source_tamper_is_rejected(tmp_path: Path, relative: str) -> None:
    copied = _copy_source(tmp_path)
    target = copied / relative
    payload = bytearray(target.read_bytes())
    payload[len(payload) // 2] ^= 1
    target.write_bytes(payload)
    with pytest.raises(ConfigError, match="identity mismatch"):
        source.verify_songgeneration_source(copied)


def test_manifest_cannot_be_rewritten_to_self_sign_tampered_source(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    manifest_path = copied / "SOURCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ConfigError, match="manifest digest"):
        source.verify_songgeneration_source(copied)


@pytest.mark.parametrize("relative", ["ambient.py", "codeclm/extra.json", "empty/child.txt"])
def test_unmanifested_files_and_directories_are_rejected(tmp_path: Path, relative: str) -> None:
    copied = _copy_source(tmp_path)
    target = copied / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"unreviewed")
    with pytest.raises(ConfigError, match="unexpected (file|executable|directory)"):
        source.verify_songgeneration_source(copied)


def test_linked_source_entry_is_rejected(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    target = copied / "codeclm/models/levo.py"
    outside = tmp_path / "outside.py"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ConfigError, match="linked"):
        source.verify_songgeneration_source(copied)


def test_verified_loader_rehashes_every_source_read(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    root, pins = source.verify_songgeneration_source(copied)
    target = root / "codeclm/models/levo.py"
    loader = source._VerifiedSourceLoader("codeclm.models.levo", str(target), root, pins)
    assert loader.get_code("codeclm.models.levo") is not None
    payload = bytearray(target.read_bytes())
    payload[-1] ^= 1
    target.write_bytes(payload)
    with pytest.raises(ImportError, match="changed after verification"):
        loader.get_code("codeclm.models.levo")


def test_standard_derived_bytecode_is_accepted_but_never_copied_or_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied = _copy_source(tmp_path / "published")
    source_file = copied / "generate.py"
    cache = source_file.parent / "__pycache__" / f"generate.{sys.implementation.cache_tag}.pyc"
    cache.parent.mkdir()
    poison = b"poisoned bytecode must never enter the workspace"
    cache.write_bytes(poison)
    root, pins = source.verify_songgeneration_source(copied)
    loader = source._VerifiedSourceLoader("generate", str(source_file), root, pins)
    code = loader.get_code("generate")
    assert code.co_filename == str(source_file)
    assert poison.decode() not in repr(code.co_consts)

    checkpoints = _runtime_assets(tmp_path, monkeypatch)
    with source.songgeneration_source_workspace(copied, checkpoints) as workspace:
        assert not list(workspace.rglob("__pycache__"))
        assert not list(workspace.rglob("*.pyc"))


def test_numeric_optimized_derived_bytecode_is_accepted(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    cache = copied / "__pycache__" / f"generate.{sys.implementation.cache_tag}.opt-2.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"ignored optimized cache")
    source.verify_songgeneration_source(copied)


@pytest.mark.parametrize(
    "relative",
    [
        f"__pycache__/unexpected.{sys.implementation.cache_tag}.pyc",
        f"__pycache__/generate.{sys.implementation.cache_tag}.so",
        f"__pycache__/generate.{sys.implementation.cache_tag}.pyc.extra",
        "__pycache__/generate.foreign-tag.pyc",
        "__pycache__/nested/child.pyc",
    ],
)
def test_unattributed_or_non_bytecode_cache_entries_are_rejected(
    tmp_path: Path, relative: str,
) -> None:
    copied = _copy_source(tmp_path)
    target = copied / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"untrusted cache entry")
    with pytest.raises(ConfigError, match="unexpected (cache file|directory)"):
        source.verify_songgeneration_source(copied)


def test_linked_derived_bytecode_is_rejected(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    cache = copied / "__pycache__" / f"generate.{sys.implementation.cache_tag}.pyc"
    cache.parent.mkdir()
    outside = tmp_path / "foreign.pyc"
    outside.write_bytes(b"foreign bytecode")
    try:
        cache.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ConfigError, match="unexpected link"):
        source.verify_songgeneration_source(copied)


def test_hard_linked_derived_bytecode_is_rejected(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    cache = copied / "__pycache__" / f"generate.{sys.implementation.cache_tag}.pyc"
    cache.parent.mkdir()
    outside = tmp_path / "foreign-hardlink.pyc"
    outside.write_bytes(b"foreign bytecode")
    try:
        cache.hardlink_to(outside)
    except OSError:
        pytest.skip("hard links unavailable")
    with pytest.raises(ConfigError, match="unexpected cache file"):
        source.verify_songgeneration_source(copied)


def test_linked_cache_directory_is_rejected(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    outside = tmp_path / "foreign-cache"
    outside.mkdir()
    cache_dir = copied / "__pycache__"
    try:
        cache_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ConfigError, match="unexpected link"):
        source.verify_songgeneration_source(copied)


def test_workspace_is_owned_isolated_and_cleaned_without_mutating_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    package_digest_before = hashlib.sha256((VENDOR / "SOURCE_MANIFEST.json").read_bytes()).hexdigest()
    ambient_codeclm = types.ModuleType("codeclm")
    ambient_tools = types.ModuleType("tools")
    ambient_generate = types.ModuleType("generate")
    monkeypatch.setitem(sys.modules, "codeclm", ambient_codeclm)
    monkeypatch.setitem(sys.modules, "tools", ambient_tools)
    monkeypatch.setitem(sys.modules, "generate", ambient_generate)
    before_path = list(sys.path)
    before_meta_path = list(sys.meta_path)
    before_cache = dict(sys.path_importer_cache)

    with source.songgeneration_source_workspace(published, checkpoints) as workspace:
        workspace_parent = workspace.parent
        assert workspace != published.resolve()
        assert Path.cwd() == workspace
        assert sys.modules.get("codeclm") is not ambient_codeclm
        assert sys.modules.get("tools") is not ambient_tools
        assert sys.modules.get("generate") is not ambient_generate
        assert sys.path[:2] == [
            str(workspace / "codeclm/tokenizer/Flow1dVAE"), str(workspace),
        ]
        for relative in source._ASSET_PATHS:
            assert (workspace / relative).is_symlink()

    assert not workspace_parent.exists()
    assert sys.modules["codeclm"] is ambient_codeclm
    assert sys.modules["tools"] is ambient_tools
    assert sys.modules["generate"] is ambient_generate
    assert sys.path == before_path
    assert sys.meta_path == before_meta_path
    assert sys.path_importer_cache == before_cache
    assert hashlib.sha256((VENDOR / "SOURCE_MANIFEST.json").read_bytes()).hexdigest() == package_digest_before
    assert all(not (VENDOR / relative).exists() for relative in source._ASSET_PATHS)
    assert not (VENDOR / source._AUTO_PROMPT_PATH).exists()


def test_cwd_restore_failure_still_restores_all_import_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    owned_temp = tmp_path / "owned-temp"
    ambient_codeclm = types.ModuleType("codeclm")
    ambient_generate = types.ModuleType("generate")
    monkeypatch.setitem(sys.modules, "codeclm", ambient_codeclm)
    monkeypatch.setitem(sys.modules, "generate", ambient_generate)
    before_path = list(sys.path)
    before_meta_path = list(sys.meta_path)
    before_cache = dict(sys.path_importer_cache)
    original_cwd = Path.cwd()
    real_chdir = source.os.chdir

    class _TemporaryDirectory:
        def __init__(self, *, prefix: str):
            assert prefix == "arrietty-songgeneration-"
        def __enter__(self) -> str:
            owned_temp.mkdir()
            return str(owned_temp)
        def __exit__(self, *_args: object) -> None:
            pass

    monkeypatch.setattr(source.tempfile, "TemporaryDirectory", _TemporaryDirectory)
    try:
        with pytest.raises(OSError, match="forced cwd restore failure"):
            with source.songgeneration_source_workspace(published, checkpoints):
                def fail_original_cwd(_path: object) -> None:
                    raise OSError("forced cwd restore failure")
                monkeypatch.setattr(source.os, "chdir", fail_original_cwd)
    finally:
        monkeypatch.setattr(source.os, "chdir", real_chdir)
        real_chdir(original_cwd)
        shutil.rmtree(owned_temp, ignore_errors=True)

    assert sys.modules["codeclm"] is ambient_codeclm
    assert sys.modules["generate"] is ambient_generate
    assert sys.path == before_path
    assert sys.meta_path == before_meta_path
    assert sys.path_importer_cache == before_cache


def test_workspace_filefinder_imports_only_pinned_fixture_and_rejects_lazy_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    fixture = tmp_path / "fixture-source"
    flow = fixture / "codeclm/tokenizer/Flow1dVAE"
    package = flow / "fixture_package"
    package.mkdir(parents=True)
    files = {
        "generate.py": b"VALUE = 'trusted-root'\n",
        "codeclm/tokenizer/Flow1dVAE/fixture_bare.py": b"VALUE = 'trusted-bare'\n",
        "codeclm/tokenizer/Flow1dVAE/fixture_lazy.py": b"VALUE = 'trusted-lazy'\n",
        "codeclm/tokenizer/Flow1dVAE/fixture_package/__init__.py": b"VALUE = 'trusted-package'\n",
    }
    pins: dict[str, tuple[int, str]] = {}
    for relative, payload in files.items():
        path = fixture / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        pins[relative] = (len(payload), hashlib.sha256(payload).hexdigest())
    fixture_manifest = b"opaque controlled fixture manifest\n"
    (fixture / "SOURCE_MANIFEST.json").write_bytes(fixture_manifest)
    monkeypatch.setattr(source, "SOURCE_MANIFEST_SIZE", len(fixture_manifest))
    monkeypatch.setattr(source, "SOURCE_MANIFEST_SHA256", hashlib.sha256(fixture_manifest).hexdigest())

    def verified(root: Path) -> tuple[Path, dict[str, tuple[int, str]]]:
        return Path(root).resolve(strict=True), pins

    checkpoints = _runtime_assets(tmp_path, monkeypatch)
    ambient = {
        "generate": types.ModuleType("generate"),
        "fixture_bare": types.ModuleType("fixture_bare"),
        "fixture_package": types.ModuleType("fixture_package"),
    }
    ambient["generate"].VALUE = "ambient-root"
    ambient["fixture_bare"].VALUE = "ambient-bare"
    ambient["fixture_package"].VALUE = "ambient-package"
    for name, module in ambient.items():
        monkeypatch.setitem(sys.modules, name, module)
    before_path = list(sys.path)
    before_meta_path = list(sys.meta_path)
    before_cache = dict(sys.path_importer_cache)
    monkeypatch.setattr(source, "verify_songgeneration_source", verified)

    with source.songgeneration_source_workspace(fixture, checkpoints) as workspace:
        assert (workspace / "SOURCE_MANIFEST.json").read_bytes() == fixture_manifest
        root_module = importlib.import_module("generate")
        bare_module = importlib.import_module("fixture_bare")
        package_module = importlib.import_module("fixture_package")
        assert root_module.VALUE == "trusted-root"
        assert bare_module.VALUE == "trusted-bare"
        assert package_module.VALUE == "trusted-package"
        assert Path(root_module.__file__).resolve().is_relative_to(workspace)
        assert Path(bare_module.__file__).resolve().is_relative_to(workspace)
        assert Path(next(iter(package_module.__path__))).resolve().is_relative_to(workspace)
        assert isinstance(root_module.__loader__, source._VerifiedSourceLoader)
        assert isinstance(bare_module.__loader__, source._VerifiedSourceLoader)
        assert isinstance(package_module.__loader__, source._VerifiedSourceLoader)

        lazy_path = workspace / "codeclm/tokenizer/Flow1dVAE/fixture_lazy.py"
        changed = bytearray(lazy_path.read_bytes())
        changed[-2] ^= 1
        lazy_path.write_bytes(changed)
        with pytest.raises(ImportError, match="changed after verification"):
            importlib.import_module("fixture_lazy")

    for name, module in ambient.items():
        assert sys.modules[name] is module
    assert "fixture_lazy" not in sys.modules
    assert sys.path == before_path
    assert sys.meta_path == before_meta_path
    assert sys.path_importer_cache == before_cache


def test_owned_namespace_cannot_merge_with_ambient_namespace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    fixture = tmp_path / "fixture-source"
    trusted = fixture / "codeclm/trusted.py"
    trusted.parent.mkdir(parents=True)
    trusted.write_bytes(b"VALUE = 'trusted'\n")
    flow_marker = fixture / "codeclm/tokenizer/Flow1dVAE/fixture_bare.py"
    flow_marker.parent.mkdir(parents=True)
    flow_marker.write_bytes(b"VALUE = 'trusted-bare'\n")
    pins = {
        path.relative_to(fixture).as_posix(): (
            len(path.read_bytes()), hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in (trusted, flow_marker)
    }
    fixture_manifest = b"opaque namespace fixture manifest\n"
    (fixture / "SOURCE_MANIFEST.json").write_bytes(fixture_manifest)
    monkeypatch.setattr(source, "SOURCE_MANIFEST_SIZE", len(fixture_manifest))
    monkeypatch.setattr(source, "SOURCE_MANIFEST_SHA256", hashlib.sha256(fixture_manifest).hexdigest())
    ambient_root = tmp_path / "ambient"
    ambient_codeclm = ambient_root / "codeclm"
    ambient_codeclm.mkdir(parents=True)
    (ambient_codeclm / "foreign_only.py").write_bytes(b"VALUE = 'ambient'\n")
    ambient_holder = types.ModuleType("codeclm")
    ambient_foreign_holder = types.ModuleType("codeclm.foreign_only")
    monkeypatch.setitem(sys.modules, "codeclm", ambient_holder)
    monkeypatch.setitem(sys.modules, "codeclm.foreign_only", ambient_foreign_holder)
    monkeypatch.syspath_prepend(str(ambient_root))
    before_path = list(sys.path)
    before_meta_path = list(sys.meta_path)
    before_cache = dict(sys.path_importer_cache)
    checkpoints = _runtime_assets(tmp_path, monkeypatch)
    monkeypatch.setattr(
        source, "verify_songgeneration_source",
        lambda root: (Path(root).resolve(strict=True), pins),
    )

    with source.songgeneration_source_workspace(fixture, checkpoints) as workspace:
        assert (workspace / "SOURCE_MANIFEST.json").read_bytes() == fixture_manifest
        namespace = importlib.import_module("codeclm")
        trusted_module = importlib.import_module("codeclm.trusted")
        assert list(namespace.__path__) == [str(workspace / "codeclm")]
        assert trusted_module.VALUE == "trusted"
        assert isinstance(trusted_module.__loader__, source._VerifiedSourceLoader)
        with pytest.raises(ModuleNotFoundError, match="absent from verified source"):
            importlib.import_module("codeclm.foreign_only")

    assert sys.modules["codeclm"] is ambient_holder
    assert sys.modules["codeclm.foreign_only"] is ambient_foreign_holder
    assert "codeclm.trusted" not in sys.modules
    assert sys.path == before_path
    assert sys.meta_path == before_meta_path
    assert sys.path_importer_cache == before_cache


def test_external_exact_source_copy_is_accepted(tmp_path: Path) -> None:
    copied = _copy_source(tmp_path)
    root, pins = source.verify_songgeneration_source(copied)
    assert root == copied.resolve()
    assert len(pins) == source.SOURCE_FILE_COUNT


def test_checkpoint_download_delegates_to_immutable_asset_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, str]] = []
    expected = {"variant": "verified-variant", "runtime": "verified-runtime"}

    def publish(root: Path, variant: str) -> dict[str, str]:
        calls.append((root, variant))
        return expected

    monkeypatch.setattr(checkpoints, "publish_songgeneration_assets", publish)
    monkeypatch.setattr(
        checkpoints, "snapshot_download",
        lambda **_kwargs: pytest.fail("legacy snapshot downloader must not be called"),
    )
    assert checkpoints._download_songgeneration_checkpoints(
        tmp_path, "songgeneration_base",
    ) is expected
    assert calls == [(tmp_path, "songgeneration_base")]


def test_checkpoint_download_propagates_publisher_rejection_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject(_root: Path, _variant: str) -> dict[str, str]:
        raise RuntimeError("immutable inventory rejected")

    monkeypatch.setattr(checkpoints, "publish_songgeneration_assets", reject)
    monkeypatch.setattr(
        checkpoints, "snapshot_download",
        lambda **_kwargs: pytest.fail("legacy fallback must not be called"),
    )
    with pytest.raises(RuntimeError, match="immutable inventory rejected"):
        checkpoints._download_songgeneration_checkpoints(tmp_path, "songgeneration_base")


def test_workspace_wires_only_verified_runtime_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    with source.songgeneration_source_workspace(published, checkpoints_dir) as workspace:
        linked = {
            path.relative_to(workspace).as_posix()
            for path in workspace.rglob("*") if path.is_symlink()
        }
        assert linked == {relative.as_posix() for relative in source._ASSET_PATHS}
        table = workspace / source._AUTO_PROMPT_PATH
        assert table.read_bytes() == b"small pinned auto-prompt fixture"
        assert table.is_file() and not table.is_symlink()
        assert not (workspace / "third_party").is_symlink()
        assert not (workspace / "third_party/stable_audio_tools").is_symlink()


@pytest.mark.parametrize("missing", source._ASSET_PATHS)
def test_workspace_rejects_each_missing_runtime_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: Path,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    shutil.rmtree(checkpoints_dir / "songgeneration_runtime" / missing)
    with pytest.raises(ConfigError, match="runtime model data is missing or linked"):
        with source.songgeneration_source_workspace(published, checkpoints_dir):
            pytest.fail("workspace yielded with a missing runtime asset")


@pytest.mark.parametrize(
    "defect", ["missing", "wrong-size", "wrong-digest", "linked", "hard-linked", "linked-parent"],
)
def test_workspace_rejects_invalid_auto_prompt_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    table = checkpoints_dir / "songgeneration_runtime" / source._AUTO_PROMPT_PATH
    if defect == "missing":
        table.unlink()
    elif defect == "wrong-size":
        table.write_bytes(b"short")
    elif defect == "wrong-digest":
        payload = bytearray(table.read_bytes())
        payload[0] ^= 1
        table.write_bytes(payload)
    elif defect in {"linked", "hard-linked"}:
        outside = tmp_path / "outside-auto-prompt.pt"
        outside.write_bytes(table.read_bytes())
        table.unlink()
        try:
            if defect == "linked":
                table.symlink_to(outside)
            else:
                table.hardlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable")
    else:
        tools = table.parent
        outside = tmp_path / "outside-tools"
        tools.rename(outside)
        try:
            tools.symlink_to(outside, target_is_directory=True)
        except OSError:
            outside.rename(tools)
            pytest.skip("directory symlinks unavailable")

    with pytest.raises(ConfigError, match="auto-prompt table"):
        with source.songgeneration_source_workspace(published, checkpoints_dir):
            pytest.fail("workspace yielded with an invalid auto-prompt table")
    assert not (published / source._AUTO_PROMPT_PATH).exists()


def test_auto_prompt_read_cancellation_closes_resources_and_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    package_hash = hashlib.sha256((published / "SOURCE_MANIFEST.json").read_bytes()).hexdigest()
    temporary_root = tmp_path / "cancelled-read-workspace"
    real_fdopen = source.os.fdopen
    held = io.BytesIO()
    incoming: list[object] = []

    class TemporaryDirectory:
        def __init__(self, *, prefix: str):
            assert prefix == "arrietty-songgeneration-"
        def __enter__(self) -> str:
            temporary_root.mkdir()
            return str(temporary_root)
        def __exit__(self, *_args: object) -> None:
            shutil.rmtree(temporary_root, ignore_errors=True)

    class InterruptingIncoming:
        def __init__(self, descriptor: int, mode: str, **kwargs):
            self.stream = real_fdopen(descriptor, mode, **kwargs)
        @property
        def closed(self) -> bool:
            return self.stream.closed
        def fileno(self) -> int:
            return self.stream.fileno()
        def read(self, _size: int = -1) -> bytes:
            raise KeyboardInterrupt
        def __enter__(self):
            return self
        def __exit__(self, *_args: object) -> None:
            self.stream.close()

    def fdopen(descriptor: int, mode: str, **kwargs):
        stream = InterruptingIncoming(descriptor, mode, **kwargs)
        incoming.append(stream)
        return stream

    monkeypatch.setattr(source.tempfile, "TemporaryDirectory", TemporaryDirectory)
    monkeypatch.setattr(source.tempfile, "TemporaryFile", lambda *, mode, buffering: held)
    monkeypatch.setattr(source.os, "fdopen", fdopen)
    with pytest.raises(KeyboardInterrupt):
        with source.songgeneration_source_workspace(published, checkpoints_dir):
            pytest.fail("workspace yielded after read cancellation")

    assert incoming and incoming[0].closed
    assert held.closed
    assert not temporary_root.exists()
    assert hashlib.sha256((published / "SOURCE_MANIFEST.json").read_bytes()).hexdigest() == package_hash
    assert not (published / source._AUTO_PROMPT_PATH).exists()


def test_auto_prompt_output_cancellation_closes_resources_and_partial_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    package_hash = hashlib.sha256((published / "SOURCE_MANIFEST.json").read_bytes()).hexdigest()
    temporary_root = tmp_path / "cancelled-output-workspace"
    real_fdopen = source.os.fdopen
    real_copy = source._copy_pinned
    held = io.BytesIO()
    incoming: list[object] = []
    outputs: list[object] = []

    class TemporaryDirectory:
        def __init__(self, *, prefix: str):
            assert prefix == "arrietty-songgeneration-"
        def __enter__(self) -> str:
            temporary_root.mkdir()
            return str(temporary_root)
        def __exit__(self, *_args: object) -> None:
            shutil.rmtree(temporary_root, ignore_errors=True)

    class TrackingIncoming:
        def __init__(self, descriptor: int, mode: str, **kwargs):
            self.stream = real_fdopen(descriptor, mode, **kwargs)
        @property
        def closed(self) -> bool:
            return self.stream.closed
        def fileno(self) -> int:
            return self.stream.fileno()
        def read(self, size: int = -1) -> bytes:
            return self.stream.read(size)
        def __enter__(self):
            return self
        def __exit__(self, *_args: object) -> None:
            self.stream.close()

    def fdopen(descriptor: int, mode: str, **kwargs):
        stream = TrackingIncoming(descriptor, mode, **kwargs)
        incoming.append(stream)
        return stream

    def copy_pinned(reader, writer, *args, **kwargs):
        if reader is held:
            outputs.append(writer)
            writer.write(reader.read(1))
            raise KeyboardInterrupt
        return real_copy(reader, writer, *args, **kwargs)

    monkeypatch.setattr(source.tempfile, "TemporaryDirectory", TemporaryDirectory)
    monkeypatch.setattr(source.tempfile, "TemporaryFile", lambda *, mode, buffering: held)
    monkeypatch.setattr(source.os, "fdopen", fdopen)
    monkeypatch.setattr(source, "_copy_pinned", copy_pinned)
    with pytest.raises(KeyboardInterrupt):
        with source.songgeneration_source_workspace(published, checkpoints_dir):
            pytest.fail("workspace yielded after output cancellation")

    assert incoming and incoming[0].closed
    assert held.closed
    assert outputs and outputs[0].closed
    assert not temporary_root.exists()
    assert hashlib.sha256((published / "SOURCE_MANIFEST.json").read_bytes()).hexdigest() == package_hash
    assert not (published / source._AUTO_PROMPT_PATH).exists()


def test_failed_asset_link_cleans_workspace_and_preserves_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    published = _copy_source(tmp_path / "published")
    vendor_hash = hashlib.sha256((published / "third_party/demucs/models/apply.py").read_bytes()).hexdigest()
    temporary_root = tmp_path / "owned-temp"

    class _TemporaryDirectory:
        def __init__(self, *, prefix: str):
            assert prefix == "arrietty-songgeneration-"
        def __enter__(self) -> str:
            temporary_root.mkdir()
            return str(temporary_root)
        def __exit__(self, *_args: object) -> None:
            shutil.rmtree(temporary_root, ignore_errors=True)

    monkeypatch.setattr(source.tempfile, "TemporaryDirectory", _TemporaryDirectory)
    monkeypatch.setattr(
        Path if sys.platform == "win32" else source.os,
        "symlink_to" if sys.platform == "win32" else "symlink",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(ConfigError, match="Could not wire SongGeneration runtime model data"):
        with source.songgeneration_source_workspace(published, checkpoints_dir):
            pytest.fail("workspace yielded after link failure")
    assert not temporary_root.exists()
    assert hashlib.sha256((published / "third_party/demucs/models/apply.py").read_bytes()).hexdigest() == vendor_hash


@pytest.mark.parametrize(
    ("module_name", "entrypoint", "implementation"),
    [
        ("arrietty.training.songgeneration", "train_songgeneration_lora", "_train_songgeneration_lora_impl"),
        ("arrietty.training.songgeneration_generate", "generate_songgeneration", "_generate_songgeneration_impl"),
    ],
)
def test_entrypoint_passes_scoped_workspace_without_mutating_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    module_name: str, entrypoint: str, implementation: str,
) -> None:
    import contextlib
    import importlib

    module = importlib.import_module(module_name)
    original = tmp_path / "original-source"
    workspace = tmp_path / "workspace-copy"
    config = types.SimpleNamespace(
        trainer=types.SimpleNamespace(vendor_repo=original, checkpoints_dir=tmp_path / "checkpoints"),
    )
    observed: dict[str, object] = {}

    @contextlib.contextmanager
    def fake_context(source_root: Path, checkpoints_dir: Path):
        assert source_root == original
        assert checkpoints_dir == config.trainer.checkpoints_dir
        yield workspace

    def fake_impl(received_config: object, **kwargs: object) -> None:
        observed.update(config=received_config, **kwargs)

    monkeypatch.setattr(module, "songgeneration_source_workspace", fake_context, raising=False)
    if module_name.endswith("songgeneration_generate"):
        monkeypatch.setattr(source, "songgeneration_source_workspace", fake_context)
    monkeypatch.setattr(module, implementation, fake_impl)
    getattr(module, entrypoint)(
        config, run_dir=tmp_path / "run", log_event=lambda *_args: None,
        update_metrics=lambda *_args: None,
    )
    assert config.trainer.vendor_repo == original
    assert observed["config"] is config
    assert observed["vendor_repo"] == workspace


@pytest.mark.parametrize("relative", ["generate.py", "SOURCE_MANIFEST.json"])
def test_hard_linked_pinned_source_is_rejected(tmp_path: Path, relative: str) -> None:
    copied = _copy_source(tmp_path)
    target = copied / relative
    outside = tmp_path / "foreign-source"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.hardlink_to(outside)
    with pytest.raises(ConfigError, match="hard linked|identity mismatch|file is linked or changed"):
        source.verify_songgeneration_source(copied)


@pytest.mark.parametrize("linked", [False, True])
def test_source_copy_never_truncates_preexisting_or_linked_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool,
) -> None:
    incoming = tmp_path / "source"
    incoming.mkdir()
    (incoming / "generate.py").write_bytes(b"trusted source")
    workspace = tmp_path / "workspace"
    foreign = tmp_path / "foreign.py"
    foreign.write_bytes(b"foreign content must survive")
    real_open = Path.open

    def raced_open(path: Path, mode: str = "r", *args, **kwargs):
        if path == workspace / "generate.py" and mode == "xb":
            if linked:
                path.hardlink_to(foreign)
            else:
                path.write_bytes(b"preexisting output must survive")
        return real_open(path, mode, *args, **kwargs)

    if sys.platform == "win32":
        monkeypatch.setattr(Path, "open", raced_open)
    else:
        real_os_open = source.os.open

        def raced_os_open(path, flags, mode=0o777, *, dir_fd=None):
            if path == "generate.py" and flags & source.os.O_CREAT:
                if linked:
                    source.os.link(foreign, path, dst_dir_fd=dir_fd)
                else:
                    descriptor = real_os_open(path, flags, mode, dir_fd=dir_fd)
                    source.os.write(descriptor, b"preexisting output must survive")
                    source.os.close(descriptor)
            return real_os_open(path, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(source.os, "open", raced_os_open)
    expected = (FileExistsError, PermissionError) if linked and sys.platform == "win32" else FileExistsError
    with pytest.raises(expected):
        source._copy_verified_source(incoming, workspace, {"generate.py": (14, "unused")})
    assert foreign.read_bytes() == b"foreign content must survive"
    if (workspace / "generate.py").exists():
        assert (workspace / "generate.py").read_bytes() == (
            b"foreign content must survive" if linked else b"preexisting output must survive"
        )
    else:
        # Windows may reject the attack's hardlink creation while its parent is locked.
        assert linked and sys.platform == "win32"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows reparse-point and sharing semantics")
@pytest.mark.parametrize("location", ["published-source", "auto-prompt-parent"])
def test_windows_junction_is_rejected_without_reading_foreign_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str,
) -> None:
    import _winapi

    if location == "published-source":
        original = _copy_source(tmp_path / "original")
        junction = tmp_path / "linked-source"
        _winapi.CreateJunction(str(original), str(junction))
        with pytest.raises(ConfigError, match="linked"):
            source.verify_songgeneration_source(junction)
    else:
        checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
        tools = checkpoints_dir / "songgeneration_runtime/tools"
        foreign = tmp_path / "foreign-tools"
        tools.rename(foreign)
        _winapi.CreateJunction(str(foreign), str(tools))
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        with pytest.raises(ConfigError, match="auto-prompt table"):
            source._wire_assets(workspace, checkpoints_dir)
        assert not (workspace / source._AUTO_PROMPT_PATH).exists()
        assert (foreign / source._AUTO_PROMPT_PATH.name).read_bytes() == b"small pinned auto-prompt fixture"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows directory handles deny replacement")
def test_windows_auto_prompt_parent_cannot_be_swapped_during_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    parent = checkpoints_dir / "songgeneration_runtime/tools"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    real_fdopen = source.os.fdopen
    attempted = []

    class RacingReader:
        def __init__(self, descriptor: int, mode: str, **kwargs):
            self.stream = real_fdopen(descriptor, mode, **kwargs)
        def fileno(self):
            return self.stream.fileno()
        def read(self, size=-1):
            if not attempted:
                with pytest.raises(PermissionError):
                    parent.rename(tmp_path / "moved-tools")
                with pytest.raises(PermissionError):
                    (parent / source._AUTO_PROMPT_PATH.name).write_bytes(b"replacement")
                attempted.append(True)
            return self.stream.read(size)
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            self.stream.close()

    monkeypatch.setattr(source.os, "fdopen", RacingReader)
    source._wire_assets(workspace, checkpoints_dir)
    assert attempted
    assert (workspace / source._AUTO_PROMPT_PATH).read_bytes() == b"small pinned auto-prompt fixture"
    parent.rename(tmp_path / "released-tools")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows output parent handles deny replacement")
def test_windows_output_parent_cannot_redirect_exclusive_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    (workspace / "tools").mkdir(parents=True)
    real_open = Path.open
    attempted = []

    def raced_open(path: Path, mode: str = "r", *args, **kwargs):
        if path == workspace / source._AUTO_PROMPT_PATH and mode == "xb":
            with pytest.raises(PermissionError):
                path.parent.rename(tmp_path / "moved-output")
            attempted.append(True)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", raced_open)
    source._wire_assets(workspace, checkpoints_dir)
    assert attempted
    assert (workspace / source._AUTO_PROMPT_PATH).read_bytes() == b"small pinned auto-prompt fixture"
    (workspace / "tools").rename(tmp_path / "released-output")


def test_auto_prompt_raced_hardlink_output_preserves_foreign_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    foreign = tmp_path / "foreign-output.pt"
    foreign.write_bytes(b"foreign output must survive")
    real_open = Path.open

    def raced_open(path: Path, mode: str = "r", *args, **kwargs):
        if path == workspace / source._AUTO_PROMPT_PATH and mode == "xb":
            path.hardlink_to(foreign)
        return real_open(path, mode, *args, **kwargs)

    if sys.platform == "win32":
        monkeypatch.setattr(Path, "open", raced_open)
    else:
        real_os_open = source.os.open

        def raced_os_open(path, flags, mode=0o777, *, dir_fd=None):
            if path == source._AUTO_PROMPT_PATH.name and flags & source.os.O_CREAT:
                source.os.link(foreign, path, dst_dir_fd=dir_fd)
            return real_os_open(path, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(source.os, "open", raced_os_open)
    with pytest.raises(ConfigError, match="auto-prompt table"):
        source._wire_assets(workspace, checkpoints_dir)
    assert foreign.read_bytes() == b"foreign output must survive"


def test_auto_prompt_fdopen_failure_releases_file_and_parent_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    table = checkpoints_dir / "songgeneration_runtime" / source._AUTO_PROMPT_PATH

    def fail_fdopen(*_args, **_kwargs):
        raise OSError("controlled fdopen failure")

    monkeypatch.setattr(source.os, "fdopen", fail_fdopen)
    with pytest.raises(ConfigError, match="controlled fdopen failure"):
        source._wire_assets(workspace, checkpoints_dir)
    table.rename(table.with_suffix(".released"))
    table.parent.rename(tmp_path / "released-source-parent")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction traversal during mkdir")
def test_windows_source_copy_never_creates_foreign_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import _winapi

    incoming = tmp_path / "incoming"
    (incoming / "pkg/nested").mkdir(parents=True)
    (incoming / "pkg/nested/file.py").write_bytes(b"trusted")
    workspace = tmp_path / "workspace"
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    real_locks = source._windows_directory_locks
    attempted = []

    def raced_locks(path: Path, *, create: bool = False):
        if path == workspace / "pkg/nested":
            _winapi.CreateJunction(str(foreign), str(workspace / "pkg"))
            attempted.append(True)
        return real_locks(path, create=create)

    monkeypatch.setattr(source, "_windows_directory_locks", raced_locks)
    with pytest.raises(OSError, match="linked"):
        source._copy_verified_source(incoming, workspace, {"pkg/nested/file.py": (7, "unused")})
    assert attempted
    assert list(foreign.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction traversal during mkdir")
@pytest.mark.parametrize("operation", ["model-directory", "auto-prompt"])
def test_windows_asset_wiring_never_creates_foreign_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    import _winapi

    if operation == "model-directory":
        monkeypatch.setattr(source, "_ASSET_PATHS", (Path("pkg/nested/models"),))
    else:
        monkeypatch.setattr(source, "_AUTO_PROMPT_PATH", Path("pkg/nested/prompt.pt"))
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    _winapi.CreateJunction(str(foreign), str(workspace / "pkg"))
    with pytest.raises(ConfigError, match="Could not wire SongGeneration"):
        source._wire_assets(workspace, checkpoints_dir)
    assert list(foreign.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Native POSIX dir_fd operations")
@pytest.mark.parametrize("operation", ["model-directory", "auto-prompt"])
def test_posix_asset_parent_link_creates_no_foreign_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    if operation == "model-directory":
        monkeypatch.setattr(source, "_ASSET_PATHS", (Path("pkg/nested/models"),))
    else:
        monkeypatch.setattr(source, "_AUTO_PROMPT_PATH", Path("pkg/nested/prompt.pt"))
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (workspace / "pkg").symlink_to(foreign, target_is_directory=True)
    with pytest.raises(ConfigError):
        source._wire_assets(workspace, checkpoints_dir)
    assert list(foreign.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Native POSIX dir_fd operations")
@pytest.mark.parametrize("operation", ["source-file", "auto-prompt", "asset-link"])
def test_posix_parent_replacement_cannot_redirect_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    checkpoints_dir = _runtime_assets(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    moved = tmp_path / "moved-owned-parent"
    real_open, real_symlink = source.os.open, source.os.symlink
    attacked = []

    def replace_parent(parent):
        parent.rename(moved)
        real_symlink(str(foreign), str(parent), target_is_directory=True)
        attacked.append(True)

    if operation == "source-file":
        incoming = tmp_path / "incoming"
        (incoming / "pkg").mkdir(parents=True)
        (incoming / "pkg/file.py").write_bytes(b"trusted")
        (incoming / "SOURCE_MANIFEST.json").write_bytes(b"fixture")
        target_name, parent = "file.py", workspace / "pkg"
    elif operation == "auto-prompt":
        workspace.mkdir()
        target_name, parent = source._AUTO_PROMPT_PATH.name, workspace / source._AUTO_PROMPT_PATH.parent
    else:
        workspace.mkdir()
        parent = workspace / "third_party"

    def raced_open(path, flags, mode=0o777, *, dir_fd=None):
        if operation != "asset-link" and path == target_name and flags & source.os.O_CREAT:
            assert dir_fd is not None
            replace_parent(parent)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def raced_symlink(src, dst, target_is_directory=False, *, dir_fd=None):
        if operation == "asset-link" and dst == "Qwen2-7B":
            assert dir_fd is not None
            replace_parent(parent)
        return real_symlink(src, dst, target_is_directory=target_is_directory, dir_fd=dir_fd)

    monkeypatch.setattr(source.os, "open", raced_open)
    monkeypatch.setattr(source.os, "symlink", raced_symlink)
    with pytest.raises(ConfigError, match="changed|auto-prompt"):
        if operation == "source-file":
            source._copy_verified_source(incoming, workspace, {
                "pkg/file.py": (7, hashlib.sha256(b"trusted").hexdigest()),
            })
        else:
            source._wire_assets(workspace, checkpoints_dir)
    assert attacked
    assert list(foreign.iterdir()) == []
    if operation == "asset-link":
        assert (moved / "Qwen2-7B").is_symlink()
    else:
        assert (moved / target_name).is_file()


@pytest.mark.parametrize("change", ["append", "continuous-append", "truncate", "late-append"])
def test_pinned_copy_rejects_growth_and_truncation_with_bounded_io(tmp_path: Path, change: str) -> None:
    path = tmp_path / "pinned.bin"
    payload = b"ten-bytes!"
    path.write_bytes(payload)
    observed = []
    with path.open("rb", buffering=0) as original, io.BytesIO() as output:
        class RacingReader:
            def read(self, size):
                assert 0 < size <= len(payload)
                if change == "continuous-append" or (not observed and change == "append"):
                    with path.open("ab") as writer:
                        writer.write(b"x" * 4096)
                elif not observed and change == "truncate":
                    with path.open("r+b") as writer:
                        writer.truncate(3)
                block = original.read(size)
                if change == "late-append" and size == 1 and not block:
                    with path.open("ab") as writer:
                        writer.write(b"x" * 4096)
                observed.append((size, len(block)))
                return block
        with pytest.raises(ConfigError, match="identity mismatch"):
            source._copy_pinned(RacingReader(), output, len(payload), hashlib.sha256(payload).hexdigest(),
                                "fixture", descriptor=original.fileno())
        assert sum(count for _, count in observed) <= len(payload) + 1
        assert len(output.getvalue()) <= len(payload)
        assert len(observed) <= 3


def test_manifest_pin_binds_exact_size() -> None:
    assert (VENDOR / "SOURCE_MANIFEST.json").stat().st_size == source.SOURCE_MANIFEST_SIZE


@pytest.mark.parametrize("size", [-1, True])
def test_pinned_copy_rejects_invalid_size_before_read(size) -> None:
    class NoRead:
        def read(self, _size):
            pytest.fail("invalid pin must not read input")
    with pytest.raises(ConfigError, match="invalid size pin"):
        source._copy_pinned(NoRead(), io.BytesIO(), size, "0" * 64, "fixture")
