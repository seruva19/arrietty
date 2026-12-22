import hashlib
import json
import base64
import importlib.machinery
import os
import stat
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from arrietty import midigpt_assets as assets
from arrietty.config_base import ConfigError
from arrietty.training import midigpt as training
from scripts import provision_midigpt as provisioner


def _paths(root: Path, variant: str = "midigpt-yellow-small"):
    source, checkpoint, _ = assets.canonical_paths(root, variant)
    return {"variant": variant, "source_dir": source, "checkpoint_path": checkpoint}


def _fake_release(monkeypatch, checkpoint: bytes = b"checkpoint"):
    license_bytes, card = b"MIT license\n", b"---\nlicense: cc-by-nc-4.0\n---\n"
    variant = "midigpt-yellow-small"
    name = assets.CHECKPOINTS[variant][0]
    monkeypatch.setitem(assets.CHECKPOINTS, variant,
                        (name, len(checkpoint), hashlib.sha256(checkpoint).hexdigest()))
    monkeypatch.setattr(assets, "SOURCE_LICENSE_BYTES", len(license_bytes))
    monkeypatch.setattr(assets, "SOURCE_LICENSE_SHA256", hashlib.sha256(license_bytes).hexdigest())
    monkeypatch.setattr(assets, "MODEL_CARD_BYTES", len(card))
    monkeypatch.setattr(assets, "MODEL_CARD_SHA256", hashlib.sha256(card).hexdigest())

    def run(argv, *, check, timeout):
        if argv[1] == "clone":
            source = Path(argv[-1]); (source / ".git").mkdir(parents=True)
            (source / "LICENSE").write_bytes(license_bytes)
            package = source / "src/python/midigpt"; package.mkdir(parents=True)
            (package / "__init__.py").write_text("__version__ = '0.3.4'\n", encoding="utf-8")
    monkeypatch.setattr(assets.subprocess, "run", run)
    monkeypatch.setattr(assets.subprocess, "check_output", lambda argv, **kwargs:
                        assets.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")

    def download(url, destination, size, digest, label):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(card if label == "model card" else checkpoint)
    monkeypatch.setattr(assets, "_download", download)
    return variant


def test_automatic_provision_publishes_exact_manifest(tmp_path, monkeypatch):
    variant = _fake_release(monkeypatch)
    root = tmp_path / variant
    result = assets.provision_midigpt_assets(root, **_paths(root, variant))
    assert result["root"] == str(root.resolve())
    assets.verify_midigpt_assets(root, **_paths(root, variant))
    assert json.loads((root / assets.MANIFEST_NAME).read_text()) == assets._manifest(root, variant)
    assert not list(tmp_path.glob(f".{variant}.midigpt-*.tmp"))


def test_invalid_existing_root_is_preserved_without_network(tmp_path, monkeypatch):
    root = tmp_path / "midigpt-yellow-small"; root.mkdir()
    marker = root / "caller"; marker.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(assets, "_download", lambda *_a, **_k: pytest.fail("network opened"))
    with pytest.raises(ConfigError, match="Refusing to replace"):
        assets.provision_midigpt_assets(root, **_paths(root))
    assert marker.read_text(encoding="utf-8") == "keep"


def test_noncanonical_paths_fail_before_clone(tmp_path, monkeypatch):
    root = tmp_path / "midigpt-yellow-small"
    monkeypatch.setattr(assets.subprocess, "run", lambda *_a, **_k: pytest.fail("clone started"))
    with pytest.raises(ConfigError, match="canonical"):
        assets.provision_midigpt_assets(
            root, variant="midigpt-yellow-small", source_dir=tmp_path / "other",
            checkpoint_path=root / "assets/yellow_small-final.safetensors",
        )


def test_corrupt_staged_checkpoint_removes_only_owned_stage(tmp_path, monkeypatch):
    variant = _fake_release(monkeypatch)
    root = tmp_path / variant; keep = tmp_path / "keep"; keep.write_text("caller")
    def corrupt(url, destination, size, digest, label):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"wrong")
        if label == "checkpoint":
            raise ConfigError("download differs")
    monkeypatch.setattr(assets, "_download", corrupt)
    with pytest.raises(ConfigError, match="differs"):
        assets.provision_midigpt_assets(root, **_paths(root, variant))
    assert not root.exists() and keep.read_text() == "caller"
    assert not list(tmp_path.glob(f".{variant}.midigpt-*.tmp"))


def test_replaced_staging_path_is_preserved(tmp_path, monkeypatch):
    variant = _fake_release(monkeypatch)
    root = tmp_path / variant
    def replace_stage(_url, destination, _size, _digest, _label):
        stage = Path(destination).parents[1]
        import shutil
        shutil.rmtree(stage)
        stage.mkdir(); (stage / "foreign").write_text("preserve", encoding="utf-8")
        raise ConfigError("download interrupted")
    monkeypatch.setattr(assets, "_download", replace_stage)
    with pytest.raises(ConfigError, match="replaced MIDI-GPT staging"):
        assets.provision_midigpt_assets(root, **_paths(root, variant))
    foreign = next(tmp_path.glob(f".{variant}.midigpt-*.tmp"))
    assert (foreign / "foreign").read_text(encoding="utf-8") == "preserve"


def test_no_replace_collision_preserves_destination_and_cleans_owned_stage(tmp_path, monkeypatch):
    variant = _fake_release(monkeypatch)
    root = tmp_path / variant
    original = assets._rename_directory_noreplace
    def collide(stage, destination):
        destination.mkdir(); (destination / "foreign").write_text("preserve", encoding="utf-8")
        original(stage, destination)
    monkeypatch.setattr(assets, "_rename_directory_noreplace", collide)
    with pytest.raises(FileExistsError):
        assets.provision_midigpt_assets(root, **_paths(root, variant))
    assert (root / "foreign").read_text(encoding="utf-8") == "preserve"
    assert not list(tmp_path.glob(f".{variant}.midigpt-*.tmp"))


def test_windows_reparse_attribute_rejected_before_network(tmp_path, monkeypatch):
    root = tmp_path / "assets"; root.mkdir()
    original = assets.os.lstat
    flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    def marked(path):
        result = original(path)
        if Path(path) == root:
            class Result:
                st_mode = result.st_mode; st_dev = result.st_dev; st_ino = result.st_ino
                st_file_attributes = flag
            return Result()
        return result
    monkeypatch.setattr(assets.os, "lstat", marked)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("network opened"))
    with pytest.raises(ConfigError, match="reparse"):
        assets.provision_midigpt_assets(root, **_paths(root))


def test_download_deadline_checked_after_eof_and_owned_file_removed(tmp_path, monkeypatch):
    payload = b"checkpoint"
    real_download = assets._download
    variant = _fake_release(monkeypatch, payload)
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def read(self, _size):
            if not hasattr(self, "sent"): self.sent = True; return payload
            return b""
    times = iter((0.0, 0.0, 2.0))
    monkeypatch.setattr(assets.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(assets, "DOWNLOAD_DEADLINE_SECONDS", 1.0)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *_a, **_k: Response())
    monkeypatch.setattr(assets, "_download", real_download)
    root = tmp_path / variant
    with pytest.raises(ConfigError, match="time limit"):
        assets.provision_midigpt_assets(root, **_paths(root, variant))
    assert not root.exists()
    assert not list(tmp_path.glob(f".{variant}.midigpt-*.tmp"))


def test_legacy_provision_wrapper_preserves_default_and_signature(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(provisioner, "provision_midigpt_from_local",
                        lambda destination, checkpoint, **kwargs: calls.append(
                            (destination, checkpoint, kwargs)) or tmp_path / "manifest.json")
    result = provisioner.provision(tmp_path / "root", tmp_path / "model")
    assert result == tmp_path / "manifest.json"
    assert calls == [(tmp_path / "root", tmp_path / "model", {
        "variant": provisioner.MODEL_VARIANT, "source_repository": None})]


def test_native_consumer_delegates_nested_manifest_and_installed_origin(tmp_path, monkeypatch):
    root = tmp_path / "assets"; source = root / "source"; checkpoint = root / "assets/model"
    source.mkdir(parents=True); checkpoint.parent.mkdir(); checkpoint.write_bytes(b"model")
    verified = []
    monkeypatch.setattr(assets, "verify_midigpt_assets", lambda passed_root, **kwargs:
                        verified.append((passed_root, kwargs)))
    section = SimpleNamespace(source_dir=root, checkpoint_path=checkpoint)
    assert training._assets(section) == source.resolve()
    assert verified == [(root.resolve(), {"variant": "midigpt-yellow-small",
        "source_dir": source.resolve(), "checkpoint_path": checkpoint.resolve()})]
    monkeypatch.setattr(assets, "verify_installed_midigpt", lambda passed: verified.append(passed))
    package = SimpleNamespace(__file__=str(tmp_path / "site/midigpt/__init__.py"))
    monkeypatch.setitem(sys.modules, "midigpt", package)
    assert training._upstream(source) is package
    assert verified[-1] == source


def test_installed_provenance_rejects_duplicate_record_before_import(tmp_path, monkeypatch):
    source = tmp_path / "source"; (source / ".git").mkdir(parents=True)
    (source / "LICENSE").write_bytes(b"license")
    package_source = source / "src/python/midigpt"; package_source.mkdir(parents=True)
    (package_source / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(assets, "SOURCE_LICENSE_BYTES", 7)
    monkeypatch.setattr(assets, "SOURCE_LICENSE_SHA256", hashlib.sha256(b"license").hexdigest())
    monkeypatch.setattr(assets.subprocess, "check_output", lambda argv, **kwargs:
                        assets.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")
    root = tmp_path / "env/lib/python3.11/site-packages"; package = root / "midigpt"; package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    info = root / "midigpt-0.3.4.dist-info"; info.mkdir()
    record = info / "RECORD"
    record.write_text("midigpt/__init__.py,sha256=AAAA,0\nmidigpt/__init__.py,sha256=AAAA,0\n")

    class Distribution:
        version = assets.PACKAGE_VERSION
        files = [PurePosixPath("midigpt/__init__.py"), PurePosixPath("midigpt-0.3.4.dist-info/RECORD")]
        entry_points = [SimpleNamespace(group="console_scripts", name=name, value=value) for name, value in {
            "midigpt-http": "midigpt.http.server:main", "midigpt-listen": "midigpt.osc.listen:main",
            "midigpt-server": "midigpt.osc.server:main"}.items()]
        def locate_file(self, item): return root / item
        def read_text(self, name):
            return json.dumps({"url": assets.SOURCE_URL, "vcs_info": {
                "commit_id": assets.SOURCE_COMMIT, "requested_revision": assets.SOURCE_COMMIT,
                "vcs": "git"}}) if name == "direct_url.json" else None

    monkeypatch.setattr(assets.importlib.metadata, "distribution", lambda _name: Distribution())
    with pytest.raises(ConfigError, match="duplicate"):
        assets.verify_installed_midigpt(source)


def _installed_fixture(tmp_path, monkeypatch, *, windows=False):
    source = tmp_path / "source"; (source / ".git").mkdir(parents=True)
    (source / "LICENSE").write_bytes(b"license")
    source_package = source / "src/python/midigpt"; source_package.mkdir(parents=True)
    (source_package / "__init__.py").write_bytes(b"version = '0.3.4'\n")
    monkeypatch.setattr(assets, "SOURCE_LICENSE_BYTES", 7)
    monkeypatch.setattr(assets, "SOURCE_LICENSE_SHA256", hashlib.sha256(b"license").hexdigest())
    monkeypatch.setattr(assets.subprocess, "check_output", lambda argv, **kwargs:
                        assets.SOURCE_COMMIT + "\n" if "rev-parse" in argv else "")
    root = tmp_path / ("env/Lib/site-packages" if windows else "env/lib/python3.11/site-packages")
    package = root / "midigpt"; package.mkdir(parents=True)
    installed_init = package / "__init__.py"; installed_init.write_bytes((source_package / "__init__.py").read_bytes())
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    core = package / f"_core{suffix}"; core.write_bytes(b"compiled extension")
    bin_dir = tmp_path / ("env/Scripts" if windows else "env/bin"); bin_dir.mkdir()
    monkeypatch.setattr(assets.sys, "executable", str(bin_dir / "python"))
    monkeypatch.setattr(assets.sysconfig, "get_path", lambda name: str(bin_dir) if name == "scripts" else None)
    console = {"midigpt-http": "midigpt.http.server:main", "midigpt-listen": "midigpt.osc.listen:main",
               "midigpt-server": "midigpt.osc.server:main"}
    console_files = {name: f"{name}.exe" if windows else name for name in console}
    for name, filename in console_files.items():
        (bin_dir / filename).write_text(f"#!python\n{name}\n", encoding="utf-8")
    info = root / "midigpt-0.3.4.dist-info"; info.mkdir()
    record = info / "RECORD"
    relative = [PurePosixPath("midigpt/__init__.py"), PurePosixPath(f"midigpt/_core{suffix}"),
                *(PurePosixPath(Path(os.path.relpath(bin_dir / filename, root)).as_posix())
                  for filename in console_files.values()),
                PurePosixPath("midigpt-0.3.4.dist-info/RECORD")]
    console_paths = {path.as_posix(): bin_dir / path.name for path in relative[2:-1]}
    def resolved(path):
        return console_paths.get(str(path).replace("\\", "/"), root / path)
    def entry(path):
        payload = resolved(path).read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
        return f"{path.as_posix()},sha256={digest},{len(payload)}"
    record.write_text("\n".join(entry(path) for path in relative[:-1]) +
                      f"\n{relative[-1].as_posix()},,\n", encoding="utf-8")
    direct = {"url": assets.SOURCE_URL, "vcs_info": {"commit_id": assets.SOURCE_COMMIT,
              "requested_revision": assets.SOURCE_COMMIT, "vcs": "git"}}
    class Distribution:
        version = assets.PACKAGE_VERSION
        files = relative
        entry_points = [SimpleNamespace(group="console_scripts", name=name, value=value)
                        for name, value in console.items()]
        def locate_file(self, item): return resolved(Path(item))
        def read_text(self, name): return json.dumps(direct) if name == "direct_url.json" else None
    distribution = Distribution()
    monkeypatch.setattr(assets.importlib.metadata, "distribution", lambda _name: distribution)
    monkeypatch.setattr(assets.importlib, "import_module", lambda name:
                        SimpleNamespace(__file__=str(installed_init if name == "midigpt" else core)))
    return source, root, record, distribution, direct, core, source_package


def test_installed_provenance_accepts_exact_inventory_and_origins(tmp_path, monkeypatch):
    source, *_ = _installed_fixture(tmp_path, monkeypatch)
    assert assets.verify_installed_midigpt(source).name == "__init__.py"


def test_installed_provenance_honors_only_the_pinned_wheel_exclusion(tmp_path, monkeypatch):
    source, *_rest, source_package = _installed_fixture(tmp_path, monkeypatch)
    studio = source_package / "osc" / "studio"
    studio.mkdir(parents=True)
    (studio / "server.py").write_text("excluded by pinned wheel contract\n", encoding="utf-8")
    assert assets.verify_installed_midigpt(source).name == "__init__.py"

    (source_package / "required.py").write_text("required module\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="inventory"):
        assets.verify_installed_midigpt(source)


def test_console_path_uses_venv_scripts_when_interpreter_is_symlink(tmp_path, monkeypatch):
    source, *_ = _installed_fixture(tmp_path, monkeypatch)
    target = tmp_path / "system-python"; target.write_text("python", encoding="utf-8")
    interpreter = tmp_path / "env/bin/python"
    try:
        interpreter.symlink_to(target)
    except OSError:
        pytest.skip("file symlinks are unavailable")
    monkeypatch.setattr(assets.sys, "executable", str(interpreter))
    assert assets.verify_installed_midigpt(source).name == "__init__.py"


def test_console_path_accepts_exact_simulated_windows_scripts_layout(tmp_path, monkeypatch):
    source, *_ = _installed_fixture(tmp_path, monkeypatch, windows=True)
    assert assets.verify_installed_midigpt(source).name == "__init__.py"


@pytest.mark.parametrize("payload", [None, [], "url", 1, True])
def test_installed_provenance_rejects_nonobject_pep610(tmp_path, monkeypatch, payload):
    source, _root, _record, distribution, _direct, *_ = _installed_fixture(tmp_path, monkeypatch)
    distribution.read_text = lambda name: json.dumps(payload)
    with pytest.raises(ConfigError, match="PEP 610"):
        assets.verify_installed_midigpt(source)


def test_installed_provenance_rejects_malformed_and_unsafe_record(tmp_path, monkeypatch):
    source, _root, record, distribution, _direct, *_ = _installed_fixture(tmp_path, monkeypatch)
    record.write_text("../../escape,sha256=AAAA,0,extra\n", encoding="utf-8")
    distribution.files = [PurePosixPath("../../escape"), PurePosixPath("midigpt-0.3.4.dist-info/RECORD")]
    with pytest.raises(ConfigError, match="malformed|unsafe"):
        assets.verify_installed_midigpt(source)


def test_known_console_name_at_unrelated_traversal_is_rejected(tmp_path, monkeypatch):
    source, root, record, distribution, _direct, *_ = _installed_fixture(tmp_path, monkeypatch)
    unsafe = PurePosixPath("../../../../tmp/midigpt-http")
    record.write_text(f"{unsafe.as_posix()},sha256=AAAA,0\n", encoding="utf-8")
    distribution.files = [unsafe, PurePosixPath("midigpt-0.3.4.dist-info/RECORD")]
    with pytest.raises(ConfigError, match="unsafe"):
        assets.verify_installed_midigpt(source)


def test_installed_provenance_rejects_missing_extension_and_source_byte_change(tmp_path, monkeypatch):
    source, root, record, distribution, _direct, core, source_package = _installed_fixture(tmp_path, monkeypatch)
    all_files = list(distribution.files)
    distribution.files = [PurePosixPath("midigpt/__init__.py"), PurePosixPath("midigpt-0.3.4.dist-info/RECORD")]
    with pytest.raises(ConfigError, match="inventory"):
        assets.verify_installed_midigpt(source)
    source_package.joinpath("__init__.py").write_bytes(b"different source\n")
    distribution.files = all_files
    with pytest.raises(ConfigError, match="differs from pinned source"):
        assets.verify_installed_midigpt(source)


def test_installed_provenance_rejects_record_hash_and_cached_import_origin(tmp_path, monkeypatch):
    source, root, record, _distribution, _direct, core, _source_package = _installed_fixture(tmp_path, monkeypatch)
    core.write_bytes(b"tampered extension")
    with pytest.raises(ConfigError, match="RECORD hash"):
        assets.verify_installed_midigpt(source)
    source, root, record, _distribution, _direct, core, _source_package = _installed_fixture(tmp_path / "fresh", monkeypatch)
    monkeypatch.setattr(assets.importlib, "import_module", lambda _name:
                        SimpleNamespace(__file__=str(root / "foreign.py")))
    with pytest.raises(ConfigError, match="do not originate"):
        assets.verify_installed_midigpt(source)
