from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.backend_install_artifact import (
    InstallArtifactError,
    resolve_installed_wheel,
    wheel_payload_sha256,
)


def _digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _wheel(
    path: Path, *, name: str = "arrietty", version: str = "1.2.3",
    package_data: bytes = b"VALUE = 1\n",
    extra_payload: dict[str, bytes] | None = None,
) -> Path:
    stem = f"{name}-{version}.dist-info"
    payload = {
        f"{name}/__init__.py": package_data,
        f"{stem}/METADATA": f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n".encode(),
        f"{stem}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    payload.update(extra_payload or {})
    record = f"{stem}/RECORD"
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    for member, data in sorted(payload.items()):
        writer.writerow([member, f"sha256={_digest(data)}", len(data)])
    writer.writerow([record, "", ""])
    payload[record] = stream.getvalue().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for member, data in payload.items():
            archive.writestr(member, data)
    return path


def test_payload_identity_ignores_zip_container_but_binds_member_bytes(
    tmp_path: Path,
) -> None:
    first = _wheel(tmp_path / "first.whl")
    second = _wheel(tmp_path / "second.whl")
    with zipfile.ZipFile(second, "a") as archive:
        archive.comment = b"different container bytes"
    changed = _wheel(tmp_path / "changed.whl", package_data=b"VALUE = 2\n")

    assert hashlib.sha256(first.read_bytes()).hexdigest() != hashlib.sha256(
        second.read_bytes()
    ).hexdigest()
    assert wheel_payload_sha256(first) == wheel_payload_sha256(second)
    assert wheel_payload_sha256(first) != wheel_payload_sha256(changed)


class _Item:
    def __init__(self, name: str, data: bytes | None):
        self.name = name
        if data is None:
            self.hash = None
            self.size = None
        else:
            self.hash = SimpleNamespace(mode="sha256", value=_digest(data))
            self.size = len(data)

    def __str__(self) -> str:
        return self.name


class _Distribution:
    def __init__(self, site: Path, files: dict[str, Path], contents: dict[str, bytes], *, direct=None):
        self.metadata = {"Name": "arrietty"}
        self.version = "1.2.3"
        self._path = site / "arrietty-1.2.3.dist-info"
        self.entry_points = [SimpleNamespace(name="arrietty", group="console_scripts")]
        self.files = [_Item(name, None if name.endswith("/RECORD") else contents[name]) for name in files]
        self._files = files
        self._direct = direct

    def locate_file(self, item):
        return self._files[str(item)]

    def read_text(self, name: str):
        if name == "direct_url.json":
            return json.dumps(self._direct) if self._direct is not None else None
        path = self._path / name
        return path.read_text(encoding="utf-8") if path.is_file() else None


def _installed_distribution(tmp_path: Path):
    site, scripts, data_root = tmp_path / "site", tmp_path / "bin", tmp_path / "prefix"
    dist_info = site / "arrietty-1.2.3.dist-info"
    contents = {
        "arrietty/__init__.py": b"VALUE = 1\n",
        "arrietty-1.2.3.dist-info/METADATA": b"Metadata-Version: 2.4\nName: arrietty\nVersion: 1.2.3\n",
        "arrietty-1.2.3.dist-info/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "arrietty-1.2.3.dist-info/entry_points.txt": b"[console_scripts]\narrietty = arrietty.cli:main\n",
        "../../../bin/arrietty": b"#!/installed/python\nlauncher\n",
        "../../../share/arrietty/profile.toml": b"profile = true\n",
    }
    locations = {
        "arrietty/__init__.py": site / "arrietty/__init__.py",
        "arrietty-1.2.3.dist-info/METADATA": dist_info / "METADATA",
        "arrietty-1.2.3.dist-info/WHEEL": dist_info / "WHEEL",
        "arrietty-1.2.3.dist-info/entry_points.txt": dist_info / "entry_points.txt",
        "arrietty-1.2.3.dist-info/RECORD": dist_info / "RECORD",
        "../../../bin/arrietty": scripts / "arrietty",
        "../../../share/arrietty/profile.toml": data_root / "share/arrietty/profile.toml",
    }
    for name, path in locations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents.get(name, b"record\n"))
    contents["arrietty-1.2.3.dist-info/RECORD"] = b"record\n"
    return _Distribution(site, locations, contents), site, scripts, data_root


def test_resolves_retained_local_wheel_only_with_recorded_archive_hash(tmp_path, monkeypatch):
    wheel = _wheel(tmp_path / "arrietty-1.2.3-py3-none-any.whl")
    direct = {"url": wheel.as_uri(), "archive_info": {"hash": f"sha256={hashlib.sha256(wheel.read_bytes()).hexdigest()}"}}
    dist = SimpleNamespace(metadata={"Name": "arrietty"}, version="1.2.3", read_text=lambda name: json.dumps(direct))
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    with zipfile.ZipFile(wheel) as archive:
        payload = {name: archive.read(name) for name in archive.namelist() if not name.endswith(".dist-info/RECORD")}
    monkeypatch.setattr("arrietty.backend_install_artifact._installed_payload", lambda *args: (payload, "unused"))
    assert resolve_installed_wheel(cache_root=tmp_path / "cache") == wheel.resolve()


def test_rejects_retained_wheel_whose_bytes_do_not_match_direct_url(tmp_path, monkeypatch):
    wheel = _wheel(tmp_path / "arrietty-1.2.3-py3-none-any.whl")
    direct = {"url": wheel.as_uri(), "archive_info": {"hashes": {"sha256": "0" * 64}}}
    dist = SimpleNamespace(metadata={"Name": "arrietty"}, version="1.2.3", read_text=lambda name: json.dumps(direct))
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    with pytest.raises(InstallArtifactError, match="sha256 mismatch"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


@pytest.mark.parametrize("editable", [False, True])
def test_rejects_source_directory_and_editable_installs(tmp_path, monkeypatch, editable):
    direct = {"url": tmp_path.as_uri(), "dir_info": {"editable": editable}}
    dist = SimpleNamespace(metadata={"Name": "arrietty"}, version="1.2.3", read_text=lambda name: json.dumps(direct))
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    with pytest.raises(InstallArtifactError, match="source|editable"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_rehydrates_verified_record_deterministically_and_preserves_data(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    wheel = resolve_installed_wheel(cache_root=tmp_path / "cache")
    first = wheel.read_bytes()
    assert resolve_installed_wheel(cache_root=tmp_path / "cache").read_bytes() == first
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert "arrietty/__init__.py" in names
        assert "arrietty-1.2.3.dist-info/entry_points.txt" in names
        assert "arrietty-1.2.3.data/data/share/arrietty/profile.toml" in names
        assert "arrietty-1.2.3.data/scripts/arrietty" not in names


def test_rehydration_ignores_only_known_generated_bytecode_and_installer_metadata(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    generated = {
        f"arrietty/__pycache__/__init__.{sys.implementation.cache_tag}.pyc": b"bytecode",
        "arrietty-1.2.3.dist-info/INSTALLER": b"pip\n",
        "arrietty-1.2.3.dist-info/REQUESTED": b"",
        "arrietty-1.2.3.dist-info/direct_url.json": b'{"url":"old"}',
    }
    for name, data in generated.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        item = _Item(name, data)
        if name.endswith(".pyc"):
            item.hash = None
            item.size = None
        dist.files.append(item)
        dist._files[name] = path
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    wheel = resolve_installed_wheel(cache_root=tmp_path / "cache")
    with zipfile.ZipFile(wheel) as archive:
        assert not any(name.endswith(".pyc") or name.endswith(("/INSTALLER", "/REQUESTED", "/direct_url.json")) for name in archive.namelist())


def test_external_pycache_bytecode_is_ignored_for_retained_and_rehydrated_wheels(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    original = resolve_installed_wheel(cache_root=tmp_path / "original-cache")
    for optimization in ("", ".opt-1"):
        filename = f"__init__.{sys.implementation.cache_tag}{optimization}.pyc"
        external_name = (
            "../../../../base-runtime/pycache/tmp/task/base-env/lib/python3.11/"
            f"site-packages/arrietty/{filename}"
        )
        external_path = tmp_path / "base-runtime/pycache/tmp/task/base-env/lib/python3.11/site-packages/arrietty" / filename
        external_path.parent.mkdir(parents=True, exist_ok=True)
        external_path.write_bytes(b"installer-generated external cache bytecode")
        dist.files.append(_Item(external_name, None))
        dist._files[external_name] = external_path
    dist._direct = {
        "url": original.as_uri(),
        "archive_info": {"hashes": {"sha256": hashlib.sha256(original.read_bytes()).hexdigest()}},
    }

    assert resolve_installed_wheel(cache_root=tmp_path / "retained-cache") == original.resolve()
    dist._direct = None
    rebuilt = resolve_installed_wheel(cache_root=tmp_path / "rebuilt-cache")
    assert wheel_payload_sha256(rebuilt) == wheel_payload_sha256(original)
    with zipfile.ZipFile(rebuilt) as archive:
        assert not any(name.endswith(".pyc") for name in archive.namelist())


def test_rehydration_rejects_unhashed_python_source(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    path = site / "arrietty/missinghash.py"
    path.write_bytes(b"VALUE = 2\n")
    dist.files.append(_Item("arrietty/missinghash.py", None))
    dist._files["arrietty/missinghash.py"] = path
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])

    with pytest.raises(InstallArtifactError, match="lacks hash or size"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_rehydration_still_verifies_hashed_bytecode(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    name = f"arrietty/__pycache__/__init__.{sys.implementation.cache_tag}.pyc"
    recorded = b"recorded bytecode"
    path = site / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"X" * len(recorded))
    dist.files.append(_Item(name, recorded))
    dist._files[name] = path
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda value: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])

    with pytest.raises(InstallArtifactError, match="hash mismatch"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


@pytest.mark.parametrize("case", ["unmatched-source", "foreign-tag", "hash-only", "size-only"])
def test_rehydration_rejects_unqualified_unhashed_bytecode(tmp_path, monkeypatch, case):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    stem = "ghost" if case == "unmatched-source" else "__init__"
    tag = "foreign-tag" if case == "foreign-tag" else sys.implementation.cache_tag
    name = f"../../../../external-cache/site-packages/arrietty/{stem}.{tag}.pyc"
    data = b"unqualified bytecode"
    path = tmp_path / "external-cache" / Path(name).name
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    item = _Item(name, None)
    if case == "hash-only":
        item.hash = SimpleNamespace(mode="sha256", value=_digest(data))
    elif case == "size-only":
        item.size = len(data)
    dist.files.append(item)
    dist._files[name] = path
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda value: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])

    with pytest.raises(InstallArtifactError, match="lacks hash or size"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def _add_uv_cache(dist, site: Path, data: bytes) -> None:
    installer_name = "arrietty-1.2.3.dist-info/INSTALLER"
    installer_path = site / installer_name
    installer_path.write_bytes(b"uv")
    dist.files.append(_Item(installer_name, b"uv"))
    dist._files[installer_name] = installer_path
    cache_name = "arrietty-1.2.3.dist-info/uv_cache.json"
    cache_path = site / cache_name
    cache_path.write_bytes(data)
    dist.files.append(_Item(cache_name, data))
    dist._files[cache_name] = cache_path


def test_rehydration_excludes_verified_uv_cache_metadata(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    original_payload = resolve_installed_wheel(cache_root=tmp_path / "before")
    cache = json.dumps({
        "timestamp": {"secs_since_epoch": 1791108859, "nanos_since_epoch": 120751176},
        "commit": None, "tags": None, "env": {}, "directories": {},
    }, separators=(",", ":")).encode()
    _add_uv_cache(dist, site, cache)
    wheel = resolve_installed_wheel(cache_root=tmp_path / "cache")
    assert wheel_payload_sha256(wheel) == wheel_payload_sha256(original_payload)
    with zipfile.ZipFile(wheel) as archive:
        assert not any(name.endswith("/uv_cache.json") for name in archive.namelist())


@pytest.mark.parametrize("mutation", ["hash", "schema", "installer"])
def test_rehydration_rejects_unproven_uv_cache_metadata(tmp_path, monkeypatch, mutation):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    cache = json.dumps({
        "timestamp": {"secs_since_epoch": 1791108859, "nanos_since_epoch": 120751176},
        "commit": None, "tags": None, "env": {}, "directories": {},
    }, separators=(",", ":")).encode()
    _add_uv_cache(dist, site, cache)
    if mutation == "hash":
        (site / "arrietty-1.2.3.dist-info/uv_cache.json").write_bytes(cache + b" ")
    elif mutation == "schema":
        malformed = b'{"timestamp":{},"commit":null,"tags":null,"env":{},"directories":{}}'
        path = site / "arrietty-1.2.3.dist-info/uv_cache.json"
        path.write_bytes(malformed)
        item = next(item for item in dist.files if str(item).endswith("/uv_cache.json"))
        item.hash = SimpleNamespace(mode="sha256", value=_digest(malformed))
        item.size = len(malformed)
    else:
        (site / "arrietty-1.2.3.dist-info/INSTALLER").write_bytes(b"pip")
        item = next(item for item in dist.files if str(item).endswith("/INSTALLER"))
        item.hash = SimpleNamespace(mode="sha256", value=_digest(b"pip"))
        item.size = 3
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    with pytest.raises(InstallArtifactError, match="uv_cache|hash mismatch|size mismatch"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_wheel_archive_rejects_installer_reserved_uv_cache_member(tmp_path):
    wheel = _wheel(
        tmp_path / "reserved.whl",
        extra_payload={"arrietty-1.2.3.dist-info/uv_cache.json": b"{}"},
    )
    with pytest.raises(InstallArtifactError, match="installer-reserved metadata"):
        wheel_payload_sha256(wheel)


def test_retained_wheel_is_rejected_after_installed_payload_drift(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    wheel = resolve_installed_wheel(cache_root=tmp_path / "cache")
    dist._direct = {"url": wheel.as_uri(), "archive_info": {"hashes": {"sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}}}
    assert resolve_installed_wheel(cache_root=tmp_path / "other-cache") == wheel.resolve()
    dist._files["arrietty/__init__.py"].write_text("drifted but same-ish\n", encoding="utf-8")
    with pytest.raises(InstallArtifactError, match="size mismatch|hash mismatch"):
        resolve_installed_wheel(cache_root=tmp_path / "other-cache")


def test_local_retained_wheel_without_archive_hash_falls_back_to_record_rehydration(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    retained = resolve_installed_wheel(cache_root=tmp_path / "first-cache")
    dist._direct = {"url": retained.as_uri(), "archive_info": {}}
    rebuilt = resolve_installed_wheel(cache_root=tmp_path / "fallback-cache")
    assert rebuilt != retained
    assert rebuilt.parent.parent == (tmp_path / "fallback-cache").resolve()
    assert rebuilt.read_bytes() == retained.read_bytes()


def test_sdist_archive_provenance_uses_verified_record_rehydration(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    dist._direct = {
        "url": "https://packages.example/arrietty-1.2.3.tar.gz",
        "archive_info": {"hashes": {"sha256": "1" * 64}},
    }
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    rebuilt = resolve_installed_wheel(cache_root=tmp_path / "cache")
    assert rebuilt.is_file()
    assert rebuilt.parent.parent == (tmp_path / "cache").resolve()
    with zipfile.ZipFile(rebuilt) as archive:
        assert "arrietty/__init__.py" in archive.namelist()


def test_generated_entrypoint_bytes_do_not_change_rehydrated_identity(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    first = resolve_installed_wheel(cache_root=tmp_path / "cache")
    launcher = dist._files["../../../bin/arrietty"]
    changed = b"#!/a/different/environment/python\nlauncher\n"
    launcher.write_bytes(changed)
    item = next(item for item in dist.files if str(item) == "../../../bin/arrietty")
    item.hash = SimpleNamespace(mode="sha256", value=_digest(changed))
    item.size = len(changed)
    second = resolve_installed_wheel(cache_root=tmp_path / "cache")
    assert second == first
    assert second.read_bytes() == first.read_bytes()


def test_rehydration_rejects_changed_installed_file(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    dist._files["arrietty/__init__.py"].write_text("tampered\n", encoding="utf-8")
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    with pytest.raises(InstallArtifactError, match="size mismatch|hash mismatch"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_rehydration_rejects_unhashed_non_generated_record(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    path = site / "arrietty/unhashed.dat"
    path.write_bytes(b"unhashed")
    dist.files.append(_Item("arrietty/unhashed.dat", None))
    dist._files["arrietty/unhashed.dat"] = path
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    with pytest.raises(InstallArtifactError, match="lacks hash or size"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_rehydration_rejects_recorded_path_outside_installation_schemes(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    payload = b"private\n"
    outside = tmp_path / "outside/private.txt"
    outside.parent.mkdir()
    outside.write_bytes(payload)
    dist.files.append(_Item("../../outside/private.txt", payload))
    dist._files["../../outside/private.txt"] = outside
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    with pytest.raises(InstallArtifactError, match="outside recognized installation schemes"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")


def test_rehydration_rejects_symlinked_payload_parent(tmp_path, monkeypatch):
    dist, site, scripts, data_root = _installed_distribution(tmp_path)
    real = site / "real"
    real.mkdir()
    alias = site / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    payload = b"linked\n"
    (real / "payload.txt").write_bytes(payload)
    dist.files.append(_Item("alias/payload.txt", payload))
    dist._files["alias/payload.txt"] = alias / "payload.txt"
    monkeypatch.setattr("arrietty.backend_install_artifact.metadata.distribution", lambda name: dist)
    monkeypatch.setattr("arrietty.backend_install_artifact._scheme_roots", lambda: [
        ("purelib", site.resolve()), ("scripts", scripts.resolve()), ("data", data_root.resolve()),
    ])
    with pytest.raises(InstallArtifactError, match="symlink"):
        resolve_installed_wheel(cache_root=tmp_path / "cache")
