from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from scripts.compare_wheel_payloads import PayloadMismatch, compare_wheels, validate_sdist


DIST_INFO = "arrietty-0.1.0.dist-info"
BASE_PAYLOAD = {
    "arrietty/__init__.py": b"__version__ = '0.1.0'\n",
    "arrietty/vendors/example/LICENSE": b"MIT\n",
    "arrietty/vendors/example/model.py": b"class Model: pass\n",
    "share/arrietty/configs/example/example.yaml": b"model:\n  backend: example\n",
    "share/arrietty/environments/example.toml": b"constraint-dependencies = []\n",
    "share/arrietty/web/index.html": b"<!doctype html>\n",
    "share/arrietty/THIRD_PARTY_NOTICES.md": b"# Notices\n",
    f"{DIST_INFO}/METADATA": b"Metadata-Version: 2.4\nName: arrietty\nVersion: 0.1.0\n",
    f"{DIST_INFO}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    f"{DIST_INFO}/entry_points.txt": b"[console_scripts]\narrietty = arrietty.cli:main\n",
}


def _wheel(path: Path, payload: dict[str, bytes]) -> Path:
    rows = []
    for name, contents in payload.items():
        digest = hashlib.sha256(contents).digest()
        encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        rows.append((name, f"sha256={encoded}", str(len(contents))))
    record_name = f"{DIST_INFO}/RECORD"
    rows.append((record_name, "", ""))
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    with zipfile.ZipFile(path, "w") as archive:
        for name, contents in payload.items():
            archive.writestr(name, contents)
        archive.writestr(record_name, output.getvalue().encode())
    return path


def test_semantic_parity_ignores_record_and_zip_order(tmp_path: Path) -> None:
    direct = _wheel(tmp_path / "direct.whl", BASE_PAYLOAD)
    rebuilt = _wheel(
        tmp_path / "rebuilt.whl",
        dict(reversed(list(BASE_PAYLOAD.items()))),
    )

    result = compare_wheels(direct, rebuilt)

    assert result["status"] == "pass"
    assert result["member_count"] == len(BASE_PAYLOAD)
    assert len(result["normalized_payload_sha256"]) == 64
    assert len(result["wheel_payload_sha256"]) == 64


def test_required_installed_resources_accept_wheel_data_layout(tmp_path: Path) -> None:
    data_prefix = "arrietty-0.1.0.data/data/"
    payload = {
        (data_prefix + name if name.startswith("share/arrietty/") else name): contents
        for name, contents in BASE_PAYLOAD.items()
    }
    direct = _wheel(tmp_path / "direct-data-layout.whl", payload)
    rebuilt = _wheel(tmp_path / "rebuilt-data-layout.whl", dict(reversed(list(payload.items()))))

    result = compare_wheels(direct, rebuilt)

    assert result["status"] == "pass"
    assert result["member_count"] == len(payload)


def test_wheel_data_layout_still_requires_every_installed_resource(tmp_path: Path) -> None:
    data_prefix = "arrietty-0.1.0.data/data/"
    payload = {
        (data_prefix + name if name.startswith("share/arrietty/") else name): contents
        for name, contents in BASE_PAYLOAD.items()
        if name != "share/arrietty/THIRD_PARTY_NOTICES.md"
    }
    direct = _wheel(tmp_path / "direct-missing-notice.whl", payload)

    with pytest.raises(PayloadMismatch, match="share/arrietty/THIRD_PARTY_NOTICES.md"):
        compare_wheels(direct, direct)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("missing", "missing_from_rebuilt"),
        ("tampered", "changed"),
    ],
)
def test_parity_rejects_missing_or_tampered_payload(
    tmp_path: Path, mutation: str, expected: str,
) -> None:
    direct = _wheel(tmp_path / "direct.whl", BASE_PAYLOAD)
    changed = dict(BASE_PAYLOAD)
    if mutation == "missing":
        changed.pop("arrietty/vendors/example/LICENSE")
    else:
        changed["share/arrietty/web/index.html"] = b"tampered\n"
    rebuilt = _wheel(tmp_path / "rebuilt.whl", changed)

    with pytest.raises(PayloadMismatch, match=expected):
        compare_wheels(direct, rebuilt)


@pytest.mark.parametrize("name", [
    "share/arrietty/.dev/internal.json",
    "arrietty/_vendor/example/.private/internal.py",
    "arrietty/_vendor/example/.PRIVATE/internal.py",
    "arrietty/_vendor/example/STATE.md",
    "share/arrietty/docs/state_trace.MD",
    "arrietty/_vendor/example/.private/",
])
def test_comparator_rejects_forbidden_private_member(tmp_path: Path, name: str) -> None:
    payload = dict(BASE_PAYLOAD)
    payload[name] = b""
    direct = _wheel(tmp_path / "direct.whl", payload)
    rebuilt = _wheel(tmp_path / "rebuilt.whl", payload)

    with pytest.raises(PayloadMismatch, match="forbidden wheel member"):
        compare_wheels(direct, rebuilt)


def _sdist(path: Path, members: list[str]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name in members:
            data = b"fixture"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("name", [
    "arrietty-0.1/.private/secret.txt",
    "arrietty-0.1/vendor/example/.DEV/internal.py",
    "arrietty-0.1/STATE_ARCHIVE.md",
    "arrietty-0.1/docs/state_trace.MD",
])
def test_comparator_rejects_forbidden_sdist_member(tmp_path: Path, name: str) -> None:
    direct = _wheel(tmp_path / "direct.whl", BASE_PAYLOAD)
    source = _sdist(tmp_path / "source.tar.gz", ["arrietty-0.1/README.md", name])

    with pytest.raises(PayloadMismatch, match="forbidden sdist member"):
        compare_wheels(direct, direct, sdist=source)


@pytest.mark.parametrize("unsafe_name", [
    "arrietty-0.1/../outside",
    "/absolute/outside",
    "C:/outside",
    "arrietty-0.1\\outside",
])
def test_sdist_validation_rejects_unsafe_paths_and_accepts_public_names(tmp_path: Path, unsafe_name: str) -> None:
    source = _sdist(tmp_path / "source.tar.gz", [
        "arrietty-0.1/docs/state/guide.md",
        "arrietty-0.1/vendor/example/.private-example/readme.md",
        "arrietty-0.1/docs/state.json",
    ])
    direct = _wheel(tmp_path / "direct.whl", BASE_PAYLOAD)
    result = compare_wheels(direct, direct, sdist=source)
    assert result["sdist_member_count"] == 3

    unsafe = _sdist(tmp_path / "unsafe.tar.gz", [unsafe_name])
    with pytest.raises(PayloadMismatch, match="unsafe sdist member"):
        validate_sdist(unsafe)


def test_distribution_build_excludes_private_paths_and_rejects_stale_builds(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    checkout = Path(__file__).resolve().parents[1]
    shutil.copyfile(checkout / "setup.py", project / "setup.py")
    (project / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools", "wheel"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "fixture"\nversion = "0.1"\n'
        '[tool.setuptools]\npackage-dir = {"" = "src"}\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n'
        '[tool.setuptools.package-data]\nfixture = ["*.md", "*.json", ".private/*", ".dev/*"]\n',
        encoding="utf-8",
    )
    (project / "MANIFEST.in").write_text(
        "graft src\ngraft vendor\ngraft web\ngraft .private\ngraft .dev\ninclude STATE.md\n",
        encoding="utf-8",
    )
    files = {
        "src/fixture/__init__.py": "",
        "src/fixture/README.md": "public package documentation",
        "src/fixture/state.json": "{}",
        "src/fixture/STATE_TRACE.md": "private state",
        "src/fixture/.private/secret.txt": "private data",
        "src/fixture/.private/secret.py": "private data",
        "src/fixture/.dev/secret.txt": "private data",
        "src/fixture/.dev/secret.py": "private data",
        "vendor/Backend/model.py": "pass",
        "vendor/Backend/STATE.md": "private state",
        "vendor/Backend/.private/secret.py": "private data",
        "vendor/Backend/.dev/secret.py": "private data",
        ".private/secret.txt": "private data",
        ".dev/secret.txt": "private data",
        "STATE.md": "private state",
        "web/index.html": '<script src="app.js"></script>',
        "web/app.js": "",
    }
    for name, contents in files.items():
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    def build(root: Path, *commands: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "setup.py", *commands], cwd=root, env=env,
            text=True, capture_output=True, timeout=60, check=False,
        )

    built = build(project, "sdist", "bdist_wheel")
    assert built.returncode == 0, built.stdout + built.stderr
    source = next((project / "dist").glob("*.tar.gz"))
    wheel = next((project / "dist").glob("*.whl"))
    with tarfile.open(source, "r:gz") as archive:
        source_names = archive.getnames()
        sources = next(member for member in archive.getmembers() if member.name.endswith(".egg-info/SOURCES.txt"))
        source_manifest = archive.extractfile(sources)
        assert source_manifest is not None
        listed_sources = source_manifest.read().decode("utf-8").splitlines()
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
        direct_payload = {name: archive.read(name) for name in wheel_names if not name.endswith(".dist-info/RECORD")}

    def assert_public(names: list[str]) -> None:
        for name in names:
            parts = name.lower().split("/")
            assert ".private" not in parts and ".dev" not in parts
            assert not (parts[-1].startswith("state") and parts[-1].endswith(".md"))

    assert_public(source_names)
    assert_public(listed_sources)
    assert_public(wheel_names)
    assert any(name.endswith("src/fixture/README.md") for name in source_names)
    assert "fixture/README.md" in wheel_names and "fixture/state.json" in wheel_names
    assert "arrietty/_vendor/Backend/model.py" in wheel_names

    extracted = tmp_path / "extracted"
    shutil.unpack_archive(source, extracted)
    rebuilt_project = next(extracted.iterdir())
    rebuilt = build(rebuilt_project, "bdist_wheel")
    assert rebuilt.returncode == 0, rebuilt.stdout + rebuilt.stderr
    with zipfile.ZipFile(next((rebuilt_project / "dist").glob("*.whl"))) as archive:
        assert_public(archive.namelist())
        assert "arrietty/_vendor/Backend/model.py" in archive.namelist()
        rebuilt_payload = {
            name: archive.read(name) for name in archive.namelist() if not name.endswith(".dist-info/RECORD")
        }
    assert rebuilt_payload == direct_payload

    stale = project / "build/lib/fixture/.private/old.txt"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old", encoding="utf-8")
    blocked = build(project, "bdist_wheel")
    assert blocked.returncode != 0
    assert "Private file in build directory" in blocked.stderr

    stale_source = project / "fixture-0.1/.dev/old.txt"
    stale_source.parent.mkdir(parents=True, exist_ok=True)
    stale_source.write_text("old", encoding="utf-8")
    blocked_source = build(project, "sdist")
    assert blocked_source.returncode != 0
    assert "Private file in build directory" in blocked_source.stderr
