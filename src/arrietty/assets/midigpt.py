"""Pinned MIDI-GPT source, checkpoint, license, and installed-package identity."""
from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import importlib.machinery
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys as sys
import time
import sysconfig
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote

from arrietty.backend_environments import _rename_directory_noreplace
from arrietty.config_base import ConfigError
from arrietty.configs.midigpt import CHECKPOINTS, SOURCE_REVISION

SOURCE_COMMIT = SOURCE_REVISION

SOURCE_URL = "https://github.com/Metacreation-Lab/MIDI-GPT.git"
MODEL_REPO = "Metacreation/MIDI-GPT"
MODEL_REVISION = "3aa5748ba68e32a43c70ddc66b5e595069484532"
PACKAGE_VERSION = "0.3.4"
SOURCE_LICENSE_BYTES = 1073
SOURCE_LICENSE_SHA256 = "b8aa77c80ab1a0da8a6234177a99e51b12573c897a6a0680357f1ab4fde567a3"
MODEL_CARD_BYTES = 4535
MODEL_CARD_SHA256 = "d846fca320d10b8b4e8c257a7bc304a581eb7aa502c864a20c6a74901f8cdb92"
MODEL_CARD_URL = f"https://huggingface.co/{MODEL_REPO}/raw/{MODEL_REVISION}/README.md"
MANIFEST_NAME = "midigpt-assets.json"
DOWNLOAD_DEADLINE_SECONDS = 900.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, size: int, digest: str, label: str) -> None:
    lexical = Path(os.path.abspath(path))
    _reject_links(lexical)
    if not lexical.is_file() or lexical.stat().st_size != size or _sha256(lexical) != digest:
        raise ConfigError(f"MIDI-GPT {label} differs from the pinned release: {path}")


def _reject_links(path: Path) -> None:
    current = Path(os.path.abspath(path))
    while True:
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            metadata = None
        if metadata is not None:
            attributes = int(getattr(metadata, "st_file_attributes", 0))
            reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
            if stat.S_ISLNK(metadata.st_mode) or attributes & reparse:
                raise ConfigError(f"MIDI-GPT managed paths must not contain links or reparse points: {current}")
        if current == current.parent:
            return
        current = current.parent


def canonical_paths(root: Path, variant: str) -> tuple[Path, Path, Path]:
    name, _, _ = CHECKPOINTS[variant]
    return root / "source", root / "assets" / name, root / MANIFEST_NAME


def verify_checkpoint(path: Path, variant: str) -> None:
    """Compatibility verifier for caller-owned release checkpoint bytes."""
    if variant not in CHECKPOINTS:
        raise ValueError(f"Unsupported MIDI-GPT variant: {variant}")
    name, size, digest = CHECKPOINTS[variant]
    if path.name != name:
        raise ValueError(f"Expected the selected checkpoint filename: {name}")
    try:
        _verify_file(path, size, digest, "checkpoint")
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc


def _manifest(root: Path, variant: str) -> dict[str, object]:
    source, checkpoint, _ = canonical_paths(root.resolve(), variant)
    name, size, digest = CHECKPOINTS[variant]
    return {
        "format_version": 1, "variant": variant,
        "source": {"url": SOURCE_URL, "commit": SOURCE_COMMIT, "path": str(source)},
        "checkpoint": {"repo_id": MODEL_REPO, "revision": MODEL_REVISION, "name": name,
                       "path": str(checkpoint), "size": size, "sha256": digest},
        "license": {"source": "MIT", "weights": "CC-BY-NC-4.0",
                    "source_file": "source/LICENSE", "source_bytes": SOURCE_LICENSE_BYTES,
                    "source_sha256": SOURCE_LICENSE_SHA256,
                    "model_card_file": "notices/model-card-README.md",
                    "model_card_bytes": MODEL_CARD_BYTES, "model_card_sha256": MODEL_CARD_SHA256},
    }


def _verify_source(source: Path) -> None:
    _reject_links(Path(os.path.abspath(source)))
    if not (source / ".git").is_dir():
        raise ConfigError("Pinned MIDI-GPT source checkout is missing")
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=30,
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
        timeout=30,
    ).strip()
    if revision != SOURCE_COMMIT or dirty:
        raise ConfigError("Pinned MIDI-GPT source revision or tracked bytes differ")
    _verify_file(source / "LICENSE", SOURCE_LICENSE_BYTES, SOURCE_LICENSE_SHA256, "source license")
    if not (source / "src" / "python" / "midigpt" / "__init__.py").is_file():
        raise ConfigError("Pinned MIDI-GPT Python source is incomplete")


def verify_midigpt_assets(root: Path, *, variant: str, source_dir: Path,
                          checkpoint_path: Path) -> None:
    for configured in (root, source_dir, checkpoint_path):
        _reject_links(Path(os.path.abspath(configured.expanduser())))
    root = root.expanduser().resolve()
    source, checkpoint, manifest = canonical_paths(root, variant)
    if source_dir.expanduser().resolve() != source or checkpoint_path.expanduser().resolve() != checkpoint:
        raise ConfigError("MIDI-GPT automatic asset paths must select the canonical root")
    _verify_source(source)
    name, size, digest = CHECKPOINTS[variant]
    _verify_file(checkpoint, size, digest, f"{name} checkpoint")
    _verify_file(root / "notices" / "model-card-README.md", MODEL_CARD_BYTES,
                 MODEL_CARD_SHA256, "model card")
    _reject_links(Path(os.path.abspath(manifest)))
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("MIDI-GPT asset manifest is missing or invalid") from exc
    if payload != _manifest(root, variant):
        raise ConfigError("MIDI-GPT asset manifest does not match the pinned release")


def missing_midigpt_assets(root: Path, *, variant: str, source_dir: Path | None,
                           checkpoint_path: Path | None) -> list[str]:
    if variant not in CHECKPOINTS:
        return [f"unsupported variant: {variant}"]
    if source_dir is None or checkpoint_path is None:
        return ["source_dir/checkpoint_path"]
    try:
        verify_midigpt_assets(root, variant=variant, source_dir=source_dir,
                              checkpoint_path=checkpoint_path)
    except (ConfigError, OSError, subprocess.SubprocessError):
        return [MANIFEST_NAME, "source", CHECKPOINTS.get(variant, (variant,))[0]]
    return []


def _download(url: str, destination: Path, size: int, digest: str, label: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers: dict[str, str] = {}
    if url.startswith("https://huggingface.co/"):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token

                token = get_token()
            except Exception:
                token = None
        if token:
            headers["Authorization"] = f"Bearer {token.strip()}"
    request = urllib.request.Request(url, headers=headers)
    total = 0; actual = hashlib.sha256(); started = time.monotonic()
    with destination.open("xb") as output, urllib.request.urlopen(request, timeout=120) as response:
        while block := response.read(1024 * 1024):
            total += len(block)
            if total > size:
                raise ConfigError(f"Downloaded MIDI-GPT {label} exceeds its pinned size")
            if time.monotonic() - started > DOWNLOAD_DEADLINE_SECONDS:
                raise ConfigError(f"Downloaded MIDI-GPT {label} exceeded its time limit")
            output.write(block); actual.update(block)
        if time.monotonic() - started > DOWNLOAD_DEADLINE_SECONDS:
            raise ConfigError(f"Downloaded MIDI-GPT {label} exceeded its time limit")
    if total != size or actual.hexdigest() != digest:
        raise ConfigError(f"Downloaded MIDI-GPT {label} differs from the pinned release")


def provision_midigpt_assets(root: Path, *, variant: str, source_dir: Path,
                             checkpoint_path: Path) -> dict[str, str]:
    if variant not in CHECKPOINTS:
        raise ConfigError(f"Unsupported MIDI-GPT variant: {variant}")
    for configured in (root, source_dir, checkpoint_path):
        _reject_links(Path(os.path.abspath(configured.expanduser())))
    root = root.expanduser().resolve()
    source, checkpoint, manifest = canonical_paths(root, variant)
    if source_dir.expanduser().resolve() != source or checkpoint_path.expanduser().resolve() != checkpoint:
        raise ConfigError("Automatic MIDI-GPT provisioning only writes the canonical configured root")
    if root.exists():
        try:
            verify_midigpt_assets(root, variant=variant, source_dir=source, checkpoint_path=checkpoint)
            return {"root": str(root), "manifest": str(manifest)}
        except ConfigError as exc:
            raise ConfigError(f"Refusing to replace existing MIDI-GPT assets: {exc}") from exc
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.midigpt-{uuid.uuid4().hex}.tmp"
    created = False; staging_identity: tuple[int, int] | None = None; stage_nonce: str | None = None
    try:
        staging.mkdir(); created = True
        metadata = os.lstat(staging); staging_identity = (metadata.st_dev, metadata.st_ino)
        stage_nonce = uuid.uuid4().hex
        with (staging / ".arrietty-owned-stage").open("x", encoding="ascii") as marker:
            marker.write(stage_nonce)
        staged_source, staged_checkpoint, staged_manifest = canonical_paths(staging, variant)
        subprocess.run(["git", "clone", "--no-hardlinks", SOURCE_URL, str(staged_source)],
                       check=True, timeout=600)
        subprocess.run(["git", "-C", str(staged_source), "checkout", "--detach", SOURCE_COMMIT],
                       check=True, timeout=120)
        _verify_source(staged_source)
        name, size, digest = CHECKPOINTS[variant]
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{quote(name)}?download=true"
        _download(url, staged_checkpoint, size, digest, "checkpoint")
        _download(MODEL_CARD_URL, staging / "notices" / "model-card-README.md",
                  MODEL_CARD_BYTES, MODEL_CARD_SHA256, "model card")
        staged_manifest.write_text(json.dumps(_manifest(root, variant), sort_keys=True,
                                              separators=(",", ":")) + "\n", encoding="utf-8")
        _release_stage_marker(staging, staging_identity, stage_nonce)
        _rename_directory_noreplace(staging, root); created = False
        _remove_published_marker(root, staging_identity, stage_nonce)
        verify_midigpt_assets(root, variant=variant, source_dir=source, checkpoint_path=checkpoint)
        return {"root": str(root), "source": str(source), "checkpoint": str(checkpoint),
                "manifest": str(manifest)}
    finally:
        if created:
            _cleanup_owned_stage(staging, staging_identity, stage_nonce)


def provision_midigpt_from_local(root: Path, checkpoint: Path, *, variant: str,
                                 source_repository: Path | None = None) -> Path:
    """Create the verified layout from caller-owned checkpoint bytes."""
    if variant not in CHECKPOINTS:
        raise ConfigError(f"Unsupported MIDI-GPT variant: {variant}")
    for configured in (root, checkpoint):
        _reject_links(Path(os.path.abspath(configured.expanduser())))
    if source_repository is not None:
        _reject_links(Path(os.path.abspath(source_repository.expanduser())))
    root = root.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    name, size, digest = CHECKPOINTS[variant]
    _verify_file(checkpoint, size, digest, "checkpoint")
    if root.exists():
        raise ConfigError("MIDI-GPT local provision destination must be absent")
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.midigpt-local-{uuid.uuid4().hex}.tmp"
    created = False; staging_identity: tuple[int, int] | None = None; stage_nonce: str | None = None
    try:
        staging.mkdir(); created = True
        metadata = os.lstat(staging); staging_identity = (metadata.st_dev, metadata.st_ino)
        stage_nonce = uuid.uuid4().hex
        with (staging / ".arrietty-owned-stage").open("x", encoding="ascii") as marker:
            marker.write(stage_nonce)
        source, output, manifest = canonical_paths(staging, variant)
        repository = str(source_repository.expanduser().resolve(strict=True)) if source_repository else SOURCE_URL
        subprocess.run(["git", "clone", "--no-hardlinks", repository, str(source)],
                       check=True, timeout=600)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT],
                       check=True, timeout=120)
        _verify_source(source)
        output.parent.mkdir(parents=True); shutil.copyfile(checkpoint, output)
        _verify_file(output, size, digest, name)
        _download(MODEL_CARD_URL, staging / "notices" / "model-card-README.md",
                  MODEL_CARD_BYTES, MODEL_CARD_SHA256, "model card")
        manifest.write_text(json.dumps(_manifest(root, variant), sort_keys=True,
                                       separators=(",", ":")) + "\n", encoding="utf-8")
        _release_stage_marker(staging, staging_identity, stage_nonce)
        _rename_directory_noreplace(staging, root); created = False
        _remove_published_marker(root, staging_identity, stage_nonce)
        source, output, manifest = canonical_paths(root, variant)
        verify_midigpt_assets(root, variant=variant, source_dir=source, checkpoint_path=output)
        return manifest
    finally:
        if created:
            _cleanup_owned_stage(staging, staging_identity, stage_nonce)


def _owned_stage(path: Path, identity: tuple[int, int] | None, nonce: str | None) -> bool:
    """Return whether the path still carries this invocation's stage identity."""
    try:
        metadata = os.lstat(path)
        marker_metadata = os.lstat(path / ".arrietty-owned-stage")
    except FileNotFoundError:
        return False
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    marker_attributes = int(getattr(marker_metadata, "st_file_attributes", 0))
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    try:
        marker_value = (path / ".arrietty-owned-stage").read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return False
    return bool(
        identity is not None and nonce is not None
        and (metadata.st_dev, metadata.st_ino) == identity
        and stat.S_ISDIR(metadata.st_mode) and not stat.S_ISLNK(metadata.st_mode)
        and not attributes & reparse
        and stat.S_ISREG(marker_metadata.st_mode) and not stat.S_ISLNK(marker_metadata.st_mode)
        and not marker_attributes & reparse and marker_value == nonce
    )


def _release_stage_marker(path: Path, identity: tuple[int, int] | None, nonce: str | None) -> None:
    if not _owned_stage(path, identity, nonce):
        raise ConfigError(f"MIDI-GPT staging ownership changed before publication: {path}")


def _remove_published_marker(path: Path, identity: tuple[int, int] | None, nonce: str | None) -> None:
    if not _owned_stage(path, identity, nonce):
        raise ConfigError(f"MIDI-GPT published asset identity changed: {path}")
    (path / ".arrietty-owned-stage").unlink()


def _cleanup_owned_stage(path: Path, identity: tuple[int, int] | None, nonce: str | None) -> None:
    """Delete only the same plain directory this invocation created."""
    if not path.exists() and not path.is_symlink():
        return
    if not _owned_stage(path, identity, nonce):
        raise ConfigError(f"Refusing to remove replaced MIDI-GPT staging path: {path}")
    shutil.rmtree(path)


def verify_installed_midigpt(source: Path) -> Path:
    """Bind the installed native package to the independently verified checkout."""
    _verify_source(source)
    try:
        distribution = importlib.metadata.distribution("midigpt")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ConfigError("Installed MIDI-GPT distribution is missing") from exc
    if distribution.version != PACKAGE_VERSION:
        raise ConfigError("Installed MIDI-GPT version differs from the pinned release")
    try:
        direct = json.loads(distribution.read_text("direct_url.json") or "null")
    except ValueError as exc:
        raise ConfigError("Installed MIDI-GPT PEP 610 provenance is malformed") from exc
    expected = {"url": SOURCE_URL, "vcs_info": {"commit_id": SOURCE_COMMIT,
                "requested_revision": SOURCE_COMMIT, "vcs": "git"}}
    if not isinstance(direct, dict) or direct != expected:
        raise ConfigError("Installed MIDI-GPT lacks exact non-editable PEP 610 provenance")
    files = list(distribution.files or ())
    record_item = next((item for item in files if str(item).endswith(".dist-info/RECORD")), None)
    if record_item is None:
        raise ConfigError("Installed MIDI-GPT RECORD is missing")
    record_path = Path(distribution.locate_file(record_item)).resolve()
    parsed = list(csv.reader(record_path.open(encoding="utf-8", newline="")))
    if any(len(row) != 3 or not row[0] for row in parsed):
        raise ConfigError("Installed MIDI-GPT RECORD has malformed rows")
    if len({row[0] for row in parsed}) != len(parsed):
        raise ConfigError("Installed MIDI-GPT RECORD has duplicate paths")
    rows = {row[0].replace("\\", "/"): row for row in parsed}
    dist_root = Path(distribution.locate_file(".")).resolve()
    package_root = (dist_root / "midigpt").resolve()
    expected_entry_points = {
        "midigpt-http": "midigpt.http.server:main",
        "midigpt-listen": "midigpt.osc.listen:main",
        "midigpt-server": "midigpt.osc.server:main",
    }
    actual_entry_points = {
        entry.name: entry.value for entry in distribution.entry_points
        if entry.group == "console_scripts"
    }
    if actual_entry_points != expected_entry_points:
        raise ConfigError("Installed MIDI-GPT console entry points differ from the pinned release")
    console_seen: set[str] = set()
    installed: dict[str, Path] = {}
    core_paths: list[Path] = []
    for item in files:
        normalized = str(item).replace("\\", "/")
        pure = Path(normalized)
        console_name = pure.name
        console_base = console_name.removesuffix(".exe").removesuffix("-script.py")
        scripts_dir_lexical = Path(os.path.abspath(sysconfig.get_path("scripts")))
        expected_row = os.path.relpath(scripts_dir_lexical / console_name, dist_root).replace("\\", "/")
        is_console = console_base in expected_entry_points and normalized == expected_row
        if is_console:
            lexical_path = Path(os.path.abspath(distribution.locate_file(item)))
            _reject_links(lexical_path)
            path = lexical_path.resolve()
            expected_path = (scripts_dir_lexical / console_name).resolve()
            row = rows.get(normalized)
            if path != expected_path or row is None or not row[1].startswith("sha256=") or not row[2].isdigit():
                raise ConfigError("Installed MIDI-GPT console script identity is incomplete")
            try:
                encoded = row[1][7:]
                expected_hash = base64.b64decode(
                    encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True,
                ).hex()
            except (ValueError, TypeError) as exc:
                raise ConfigError("Installed MIDI-GPT console script hash is malformed") from exc
            if not path.is_file() or path.stat().st_size != int(row[2]) or _sha256(path) != expected_hash:
                raise ConfigError("Installed MIDI-GPT console script differs from its RECORD entry")
            console_seen.add(console_base)
            continue
        if pure.is_absolute() or pure.drive or ".." in pure.parts:
            raise ConfigError("Installed MIDI-GPT distribution contains an unsafe path")
        if normalized.startswith("midigpt/") and normalized.endswith(".py"):
            installed[normalized.removeprefix("midigpt/")] = Path(distribution.locate_file(item)).resolve()
        if (normalized.startswith("midigpt/") and Path(normalized).name.startswith("_core")
                and any(normalized.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)):
            core_paths.append(Path(distribution.locate_file(item)).resolve())
        if normalized.startswith("midigpt/"):
            if "__pycache__" in pure.parts and normalized.endswith(".pyc"):
                continue
            row = rows.get(normalized)
            path = Path(distribution.locate_file(item)).resolve()
            try:
                path.relative_to(package_root)
            except ValueError as exc:
                raise ConfigError("Installed MIDI-GPT file escapes its package root") from exc
            _reject_links(Path(os.path.abspath(distribution.locate_file(item))))
            if row is None or not row[1].startswith("sha256=") or not row[2].isdigit():
                raise ConfigError("Installed MIDI-GPT RECORD identity is incomplete")
            try:
                encoded = row[1][7:]
                expected_hash = base64.b64decode(
                    encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True,
                ).hex()
            except (ValueError, TypeError) as exc:
                raise ConfigError("Installed MIDI-GPT RECORD hash is malformed") from exc
            if not path.is_file() or path.stat().st_size != int(row[2]) or _sha256(path) != expected_hash:
                raise ConfigError("Installed MIDI-GPT RECORD hash differs from installed bytes")
    source_root = source.resolve() / "src" / "python" / "midigpt"
    # The pinned upstream wheel contract explicitly excludes midigpt/osc/studio*.
    # Bind every other Python module byte-for-byte to the verified checkout.
    expected_sources = {
        relative.as_posix(): path
        for path in source_root.rglob("*.py")
        if not (relative := path.relative_to(source_root)).as_posix().startswith("osc/studio")
    }
    if "__init__.py" not in expected_sources or set(installed) != set(expected_sources) or len(core_paths) != 1:
        raise ConfigError("Installed MIDI-GPT package inventory differs from pinned source")
    if console_seen != set(expected_entry_points):
        raise ConfigError("Installed MIDI-GPT console script inventory differs from pinned entry points")
    for name, path in installed.items():
        if _sha256(path) != _sha256(expected_sources[name]):
            raise ConfigError(f"Installed MIDI-GPT module differs from pinned source: {name}")
    installed_init = Path(distribution.locate_file("midigpt/__init__.py")).resolve()
    package = importlib.import_module("midigpt")
    core = importlib.import_module("midigpt._core")
    if Path(package.__file__).resolve() != installed_init or Path(core.__file__).resolve() != core_paths[0]:
        raise ConfigError("Imported MIDI-GPT modules do not originate from the verified distribution")
    return installed_init
