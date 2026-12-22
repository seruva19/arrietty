"""Pinned automatic provisioning for the Ultimate Drums 4L V4 release."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote

from arrietty.config_base import ConfigError
from arrietty.backend_environments import _rename_directory_noreplace
from arrietty.configs.ultimate_drums import (
    CHECKPOINT_BYTES, CHECKPOINT_FILENAME, CHECKPOINT_REVISION,
    CHECKPOINT_SHA256, MODEL_VARIANT, SOURCE_REVISION,
)

SOURCE_URL = "https://github.com/asigalov61/Ultimate-Drums-Transformer.git"
MODEL_REPO = "asigalov61/Ultimate-Drums-Transformer"
MODEL_URL = (
    f"https://huggingface.co/{MODEL_REPO}/resolve/{CHECKPOINT_REVISION}/"
    f"{quote(CHECKPOINT_FILENAME)}?download=true"
)
SOURCE_LICENSE = "Apache-2.0"
SOURCE_LICENSE_BYTES = 11357
SOURCE_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
MANIFEST_NAME = "ultimate-drums-assets.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path, size: int, sha256: str, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"Missing pinned Ultimate Drums {label}: {path}")
    if path.stat().st_size != size or _sha256(path) != sha256:
        raise ConfigError(f"Ultimate Drums {label} differs from the pinned release: {path}")


def _paths(root: Path) -> tuple[Path, Path, Path]:
    return root / "source", root / "assets" / CHECKPOINT_FILENAME, root / MANIFEST_NAME


def verify_ultimate_drums_assets(root: Path, *, source_dir: Path, checkpoint_path: Path) -> None:
    root, source_dir, checkpoint_path = root.resolve(), source_dir.resolve(), checkpoint_path.resolve()
    asset_root = source_dir
    expected_source, expected_checkpoint, manifest = _paths(asset_root)
    source = expected_source
    if not (source / ".git").is_dir():
        raise ConfigError(f"Missing pinned Ultimate Drums source checkout: {source}")
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != SOURCE_REVISION:
        raise ConfigError("Ultimate Drums source revision differs from the pinned release")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip():
        raise ConfigError("Pinned Ultimate Drums source has modified tracked files")
    for filename in ("TMIDIX.py", "x_transformer_1_23_2.py"):
        if not (source / filename).is_file():
            raise ConfigError(f"Pinned Ultimate Drums source file is missing: {filename}")
    _verify(source / "LICENSE", SOURCE_LICENSE_BYTES, SOURCE_LICENSE_SHA256, "source license")
    _verify(checkpoint_path, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
    if checkpoint_path != expected_checkpoint:
        raise ConfigError("Ultimate Drums checkpoint_path must select the pinned checkpoint under source_dir")
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Ultimate Drums asset manifest is missing or invalid: {manifest}") from exc
    expected = _manifest_payload(asset_root)
    if payload != expected:
        raise ConfigError("Ultimate Drums asset manifest does not match the pinned release")


def missing_ultimate_drums_assets(root: Path, *, source_dir: Path | None, checkpoint_path: Path | None) -> list[str]:
    if source_dir is None or checkpoint_path is None:
        return ["source_dir/checkpoint_path"]
    try:
        verify_ultimate_drums_assets(root, source_dir=source_dir, checkpoint_path=checkpoint_path)
    except (ConfigError, OSError, subprocess.SubprocessError):
        return [MANIFEST_NAME, "source", CHECKPOINT_FILENAME]
    return []


def provision_ultimate_drums_assets(root: Path, *, source_dir: Path, checkpoint_path: Path) -> dict[str, str]:
    root = root.expanduser().resolve()
    expected_source, expected_checkpoint, manifest = _paths(root)
    requested_source = source_dir.expanduser().resolve()
    requested_checkpoint = checkpoint_path.expanduser().resolve()
    if requested_source != root or requested_checkpoint != expected_checkpoint:
        raise ConfigError("Automatic Ultimate Drums provisioning only writes the canonical configured provision root")
    if root.exists():
        try:
            verify_ultimate_drums_assets(root, source_dir=requested_source, checkpoint_path=requested_checkpoint)
            return {"root": str(root), "manifest": str(manifest)}
        except ConfigError as exc:
            raise ConfigError(f"Refusing to replace existing Ultimate Drums assets: {exc}") from exc
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.ultimate-drums-{uuid.uuid4().hex}.tmp"
    try:
        staging.mkdir()
        source, checkpoint, staged_manifest = _paths(staging)
        subprocess.run(["git", "clone", "--no-hardlinks", SOURCE_URL, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_REVISION], check=True)
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != SOURCE_REVISION:
            raise ConfigError("Ultimate Drums source revision differs from the pinned release")
        if subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
        ).strip():
            raise ConfigError("Pinned Ultimate Drums source has modified tracked files")
        for filename in ("TMIDIX.py", "x_transformer_1_23_2.py"):
            if not (source / filename).is_file():
                raise ConfigError(f"Pinned Ultimate Drums source file is missing: {filename}")
        _verify(source / "LICENSE", SOURCE_LICENSE_BYTES, SOURCE_LICENSE_SHA256, "source license")
        checkpoint.parent.mkdir()
        urllib.request.urlretrieve(MODEL_URL, checkpoint)
        _verify(checkpoint, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
        staged_manifest.write_text(json.dumps(_manifest_payload(root), indent=2) + "\n", encoding="utf-8")
        _rename_directory_noreplace(staging, root)
        verify_ultimate_drums_assets(root, source_dir=requested_source, checkpoint_path=requested_checkpoint)
        return {"root": str(root), "source": str(expected_source),
                "checkpoint": str(expected_checkpoint), "manifest": str(manifest)}
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def provision_ultimate_drums_from_local(
    destination: Path, checkpoint: Path, *, source_repository: Path | None = None,
) -> Path:
    """Build the verified layout from caller-owned release bytes."""
    destination, checkpoint = destination.resolve(), checkpoint.resolve(strict=True)
    _verify(checkpoint, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Destination must be a new empty task directory")
    if destination == checkpoint or destination in checkpoint.parents:
        raise ValueError("Checkpoint must be outside the provisioning destination")
    destination.mkdir(parents=True, exist_ok=True)
    try:
        source, output, manifest = _paths(destination)
        repository = str(source_repository.resolve(strict=True)) if source_repository else SOURCE_URL
        subprocess.run(["git", "clone", "--no-hardlinks", repository, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_REVISION], check=True)
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != SOURCE_REVISION:
            raise ValueError("Source revision does not match the pinned commit")
        if not (source / ".git").is_dir():
            raise ValueError("Pinned Ultimate Drums source checkout is missing Git metadata")
        if subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
        ).strip():
            raise ValueError("Pinned Ultimate Drums source has modified tracked files")
        for filename in ("TMIDIX.py", "x_transformer_1_23_2.py"):
            if not (source / filename).is_file():
                raise ValueError(f"Pinned Ultimate Drums source file is missing: {filename}")
        _verify(source / "LICENSE", SOURCE_LICENSE_BYTES, SOURCE_LICENSE_SHA256, "source license")
        output.parent.mkdir()
        shutil.copyfile(checkpoint, output)
        _verify(output, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
        manifest.write_text(json.dumps(_manifest_payload(destination), indent=2) + "\n", encoding="utf-8")
        return manifest
    except BaseException:
        if destination.exists():
            shutil.rmtree(destination)
        raise


def _manifest_payload(root: Path) -> dict[str, object]:
    source, checkpoint, _ = _paths(root.resolve())
    return {
        "format_version": 1,
        "variant": MODEL_VARIANT,
        "source_url": SOURCE_URL,
        "source_commit": SOURCE_REVISION,
        "source_path": str(source),
        "checkpoint": {"repo_id": MODEL_REPO, "revision": CHECKPOINT_REVISION,
                       "name": CHECKPOINT_FILENAME, "path": str(checkpoint),
                       "size": CHECKPOINT_BYTES, "sha256": CHECKPOINT_SHA256},
        "license": {"source": SOURCE_LICENSE, "model": SOURCE_LICENSE,
                    "source_file": "source/LICENSE", "source_license_bytes": SOURCE_LICENSE_BYTES,
                    "source_license_sha256": SOURCE_LICENSE_SHA256},
    }
