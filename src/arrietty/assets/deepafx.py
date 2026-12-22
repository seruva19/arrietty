"""Pinned automatic provisioning for the DeepAFx-ST Jamendo release."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
import uuid
from pathlib import Path

from arrietty.backend_environments import _rename_directory_noreplace
from arrietty.config_base import ConfigError

SOURCE_URL = "https://github.com/adobe-research/DeepAFx-ST.git"
SOURCE_COMMIT = "d27f7a9fc0601b1247606e9018a7ca3f7bf37f6b"
ARCHIVE_URL = "https://github.com/adobe-research/DeepAFx-ST/releases/download/v0.1.0/checkpoints_and_examples.tar.gz"
ARCHIVE_BYTES = 1_092_031_781
ARCHIVE_SHA256 = "0e16a09d1b1c87130e0c8a48ff4a2de8123384c03d2a0e54d9445f97119fd3e7"
CHECKPOINT_MEMBER = (
    "checkpoints/style/jamendo/autodiff/lightning_logs/version_0/checkpoints/"
    "epoch=362-step=1210241-val-jamendo-autodiff.ckpt"
)
LICENSE_MEMBER = "checkpoints/LICENSE"
CHECKPOINT_NAME = "epoch=362-step=1210241-val-jamendo-autodiff.ckpt"
CHECKPOINT_BYTES = 39_438_521
CHECKPOINT_SHA256 = "ac495c725982098046440aef7eb8b2d8401bd4519959a9fd33713c0bed19f143"
MANIFEST_NAME = "asset-manifest.json"
TERMS = "Adobe Research License; noncommercial research only"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, size: int, sha256: str, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ConfigError(f"Missing pinned DeepAFx-ST {label}: {path}")
    if path.stat().st_size != size or _sha256(path) != sha256:
        raise ConfigError(f"DeepAFx-ST {label} differs from the pinned release: {path}")


def _paths(root: Path) -> tuple[Path, Path, Path, Path]:
    return root / "source", root / CHECKPOINT_NAME, root / MANIFEST_NAME, root / "LICENSE"


def _manifest_payload() -> dict[str, object]:
    return {
        "source_commit": SOURCE_COMMIT,
        "checkpoint": {"filename": CHECKPOINT_NAME, "size": CHECKPOINT_BYTES,
                       "sha256": CHECKPOINT_SHA256},
        "source_url": SOURCE_URL,
        "release_url": ARCHIVE_URL,
        "archive": {"size": ARCHIVE_BYTES, "sha256": ARCHIVE_SHA256},
        "terms": TERMS,
    }


def _source_revision(source: Path) -> None:
    if source.is_symlink() or not (source / ".git").is_dir():
        raise ConfigError("Pinned DeepAFx-ST source checkout is incomplete")
    for relative in ("deepafx_st/system.py", "LICENSE"):
        path = source / relative
        if path.is_symlink() or not path.is_file():
            raise ConfigError(f"Pinned DeepAFx-ST source file is missing or unsafe: {relative}")
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
        capture_output=True, check=True, timeout=120,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        text=True, capture_output=True, check=True, timeout=120,
    ).stdout.strip()
    if revision != SOURCE_COMMIT or status:
        raise ConfigError("DeepAFx-ST source revision or tracked files differ from the pinned release")


def verify_deepafx_assets(
    root: Path, *, source_path: Path, checkpoint_path: Path, asset_manifest: Path,
) -> None:
    if Path(root).expanduser().is_symlink():
        raise ConfigError("DeepAFx-ST provision root must not be a symlink")
    if Path(source_path).expanduser().is_symlink() or Path(checkpoint_path).expanduser().is_symlink():
        raise ConfigError("DeepAFx-ST source and checkpoint paths must not be symlinks")
    if Path(asset_manifest).expanduser().is_symlink():
        raise ConfigError("DeepAFx-ST asset manifest must be a regular file")
    root = root.expanduser().resolve()
    expected_source, expected_checkpoint, expected_manifest, license_path = _paths(root)
    if (source_path.expanduser().resolve(), checkpoint_path.expanduser().resolve(),
            asset_manifest.expanduser().resolve()) != (
                expected_source, expected_checkpoint, expected_manifest,
            ):
        raise ConfigError("DeepAFx-ST asset paths must select the canonical provision root")
    _source_revision(expected_source)
    _verify_file(expected_checkpoint, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
    if license_path.is_symlink() or not license_path.is_file():
        raise ConfigError("Pinned DeepAFx-ST release license is missing")
    if license_path.read_bytes().replace(b"\r\n", b"\n") != (
        expected_source / "LICENSE"
    ).read_bytes().replace(b"\r\n", b"\n"):
        raise ConfigError("DeepAFx-ST checkpoint and source license texts differ")
    try:
        manifest = json.loads(expected_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("DeepAFx-ST asset manifest is missing or invalid") from exc
    if manifest != _manifest_payload():
        raise ConfigError("DeepAFx-ST asset manifest does not match the pinned release")


def missing_deepafx_assets(
    root: Path, *, source_path: Path | None, checkpoint_path: Path | None,
    asset_manifest: Path | None,
) -> list[str]:
    if source_path is None or checkpoint_path is None or asset_manifest is None:
        return ["source_path/checkpoint_path/asset_manifest"]
    try:
        verify_deepafx_assets(root, source_path=source_path, checkpoint_path=checkpoint_path,
                              asset_manifest=asset_manifest)
    except (ConfigError, OSError, subprocess.SubprocessError):
        return ["source", CHECKPOINT_NAME, MANIFEST_NAME, "LICENSE"]
    return []


def _download(url: str, destination: Path, expected_size: int) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("xb") as output:
        total = 0
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            total += len(block)
            if total > expected_size:
                raise ConfigError("DeepAFx-ST release archive exceeds its pinned size")
            output.write(block)
    if total != expected_size:
        raise ConfigError("DeepAFx-ST release archive size differs from the pinned release")


def _extract_release(archive: Path, root: Path) -> None:
    _, checkpoint, _, license_path = _paths(root)
    with tarfile.open(archive, "r:gz") as bundle:
        for member_name, destination in (
            (CHECKPOINT_MEMBER, checkpoint), (LICENSE_MEMBER, license_path),
        ):
            try:
                member = bundle.getmember(member_name)
            except KeyError as exc:
                raise ConfigError(f"Pinned DeepAFx-ST archive member is missing: {member_name}") from exc
            if not member.isfile():
                raise ConfigError(f"Pinned DeepAFx-ST archive member is not a regular file: {member_name}")
            if member_name == CHECKPOINT_MEMBER and member.size != CHECKPOINT_BYTES:
                raise ConfigError("Pinned DeepAFx-ST checkpoint member has an unexpected size")
            stream = bundle.extractfile(member)
            if stream is None:
                raise ConfigError(f"Pinned DeepAFx-ST archive member has no data: {member_name}")
            with stream, destination.open("xb") as output:
                shutil.copyfileobj(stream, output, length=1 << 20)


def provision_deepafx_assets(
    root: Path, *, source_path: Path, checkpoint_path: Path, asset_manifest: Path,
) -> dict[str, str]:
    if Path(root).expanduser().is_symlink():
        raise ConfigError("DeepAFx-ST provision root must not be a symlink")
    root = root.expanduser().resolve()
    expected_source, expected_checkpoint, expected_manifest, expected_license = _paths(root)
    requested = tuple(Path(value).expanduser().resolve() for value in
                      (source_path, checkpoint_path, asset_manifest))
    if requested != (expected_source, expected_checkpoint, expected_manifest):
        raise ConfigError("Automatic DeepAFx-ST provisioning only writes the canonical configured root")
    if root.exists():
        try:
            verify_deepafx_assets(root, source_path=expected_source,
                                  checkpoint_path=expected_checkpoint,
                                  asset_manifest=expected_manifest)
            return {"root": str(root), "manifest": str(expected_manifest)}
        except ConfigError as exc:
            raise ConfigError(f"Refusing to replace existing DeepAFx-ST assets: {exc}") from exc
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / f".{root.name}.deepafx-st-{uuid.uuid4().hex}.tmp"
    archive = staging / "release.tar.gz"
    try:
        staging.mkdir()
        source, checkpoint, manifest, license_path = _paths(staging)
        subprocess.run(["git", "clone", "--no-hardlinks", SOURCE_URL, str(source)],
                       check=True, timeout=600)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT],
                       check=True, timeout=120)
        _source_revision(source)
        _download(ARCHIVE_URL, archive, ARCHIVE_BYTES)
        _verify_file(archive, ARCHIVE_BYTES, ARCHIVE_SHA256, "release archive")
        _extract_release(archive, staging)
        _verify_file(checkpoint, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
        if license_path.read_bytes().replace(b"\r\n", b"\n") != (
            source / "LICENSE"
        ).read_bytes().replace(b"\r\n", b"\n"):
            raise ConfigError("DeepAFx-ST checkpoint and source license texts differ")
        archive.unlink()
        manifest.write_text(json.dumps(_manifest_payload(), sort_keys=True,
                                       separators=(",", ":")) + "\n", encoding="utf-8")
        _rename_directory_noreplace(staging, root)
        verify_deepafx_assets(root, source_path=expected_source,
                              checkpoint_path=expected_checkpoint,
                              asset_manifest=expected_manifest)
        return {"root": str(root), "source": str(expected_source),
                "checkpoint": str(expected_checkpoint), "manifest": str(expected_manifest),
                "license": str(expected_license)}
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def provision_deepafx_from_local(
    destination: Path, archive: Path, *, source_repository: Path | None = None,
) -> Path:
    if Path(destination).expanduser().is_symlink():
        raise ValueError("Destination must not be a symlink")
    destination = destination.expanduser().resolve()
    archive = archive.expanduser().resolve(strict=True)
    _verify_file(archive, ARCHIVE_BYTES, ARCHIVE_SHA256, "release archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.deepafx-st-local-{uuid.uuid4().hex}.tmp"
    try:
        staging.mkdir()
        source, checkpoint, manifest, license_path = _paths(staging)
        repository = str(source_repository.resolve(strict=True)) if source_repository else SOURCE_URL
        subprocess.run(["git", "clone", "--no-hardlinks", repository, str(source)],
                       check=True, timeout=600)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT],
                       check=True, timeout=120)
        _source_revision(source)
        _extract_release(archive, staging)
        _verify_file(checkpoint, CHECKPOINT_BYTES, CHECKPOINT_SHA256, "checkpoint")
        if license_path.read_bytes().replace(b"\r\n", b"\n") != (
            source / "LICENSE"
        ).read_bytes().replace(b"\r\n", b"\n"):
            raise ConfigError("DeepAFx-ST checkpoint and source license texts differ")
        manifest.write_text(json.dumps(_manifest_payload(), sort_keys=True,
                                       separators=(",", ":")) + "\n", encoding="utf-8")
        _rename_directory_noreplace(staging, destination)
        source, checkpoint, manifest, _ = _paths(destination)
        verify_deepafx_assets(destination, source_path=source,
                              checkpoint_path=checkpoint, asset_manifest=manifest)
        return manifest
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
