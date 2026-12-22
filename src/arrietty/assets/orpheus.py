"""Exact checkpoint provisioning for the Orpheus Music Transformer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import uuid

from huggingface_hub import hf_hub_download

from arrietty.assets.musicgen_style import _rename_noreplace

REPO_ID = "asigalov61/Orpheus-Music-Transformer"
REVISION = "568421b1d9064f0abe9b0b95467a30e585644714"
PROVENANCE_FILE = "PROVENANCE.json"
PROVENANCE_FORMAT = "arrietty-orpheus-assets-v1"
TERMS = "Apache-2.0"
# These hashes bind the notices shipped in this repository. They do not replace
# or make additional claims about the upstream model card.
TERMS_EVIDENCE = {
    "upstream_notice_sha256": "3f5df20f0c865879e7c7d28318a34d9c4cb68332c17de4ab89b7a776d5e2e0ed",
    "tmidix_license_sha256": "51aafd783f0692c58b1565fc616a890e8f2e22cb4f1f56ade7c8e74bf1440d9c",
    "x_transformers_license_sha256": "02cf6ed7df17f94fafa61e67a089ee51faac006db35ffa173c70e6763c253cf6",
}

# (filename, bytes, sha256), from the LFS pointers at REVISION.
CHECKPOINTS = {
    "orpheus-medium": (
        "Orpheus_Music_Transformer_Trained_Model_128497_steps_0.6934_loss_0.7927_acc.pth",
        1_919_471_570,
        "e7a6ba8460dc47dc8cd2bca0baf8af426c3f40a0fd516a061c6d09bf0964ca72",
    ),
    "orpheus-large": (
        "Orpheus_Music_Transformer_Large_Trained_Model_43860_steps_0.6682_loss_0.8054_acc.pth",
        2_993_708_765,
        "370c6c471c1df310da3e2db2ac23828e9028b69c52691636c981be85f6c9f94f",
    ),
}

REPOS = {variant: (REPO_ID, REVISION) for variant in CHECKPOINTS}
VARIANT_DIRS = {variant: variant for variant in CHECKPOINTS}


def _spec(variant: str) -> tuple[str, int, str]:
    try:
        return CHECKPOINTS[variant]
    except KeyError as exc:
        raise ValueError(f"Unknown Orpheus variant: {variant}") from exc


def variant_dir(root: Path, variant: str) -> Path:
    _spec(variant)
    return Path(root) / VARIANT_DIRS[variant]


def checkpoint_path(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / _spec(variant)[0]


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction and junction():
        return True
    try:
        return bool(
            os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
    except (AttributeError, OSError):
        return False


def _assert_ancestors_unlinked(path: Path) -> None:
    absolute = path.absolute()
    for candidate in (absolute, *absolute.parents):
        if _is_link(candidate):
            raise RuntimeError(f"Orpheus asset path is linked: {candidate}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_file(path: Path, size: int, digest: str) -> bool:
    return (
        path.is_file()
        and not _is_link(path)
        and path.stat().st_size == size
        and _sha256(path) == digest
    )


def _expected_provenance(variant: str, nonce: str) -> dict[str, object]:
    filename, size, digest = _spec(variant)
    return {
        "format": PROVENANCE_FORMAT,
        "publication_nonce": nonce,
        "variant": variant,
        "repo_id": REPO_ID,
        "revision": REVISION,
        "checkpoint": filename,
        "bytes": size,
        "sha256": digest,
        "terms": TERMS,
        "terms_evidence": TERMS_EVIDENCE,
    }


def _read_provenance(path: Path) -> dict[str, object]:
    if not path.is_file() or _is_link(path):
        raise RuntimeError("Orpheus provenance is missing or linked")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Orpheus provenance is unreadable") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Orpheus provenance is not an object")
    return payload


def _open_stage_handle(stage: Path) -> int | None:
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if directory_flag is None:
        return None
    flags = os.O_RDONLY | directory_flag
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    return os.open(stage, flags)


def _same_stage(
    stage: Path, identity: tuple[int, int], handle: int | None
) -> bool:
    try:
        current = os.lstat(stage)
    except OSError:
        return False
    if handle is not None:
        try:
            opened = os.fstat(handle)
        except OSError:
            return False
        if (opened.st_dev, opened.st_ino) != identity:
            return False
    return ((current.st_dev, current.st_ino) == identity
            and not _is_link(stage) and stage.is_dir())


def _verify_staged_release(
    stage: Path, variant: str, nonce: str,
    identity: tuple[int, int], handle: int | None,
) -> None:
    if not _same_stage(stage, identity, handle):
        raise RuntimeError("Orpheus staging directory was replaced before publication")
    filename, size, digest = _spec(variant)
    if {path.name for path in stage.iterdir()} != {filename, PROVENANCE_FILE}:
        raise RuntimeError("Orpheus staging inventory changed before publication")
    if not _valid_file(stage / filename, size, digest):
        raise RuntimeError("Orpheus staged checkpoint changed before publication")
    if _read_provenance(stage / PROVENANCE_FILE) != _expected_provenance(
        variant, nonce
    ):
        raise RuntimeError("Orpheus staging provenance changed before publication")
    if not _same_stage(stage, identity, handle):
        raise RuntimeError("Orpheus staging directory was replaced before publication")


def verify_orpheus_checkpoint(root: Path, variant: str) -> Path:
    """Return the exact published checkpoint or fail closed."""
    target = variant_dir(root, variant).absolute()
    _assert_ancestors_unlinked(target)
    if not target.is_dir() or _is_link(target):
        raise RuntimeError(f"Orpheus asset directory is unavailable: {target}")

    filename, size, digest = _spec(variant)
    checkpoint = target / filename
    if not _valid_file(checkpoint, size, digest):
        raise RuntimeError(
            f"Orpheus checkpoint failed pinned identity verification: {filename}"
        )

    provenance = _read_provenance(target / PROVENANCE_FILE)
    nonce = provenance.get("publication_nonce")
    if (
        not isinstance(nonce, str)
        or len(nonce) != 32
        or any(char not in "0123456789abcdef" for char in nonce)
    ):
        raise RuntimeError("Orpheus provenance has an invalid publication nonce")
    if provenance != _expected_provenance(variant, nonce):
        raise RuntimeError("Orpheus provenance does not match the pinned release")

    unexpected = {path.name for path in target.iterdir()} - {
        filename,
        PROVENANCE_FILE,
    }
    if unexpected:
        raise RuntimeError(
            "Orpheus asset directory contains unexpected entries: "
            + ", ".join(sorted(unexpected))
        )
    return checkpoint


def missing_orpheus_checkpoints(root: Path, variant: str) -> list[str]:
    filename, _, _ = _spec(variant)
    try:
        verify_orpheus_checkpoint(root, variant)
    except RuntimeError:
        return [f"{variant}/{filename}", f"{variant}/{PROVENANCE_FILE}"]
    return []


def download_orpheus_checkpoints(root: Path, variant: str) -> dict[str, str]:
    filename, size, digest = _spec(variant)
    target = variant_dir(root, variant).absolute()
    _assert_ancestors_unlinked(target)
    if target.exists() or _is_link(target):
        verify_orpheus_checkpoint(root, variant)
        return {
            "variant_dir": str(target),
            "repo_id": REPO_ID,
            "revision": REVISION,
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    _assert_ancestors_unlinked(target.parent)
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    stage_handle = None
    marker = stage / PROVENANCE_FILE
    try:
        stage_handle = _open_stage_handle(stage)
        marker.write_text(
            json.dumps({"publication_nonce": nonce, "state": "staging"}) + "\n",
            encoding="utf-8",
        )
        returned = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                revision=REVISION,
                filename=filename,
                repo_type="model",
            )
        )
        try:
            cached = returned.resolve(strict=True)
        except OSError as exc:
            raise RuntimeError(
                f"Pinned Orpheus cache path is invalid: {filename}"
            ) from exc
        if not _valid_file(cached, size, digest):
            raise RuntimeError(f"Pinned Orpheus download mismatch: {filename}")

        output = stage / filename
        with cached.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination, 4 << 20)
            destination.flush()
            os.fsync(destination.fileno())
        if not _valid_file(output, size, digest):
            raise RuntimeError(f"Copied Orpheus checkpoint mismatch: {filename}")

        marker.write_text(
            json.dumps(
                _expected_provenance(variant, nonce), indent=2, sort_keys=True
            )
            + "\n",
            encoding="utf-8",
        )
        # Recheck both the path and the exact staged object after external I/O.
        _assert_ancestors_unlinked(target)
        if target.exists() or _is_link(target):
            raise FileExistsError(target)
        _verify_staged_release(stage, variant, nonce, identity, stage_handle)
        _rename_noreplace(stage, target)
        verify_orpheus_checkpoint(root, variant)
    finally:
        if stage.exists() or _is_link(stage):
            same_identity = _same_stage(stage, identity, stage_handle)
            owned = False
            if same_identity:
                try:
                    owned = (
                        _read_provenance(marker).get("publication_nonce") == nonce
                    )
                except RuntimeError:
                    pass
            if not owned and same_identity:
                try:
                    owned = all(path == marker for path in stage.iterdir())
                except OSError:
                    pass
            if not owned:
                if sys.exc_info()[0] is None:
                    raise RuntimeError(
                        f"Refusing to remove unowned Orpheus staging path: {stage}"
                    )
                # Preserve the active acquisition/publication failure. The path
                # is deliberately left untouched when ownership is uncertain.
            else:
                shutil.rmtree(stage)
        if stage_handle is not None:
            os.close(stage_handle)
    return {"variant_dir": str(target), "repo_id": REPO_ID, "revision": REVISION}
