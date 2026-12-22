"""Exact, ownership-safe assets for the released MusicGen Stereo checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrietty.assets.musicgen_style import _rename_noreplace

VARIANT = "musicgen-stereo-small"
REPO_ID = "facebook/musicgen-stereo-small"
REVISION = "3a110c0092820d470372c880c5ea06ce21a78ddd"
TERMS = "cc-by-nc-4.0"
README_SHA256 = "21df01d867dad02b7b2d449aae81c68fc69afd17b26ed0de52a4b313fa9d99e6"
PROVENANCE_FILE = "arrietty-musicgen-stereo-assets.json"
FILE_PINS = {
    "README.md": (14044, README_SHA256),
    "config.json": (7747, "3da474a14e5a002816462ff8e75b6c71392ce6acf36bdca0983f85d63fcd366d"),
    "generation_config.json": (224, "0899bfea42953ac868181ba908bad55a3d7eedee96d686b6258269beb26b524c"),
    "model.safetensors": (1215815916, "0130758fdb8e4fda25f813b5f2301da70b197fef8ce7d92b6e8b97489ec745de"),
    "preprocessor_config.json": (275, "247807c6fc8025b6c2bce9c45b414d33fee91092e6ebce21ef18c4ef439c12b2"),
    "special_tokens_map.json": (2201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer.json": (2422123, "1bbfe115157a6a057b4ed4f0a5fadc3515e92f69e8e8395d9bdbda9bbd258ced"),
    "tokenizer_config.json": (20788, "724108b918b10bab1fa57857cec9e45efaa04e734a85c7a9056371ab1d30081d"),
}
CONFIG_CONTRACT = {
    "sampling_rate": 32000,
    "upsampling_ratios": [8, 5, 4, 4],
    "hop_length": 640,
    "frame_rate": 50,
    "audio_channels": 2,
    "num_codebooks": 8,
    "bos_token_id": 2048,
    "pad_token_id": 2048,
    "max_position_embeddings": 2048,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _linked(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction is not None and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, FileNotFoundError, OSError):
        return False


def _assert_unlinked_ancestors(path: Path) -> None:
    for candidate in (path.absolute(), *path.absolute().parents):
        if _linked(candidate):
            raise RuntimeError(f"MusicGen Stereo asset path is linked: {candidate}")


def _valid(path: Path, pin: tuple[int, str]) -> bool:
    return (
        path.is_file()
        and not _linked(path)
        and path.stat().st_size == pin[0]
        and _sha256(path) == pin[1]
    )


def _provenance(nonce: str) -> dict:
    return {
        "format": "arrietty-musicgen-stereo-assets-v1",
        "publication_nonce": nonce,
        "variant": VARIANT,
        "repo_id": REPO_ID,
        "revision": REVISION,
        "terms": TERMS,
        "terms_evidence": {"file": "README.md", "sha256": README_SHA256},
        "config_contract": CONFIG_CONTRACT,
        "files": {
            name: {"bytes": pin[0], "sha256": pin[1]}
            for name, pin in FILE_PINS.items()
        },
    }


def _read_provenance(root: Path) -> dict | None:
    marker = root / PROVENANCE_FILE
    if _linked(marker) or not marker.is_file():
        return None
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def missing_musicgen_stereo_assets(root: Path) -> list[str]:
    root = Path(root).absolute()
    _assert_unlinked_ancestors(root)
    if not root.is_dir():
        return list(FILE_PINS) + [PROVENANCE_FILE]
    invalid = [name for name, pin in FILE_PINS.items() if not _valid(root / name, pin)]
    expected_entries = set(FILE_PINS) | {PROVENANCE_FILE}
    present_entries = {path.name for path in root.iterdir()}
    invalid.extend(sorted(present_entries - expected_entries))
    selected_weights = {"model.safetensors"}
    present_weights = {
        path.name
        for path in root.iterdir()
        if (path.name.startswith("model") or path.name.startswith("pytorch_model"))
        and path.name.endswith((".bin", ".safetensors", ".index.json"))
        and (path.is_file() or _linked(path))
    }
    invalid.extend(sorted(present_weights - selected_weights))
    provenance = _read_provenance(root)
    nonce = provenance.get("publication_nonce") if provenance else None
    expected = _provenance(nonce) if isinstance(nonce, str) else None
    if not isinstance(nonce, str) or re.fullmatch(r"[0-9a-f]{32}", nonce) is None or provenance != expected:
        invalid.append(PROVENANCE_FILE)
    return invalid


def verify_musicgen_stereo_assets(root: Path) -> None:
    invalid = missing_musicgen_stereo_assets(root)
    if invalid:
        raise RuntimeError(f"MusicGen Stereo snapshot is incomplete or invalid: {', '.join(invalid)}")


def _cleanup_owned_staging(
    staging: Path, marker: Path, nonce: str, identity: tuple[int, int], directory_fd: int | None,
    cleanup_allowed: bool,
) -> None:
    if not (staging.exists() or _linked(staging)):
        return
    if not cleanup_allowed:
        raise RuntimeError(f"Refusing to remove unverified MusicGen Stereo staging path: {staging}")
    owned = False
    try:
        current = os.lstat(staging)
        same_directory = (current.st_dev, current.st_ino) == identity
        if directory_fd is not None:
            opened = os.fstat(directory_fd)
            same_directory = same_directory and (opened.st_dev, opened.st_ino) == identity
    except OSError:
        same_directory = False
    if same_directory and staging.is_dir() and not _linked(staging) and marker.is_file() and not _linked(marker):
        try:
            owned = json.loads(marker.read_text(encoding="utf-8")).get("publication_nonce") == nonce
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
    if not owned:
        raise RuntimeError(f"Refusing to remove unowned MusicGen Stereo staging path: {staging}")
    shutil.rmtree(staging)


def _cleanup_failed_initial_marker(
    staging: Path, marker: Path, identity: tuple[int, int], directory_fd: int | None,
) -> None:
    """Remove only the directory created by this call after its first marker write fails."""
    try:
        current = os.lstat(staging)
        if _linked(staging) or (current.st_dev, current.st_ino) != identity:
            return
        if directory_fd is not None:
            opened = os.fstat(directory_fd)
            if (opened.st_dev, opened.st_ino) != identity:
                return
        children = list(staging.iterdir())
        if children and children != [marker]:
            return
        if marker.exists() and not _linked(marker) and marker.is_file():
            marker.unlink()
        staging.rmdir()
    except OSError:
        return


def download_musicgen_stereo_assets(root: Path) -> dict[str, str]:
    root = Path(root).absolute()
    _assert_unlinked_ancestors(root)
    if root.exists():
        verify_musicgen_stereo_assets(root)
        return {"variant": str(root), "repo_id": REPO_ID, "revision": REVISION}
    root.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked_ancestors(root)
    nonce = uuid.uuid4().hex
    staging = root.parent / f".{root.name}.{nonce}.partial"
    marker = staging / PROVENANCE_FILE
    staging.mkdir()
    staging_stat = os.lstat(staging)
    staging_identity = (staging_stat.st_dev, staging_stat.st_ino)
    directory_fd = None
    if os.name != "nt":
        directory_fd = os.open(
            staging,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    try:
        marker.write_text(json.dumps({
            "format": "arrietty-musicgen-stereo-assets-v1",
            "publication_nonce": nonce,
            "state": "staging",
        }) + "\n", encoding="utf-8")
    except BaseException:
        try:
            _cleanup_failed_initial_marker(staging, marker, staging_identity, directory_fd)
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
        raise
    cleanup_allowed = True
    try:
        for name, pin in FILE_PINS.items():
            returned = Path(hf_hub_download(
                repo_id=REPO_ID,
                revision=REVISION,
                filename=name,
                repo_type="model",
            ))
            try:
                cached = returned.resolve(strict=True)
            except OSError as exc:
                raise RuntimeError(f"Pinned MusicGen Stereo cache path is invalid: {name}") from exc
            if cached.is_symlink() or not _valid(cached, pin):
                raise RuntimeError(f"Pinned MusicGen Stereo download mismatch: {name}")
            target = staging / name
            with cached.open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1 << 20)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid(target, pin):
                raise RuntimeError(f"Copied MusicGen Stereo asset mismatch: {name}")
        marker.write_text(json.dumps(_provenance(nonce), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _assert_unlinked_ancestors(root)
        current_staging = os.lstat(staging)
        if _linked(staging) or (current_staging.st_dev, current_staging.st_ino) != staging_identity:
            raise RuntimeError("MusicGen Stereo staging directory ownership changed before publication")
        if directory_fd is not None:
            opened_staging = os.fstat(directory_fd)
            if (opened_staging.st_dev, opened_staging.st_ino) != staging_identity:
                raise RuntimeError("MusicGen Stereo staging descriptor identity changed")
        try:
            verify_musicgen_stereo_assets(staging)
        except BaseException:
            cleanup_allowed = False
            raise
        _rename_noreplace(staging, root)
        verify_musicgen_stereo_assets(root)
    finally:
        try:
            _cleanup_owned_staging(
                staging, marker, nonce, staging_identity, directory_fd, cleanup_allowed,
            )
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
    return {"variant": str(root), "repo_id": REPO_ID, "revision": REVISION}
