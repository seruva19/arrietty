"""Exact, transactional checkpoint provisioning for VampNet."""

from __future__ import annotations

from collections.abc import Callable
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

REPO_ID = "hugggof/vampnet"
REVISION = "69e9c7dba72b54a45f93122ef91aa738d2e803ba"
VARIANT = "vampnet-base"
PROVENANCE_FILE = "PROVENANCE.json"
PROVENANCE_FORMAT = "arrietty-vampnet-assets-v1"
TERMS = "CC-BY-SA-4.0"
PINS: dict[str, tuple[int, str]] = {
    "codec.pth": (600_996_465, "3db3fa43ab5d160439ddb81fc540b5573ad5ae962230de3fc5b47d218845b855"),
    "coarse.pth": (1_332_182_321, "78e4ad4f8398e8ec3651bc5e5c6ea2995e1080b6226be186723ccf4320c9756c"),
    "c2f.pth": (1_101_898_865, "b10ea2d45459d34edb773cbacd71f40f7baa1f4e75ac8bcd93b022ac69f8fa63"),
    "README.md": (33, "f35ac7b30195da3b9b01d156fe7f0626e0ae4ac7f6d5757eb0b6ee3b8f31dcab"),
}
FILES = ("codec.pth", "coarse.pth", "c2f.pth")
REPOS = {VARIANT: (REPO_ID, REVISION)}
VARIANT_DIRS = {VARIANT: VARIANT}


def _variant(variant: str) -> None:
    if variant != VARIANT:
        raise ValueError(f"Unknown VampNet variant: {variant}")


def variant_dir(root: Path, variant: str) -> Path:
    _variant(variant)
    return Path(root) / VARIANT_DIRS[variant]


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction = getattr(path, "is_junction", None)
    if junction and junction():
        return True
    try:
        return bool(os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError):
        return False


def _assert_ancestors_unlinked(path: Path) -> None:
    absolute = path.absolute()
    for candidate in (absolute, *absolute.parents):
        if _is_link(candidate):
            raise RuntimeError(f"VampNet asset path is linked: {candidate}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_file(path: Path, size: int, digest: str) -> bool:
    return (path.is_file() and not _is_link(path) and path.stat().st_size == size
            and _sha256(path) == digest)


def _expected_provenance(nonce: str) -> dict[str, object]:
    return {
        "format": PROVENANCE_FORMAT, "publication_nonce": nonce,
        "variant": VARIANT, "repo_id": REPO_ID, "revision": REVISION,
        "inventory": {name: {"bytes": size, "sha256": digest}
                      for name, (size, digest) in sorted(PINS.items())},
        "terms": TERMS,
        "terms_evidence": {"file": "README.md", "sha256": PINS["README.md"][1]},
    }


def _read_provenance(path: Path) -> dict[str, object]:
    if not path.is_file() or _is_link(path):
        raise RuntimeError("VampNet provenance is missing or linked")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("VampNet provenance is unreadable") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("VampNet provenance is not an object")
    return payload


def _open_stage_handle(stage: Path) -> int | None:
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return None
    return os.open(stage, os.O_RDONLY | flag | getattr(os, "O_CLOEXEC", 0)
                   | getattr(os, "O_NOFOLLOW", 0))


def _same_stage(stage: Path, identity: tuple[int, int], handle: int | None) -> bool:
    try:
        current = os.lstat(stage)
        opened = os.fstat(handle) if handle is not None else current
    except OSError:
        return False
    return ((current.st_dev, current.st_ino) == identity
            and (opened.st_dev, opened.st_ino) == identity
            and stage.is_dir() and not _is_link(stage))


def _verify_stage(stage: Path, nonce: str, identity: tuple[int, int], handle: int | None) -> None:
    if not _same_stage(stage, identity, handle):
        raise RuntimeError("VampNet staging directory was replaced before publication")
    if {path.name for path in stage.iterdir()} != set(PINS) | {PROVENANCE_FILE}:
        raise RuntimeError("VampNet staging inventory changed before publication")
    for name, (size, digest) in PINS.items():
        if not _valid_file(stage / name, size, digest):
            raise RuntimeError(f"VampNet staged asset changed before publication: {name}")
    if _read_provenance(stage / PROVENANCE_FILE) != _expected_provenance(nonce):
        raise RuntimeError("VampNet staging provenance changed before publication")
    if not _same_stage(stage, identity, handle):
        raise RuntimeError("VampNet staging directory was replaced before publication")


def _open_stage_file(
    stage: Path, name: str, identity: tuple[int, int], handle: int | None, *, exclusive: bool,
):
    if not _same_stage(stage, identity, handle):
        raise RuntimeError("VampNet staging directory was replaced before a write")
    _assert_ancestors_unlinked(stage)
    path = stage / name
    flags = os.O_WRONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    if exclusive:
        flags |= os.O_CREAT | os.O_EXCL
    # Opening must not truncate or create an overwrite target: O_NOFOLLOW is
    # unavailable on Windows, so a followed link must remain harmless until
    # the descriptor and the owned staging path have both been checked.
    descriptor = os.open(path, flags, 0o600)
    try:
        opened = os.fstat(descriptor)
        current = os.lstat(path)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or _is_link(path)
                or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
            raise OSError("VampNet staged output is linked or was replaced before a write")
        if not _same_stage(stage, identity, handle):
            raise RuntimeError("VampNet staging directory was replaced before a write")
        _assert_ancestors_unlinked(stage)
        if not exclusive:
            os.ftruncate(descriptor, 0)
        return os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)
        raise


def verify_vampnet_assets(root: Path, variant: str) -> dict[str, Path]:
    """Return exact runtime paths or fail closed on any inventory difference."""
    _variant(variant)
    target = variant_dir(root, variant).absolute()
    _assert_ancestors_unlinked(target)
    if not target.is_dir() or _is_link(target):
        raise RuntimeError(f"VampNet asset directory is unavailable: {target}")
    if {path.name for path in target.iterdir()} != set(PINS) | {PROVENANCE_FILE}:
        raise RuntimeError("VampNet asset inventory mismatch")
    for name, (size, digest) in PINS.items():
        if not _valid_file(target / name, size, digest):
            raise RuntimeError(f"VampNet asset failed pinned identity verification: {name}")
    provenance = _read_provenance(target / PROVENANCE_FILE)
    nonce = provenance.get("publication_nonce")
    if (not isinstance(nonce, str) or len(nonce) != 32
            or any(char not in "0123456789abcdef" for char in nonce)):
        raise RuntimeError("VampNet provenance has an invalid publication nonce")
    if provenance != _expected_provenance(nonce):
        raise RuntimeError("VampNet provenance does not match the pinned release")
    return {name: target / name for name in FILES}


def missing_vampnet_checkpoints(root: Path, variant: str) -> list[str]:
    try:
        verify_vampnet_assets(root, variant)
    except RuntimeError:
        return [f"{variant}/{name}" for name in (*FILES, "README.md", PROVENANCE_FILE)]
    return []


def download_vampnet_checkpoints(
    root: Path, variant: str, *, cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, str]:
    _variant(variant)
    cancelled = cancel_requested or (lambda: False)
    target = variant_dir(root, variant).absolute()
    _assert_ancestors_unlinked(target)
    if target.exists() or _is_link(target):
        verify_vampnet_assets(root, variant)
        return {"variant_dir": str(target), "repo_id": REPO_ID, "revision": REVISION}
    target.parent.mkdir(parents=True, exist_ok=True)
    _assert_ancestors_unlinked(target.parent)
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    identity = (stage.stat().st_dev, stage.stat().st_ino)
    handle = None
    marker = stage / PROVENANCE_FILE
    try:
        handle = _open_stage_handle(stage)
        with _open_stage_file(stage, PROVENANCE_FILE, identity, handle, exclusive=True) as stream:
            stream.write((json.dumps({"publication_nonce": nonce, "state": "staging"}) + "\n").encode())
            stream.flush(); os.fsync(stream.fileno())
        for name, (size, digest) in PINS.items():
            if cancelled():
                raise RuntimeError("VampNet asset download was cancelled")
            cached = Path(hf_hub_download(repo_id=REPO_ID, revision=REVISION,
                                          filename=name, repo_type="model")).resolve(strict=True)
            if not _valid_file(cached, size, digest):
                raise RuntimeError(f"Pinned VampNet download mismatch: {name}")
            output = stage / name
            with cached.open("rb") as source, _open_stage_file(
                stage, name, identity, handle, exclusive=True,
            ) as destination:
                while True:
                    if cancelled():
                        raise RuntimeError("VampNet asset download was cancelled")
                    block = source.read(4 << 20)
                    if not block:
                        break
                    destination.write(block)
                destination.flush()
                os.fsync(destination.fileno())
            if not _valid_file(output, size, digest):
                raise RuntimeError(f"Copied VampNet asset mismatch: {name}")
        with _open_stage_file(stage, PROVENANCE_FILE, identity, handle, exclusive=False) as stream:
            stream.write((json.dumps(_expected_provenance(nonce), indent=2, sort_keys=True) + "\n").encode())
            stream.flush(); os.fsync(stream.fileno())
        if cancelled():
            raise RuntimeError("VampNet asset download was cancelled")
        _assert_ancestors_unlinked(target)
        if target.exists() or _is_link(target):
            verify_vampnet_assets(root, variant)
        else:
            _verify_stage(stage, nonce, identity, handle)
            try:
                _rename_noreplace(stage, target)
            except FileExistsError:
                # Another publisher won the no-replace race. Accept only the exact
                # pinned release and retain our owned stage for the finally cleanup.
                verify_vampnet_assets(root, variant)
        verify_vampnet_assets(root, variant)
    finally:
        try:
            if stage.exists() or _is_link(stage):
                same = _same_stage(stage, identity, handle)
                owned = False
                if same:
                    try:
                        owned = _read_provenance(marker).get("publication_nonce") == nonce
                    except RuntimeError:
                        pass
                if not owned and same:
                    try:
                        owned = all(path == marker for path in stage.iterdir())
                    except OSError:
                        pass
                if owned:
                    shutil.rmtree(stage)
                elif sys.exc_info()[0] is None:
                    raise RuntimeError(f"Refusing to remove unowned VampNet staging path: {stage}")
        finally:
            if handle is not None:
                os.close(handle)
    return {"variant_dir": str(target), "repo_id": REPO_ID, "revision": REVISION}
