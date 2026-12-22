"""Exact, atomic checkpoint provisioning for DDSP-SVC 5.0.

Every pickle-backed release input is checked by size and SHA-256 before a
``torch.load(weights_only=True)``. Only converted safetensors, configuration,
terms, and final provenance are published. The NSF-HiFiGAN weights are
CC BY-NC-SA 4.0, so this inventory is restricted to non-commercial use.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import uuid
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

RELEASE = ("yxlllc/DDSP-SVC", "ad13f4d4725736683a7ee849aa53ffd626631a0c", "5.0")
CASCADE_URL = "https://github.com/yxlllc/DDSP-SVC/releases/download/5.0/model_0.pt"
CASCADE_PIN = (67_878_441, "ebe70c92c09d7d1c1fbfe631b21766ecca6afb21536fa195b0e932dd2fe12912")
CONTENTVEC = ("lengyue233/content-vec-best", "ab04aa7067b99ee05cc82499bc64916b980a1967")
CONTENTVEC_WEIGHTS = ("pytorch_model.bin", 378_342_945, "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e")
CONTENTVEC_CONFIG_PIN = ("config.json", 1_388, "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b")
VOCODER_URL = "https://github.com/openvpi/vocoders/releases/download/nsf-hifigan-v1/nsf_hifigan_20221211.zip"
VOCODER_PIN = (52_778_967, "d86ea84b7e2c9169afb5ccbb720b5542704be519c643f698332f2014a8f2d6bd")

CASCADE_SAFETENSORS = "cascade.safetensors"
VOCODER_SAFETENSORS = "nsf_hifigan.safetensors"
CONTENTVEC_SAFETENSORS = "contentvec.safetensors"
VOCODER_CONFIG = "nsf_hifigan_config.json"
VOCODER_NOTICE = "NSF_HIFIGAN_NOTICE.txt"
CONTENTVEC_CONFIG = "contentvec_config.json"
PROVENANCE = "PROVENANCE.json"
STAGE_MARKER = ".publication.json"
VARIANT_DIRS = {"ddsp-svc-5.0": "ddsp-svc-5.0"}
FILES = (CASCADE_SAFETENSORS, VOCODER_SAFETENSORS, VOCODER_CONFIG, VOCODER_NOTICE,
         CONTENTVEC_SAFETENSORS, CONTENTVEC_CONFIG, PROVENANCE)
_DATA_FILES = FILES[:-1]
_FORMAT = "arrietty-ddsp-svc-assets-v2"
_NONCE_RE = re.compile(r"[0-9a-f]{32}")


class _InputPathChanged(RuntimeError):
    pass


def variant_dir(root: Path, variant: str) -> Path:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown DDSP-SVC variant: {variant}")
    return Path(root) / VARIANT_DIRS[variant]


def missing_ddsp_svc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    absent = [name for name in FILES if not (target / name).is_file()]
    if absent:
        return absent
    try:
        verify_ddsp_svc_assets(root, variant)
    except (OSError, RuntimeError, ValueError) as exc:
        return [f"DDSP-SVC exact published inventory: {exc}"]
    return []


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _pin(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def _is_link(path: Path) -> bool:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    reparse = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return stat.S_ISLNK(metadata.st_mode) or bool(attributes & reparse)


def _assert_unlinked(path: Path) -> None:
    current = Path(os.path.abspath(path))
    for component in (current, *current.parents):
        if _is_link(component):
            raise RuntimeError(f"DDSP-SVC path contains a link or reparse point: {component}")


def _valid(path: Path, size: int, digest: str) -> bool:
    return (path.is_file() and not _is_link(path) and path.stat().st_size == size
            and _sha256(path) == digest)


def _check(path: Path, size: int, digest: str, label: str) -> None:
    if not _valid(path, size, digest):
        raise RuntimeError(f"Pinned DDSP-SVC input mismatch: {label}; expected {size} bytes and sha256 {digest}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and temporary.is_file() and not _is_link(temporary):
            temporary.unlink()


def _rename_noreplace(parent_fd: int | None, source: Path, destination: Path) -> None:
    if parent_fd is None or source.parent != destination.parent:
        raise RuntimeError("DDSP-SVC publication requires its held parent directory")
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RuntimeError("Atomic no-replace publication requires renameat2")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(parent_fd, os.fsencode(source.name), parent_fd, os.fsencode(destination.name), 1) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(destination)
        raise OSError(error, os.strerror(error), str(destination))


def _secure_publication_supported() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        return False
    try:
        return getattr(ctypes.CDLL(None), "renameat2", None) is not None
    except OSError:
        return False


def _copy(source: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(destination.parent)
    with destination.open("xb") as output:
        shutil.copyfileobj(source, output, 1 << 20)
        output.flush()
        os.fsync(output.fileno())


@contextmanager
def _open_verified(path: Path, size: int, digest: str, label: str):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    handle = os.fdopen(descriptor, "rb")
    try:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
            raise RuntimeError(f"Pinned DDSP-SVC input mismatch: {label}")
        actual = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 22), b""):
            actual.update(block)
        if actual.hexdigest() != digest:
            raise RuntimeError(f"Pinned DDSP-SVC input mismatch: {label}")
        handle.seek(0)
        yield handle
    finally:
        handle.close()


def _revalidate_open_path(handle: Any, path: Path, label: str) -> None:
    opened = os.fstat(handle.fileno())
    current = os.lstat(path)
    if (_is_link(path) or not stat.S_ISREG(current.st_mode)
            or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
        raise _InputPathChanged(f"Verified DDSP-SVC input path changed before conversion: {label}")


def _download_url(url: str, destination: Path) -> None:
    import urllib.request
    with urllib.request.urlopen(url, timeout=60) as response:
        _copy(response, destination)


def _download_hf(pin: tuple[str, int, str], destination: Path) -> None:
    from huggingface_hub import hf_hub_download
    name, size, digest = pin
    returned = Path(hf_hub_download(repo_id=CONTENTVEC[0], revision=CONTENTVEC[1],
                                    filename=name, repo_type="model"))
    resolved = returned.resolve(strict=True)
    with _open_verified(resolved, size, digest, f"{CONTENTVEC[0]}@{CONTENTVEC[1]}/{name}") as source:
        _copy(source, destination)
    _check(destination, size, digest, f"copied {name}")


def _save(state: dict[str, Any], output: Path, source: str) -> int:
    from safetensors.torch import save_file
    tensors = {key: value.contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    if not tensors:
        raise RuntimeError(f"DDSP-SVC {source} contains no tensors")
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def _convert_inputs(
    cascade_source: Any,
    vocoder_source: Any,
    contentvec_source: Any,
    output: Path,
) -> dict[str, int]:
    """Convert digest-verified inputs; there is deliberately no unsafe fallback."""
    import torch
    cascade = torch.load(cascade_source, map_location="cpu", weights_only=True)
    vocoder = torch.load(vocoder_source, map_location="cpu", weights_only=True)
    contentvec = torch.load(contentvec_source, map_location="cpu", weights_only=True)
    if not isinstance(cascade, dict) or not isinstance(cascade.get("model"), dict):
        raise RuntimeError("DDSP-SVC release checkpoint has no model state dict")
    if not isinstance(vocoder, dict) or not isinstance(vocoder.get("generator"), dict):
        raise RuntimeError("NSF-HiFiGAN release checkpoint has no generator state dict")
    if not isinstance(contentvec, dict):
        raise RuntimeError("ContentVec release checkpoint is not a state dict")
    return {
        "cascade": _save(cascade["model"], output / CASCADE_SAFETENSORS, CASCADE_URL),
        "vocoder": _save(vocoder["generator"], output / VOCODER_SAFETENSORS, VOCODER_URL),
        "contentvec": _save(contentvec, output / CONTENTVEC_SAFETENSORS,
                            f"{CONTENTVEC[0]}@{CONTENTVEC[1]}"),
    }


def _sources() -> dict[str, Any]:
    return {
        "cascade": {"url": CASCADE_URL, "bytes": CASCADE_PIN[0], "sha256": CASCADE_PIN[1],
                    "release": RELEASE[2], "tag_commit": RELEASE[1],
                    "terms": "MIT code; training data not stated by the author"},
        "contentvec": {"repo": CONTENTVEC[0], "revision": CONTENTVEC[1], "terms": "MIT",
                       "weights": {"file": CONTENTVEC_WEIGHTS[0], "bytes": CONTENTVEC_WEIGHTS[1],
                                   "sha256": CONTENTVEC_WEIGHTS[2]},
                       "config": {"file": CONTENTVEC_CONFIG_PIN[0], "bytes": CONTENTVEC_CONFIG_PIN[1],
                                  "sha256": CONTENTVEC_CONFIG_PIN[2]}},
        "vocoder": {"url": VOCODER_URL, "bytes": VOCODER_PIN[0], "sha256": VOCODER_PIN[1],
                    "terms": "CC BY-NC-SA 4.0 (NSF_HIFIGAN_NOTICE.txt); non-commercial"},
    }


def _provenance(nonce: str, files: dict[str, dict[str, Any]], tensors: dict[str, int]) -> dict[str, Any]:
    return {"format": _FORMAT, "variant": "ddsp-svc-5.0", "publication_nonce": nonce,
            "sources": _sources(), "files": files, "tensors": tensors,
            "terms": "NSF-HiFiGAN weights are CC BY-NC-SA 4.0; every run is non-commercial",
            "terms_evidence": VOCODER_NOTICE,
            "safe_loading": "Inputs were digest-verified before torch.load(weights_only=True)."}


def _verify_target(target: Path, variant: str) -> dict[str, Path]:
    target = target.absolute()
    _assert_unlinked(target)
    if not target.is_dir() or _is_link(target):
        raise RuntimeError(f"DDSP-SVC asset root is missing or linked: {target}")
    provenance = target / PROVENANCE
    if not provenance.is_file() or _is_link(provenance):
        raise RuntimeError("DDSP-SVC provenance is missing or linked")
    try:
        record = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DDSP-SVC provenance is invalid") from exc
    nonce = record.get("publication_nonce")
    if (not isinstance(nonce, str) or _NONCE_RE.fullmatch(nonce) is None
            or record.get("format") != _FORMAT or record.get("variant") != variant
            or record.get("sources") != _sources() or record.get("terms_evidence") != VOCODER_NOTICE):
        raise RuntimeError("DDSP-SVC provenance identity differs")
    files, tensors = record.get("files"), record.get("tensors")
    if not isinstance(files, dict) or set(files) != set(_DATA_FILES):
        raise RuntimeError("DDSP-SVC provenance file inventory differs")
    if (not isinstance(tensors, dict) or set(tensors) != {"cascade", "vocoder", "contentvec"}
            or any(not isinstance(value, int) or value <= 0 for value in tensors.values())):
        raise RuntimeError("DDSP-SVC provenance tensor inventory differs")
    if record != _provenance(nonce, files, tensors):
        raise RuntimeError("DDSP-SVC provenance contract differs")
    for name in _DATA_FILES:
        pin = files.get(name)
        path = target / name
        _assert_unlinked(path)
        if (not isinstance(pin, dict) or set(pin) != {"bytes", "sha256"}
                or not isinstance(pin["bytes"], int) or not isinstance(pin["sha256"], str)
                or len(pin["sha256"]) != 64 or not _valid(path, pin["bytes"], pin["sha256"])):
            raise RuntimeError(f"DDSP-SVC published asset differs: {name}")
    entries = list(target.iterdir())
    if any(_is_link(path) for path in entries):
        raise RuntimeError("DDSP-SVC published inventory contains a linked path")
    if {path.name for path in entries if path.is_file()} != set(FILES) or any(path.is_dir() for path in entries):
        raise RuntimeError("DDSP-SVC published inventory differs")
    return {"variant_dir": target, "cascade": target / CASCADE_SAFETENSORS,
            "vocoder": target / VOCODER_SAFETENSORS, "contentvec": target / CONTENTVEC_SAFETENSORS,
            "provenance": provenance}


def verify_ddsp_svc_assets(root: Path, variant: str) -> dict[str, Path]:
    return _verify_target(variant_dir(root, variant), variant)


def _owned(stage: Path, identity: tuple[int, int], descriptor: int | None) -> bool:
    try:
        current = os.lstat(stage)
        same = stage.is_dir() and not _is_link(stage) and (current.st_dev, current.st_ino) == identity
        if descriptor is not None:
            opened = os.fstat(descriptor)
            same = same and (opened.st_dev, opened.st_ino) == identity
        return same
    except OSError:
        return False


def _parent_unchanged(parent: Path, identity: tuple[int, int], descriptor: int | None) -> bool:
    try:
        current = os.lstat(parent)
        same = parent.is_dir() and not _is_link(parent) and (current.st_dev, current.st_ino) == identity
        if descriptor is not None:
            opened = os.fstat(descriptor)
            same = same and (opened.st_dev, opened.st_ino) == identity
        return same
    except OSError:
        return False


def _cleanup(
    stage: Path,
    marker: Path,
    nonce: str,
    identity: tuple[int, int],
    descriptor: int | None,
    cleanup_allowed: bool,
) -> None:
    if not (stage.exists() or _is_link(stage)):
        return
    if not cleanup_allowed:
        return
    if _owned(stage, identity, descriptor) and not marker.exists() and not any(stage.iterdir()):
        stage.rmdir()
        return
    owned = False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        owned = (_owned(stage, identity, descriptor) and marker.is_file() and not _is_link(marker)
                 and record.get("publication_nonce") == nonce)
    except (OSError, UnicodeError, json.JSONDecodeError):
        pass
    if not owned:
        raise RuntimeError(f"Refusing to remove unowned DDSP-SVC staging path: {stage}")
    shutil.rmtree(stage)


def download_ddsp_svc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    target = variant_dir(root, variant).absolute()
    _assert_unlinked(target)
    if target.exists() or _is_link(target):
        return {key: str(value) for key, value in verify_ddsp_svc_assets(root, variant).items()}
    if not _secure_publication_supported():
        raise RuntimeError(
            "Automatic DDSP-SVC asset publication requires Linux with "
            "O_DIRECTORY, O_NOFOLLOW, and renameat2(RENAME_NOREPLACE)"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked(target.parent)
    parent_metadata = os.lstat(target.parent)
    parent_identity = (parent_metadata.st_dev, parent_metadata.st_ino)
    parent_descriptor = None
    if os.name != "nt":
        parent_descriptor = os.open(
            target.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    nonce = uuid.uuid4().hex
    stage = target.parent / f".{target.name}.{nonce}.partial"
    stage.mkdir()
    metadata = os.lstat(stage)
    identity = (metadata.st_dev, metadata.st_ino)
    descriptor = None
    if os.name != "nt":
        descriptor = os.open(stage, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    marker = stage / STAGE_MARKER
    cleanup_allowed = True
    try:
        _write_json(marker, {"format": _FORMAT, "publication_nonce": nonce, "state": "staging"})
        inputs = stage / ".inputs"
        inputs.mkdir()
        cascade, archive = inputs / "model_0.pt", inputs / "nsf_hifigan.zip"
        weights, config = inputs / CONTENTVEC_WEIGHTS[0], inputs / CONTENTVEC_CONFIG_PIN[0]
        _download_url(CASCADE_URL, cascade)
        _download_url(VOCODER_URL, archive)
        _download_hf(CONTENTVEC_WEIGHTS, weights)
        _download_hf(CONTENTVEC_CONFIG_PIN, config)
        with ExitStack() as stack:
            cascade_source = stack.enter_context(
                _open_verified(cascade, *CASCADE_PIN, "DDSP-SVC 5.0 model_0.pt")
            )
            archive_source = stack.enter_context(
                _open_verified(archive, *VOCODER_PIN, "OpenVPI nsf_hifigan_20221211.zip")
            )
            contentvec_source = stack.enter_context(
                _open_verified(weights, CONTENTVEC_WEIGHTS[1], CONTENTVEC_WEIGHTS[2], "ContentVec weights")
            )
            config_source = stack.enter_context(
                _open_verified(config, CONTENTVEC_CONFIG_PIN[1], CONTENTVEC_CONFIG_PIN[2], "ContentVec config")
            )
            with zipfile.ZipFile(archive_source) as bundle:
                required = {"nsf_hifigan/model", "nsf_hifigan/config.json", "nsf_hifigan/NOTICE.txt"}
                if not required.issubset(bundle.namelist()):
                    raise RuntimeError("Pinned NSF-HiFiGAN archive is missing required members")
                vocoder_source = io.BytesIO(bundle.read("nsf_hifigan/model"))
                for member, destination in (("nsf_hifigan/config.json", stage / VOCODER_CONFIG),
                                            ("nsf_hifigan/NOTICE.txt", stage / VOCODER_NOTICE)):
                    with bundle.open(member) as source:
                        _copy(source, destination)
            config_source.seek(0)
            _copy(config_source, stage / CONTENTVEC_CONFIG)
            try:
                _revalidate_open_path(cascade_source, cascade, "cascade")
                _revalidate_open_path(contentvec_source, weights, "ContentVec")
                _revalidate_open_path(archive_source, archive, "NSF-HiFiGAN archive")
            except _InputPathChanged:
                cleanup_allowed = False
                raise
            tensors = _convert_inputs(cascade_source, vocoder_source, contentvec_source, stage)
        shutil.rmtree(inputs)
        files = {name: _pin(stage / name) for name in _DATA_FILES}
        _write_json(stage / PROVENANCE, _provenance(nonce, files, tensors))
        marker.unlink()
        if not _owned(stage, identity, descriptor):
            raise RuntimeError("DDSP-SVC staging ownership changed before publication")
        if not _parent_unchanged(target.parent, parent_identity, parent_descriptor):
            raise RuntimeError("DDSP-SVC publication parent changed before publication")
        _verify_target(stage, variant)
        _assert_unlinked(target)
        if not _parent_unchanged(target.parent, parent_identity, parent_descriptor):
            raise RuntimeError("DDSP-SVC publication parent changed before commit")
        _rename_noreplace(parent_descriptor, stage, target)
        verified = verify_ddsp_svc_assets(target.parent, variant)
    finally:
        try:
            _cleanup(
                stage,
                marker if marker.exists() else stage / PROVENANCE,
                nonce,
                identity,
                descriptor,
                cleanup_allowed,
            )
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if parent_descriptor is not None:
                os.close(parent_descriptor)
    return {key: str(value) for key, value in verified.items()}
