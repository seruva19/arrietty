from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

REPO_ID = "slseanwu/MIDI-LLM_Llama-3.2-1B"
REVISION = "8b82ab9ec144348900e9ea4623b123e0b12f60b3"
LICENSE = "Llama 3.2 Community License"
FILES: dict[str, tuple[int, str]] = {
    "config.json": (992, "43a3481108356db8621ca2ea509ec296f825cb8fc011f39fd34fe52d17289400"),
    "generation_config.json": (218, "0b59c8117e23d7fb95a35434cef1ee083ec40592e4c1adea0bda39ad918aa1fe"),
    "model.safetensors": (3_447_788_104, "7da7f50fefa027208121661c799d3bde2a7c04ad01d40a3d4a597be3fdcaf2ae"),
    "special_tokens_map.json": (300, "e0efa7e2ae77cb41f99df90af8ca88cdfefca5c8a57438ba321606756ac76c66"),
    "tokenizer.json": (18_197_173, "9b09f7a719e9ac35dde4eb7b220990b17087dcdcb3a813aa5a90dd08978d8a91"),
    "tokenizer_config.json": (10_385_029, "45af9bccb2bbef93fcb85f8528b838c9ddd95baf6a204a7af98fc2bf1f7e56df"),
}
VARIANT_DIRS = {"midi-llm-1b": "midi-llm-1b"}
PROVENANCE = "PROVENANCE.json"


def variant_dir(root: Path, variant: str) -> Path:
    try:
        return root / VARIANT_DIRS[variant]
    except KeyError as exc:
        raise RuntimeError(f"Unsupported MIDI-LLM variant: {variant}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_nonlink(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _readable_snapshot_file(path: Path) -> bool:
    """HF snapshots may link an allowed filename to their content-addressed blob."""
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return path.is_file() and resolved.is_file()


def verify_midi_llm_assets(root: Path, variant: str) -> dict[str, Any]:
    target = variant_dir(root, variant)
    if not target.is_dir() or target.is_symlink():
        raise RuntimeError(f"MIDI-LLM asset directory is missing or unsafe: {target}")
    expected_names = {*FILES, PROVENANCE}
    actual_names = {path.name for path in target.iterdir()}
    if actual_names != expected_names:
        raise RuntimeError(f"MIDI-LLM asset inventory differs: {sorted(actual_names ^ expected_names)}")
    for name, (size, digest) in FILES.items():
        path = target / name
        if not _regular_nonlink(path) or path.stat().st_size != size or _sha256(path) != digest:
            raise RuntimeError(f"MIDI-LLM asset failed identity validation: {name}")
    provenance_path = target / PROVENANCE
    if not _regular_nonlink(provenance_path):
        raise RuntimeError("MIDI-LLM provenance is missing or unsafe")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("MIDI-LLM provenance is invalid") from exc
    expected = {
        "repo_id": REPO_ID, "revision": REVISION, "license": LICENSE,
        "files": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in FILES.items()},
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise RuntimeError(f"MIDI-LLM provenance field differs: {key}")
    nonce = provenance.get("publication_nonce")
    if not isinstance(nonce, str) or len(nonce) != 32 or set(nonce) - set("0123456789abcdef"):
        raise RuntimeError("MIDI-LLM provenance publication nonce is invalid")
    return provenance


def missing_midi_llm_checkpoints(root: Path, variant: str) -> list[str]:
    try:
        verify_midi_llm_assets(root, variant)
    except RuntimeError:
        target = variant_dir(root, variant)
        return [str(target / name) for name in (*FILES, PROVENANCE)]
    return []


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    if source.parent != destination.parent:
        raise RuntimeError("MIDI-LLM publication requires sibling directories")
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move = kernel32.MoveFileExW
        move.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        move.restype = ctypes.c_int
        if not move(str(source), str(destination), 0):
            error = ctypes.get_last_error()
            if error in {80, 183}:
                raise FileExistsError(error, os.strerror(error), str(destination))
            raise OSError(error, os.strerror(error), str(destination))
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise RuntimeError("Safe MIDI-LLM publication requires renameat2 on Linux")
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                raise FileExistsError(error, os.strerror(error), str(destination))
            raise OSError(error, os.strerror(error), str(destination))
        return
    raise RuntimeError("Atomic no-replace MIDI-LLM publication is unsupported on this platform")


def _owned_stage(stage: Path, nonce: str) -> bool:
    provenance = stage / PROVENANCE
    if not stage.is_dir() or stage.is_symlink() or not _regular_nonlink(provenance):
        return False
    try:
        return json.loads(provenance.read_text(encoding="utf-8")).get("publication_nonce") == nonce
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def download_midi_llm_checkpoints(root: Path, variant: str) -> dict[str, str]:
    root = Path(root).absolute()
    target = variant_dir(root, variant)
    if target.exists() or target.is_symlink():
        verify_midi_llm_assets(root, variant)
        return {"variant_dir": str(target), "revision": REVISION, "provenance": str(target / PROVENANCE)}
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or root.resolve(strict=True) != root:
        raise RuntimeError(f"MIDI-LLM checkpoint root is unsafe: {root}")
    nonce = uuid.uuid4().hex
    stage = root / f".{VARIANT_DIRS[variant]}.stage-{nonce}"
    stage.mkdir()
    provenance = {
        "repo_id": REPO_ID, "revision": REVISION, "license": LICENSE,
        "files": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in FILES.items()},
        "publication_nonce": nonce,
    }
    (stage / PROVENANCE).write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        snapshot = Path(snapshot_download(repo_id=REPO_ID, revision=REVISION, allow_patterns=list(FILES)))
        for name in FILES:
            source = snapshot / name
            if not _readable_snapshot_file(source):
                raise RuntimeError(f"MIDI-LLM download did not provide a readable file: {name}")
            shutil.copyfile(source, stage / name)
        for name, (size, digest) in FILES.items():
            path = stage / name
            if path.stat().st_size != size or _sha256(path) != digest:
                raise RuntimeError(f"Downloaded MIDI-LLM asset failed identity validation: {name}")
        _rename_directory_noreplace(stage, target)
        verify_midi_llm_assets(root, variant)
    finally:
        if stage.exists() and _owned_stage(stage, nonce):
            shutil.rmtree(stage)
    return {"variant_dir": str(target), "revision": REVISION, "provenance": str(target / PROVENANCE)}
