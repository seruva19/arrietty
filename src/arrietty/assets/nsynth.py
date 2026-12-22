"""Pinned provisioning and TensorFlow-free conversion of Magenta's NSynth baseline."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

SOURCE_REPO = ("magenta/magenta", "c15687ebd1c1cc12658cd468c737d3c24c02b918")
CHECKPOINT_SOURCE_COMMIT = "d9077dad25dd22df15d9ffe2eb4887cca74a4198"
VARIANT = "baseline_nfft_1024"
URL = "https://storage.googleapis.com/download.magenta.tensorflow.org/models/nsynth/baseline-ckpt.tar"
GENERATION = "1491474019725000"
ARCHIVE_BYTES = 317_559_647
ARCHIVE_MD5 = "QJQvsf0yPHSAOEX7gDZ3EQ=="
ARCHIVE_SHA256 = "7544ca0a374f710e098d3972b1ca8c5c9322e7005ce1525da4afa2c015a50a3e"
ARCHIVE_CRC32C = "iBLh4w=="
CHECKPOINT = "baseline-ckpt/model.ckpt-351648"
FILES = ("model.safetensors", "optimizer.safetensors", "PROVENANCE.json")
TERMS = ("Apache-2.0 code. The checkpoint archive has no separate licence file and is treated conditionally under "
         "magenta/magenta's repository-wide Apache-2.0 licence and open-source model statement.")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_nsynth_checkpoints(root: Path, variant: str) -> list[str]:
    if variant != VARIANT:
        return list(FILES)
    return [name for name in FILES if not (variant_dir(root, variant) / name).is_file()]


class _HashingReader:
    def __init__(self, stream) -> None:
        self.stream = stream
        self.md5 = hashlib.md5(usedforsecurity=False)
        self.sha256 = hashlib.sha256()
        self.bytes = 0

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.md5.update(data)
        self.sha256.update(data)
        self.bytes += len(data)
        return data

    def close(self) -> None:
        self.stream.close()


def _verify_archive_identity(size: int, md5_base64: str, sha256_hex: str) -> None:
    if (size, md5_base64, sha256_hex) != (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_SHA256):
        raise RuntimeError(
            "NSynth archive failed its pinned size/MD5/SHA-256 check: "
            f"{size} bytes, {md5_base64}, {sha256_hex}"
        )


def _open_archive():
    local = os.environ.get("NSYNTH_TAR_DIR")
    if local:
        path = Path(local) / "baseline-ckpt.tar"
        if not path.is_file():
            raise FileNotFoundError(f"NSYNTH_TAR_DIR has no baseline-ckpt.tar: {path}")
        return path.open("rb"), str(path)
    immutable = f"{URL}?generation={GENERATION}"
    return urllib.request.urlopen(immutable, timeout=300), immutable  # noqa: S310 - fixed public asset


def _safe_target(staging: Path, member: tarfile.TarInfo) -> Path:
    target = (staging / Path(member.name).name).resolve()
    if staging.resolve() not in target.parents or not member.isfile():
        raise RuntimeError(f"Unsafe NSynth archive member: {member.name}")
    return target


def _download_verified_archive(staging: Path) -> tuple[Path, str]:
    source, where = _open_archive()
    hashing = _HashingReader(source)
    archive_path = staging / "baseline-ckpt.tar"
    try:
        with archive_path.open("wb") as destination:
            shutil.copyfileobj(hashing, destination, 1 << 20)
    finally:
        hashing.close()
    actual_md5 = base64.b64encode(hashing.md5.digest()).decode()
    actual_sha256 = hashing.sha256.hexdigest()
    try:
        _verify_archive_identity(hashing.bytes, actual_md5, actual_sha256)
    except RuntimeError:
        archive_path.unlink(missing_ok=True)
        raise
    return archive_path, where


def download_nsynth_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant != VARIANT:
        raise ValueError(f"NSynth supports only {VARIANT}; the WaveNet checkpoint is deferred")
    from safetensors.torch import save_file
    from arrietty.training.nsynth_runtime import build_model, convert_checkpoint, load_state, read_checkpoint

    target = variant_dir(root, variant)
    staging = target / "tensorflow"
    staging.mkdir(parents=True, exist_ok=True)
    wanted = {f"{CHECKPOINT}.index", f"{CHECKPOINT}.data-00000-of-00001"}
    found: set[str] = set()
    try:
        archive_path, where = _download_verified_archive(staging)
    except RuntimeError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    with tarfile.open(archive_path, mode="r:*") as archive:
        for member in archive:
            normalized = member.name.removeprefix("./")
            if normalized in wanted:
                destination = _safe_target(staging, member)
                with archive.extractfile(member) as src, destination.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                found.add(normalized)
    if found != wanted:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"NSynth archive from {where} failed member verification: found {sorted(found)}")
    stem = Path(CHECKPOINT).name
    prefix = staging / stem
    weights = read_checkpoint(prefix)
    state, optimizer = convert_checkpoint(weights)
    global_step = int(optimizer["global_step"][0])
    model = build_model()
    load_state(model, state)
    target.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in model.state_dict().items()}, str(target / "model.safetensors"),
              metadata={"source": where, "variant": variant})
    save_file({key: value.contiguous() for key, value in optimizer.items()}, str(target / "optimizer.safetensors"),
              metadata={"source": where, "variant": variant})
    shutil.rmtree(staging)
    provenance = {
        "url": URL, "generation": GENERATION, "bytes": ARCHIVE_BYTES, "md5_base64": ARCHIVE_MD5,
        "sha256": ARCHIVE_SHA256,
        "crc32c_base64": ARCHIVE_CRC32C, "checkpoint": CHECKPOINT, "global_step": global_step,
        "code": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}", "checkpoint_era_source": CHECKPOINT_SOURCE_COMMIT,
        "parameters": sum(parameter.numel() for parameter in model.parameters()), "terms": TERMS,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "global_step": str(global_step), "source": where}
