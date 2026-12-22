from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download


@dataclass(frozen=True, slots=True)
class MusiConGenAsset:
    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str
    directory: str
    role: str


INFERENCE_REVISION = "a9dc2b66ea84395092515cc4609f874c314c4a98"
TRAINING_REVISION = "0b2413b97bb040232deac21f4f7e4d1420fb1000"
WEIGHTS_TERMS = "CC-BY-NC-4.0"

MUSICON_GEN_ASSETS = (
    MusiConGenAsset(
        repo_id="Cyan0731/MusiConGen",
        revision=INFERENCE_REVISION,
        filename="state_dict.bin",
        size=2_771_389_847,
        sha256="a98dc74f6eb059a90cbb788864553925cbb67dee0cbc4e39a4237089c4b677bf",
        directory="musicongen",
        role="inference language model",
    ),
    MusiConGenAsset(
        repo_id="Cyan0731/MusiConGen",
        revision=INFERENCE_REVISION,
        filename="compression_state_dict.bin",
        size=589,
        sha256="4053c549fc0feda895fec82b607129d3b86cf85767d0a8540f3eee5e431a1bfd",
        directory="musicongen",
        role="EnCodec checkpoint pointer",
    ),
)

MUSICON_GEN_TRAINING_ASSET = MusiConGenAsset(
    repo_id="Cyan0731/MusiConGen_training",
    revision=TRAINING_REVISION,
    filename="checkpoint.th",
    size=12_779_125_149,
    sha256="29d8540060d90250e8b94fcce53bbbe8c9df4e1eb32886096f44a5c29c46a536",
    directory="musicongen-training",
    role="upstream full-training checkpoint",
)


def asset_path(checkpoints_dir: Path, asset: MusiConGenAsset) -> Path:
    return checkpoints_dir / asset.directory / asset.filename


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_musicon_gen_assets(
    checkpoints_dir: Path,
    *,
    include_training: bool = False,
    verify_hash: bool = False,
) -> dict[str, dict[str, object]]:
    specs = list(MUSICON_GEN_ASSETS)
    if include_training:
        specs.append(MUSICON_GEN_TRAINING_ASSET)
    report: dict[str, dict[str, object]] = {}
    for spec in specs:
        path = asset_path(checkpoints_dir, spec)
        present = path.is_file()
        actual_size = path.stat().st_size if present else None
        size_ok = actual_size == spec.size
        actual_hash = _sha256(path) if present and size_ok and verify_hash else None
        report[f"{spec.directory}/{spec.filename}"] = {
            "path": str(path),
            "present": present,
            "expected_size": spec.size,
            "actual_size": actual_size,
            "size_ok": size_ok,
            "expected_sha256": spec.sha256,
            "actual_sha256": actual_hash,
            "sha256_ok": actual_hash == spec.sha256 if actual_hash is not None else None,
            "revision": spec.revision,
            "role": spec.role,
            "terms": WEIGHTS_TERMS,
        }
    return report


def missing_musicon_gen_checkpoints(checkpoints_dir: Path, *, include_training: bool = False) -> list[str]:
    report = inspect_musicon_gen_assets(checkpoints_dir, include_training=include_training)
    return [name for name, item in report.items() if not item["size_ok"]]


def verify_musicon_gen_checkpoints(checkpoints_dir: Path, *, include_training: bool = False) -> None:
    """Verify every executable pickle before it reaches upstream ``torch.load``."""
    report = inspect_musicon_gen_assets(checkpoints_dir, include_training=include_training, verify_hash=True)
    invalid = [
        name
        for name, item in report.items()
        if not item["size_ok"] or item["sha256_ok"] is not True
    ]
    if invalid:
        raise RuntimeError(
            "MusiConGen checkpoint integrity verification failed: " + ", ".join(invalid)
        )


def download_musicon_gen_checkpoints(checkpoints_dir: Path, *, include_training: bool = False) -> dict[str, str]:
    specs = list(MUSICON_GEN_ASSETS)
    if include_training:
        specs.append(MUSICON_GEN_TRAINING_ASSET)
    downloaded: dict[str, str] = {}
    for spec in specs:
        destination = checkpoints_dir / spec.directory
        target = destination / spec.filename
        if target.is_file() and target.stat().st_size == spec.size:
            actual_hash = _sha256(target)
            if actual_hash == spec.sha256:
                continue
            raise RuntimeError(
                f"Existing MusiConGen asset has wrong SHA-256: {target} "
                f"({actual_hash} != {spec.sha256}); refusing to overwrite an untrusted pickle"
            )
        destination.mkdir(parents=True, exist_ok=True)
        resolved = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                revision=spec.revision,
                filename=spec.filename,
                local_dir=str(destination),
                cache_dir=str(checkpoints_dir / "hf_cache"),
            )
        )
        if resolved.stat().st_size != spec.size:
            raise RuntimeError(
                f"Downloaded MusiConGen asset has wrong size: {resolved} "
                f"({resolved.stat().st_size} != {spec.size})"
            )
        actual_hash = _sha256(resolved)
        if actual_hash != spec.sha256:
            raise RuntimeError(
                f"Downloaded MusiConGen asset has wrong SHA-256: {resolved} "
                f"({actual_hash} != {spec.sha256})"
            )
        downloaded[f"{spec.directory}/{spec.filename}"] = str(resolved)
    verify_musicon_gen_checkpoints(checkpoints_dir, include_training=include_training)
    return downloaded
