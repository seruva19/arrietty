"""Checkpoint provisioning for Spectrogram Diffusion.

Four components in one repository: two encoders, a decoder, and a MelGAN vocoder
shipped as ONNX. All Apache-2.0 and ungated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "music-spectrogram-diffusion": (
        "google/music-spectrogram-diffusion",
        "e2e5316f00d986686a9d09380808c0b1511b9820",
    ),
}

@dataclass(frozen=True, slots=True)
class SpectrogramDiffusionAsset:
    filename: str
    size: int
    sha256: str


ASSETS = (
    SpectrogramDiffusionAsset("notes_encoder/config.json", 300, "830be72e94962e3d5431c7d649049cfe1913d172afac6fbfe8476a93396e63aa"),
    SpectrogramDiffusionAsset("notes_encoder/diffusion_pytorch_model.bin", 350_875_059, "be7f951c6ed13ef10ae9298c10c315d9d27a29a4da42fad9f24355967fd37e4c"),
    SpectrogramDiffusionAsset("continuous_encoder/config.json", 309, "67fe9c40c394758db491ef687d0c4018c49adb3d6cb97ee1a7269150341ce1ea"),
    SpectrogramDiffusionAsset("continuous_encoder/diffusion_pytorch_model.bin", 341_044_659, "9ce0037cc2f9aad486141769202fed6a112db29487a358651424d1354ba52038"),
    SpectrogramDiffusionAsset("decoder/config.json", 269, "9401e8b249547c2ba9456bcec57c7a1f59a7022e65ed988406b18cd840cbb53b"),
    SpectrogramDiffusionAsset("decoder/diffusion_pytorch_model.bin", 954_931_957, "eda770548b0ac2432973dee6a99068fdf2120454e7599ea3b62acebde6aa1d5b"),
    SpectrogramDiffusionAsset("melgan/model.onnx", 60_487_709, "0f7bfb7c042cfed63b133aa26ec440f7b2d08192823fbc2363499696b3720603"),
    SpectrogramDiffusionAsset("scheduler/scheduler_config.json", 333, "cf1880b680d5aa09d977d4aa42dab8c0e3b77c4d598aeb39552589830e085231"),
)
FILES = tuple(asset.filename for asset in ASSETS)

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_spectrogram_diffusion_checkpoint(root: Path, variant: str) -> Path:
    target = variant_dir(root, variant)
    for asset in ASSETS:
        path = target / asset.filename
        if not path.is_file():
            raise RuntimeError(
                f"Spectrogram Diffusion checkpoint is incomplete: missing {asset.filename}"
            )
        size = path.stat().st_size
        digest = _sha256(path)
        if size != asset.size or digest != asset.sha256:
            raise RuntimeError(
                f"Spectrogram Diffusion {asset.filename} is {size} bytes with sha256 "
                f"{digest}; expected {asset.size} and {asset.sha256}"
            )
    return target


def missing_spectrogram_diffusion_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_spectrogram_diffusion_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id, revision=revision, local_dir=str(target), allow_patterns=list(FILES),
    )
    validate_spectrogram_diffusion_checkpoint(root, variant)
    return {
        "variant_dir": str(target), "repo_id": repo_id, "revision": revision,
        "files": {asset.filename: {"bytes": asset.size, "sha256": asset.sha256} for asset in ASSETS},
    }
