"""Checkpoint provisioning for MuseMorphose.

The weights are a single Zenodo artefact rather than a Hugging Face repository, so
this fetches a pinned URL instead of calling `snapshot_download`. Zenodo records are
immutable once published, which gives the same guarantee a pinned revision does.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ZENODO_RECORD = "5119525"
WEIGHTS_URL = (
    f"https://zenodo.org/record/{ZENODO_RECORD}/files/musemorphose_pretrained_weights.pt?download=1"
)
WEIGHTS_NAME = "musemorphose_pretrained_weights.pt"
# Recorded from the published artefact; a short read means a truncated download.
EXPECTED_BYTES = 359_717_524
EXPECTED_SHA256 = "180b37f72f144f2dfafd2ece12bd092947861f1e75bc148facf3c282c65c10a0"

VARIANT_DIRS = {"musemorphose-base": "musemorphose-base"}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def weights_path(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / WEIGHTS_NAME


def missing_musemorphose_checkpoints(root: Path, variant: str) -> list[str]:
    path = weights_path(root, variant)
    if not path.is_file():
        return [WEIGHTS_NAME]
    # A partial file is worse than a missing one: it loads and fails obscurely.
    return [] if path.stat().st_size == EXPECTED_BYTES else [f"{WEIGHTS_NAME} (incomplete)"]


def verify_musemorphose_checkpoint(path: Path) -> None:
    """Verify the pinned released bytes before deserializing the PyTorch archive."""
    if path.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f"MuseMorphose checkpoint size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise RuntimeError(f"MuseMorphose checkpoint SHA-256 mismatch: {path}")


def download_musemorphose_checkpoints(root: Path, variant: str) -> dict[str, str]:
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    path = weights_path(root, variant)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as response, partial.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        verify_musemorphose_checkpoint(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return {"variant_dir": str(target), "weights": str(path), "record": ZENODO_RECORD}
