"""Checkpoint provisioning for Textune.

The checkpoint and tokenizer come from one pinned MIT-licensed repository.
The tokenizer files come with it because the target side is ordinary BART text: the ABC
notation is tokenised with the same RoBERTa BPE as the English prompt, which is why
there is no separate music vocabulary to fetch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "textune-base": ("sander-wood/text-to-music", "e81a6adbef0277cfa2299cb9884e9440a31923b8"),
}

@dataclass(frozen=True, slots=True)
class TextuneAsset:
    filename: str
    size: int
    sha256: str


ASSETS = (
    TextuneAsset("config.json", 1_731, "c6ea48e5f252242770a732ed71e6f6fe1e29fc239d514f3470139689999525f0"),
    TextuneAsset("pytorch_model.bin", 557_969_145, "358ef1222e6a9ee5e7b5d6e6f90766058eff7acd2ffe10eb90e120c72fc67e39"),
    TextuneAsset("tokenizer.json", 1_355_863, "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e"),
    TextuneAsset("vocab.json", 898_823, "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655"),
    TextuneAsset("merges.txt", 456_318, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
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


def validate_textune_checkpoint(root: Path, variant: str) -> Path:
    target = variant_dir(root, variant)
    for asset in ASSETS:
        path = target / asset.filename
        if not path.is_file():
            raise RuntimeError(f"Textune checkpoint is incomplete: missing {asset.filename}")
        size = path.stat().st_size
        digest = _sha256(path)
        if size != asset.size or digest != asset.sha256:
            raise RuntimeError(
                f"Textune {asset.filename} is {size} bytes with sha256 {digest}; "
                f"expected {asset.size} and {asset.sha256}"
            )
    return target


def missing_textune_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_textune_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id, revision=revision, local_dir=str(target),
        allow_patterns=list(FILES),
    )
    validate_textune_checkpoint(root, variant)
    return {
        "variant_dir": str(target), "repo_id": repo_id, "revision": revision,
        "files": {asset.filename: {"bytes": asset.size, "sha256": asset.sha256} for asset in ASSETS},
    }
