"""Checkpoint provisioning for the Anticipatory Music Transformer.

Four released sizes, all Apache-2.0 and ungated. They are plain GPT-2 checkpoints, so
the whole repository is four files and nothing needs excluding.

The checkpoints carry a `token_out_embeddings` key that transformers reports as
UNEXPECTED. It is a null placeholder; the released model ties its embeddings.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "music-small-800k": ("stanford-crfm/music-small-800k", "fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5"),
    "music-medium-800k": ("stanford-crfm/music-medium-800k", "93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6"),
    "music-large-800k": ("stanford-crfm/music-large-800k", "e206a88d4658661c2757573eae724d5b27213824"),
    "music-medium-100k": ("stanford-crfm/music-medium-100k", "917320913ca67a099bd84cffbde455ade894f0eb"),
}

# Three of the four ship `pytorch_model.bin`; `music-large-800k` ships safetensors
# instead. The presence check accepts either rather than naming one.
FILES = ("config.json", "pytorch_model.bin")

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_anticipatory_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    if (target / "config.json").is_file() and any(target.glob("*.safetensors")):
        return []
    return [name for name in FILES if not (target / name).is_file()]


def download_anticipatory_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target))
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
