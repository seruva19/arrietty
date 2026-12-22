"""Checkpoint provisioning for Riffusion.

The repository is a standard diffusers pipeline directory, so the whole thing is
fetched rather than a list of individual files. Three things in it are deliberately
skipped: the 14.5 GB single-file `.ckpt` (the same weights again, in the other
layout), the traced UNet (a TorchScript artefact that cannot be adapted), and the
safety checker (an image classifier not loaded for mel-spectrogram generation).

The release provides weights as `.bin` files.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "riffusion-base": ("riffusion/riffusion-model-v1", "8f2e752c74e8316c6eb4fdaa6598a46ce1d88af5"),
}

# The components the pipeline actually loads.
ALLOW_PATTERNS = (
    "model_index.json",
    "unet/*",
    "vae/*",
    "text_encoder/*",
    "tokenizer/*",
    "scheduler/*",
)
IGNORE_PATTERNS = ("unet_traced/*", "*.ckpt")

# Presence markers: one per component, so a half-finished download is detected.
FILES = (
    "model_index.json",
    "unet/diffusion_pytorch_model.bin",
    "vae/diffusion_pytorch_model.bin",
    "text_encoder/pytorch_model.bin",
    "tokenizer/vocab.json",
)

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_riffusion_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_riffusion_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target),
        allow_patterns=list(ALLOW_PATTERNS),
        ignore_patterns=list(IGNORE_PATTERNS),
    )
    return {"variant_dir": str(target), "repo_id": repo_id, "revision": revision}
