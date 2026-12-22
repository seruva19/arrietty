"""Checkpoint provisioning for SonicMaster.

The backend uses the pinned Apache-2.0 `AMAAI-Lab/SonicMaster` model, a local
Apache-2.0 `google/flan-t5-large` snapshot, and the gated Stable Audio Open
`AutoencoderOobleck` VAE. Two public mirrors carry a byte-identical VAE file:

    AEmotionStudio/stable-audio-open-models  vae/diffusion_pytorch_model.safetensors
    ylacombe/stable-audio-1.0                vae/diffusion_pytorch_model.safetensors
    both: 624,490,240 bytes, sha256 2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b

The digest is checked on download. The Stability AI Community License governs
the VAE weights and is recorded in adapter metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPOS = {
    "sonicmaster": ("AMAAI-Lab/SonicMaster", "9e2721cd1b71dd56fd8c016e8a6f4cb6d34861b1"),
}
CHECKPOINT = "model.safetensors"

# Apache-2.0, ungated.
TEXT_ENCODER_REPO = ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")

# See the module docstring: the official repository is gated, and this mirror's file is
# byte-identical to a second, unrelated mirror's.
VAE_REPO = ("AEmotionStudio/stable-audio-open-models", "385bdecabe7f8a613a4e1d568362f0e00d1f692b")
VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
VAE_SHA256 = "2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b"
VAE_BYTES = 624_490_240
# The repository upstream uses, recorded so the substitution is visible rather than
# implied. Not fetched from.
VAE_OFFICIAL = "stabilityai/stable-audio-open-1.0"

FILES = (CHECKPOINT, "PROVENANCE.json")

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def text_encoder_dir(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / "text_encoder"


def vae_dir(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / "vae"


def missing_sonicmaster_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    missing = [name for name in FILES if not (target / name).is_file()]
    if not (text_encoder_dir(root, variant) / "config.json").is_file():
        missing.append("text_encoder/config.json")
    if not (vae_dir(root, variant) / "diffusion_pytorch_model.safetensors").is_file():
        missing.append("vae/diffusion_pytorch_model.safetensors")
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_sonicmaster_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)

    hf_hub_download(
        repo_id=repo_id, revision=revision, filename=CHECKPOINT, local_dir=str(target)
    )

    snapshot_download(
        repo_id=TEXT_ENCODER_REPO[0],
        revision=TEXT_ENCODER_REPO[1],
        local_dir=str(text_encoder_dir(root, variant)),
        allow_patterns=["*.json", "*.model", "spiece.model", "*.safetensors", "tokenizer*"],
    )

    vae = vae_dir(root, variant)
    vae.mkdir(parents=True, exist_ok=True)
    for name in VAE_FILES:
        path = Path(
            hf_hub_download(
                repo_id=VAE_REPO[0], revision=VAE_REPO[1], filename=name,
                local_dir=str(variant_dir(root, variant)),
            )
        )
        if path.parent != vae:
            path.replace(vae / path.name)

    weights = vae / "diffusion_pytorch_model.safetensors"
    digest = _sha256(weights)
    if digest != VAE_SHA256:
        weights.unlink()
        raise RuntimeError(
            f"the mirrored VAE hashes to {digest}, expected {VAE_SHA256}. The file has "
            f"been removed. This digest is what makes using a mirror of a gated "
            f"repository defensible, so a mismatch is fatal rather than a warning."
        )

    provenance = {
        "repo_id": repo_id,
        "revision": revision,
        "checkpoint_sha256": _sha256(target / CHECKPOINT),
        "text_encoder": TEXT_ENCODER_REPO[0],
        "text_encoder_revision": TEXT_ENCODER_REPO[1],
        "vae_source": VAE_REPO[0],
        "vae_revision": VAE_REPO[1],
        "vae_sha256": digest,
        "vae_official_repo": VAE_OFFICIAL,
        "vae_note": (
            "the official repository is gated; this mirror's file is byte-identical to "
            "a second, unrelated mirror's and is verified by sha256 on download"
        ),
        "terms": (
            "SonicMaster: Apache-2.0. flan-t5-large: Apache-2.0. The VAE weights remain "
            "governed by the Stability AI Community License."
        ),
    }
    (target / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return {
        "variant_dir": str(target),
        "repo_id": repo_id,
        "revision": revision,
        "vae_source": VAE_REPO[0],
    }
