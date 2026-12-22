"""Checkpoint provisioning for the Giant Music Transformer.

Apache-2.0, ungated. Only the two current medium checkpoints are offered - the large and
extra-large "legacy" models use a different width and absolute positions, and the author's
own package marks medium as the one to use. Both are bare `state_dict`s that upstream loads
with `weights_only=True`. Digests are the LFS pointers at the pinned revision.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "asigalov61/Giant-Music-Transformer"
REVISION = "2920a4b593b955186ed17f05238b0876604aa5c7"

# The author's pip package, whose tokeniser and loader this backend follows.
PACKAGE = ("https://github.com/asigalov61/giantmusictransformer", "b0175dae1e5fc4ad1d96ccda510252983276211e")

CHECKPOINTS = {
    "giantmusic-medium": (
        "Giant_Music_Transformer_Medium_Trained_Model_42174_steps_0.5211_loss_0.8542_acc.pth",
        1_930_243_358,
        "b56f5e029419fc743c9c11173ba824dddea5860038ec2f4856f9d6347778e66c",
    ),
    "giantmusic-medium-swapped": (
        "Giant_Music_Transformer_Medium_Swapped_Trained_Model_24663_steps_0.7008_loss_0.8106_acc.pth",
        1_930_243_358,
        "de542abd8e2145ca740c0955b78ebba54568fd5cf8c26ca559c7da14a62fcf71",
    ),
}

REPOS = {variant: (REPO_ID, REVISION) for variant in CHECKPOINTS}
VARIANT_DIRS = {variant: variant for variant in CHECKPOINTS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def checkpoint_path(root: Path, variant: str) -> Path:
    return variant_dir(root, variant) / CHECKPOINTS[variant][0]


def missing_giantmusic_checkpoints(root: Path, variant: str) -> list[str]:
    missing = [] if checkpoint_path(root, variant).is_file() else [CHECKPOINTS[variant][0]]
    if not (variant_dir(root, variant) / "PROVENANCE.json").is_file():
        missing.append("PROVENANCE.json")
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_giantmusic_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in CHECKPOINTS:
        raise ValueError(f"Unknown Giant Music Transformer variant: {variant}")
    filename, expected_bytes, expected_sha = CHECKPOINTS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo_id=REPO_ID, revision=REVISION, filename=filename, local_dir=str(target)))
    size, digest = path.stat().st_size, _sha256(path)
    if size != expected_bytes or digest != expected_sha:
        path.unlink()
        raise RuntimeError(
            f"{filename} is {size} bytes with sha256 {digest}; the pinned LFS pointer says "
            f"{expected_bytes} and {expected_sha}. Removed."
        )
    (target / "PROVENANCE.json").write_text(
        json.dumps(
            {"repo_id": REPO_ID, "revision": REVISION, "checkpoint": filename, "bytes": size,
             "sha256": digest, "package": PACKAGE[0], "package_revision": PACKAGE[1],
             "terms": "Apache-2.0"},
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"variant_dir": str(target), "repo_id": REPO_ID, "revision": REVISION}
