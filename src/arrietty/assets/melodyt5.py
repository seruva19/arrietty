"""Checkpoint provisioning for MelodyT5.

The ungated MIT repository publishes `weights.pth` as an AdamW training checkpoint.
Provisioning verifies it, reads it with `weights_only=True`, and publishes only the
model state as `model_state.pt`. The original is removed afterwards and
`PROVENANCE.json` records its source digest.

Not safetensors, for the same reason as TunesFormer: the character decoder is a
`GPT2LMHeadModel` whose `lm_head.weight` shares storage with `transformer.wte.weight`,
and the patch-level stacks are *tied to each other*, so the checkpoint is full of
aliased tensors that `safetensors` refuses. Cloning to break the aliases would silently
untie weights the model depends on being tied.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

REPOS = {
    "melodyt5-base": ("sander-wood/melodyt5", "5c1594ff1a4c183b5c21635b2df29ebca54392ab"),
}

# The upstream code this backend reimplements, pinned for the record. Nothing is
# vendored: the parts that matter are restated with their reasons in
# `training/melodyt5_model.py` and `training/melodyt5.py`.
UPSTREAM = (
    "https://github.com/sanderwood/melodyt5",
    "9fc0e7dd02ba10a77b46f9d4a669451f17885fbc",
)

UPSTREAM_WEIGHTS = "weights.pth"
STATE_DICT = "model_state.pt"

FILES = (STATE_DICT, "PROVENANCE.json")

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_melodyt5_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reduce_checkpoint(source: Path, target: Path) -> dict[str, Any]:
    """Keep the model weights, drop the optimiser, and record what was dropped."""
    import torch

    digest = _sha256(source)
    # The released checkpoint predates `weights_only`; it is a plain pickle of a dict of
    # state dicts, so it has to be read with the full unpickler once. Everything after
    # this reads `model_state.pt` with `weights_only=True`.
    checkpoint = torch.load(str(source), map_location="cpu", weights_only=True)
    if "model" not in checkpoint:
        raise RuntimeError(
            f"{source.name} has no 'model' key; got {sorted(checkpoint)}. Upstream saves "
            f"{{'model': ..., 'optimizer': ...}} and the loader depends on that shape."
        )
    state = checkpoint["model"]
    # Trained under DataParallel when more than one GPU was visible, which prefixes
    # every key.
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    torch.save(state, str(target))

    return {
        "source": UPSTREAM_WEIGHTS,
        "source_sha256": digest,
        "source_bytes": source.stat().st_size,
        "dropped": sorted(key for key in checkpoint if key != "model"),
        "tensors": len(state),
        "values": sum(int(tensor.numel()) for tensor in state.values()),
        "state_dict_bytes": target.stat().st_size,
        "upstream_repo": UPSTREAM[0],
        "upstream_revision": UPSTREAM[1],
    }


def download_melodyt5_checkpoints(root: Path, variant: str) -> dict[str, str]:
    repo_id, revision = REPOS[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)

    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=UPSTREAM_WEIGHTS,
            local_dir=str(target),
        )
    )
    provenance = reduce_checkpoint(downloaded, target / STATE_DICT)
    provenance.update({"repo_id": repo_id, "revision": revision})
    (target / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    downloaded.unlink()

    return {
        "variant_dir": str(target),
        "repo_id": repo_id,
        "revision": revision,
        "tensors": str(provenance["tensors"]),
    }
