"""Checkpoint provisioning for TunesFormer.

The ungated MIT repository contains two model formats. `config.json` plus
`pytorch_model.bin` describe a flat 12-layer `GPT2LMHeadModel` over a 128-character
vocabulary: that is the single-decoder variant behind the Hugging Face Space, not the
paper's model. The paper's model - the dual decoder with bar patching - is
`weights.pth`, a training checkpoint with no config of its own, because its shape lives
in the repository's `config.py` rather than in the hub metadata.

This backend consumes the dual-decoder format, so provisioning fetches `weights.pth`
and its card and builds the two GPT-2 configurations from `config_tunesformer`.
Provisioning verifies the AdamW training checkpoint, reads it with
`weights_only=True`, and publishes only the model state as `model_state.pt`. The
original is removed afterwards and `PROVENANCE.json` records its source digest.

Not safetensors: the character decoder is a `GPT2LMHeadModel`, whose `lm_head.weight`
shares storage with `transformer.wte.weight`, and `safetensors` refuses aliased
storage. Cloning to break the alias would silently untie the weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

REPOS = {
    "tunesformer-base": ("sander-wood/tunesformer", "08a7404558cc4bcb2c0dfeca2a8f6bb65dafa3a2"),
}

# The upstream code this backend reimplements, pinned for the record. Nothing is
# vendored: `utils.py` is 250 lines and the parts that matter are restated with their
# reasons in `training/tunesformer.py`.
UPSTREAM = (
    "https://github.com/sander-wood/tunesformer",
    "9e20c1dd8dd93c9949025c3e531c147bc3778b70",
)

# What the released checkpoint is called upstream, and what provisioning reduces it to.
UPSTREAM_WEIGHTS = "weights.pth"
STATE_DICT = "model_state.pt"

FILES = (STATE_DICT, "PROVENANCE.json")

VARIANT_DIRS = {variant: variant for variant in REPOS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def missing_tunesformer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reduce_checkpoint(source: Path, target: Path) -> dict[str, Any]:
    """Keep the model weights, drop the optimiser, and record what was dropped.

    Returns the provenance payload. Split out from the download so it can be run - and
    tested - against a checkpoint that is already on disk.
    """
    import torch

    digest = _sha256(source)
    # The released checkpoint predates `weights_only`; it is a plain pickle of a dict
    # of state dicts, so it has to be read with the full unpickler once. Everything
    # after this reads `model_state.pt` with `weights_only=True`.
    checkpoint = torch.load(str(source), map_location="cpu", weights_only=True)
    if "model" not in checkpoint:
        raise RuntimeError(
            f"{source.name} has no 'model' key; got {sorted(checkpoint)}. Upstream saves "
            f"{{'model': ..., 'optimizer': ...}} and the loader depends on that shape."
        )
    state = checkpoint["model"]
    # Trained with DataParallel when more than one GPU was visible, which prefixes
    # every key. Strip it so the shape matches a plain `TunesFormer`.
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


def download_tunesformer_checkpoints(root: Path, variant: str) -> dict[str, str]:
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
