"""Checkpoint provisioning for AnyAccomp.

The authors' Hugging Face repository `amphion/anyaccomp` (CC BY 4.0), pinned by revision and every file by digest:

* `pretrained/flow_matching/pytorch_model.bin` - the flow-matching transformer, saved as safetensors;
* `pretrained/vq/pytorch_model.bin` - the chromagram VQ-VAE; only the encoder and quantiser are kept (the melodic codes
  are all AnyAccomp reads), and the provenance lists the prefixes that were dropped;
* `pretrained/vocoder/model.safetensors` - the 24 kHz Vocos vocoder, copied.

Pickles are read only after their digest matches; each is tried weights-only first, and the provenance records whether
that sufficed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO = ("amphion/anyaccomp", "9aa9e62427337bf1df4caa3c4f3e6ad934522e71")
CODE = ("AmphionTeam/AnyAccomp", "82604b5e3107944ad4c49fc64900b86118ae2c62")
FLOW = ("pretrained/flow_matching/pytorch_model.bin", 880_790_586, "e6802bd1123935a54e990cb8d3897a18190df6c53f73db021baa28c420721129")
VQ = ("pretrained/vq/pytorch_model.bin", 177_202_134, "9d7f48cefea30602b2148c057faf14ecad168184e8063c8377dd57f208dc65fc")
VOCODER = ("pretrained/vocoder/model.safetensors", 1_020_206_416, "1b7efd04c71c058cd00b4e9a91c761b31da745f878b7d7ee839e157104d3a7da")

FLOW_SAFETENSORS = "flow_matching.safetensors"
VQ_SAFETENSORS = "vq_encoder.safetensors"
VOCODER_SAFETENSORS = "vocoder.safetensors"
# three tensors of a tag-conditioned training variant that the released model class never builds or reads
FLOW_DROPPED_PREFIXES = ("tag_infilling_emb", "tag_emb.")
# the VQ-VAE's reconstruction half, which the quantiser-only model does not build
VQ_DROPPED_PREFIXES = ("decoder.", "chromagram_output_layer.")
VARIANT_DIRS = {"anyaccomp": "anyaccomp"}
FILES = (FLOW_SAFETENSORS, VQ_SAFETENSORS, VOCODER_SAFETENSORS, "PROVENANCE.json")
TERMS = "CC BY 4.0 weights (amphion/anyaccomp), MIT code (AmphionTeam/AnyAccomp); attribute the authors"


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_anyaccomp_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(staging: Path, pin: tuple[str, int, str]) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=REPO[0], revision=REPO[1], filename=name, local_dir=str(staging)))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{REPO[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}. Removed.")
    return path


def _load(path: Path) -> tuple[dict, bool]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True), True
    except Exception:  # noqa: BLE001 - the digest already matched the pinned file
        return torch.load(str(path), map_location="cpu", weights_only=False), False


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    tensors = {key: value.detach().clone().contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def download_anyaccomp_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown AnyAccomp variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    path = _fetch(staging, FLOW)
    state, weights_only = _load(path)
    dropped = sorted(k for k in state if k.startswith(FLOW_DROPPED_PREFIXES))
    count = _save({k: v for k, v in state.items() if k not in dropped}, target / FLOW_SAFETENSORS,
                  f"{REPO[0]}@{REPO[1]} {FLOW[0]} sha256 {FLOW[2]}")
    provenance["flow_matching"] = {"file": FLOW[0], "sha256": FLOW[2], "tensors": count, "dropped": dropped,
                                   "loaded_weights_only": weights_only}
    del state
    path.unlink()

    path = _fetch(staging, VQ)
    state, weights_only = _load(path)
    kept = {k: v for k, v in state.items() if not k.startswith(VQ_DROPPED_PREFIXES)}
    count = _save(kept, target / VQ_SAFETENSORS, f"{REPO[0]}@{REPO[1]} {VQ[0]} sha256 {VQ[2]} (encoder and quantiser)")
    provenance["vq"] = {"file": VQ[0], "sha256": VQ[2], "tensors": count, "dropped_tensors": len(state) - len(kept),
                        "dropped_prefixes": list(VQ_DROPPED_PREFIXES), "loaded_weights_only": weights_only}
    del state
    path.unlink()

    path = _fetch(staging, VOCODER)
    shutil.move(str(path), str(target / VOCODER_SAFETENSORS))
    provenance["vocoder"] = {"file": VOCODER[0], "sha256": VOCODER[2]}
    shutil.rmtree(staging)
    provenance["repository"] = {"repo": REPO[0], "revision": REPO[1], "code_commit": CODE[1], "terms": TERMS}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "flow_tensors": str(provenance["flow_matching"]["tensors"]), "vq_tensors": str(provenance["vq"]["tensors"])}
