"""Checkpoint provisioning for Arranger.

The pretrained models are committed to the code repository itself (`models/<dataset>/lstm/bidirectional_embedding/
best_model.hdf5`, MIT like the rest of the repository; no separate terms). Each is fetched from the pinned commit,
checked against its size and sha256, converted to this backend's PyTorch state dict and saved as safetensors; the HDF5
file is then removed, so h5py is needed only here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

CODE = ("salu133445/arranger", "7de1051c39d0c240eefaf3fa2a7ca24236a52cda")
RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
VARIANT_FILES = {
    "arranger-lmd-bilstm": ("models/lmd/lstm/bidirectional_embedding/best_model.hdf5", 1_349_912,
                            "f8c49e8fccb34654ad3c782f9e50bd6104b00c891018ca8f604a1fcb5d5652f9", 5),
    "arranger-bach-bilstm": ("models/bach/lstm/bidirectional_embedding/best_model.hdf5", 1_349_400,
                             "89eb1d2027a2624b87c6abb139fcbcb09b98c7327ee93066f21d0caa3080385f", 4),
}
FILES = ("model.safetensors", "PROVENANCE.json")


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_arranger_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_arranger_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    from arrietty.training.arranger_runtime import build_model, keras_to_torch, load_state, read_hdf5

    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown Arranger variant: {variant}")
    path, size, sha, n_tracks = VARIANT_FILES[variant]
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    staging = target / "best_model.hdf5"
    url = RAW_URL.format(repo=CODE[0], commit=CODE[1], path=path)
    with urllib.request.urlopen(url, timeout=120) as response, staging.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)
    actual = (staging.stat().st_size, _sha256(staging))
    if actual != (size, sha):
        staging.unlink()
        raise RuntimeError(f"{path} is {actual[0]} bytes with sha256 {actual[1]}; the pinned file is {size} and {sha}. Removed.")
    weights = read_hdf5(staging)
    state = keras_to_torch(weights)
    model = build_model(n_tracks)
    load_state(model, state)  # every tensor accounted for, in both directions
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(target / "model.safetensors"),
              metadata={"source": f"{CODE[0]}@{CODE[1]} {path} sha256 {sha}"})
    staging.unlink()
    provenance = {"repo": CODE[0], "commit": CODE[1], "file": path, "bytes": size, "sha256": sha, "n_tracks": n_tracks,
                  "keras_weights": len(weights), "keras_parameters": int(sum(v.size for v in weights.values())),
                  "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                  "terms": "MIT (repository LICENSE; the models are committed to the same repository)"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    del torch
    return {"variant_dir": str(target), "tensors": str(len(state))}
