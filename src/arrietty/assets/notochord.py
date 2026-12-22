"""Pinned provisioning for the released Notochord Lakh model.

The upstream artifact is a Python/pickle Torch checkpoint.  It is never opened
until both its byte count and SHA-256 digest match this immutable release pin;
provisioning then extracts tensor-only weights into safetensors for normal runs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

SOURCE_REPO = ("Intelligent-Instruments-Lab/notochord", "ffa22b9f1eb48d8086ee4f25a37afd577d3e03de")
CHECKPOINT_URL = (
    "https://github.com/Intelligent-Instruments-Lab/iil-python-tools/releases/download/"
    "notochord-v0.4.0/notochord_lakh_50G_deep.pt"
)
CHECKPOINT_BYTES = 213_035_415
CHECKPOINT_SHA256 = "3959a4ce6a7f47038e98f1d2a6653a4c23b817f69cec407cb78c1f9ccde16c85"
FILES = ("model.safetensors", "model_config.json", "PROVENANCE.json")
TERMS = "MIT source; the release checkpoint has no separate licence file and its rights remain unverified"


def variant_dir(root: Path, variant: str = "lakh") -> Path:
    return Path(root) / variant


def missing_notochord_checkpoints(root: Path, variant: str) -> list[str]:
    if variant != "lakh":
        return [f"unsupported variant: {variant}"]
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pickle_asset(path: Path) -> None:
    """Fail before any deserialisation if the executable checkpoint changed."""
    actual = (path.stat().st_size, sha256_file(path))
    expected = (CHECKPOINT_BYTES, CHECKPOINT_SHA256)
    if actual != expected:
        raise RuntimeError(
            f"Notochord checkpoint is {actual[0]} bytes with sha256 {actual[1]}; "
            f"expected {expected[0]} bytes and {expected[1]}. Refusing to unpickle it."
        )


def download_notochord_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant != "lakh":
        raise ValueError(f"Unknown Notochord variant: {variant}")
    import torch
    from safetensors.torch import save_file

    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    raw = target / "notochord_lakh_50G_deep.pt.download"
    try:
        with urllib.request.urlopen(CHECKPOINT_URL, timeout=300) as response, raw.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle, 1 << 20)
        validate_pickle_asset(raw)
        # Security boundary: this is deliberately after validate_pickle_asset.
        checkpoint = torch.load(raw, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state")
        model_kw = checkpoint.get("kw", {}).get("model")
        if not isinstance(state, dict) or not state or not isinstance(model_kw, dict):
            raise RuntimeError("Pinned Notochord checkpoint does not contain model_state and kw.model")
        if any(not isinstance(value, torch.Tensor) for value in state.values()):
            raise RuntimeError("Pinned Notochord model_state contains a non-tensor value")
        from notochord.model import Notochord

        model = Notochord(**model_kw)
        parameter_names = set(dict(model.named_parameters()))
        missing_parameters = sorted(parameter_names - set(state))
        unexpected = sorted(set(state) - set(model.state_dict()))
        if missing_parameters or unexpected:
            raise RuntimeError(
                "Pinned Notochord state does not match its architecture: "
                f"missing parameters {missing_parameters[:8]}, unexpected tensors {unexpected[:8]}"
            )
        missing, unexpected_load = model.load_state_dict(state, strict=False)
        if unexpected_load or any(not name.startswith("cell_state_") for name in missing):
            raise RuntimeError(f"Pinned Notochord state accounting failed: missing {missing}, unexpected {unexpected_load}")
        save_file(
            {name: value.detach().cpu().contiguous() for name, value in state.items()},
            str(target / "model.safetensors"),
            metadata={"source_sha256": CHECKPOINT_SHA256, "format": "notochord-lakh"},
        )
        (target / "model_config.json").write_text(json.dumps(model_kw, indent=2), encoding="utf-8")
        (target / "PROVENANCE.json").write_text(json.dumps({
            "url": CHECKPOINT_URL,
            "bytes": CHECKPOINT_BYTES,
            "sha256": CHECKPOINT_SHA256,
            "source": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}",
            "terms": TERMS,
            "conversion": "digest-checked PyTorch pickle to tensor-only safetensors",
            "architecture": model_kw,
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "checkpoint_tensor_count": len(state),
            "runtime_only_missing_buffers": list(missing),
        }, indent=2), encoding="utf-8")
    finally:
        raw.unlink(missing_ok=True)
    return {"variant_dir": str(target), "source": CHECKPOINT_URL}
