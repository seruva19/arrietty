"""Immutable Moonbeam release pins and safe one-time checkpoint conversion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOURCE_REPO = ("guozixunnicolas/Moonbeam", "4e2c015c89ae44a9542a7e9a67f9d7098f487ef1")
CONDITIONAL_SOURCE_REPO = (
    "guozixunnicolas/Moonbeam",
    "9800a4f24f1fa6464cd74227ec8346f0037efd35",
)
HF_REPO = "guozixunnicolas/moonbeam-midi-foundation-model"
HF_REVISION = "0fd9afc7b9feca9eee2723fd26f80218484e108c"
TERMS = (
    "conditional: Apache-2.0 top-level/model/tokenizer files; mixed stale proprietary "
    "classifier and Meta/Llama file-level terms elsewhere in the source repository"
)


@dataclass(frozen=True, slots=True)
class MoonbeamAsset:
    filename: str
    sha256: str
    size: int
    config_name: str


ASSETS = {
    "moonbeam-309m": MoonbeamAsset(
        "moonbeam_309M.pt",
        "9bdc14ef0b7075529b58e38fcac6d4ee5f502a598b7c0505755920046a3cf710",
        618_898_970,
        "model_config_small.json",
    ),
    "moonbeam-839m": MoonbeamAsset(
        "moonbeam_839M.pt",
        "290255603ee940cfaa59e0dc1ca498cbb090df4747e026e6ab107ca79b9d4c40",
        1_677_779_478,
        "model_config.json",
    ),
}
FILES = ("model.safetensors", "model_config.json", "PROVENANCE.json")

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "moonbeam-309m": {
        "hidden_size": 1536, "intermediate_size": 5376, "num_hidden_layers": 9,
        "num_attention_heads": 12, "num_key_value_heads": 6, "max_len": 1024,
        "onset_vocab_size": 1026, "dur_vocab_size": 1026, "octave_vocab_size": 13,
        "pitch_class_vocab_size": 14, "instrument_vocab_size": 131,
        "velocity_vocab_size": 130, "decode_vocab_size": 2341,
        "decoder": {"hidden_size": 1024, "num_hidden_layers": 2},
    },
    "moonbeam-839m": {
        "hidden_size": 1920, "intermediate_size": 6720, "num_hidden_layers": 15,
        "num_attention_heads": 12, "num_key_value_heads": 6, "max_len": 1024,
        "onset_vocab_size": 4099, "dur_vocab_size": 4099, "octave_vocab_size": 13,
        "pitch_class_vocab_size": 14, "instrument_vocab_size": 131,
        "velocity_vocab_size": 130, "decode_vocab_size": 8487,
        "decoder": {"hidden_size": 1536, "num_hidden_layers": 4},
    },
}


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_release_pickle(path: Path, variant: str) -> None:
    asset = ASSETS.get(variant)
    if asset is None:
        raise ValueError(f"Unknown Moonbeam variant: {variant}")
    actual_size, actual_sha = path.stat().st_size, sha256_file(path)
    if actual_size != asset.size or actual_sha != asset.sha256:
        raise RuntimeError(
            f"Moonbeam {variant} checkpoint is {actual_size} bytes with sha256 {actual_sha}; "
            f"expected {asset.size} and {asset.sha256}. Refusing to deserialize it."
        )


def _tensor_state(payload: Any) -> dict[str, Any]:
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict) or not state:
        raise RuntimeError("Moonbeam checkpoint does not contain a non-empty tensor state dictionary")
    normalized: dict[str, Any] = {}
    for name, tensor in state.items():
        if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
            raise RuntimeError(f"Moonbeam checkpoint entry is not a tensor: {name!r}")
        key = str(name)
        if key.startswith("module."):
            key = key[7:]
        normalized[key] = tensor.detach().cpu().contiguous()
    return normalized


def convert_release_pickle(source: Path, destination: Path, variant: str) -> None:
    """Verify first, then use PyTorch's tensor-only unpickler and emit safetensors."""
    import torch
    from safetensors.torch import save_file

    validate_release_pickle(source, variant)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    state = _tensor_state(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".safetensors.partial")
    save_file(
        state,
        str(partial),
        metadata={"format": "moonbeam-base", "source_sha256": ASSETS[variant].sha256},
    )
    partial.replace(destination)


def missing_moonbeam_checkpoints(root: Path, variant: str) -> list[str]:
    if variant not in ASSETS:
        return [f"unsupported variant: {variant}"]
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_moonbeam_checkpoints(root: Path, variant: str) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    asset = ASSETS.get(variant)
    if asset is None:
        raise ValueError(f"Unknown Moonbeam variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(repo_id=HF_REPO, revision=HF_REVISION, filename=asset.filename))
    validate_release_pickle(cached, variant)
    convert_release_pickle(cached, target / "model.safetensors", variant)
    (target / "model_config.json").write_text(
        json.dumps(MODEL_CONFIGS[variant], indent=2), encoding="utf-8"
    )
    (target / "PROVENANCE.json").write_text(
        json.dumps(
            {
                "repository": HF_REPO,
                "revision": HF_REVISION,
                "filename": asset.filename,
                "bytes": asset.size,
                "sha256": asset.sha256,
                "source": f"{SOURCE_REPO[0]}@{SOURCE_REPO[1]}",
                "conversion": "digest verified, torch.load(weights_only=True), safetensors",
                "terms": TERMS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"variant_dir": str(target), "cached_pickle": str(cached)}
