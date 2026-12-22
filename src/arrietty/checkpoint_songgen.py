from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re


_SHARD_NAME = re.compile(
    r"^(?:model-\d{5}-of-\d{5}\.safetensors|pytorch_model-\d{5}-of-\d{5}\.bin)$"
)


def missing_songgen_snapshot(
    directory: Path, label: str, *, require_generation_assets: bool = False
) -> list[str]:
    """Return missing HF config/weight files without discarding partial snapshots."""
    missing: list[str] = []
    if not (directory / "config.json").is_file():
        missing.append(f"{label}/config.json")
    if require_generation_assets:
        for name in ("generation_config.json", "tokenizer_config.json"):
            if not (directory / name).is_file():
                missing.append(f"{label}/{name}")
        tokenizer_files = ("tokenizer.json", "vocab.json", "spiece.model", "sentencepiece.bpe.model")
        if not any((directory / name).is_file() for name in tokenizer_files):
            missing.append(f"{label}/tokenizer files")
    safetensors = directory / "model.safetensors"
    pytorch = directory / "pytorch_model.bin"
    if safetensors.is_file():
        if safetensors.stat().st_size == 0:
            missing.append(f"{label}/model weights")
        return missing
    safetensors_index = directory / "model.safetensors.index.json"
    pytorch_index = directory / "pytorch_model.bin.index.json"
    index = safetensors_index if safetensors_index.is_file() else (
        None if pytorch.is_file() else pytorch_index
    )
    if index is not None and index.is_file():
        referenced: set[str] = set()
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
            names = {str(name) for name in payload.get("weight_map", {}).values()}
        except (OSError, ValueError, TypeError, AttributeError):
            missing.append(f"{label}/{index.name} (invalid)")
            names = set()
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or len(path.parts) != 1 or not _SHARD_NAME.fullmatch(name):
                missing.append(f"{label}/{index.name} (invalid shard reference)")
            else:
                referenced.add(name)
        missing.extend(
            f"{label}/{name}"
            for name in sorted(referenced)
            if not (directory / name).is_file() or (directory / name).stat().st_size == 0
        )
        if not referenced:
            missing.append(f"{label}/model weights")
    elif not pytorch.is_file() or pytorch.stat().st_size == 0:
        missing.append(f"{label}/model weights")
    return missing
