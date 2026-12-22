from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re


_WEIGHT_NAME = re.compile(r"^model(?:-\d{5}-of-\d{5})?\.safetensors$")


def missing_yue2_snapshot(directory: Path, label: str, *, tokenizer: bool = False) -> list[str]:
    missing: list[str] = []
    if not (directory / "config.json").is_file():
        missing.append(f"{label}/config.json")
    if tokenizer and not (directory / "qwen.tiktoken").is_file():
        missing.append(f"{label}/qwen.tiktoken")
    indexes = sorted(directory.glob("*.safetensors.index.json"))
    if indexes:
        referenced: set[str] = set()
        for index in indexes:
            try:
                payload = json.loads(index.read_text(encoding="utf-8"))
                names = {str(name) for name in payload.get("weight_map", {}).values()}
            except (OSError, ValueError, TypeError, AttributeError):
                missing.append(f"{label}/{index.name} (invalid)")
                continue
            for name in names:
                path = PurePosixPath(name)
                if path.is_absolute() or len(path.parts) != 1 or not _WEIGHT_NAME.fullmatch(name):
                    missing.append(f"{label}/{index.name} (invalid shard reference)")
                else:
                    referenced.add(name)
        missing.extend(f"{label}/{name}" for name in sorted(referenced) if not (directory / name).is_file())
        if not referenced:
            missing.append(f"{label}/model weights")
    elif not (directory / "model.safetensors").is_file():
        missing.append(f"{label}/model weights")
    return missing
