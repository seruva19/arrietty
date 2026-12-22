from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arrietty.config import RunConfig
from arrietty.training.precompute_store import source_signature


def stable_audio3_cache_dir(config: RunConfig, data_dir: Path) -> Path:
    files = []
    for path in sorted(candidate for candidate in data_dir.iterdir() if candidate.is_file()):
        if path.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aif", ".aiff", ".txt"}:
            files.append(source_signature(path))
    identity = {
        "backend": "stable_audio3", "variant": config.trainer.model_variant,
        "duration": config.dataset.max_duration, "files": files,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return config.trainer.precompute_cache_dir / "stable_audio3" / config.trainer.model_variant / hashlib.sha256(encoded).hexdigest()[:32]


def reusable_stable_audio3_cache(path: Path, config: RunConfig) -> bool:
    if not config.trainer.precompute_reuse or config.trainer.precompute_rebuild:
        return False
    stems = {item.stem for item in path.glob("*.npy") if item.name != "silence.npy"}
    return (path / "silence.npy").is_file() and bool(stems) and all((path / f"{stem}.json").is_file() for stem in stems)
