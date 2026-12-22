from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from arrietty.config import RunConfig


class MuseControlCache:
    def __init__(self, config: RunConfig, workspace: Path, metadata: Path) -> None:
        self.config = config
        self.workspace = workspace
        self.root = config.trainer.precompute_cache_dir / "musecontrollite" / _cache_key(config, metadata)

    def restore(self) -> tuple[bool, bool]:
        reusable = self.config.trainer.precompute_reuse and not self.config.trainer.precompute_rebuild
        conditions = reusable and self.config.trainer.precompute_conditioning_embeddings and self._restore_dir(
            "conditions", "mtg_full_47s_conditions"
        )
        latents = reusable and self.config.trainer.precompute_vae_latents and self._restore_dir("latents", "latents")
        return conditions, latents

    def store(self, *, conditions: bool, latents: bool) -> None:
        if conditions and self.config.trainer.precompute_conditioning_embeddings:
            self._store_dir("mtg_full_47s_conditions", "conditions")
        if latents and self.config.trainer.precompute_vae_latents:
            self._store_dir("latents", "latents")

    def _restore_dir(self, cache_name: str, workspace_name: str) -> bool:
        source = self.root / cache_name
        if not source.is_dir():
            return False
        target = self.workspace / workspace_name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        return True

    def _store_dir(self, workspace_name: str, cache_name: str) -> None:
        source = self.workspace / workspace_name
        if not source.is_dir():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / cache_name
        temporary = self.root / f".{cache_name}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        shutil.copytree(source, temporary)
        if target.exists():
            shutil.rmtree(target)
        temporary.replace(target)


def _cache_key(config: RunConfig, metadata: Path) -> str:
    rows = json.loads(metadata.read_text(encoding="utf-8"))
    audio_root = metadata.parent / "audio"
    identity = {
        "format": 1,
        "conditions": list(config.musecontrol.condition_types),
        "stereo_melody": config.musecontrol.stereo_melody,
        "rows": [
            {"caption": row["Qwen_caption"], "audio": _digest(audio_root / row["path"])}
            for row in rows
        ],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:32]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
