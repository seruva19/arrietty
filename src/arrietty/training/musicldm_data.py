from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.openmusic_data import extract_openmusic_features


class MusicLDMDataset:
    def __init__(self, config: RunConfig):
        manifest = config.dataset.manifest_csv; assert manifest is not None
        self.rows: list[tuple[Path, str]] = []
        for index, row in enumerate(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")), 1):
            raw, caption = str(row.get("audio_path") or "").strip(), str(row.get(config.musicldm.caption_column) or "").strip()
            audio = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not audio.is_file() or not caption: raise ConfigError(f"MusicLDM row {index} needs audio_path and caption")
            self.rows.append((audio, caption))
        if not self.rows: raise ConfigError("MusicLDM manifest is empty")
        self.duration = config.musicldm.duration_seconds
        self.cache = config.trainer.precompute_cache_dir / "musicldm" / "mel"; self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int: return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        audio, caption = self.rows[index]
        audio_sha256 = _digest(audio)
        fingerprint = f"{audio_sha256}:{self.duration}"
        cached = self.cache / f"{hashlib.sha256(fingerprint.encode()).hexdigest()[:24]}.pt"
        if cached.is_file(): mel = torch.load(cached, map_location="cpu", weights_only=True)
        else:
            mel = extract_openmusic_features(audio, duration=self.duration)["fbank"]
            mel = torch.nn.functional.pad(mel[:1024], (0, 0, 0, max(0, 1024 - mel.shape[0])))
            torch.save(mel, cached)
        return {"mel": mel.unsqueeze(0), "caption": caption, "source_sha256": audio_sha256}


def collate_musicldm(items: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "mel": torch.stack([item["mel"] for item in items]),
        "caption": [item["caption"] for item in items],
        "source_sha256": [item["source_sha256"] for item in items],
    }


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
