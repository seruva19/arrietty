from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.openmusic_data import extract_openmusic_features


class FluxMusicDataset:
    def __init__(self, config: RunConfig) -> None:
        manifest = config.dataset.manifest_csv
        if manifest is None or not manifest.is_file():
            raise ConfigError("FluxMusic requires an existing dataset.manifest_csv")
        self.duration = config.fluxmusic.duration_seconds
        self.rows: list[tuple[Path, str]] = []
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle), 1):
                caption = str(row.get(config.fluxmusic.caption_column) or "").strip()
                raw = str(row.get("audio_path") or row.get("path") or row.get("file") or "").strip()
                audio = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
                if not caption or not audio.is_file():
                    raise ConfigError(f"FluxMusic manifest row {index} needs a caption and existing audio")
                self.rows.append((audio, caption))
        if not self.rows:
            raise ConfigError("FluxMusic manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        audio, caption = self.rows[index]
        return {"caption": caption, "fbank": extract_openmusic_features(audio, duration=self.duration)["fbank"]}
