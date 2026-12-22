from __future__ import annotations

import csv
from pathlib import Path

from arrietty.config import ConfigError, RunConfig


def read_audiocraft_rows(config: RunConfig) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("AudioCraft training requires an existing manifest")
    rows: list[dict[str, str]] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), 1):
            caption = str(row.get(config.audiocraft.caption_column) or "").strip()
            audio = _path(manifest, row.get("audio_path"))
            if not caption or audio is None or not audio.is_file():
                raise ConfigError(f"AudioCraft manifest row {index} needs caption and existing audio_path")
            item = dict(row); item["caption"] = caption; item["audio_path"] = str(audio)
            for key, column in (("reference_audio_path", config.audiocraft.reference_audio_column),
                                ("drums_audio_path", config.audiocraft.drums_audio_column)):
                resolved = _path(manifest, row.get(column))
                if resolved is not None:
                    item[key] = str(resolved)
            rows.append(item)
    if not rows:
        raise ConfigError("AudioCraft manifest is empty")
    return rows


def _path(manifest: Path, value: str | None) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else (manifest.parent / path).resolve()
