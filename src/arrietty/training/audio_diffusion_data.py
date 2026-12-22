from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.openmusic_data import extract_openmusic_features


class AudioDiffusionDataset:
    def __init__(self, config: RunConfig) -> None:
        from arrietty.training.music_flow import pairs_for

        pairs = pairs_for(config)
        if pairs:
            self.backend = config.trainer.backend
            self.duration = config.audio_diffusion.duration_seconds
            self.rows = [dict(caption=p.prompt, chosen_audio_path=str(p.chosen_audio),
                              rejected_audio_path=str(p.rejected_audio), weight=p.weight) for p in pairs]
            return
        manifest = config.dataset.manifest_csv
        if manifest is None or not manifest.is_file():
            raise ConfigError("Audio diffusion training requires an existing dataset.manifest_csv")
        section = config.audio_diffusion
        self.duration = section.duration_seconds
        self.backend = config.trainer.backend
        self.rows: list[dict[str, str]] = []
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle), 1):
                caption = str(row.get(section.caption_column) or "").strip()
                if not caption:
                    raise ConfigError(f"Audio diffusion manifest row {index} needs a caption")
                item = {"caption": caption}
                if section.objective == "dpo":
                    chosen = _resolve_audio(manifest, row, section.chosen_audio_column)
                    rejected = _resolve_audio(manifest, row, section.rejected_audio_column)
                    if not chosen.is_file() or not rejected.is_file():
                        raise ConfigError(f"TANGO 2 DPO row {index} needs existing chosen and rejected audio")
                    item.update(chosen_audio_path=str(chosen), rejected_audio_path=str(rejected))
                else:
                    audio = _resolve_audio(manifest, row, "audio_path")
                    if not audio.is_file():
                        raise ConfigError(f"Audio diffusion manifest row {index} needs an existing audio_path")
                    item["audio_path"] = str(audio)
                self.rows.append(item)
        if not self.rows:
            raise ConfigError("Audio diffusion manifest is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        row = self.rows[index]
        result: dict[str, Any] = dict(row)
        if self.backend in {"audioldm", "audioldm2"}:
            for prefix in (("chosen_", "rejected_") if "chosen_audio_path" in row else ("",)):
                fbank = extract_openmusic_features(Path(row[prefix + "audio_path"]), duration=self.duration)["fbank"]
                if fbank.shape[0] < 1024:
                    fbank = torch.nn.functional.pad(fbank, (0, 0, 0, 1024 - fbank.shape[0]))
                result[prefix + "fbank"] = fbank[:1024]
        return result


def _resolve_audio(manifest: Path, row: dict[str, str], column: str) -> Path:
    raw = str(row.get(column) or "").strip()
    path = Path(raw)
    return path if path.is_absolute() else (manifest.parent / path).resolve()
