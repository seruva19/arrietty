"""Clips for TangoFlux, read as upstream's `read_wav_file` reads them.

The first 30 s at the file's own rate, resampled to 44.1 kHz, mono duplicated to "fake stereo", each channel
right-padded to 30 s. No normalisation: upstream defines `normalize_wav` and never calls it. The duration token
carries the clip's real length, clamped to 30 s - upstream reads it from the manifest; here it is computed from the audio.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.tangoflux import MAX_SECONDS, SAMPLE_RATE


def read_rows(config: Any) -> list[dict[str, Any]]:
    section = config.tangoflux
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"TangoFlux manifest is empty: {manifest}")
    absent = [column for column in (section.audio_column, section.caption_column) if column not in rows[0]]
    if absent:
        raise ConfigError(f"TangoFlux manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
    items = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"TangoFlux row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        caption = (row.get(section.caption_column) or "").strip()
        if not caption:
            raise ConfigError(f"TangoFlux row {index}: the caption is empty")
        items.append({"audio": path, "caption": caption})
    return items


def read_clip(path: Path, *, seed: int | None = None) -> tuple[Any, float]:
    """(2, 1,323,000) float tensor and the real duration in seconds, clamped to 30."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    info = sf.info(str(path))
    frames = int(info.samplerate * MAX_SECONDS)
    start = seed % (info.frames - frames + 1) if seed is not None and info.frames > frames else 0
    data, rate = sf.read(str(path), start=start, frames=frames, always_2d=True, dtype="float32")
    waveform = torch.from_numpy(data.T.copy())
    duration = min(MAX_SECONDS, waveform.shape[1] / rate)
    if waveform.shape[0] >= 2:
        waveform = AF.resample(waveform[:2], rate, SAMPLE_RATE)
    else:
        waveform = AF.resample(waveform[:1], rate, SAMPLE_RATE).repeat(2, 1)
    target = int(SAMPLE_RATE * MAX_SECONDS)
    waveform = waveform[:, :target]
    if waveform.shape[1] < target:
        waveform = torch.nn.functional.pad(waveform, (0, target - waveform.shape[1]))
    return waveform, duration
