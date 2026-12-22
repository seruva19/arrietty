"""Manifest and audio preparation for GANSynth fine-tuning."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.training.gansynth_runtime import AUDIO_LENGTH, MAX_PITCH, MIN_PITCH, SAMPLE_RATE, crop_or_pad


def read_examples(config: Any) -> list[tuple[Path, int]]:
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    audio_key, pitch_key = config.gansynth.audio_column, config.gansynth.pitch_column
    if not rows or audio_key not in rows[0] or pitch_key not in rows[0]:
        raise ConfigError(f"GANSynth manifest needs {audio_key} and {pitch_key} columns: {manifest}")
    result = []
    for index, row in enumerate(rows, 1):
        raw = (row.get(audio_key) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        try:
            pitch = int(row.get(pitch_key, ""))
        except ValueError as exc:
            raise ConfigError(f"GANSynth row {index}: pitch is not an integer") from exc
        if not path.is_file() or not MIN_PITCH <= pitch <= MAX_PITCH:
            raise ConfigError(f"GANSynth row {index}: valid audio and pitch {MIN_PITCH}..{MAX_PITCH} required")
        result.append((path, pitch))
    return result


def load_wave(path: Path) -> Any:
    import librosa
    import numpy as np
    import soundfile as sf

    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != SAMPLE_RATE:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(crop_or_pad(wave, AUDIO_LENGTH), dtype=np.float32)


def batch_examples(rows: list[tuple[Path, int]], ids: list[int], device: Any) -> tuple[Any, list[int]]:
    import numpy as np
    import torch

    return torch.from_numpy(np.stack([load_wave(rows[i][0]) for i in ids])).to(device), [rows[i][1] for i in ids]
