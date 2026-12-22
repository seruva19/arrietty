"""Manifest and exact spectral preparation for Magenta's NSynth baseline."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError

SAMPLE_RATE = 16_000
AUDIO_LENGTH = 64_000
N_FFT = 1024
HOP_LENGTH = 256
FREQ_BINS = 512
TIME_FRAMES = 256


def load_wave(path: Path) -> Any:
    import librosa
    import numpy as np
    import soundfile as sf

    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != SAMPLE_RATE:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=SAMPLE_RATE)
    if wave.size >= AUDIO_LENGTH:
        wave = wave[:AUDIO_LENGTH]
    else:
        wave = np.pad(wave, (0, AUDIO_LENGTH - wave.size))
    return np.ascontiguousarray(wave, dtype=np.float32)


def spectrogram(wave: Any) -> Any:
    """`utils.specgram(..., n_fft=1024, hop=256, mag_only=True)` plus reader padding."""
    import librosa
    import numpy as np

    stft = librosa.stft(wave, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP_LENGTH, center=True)
    magnitude = np.abs(stft)
    scaled = librosa.power_to_db(magnitude**2, amin=1e-13, top_db=120.0, ref=np.max) / 120.0 + 1.0
    padded = np.pad(scaled, ((0, 0), (0, TIME_FRAMES - scaled.shape[1])))
    return np.ascontiguousarray(padded[:FREQ_BINS, :TIME_FRAMES][None], dtype=np.float32)


def read_examples(config: Any) -> list[tuple[Path, int]]:
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    audio_key, pitch_key = config.nsynth.audio_column, config.nsynth.pitch_column
    if not rows or audio_key not in rows[0] or pitch_key not in rows[0]:
        raise ConfigError(f"NSynth manifest needs {audio_key} and {pitch_key} columns: {manifest}")
    result = []
    for index, row in enumerate(rows, 1):
        raw = (row.get(audio_key) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        try:
            pitch = int(row.get(pitch_key, ""))
        except ValueError as exc:
            raise ConfigError(f"NSynth row {index}: pitch is not an integer") from exc
        if not path.is_file() or not 0 <= pitch <= 127:
            raise ConfigError(f"NSynth row {index}: valid audio and MIDI pitch 0..127 required")
        result.append((path, pitch))
    return result


def batch_examples(rows: list[tuple[Path, int]], ids: list[int], device: Any) -> tuple[Any, Any]:
    import numpy as np
    import torch

    specs = np.stack([spectrogram(load_wave(rows[index][0])) for index in ids])
    pitches = torch.tensor([rows[index][1] for index in ids], dtype=torch.long, device=device)
    return torch.from_numpy(specs).to(device), pitches
