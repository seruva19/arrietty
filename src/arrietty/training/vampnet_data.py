"""Load mono 44.1 kHz audio clips for VampNet, without text conditioning.

Clips use a whole number of 768-sample codec frames. Training encodes audio
after cropping, so random offsets are not fixed by a cached token sequence.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig

# The released codec: 44.1 kHz, hop 768, 14 codebooks.
SAMPLE_RATE = 44100
HOP_LENGTH = 768


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def clip_samples(seconds: float) -> int:
    """Round a duration down to a whole number of codec frames."""
    frames = max(1, int(seconds * SAMPLE_RATE) // HOP_LENGTH)
    return frames * HOP_LENGTH


def load_clip(path: Path, *, length: int, offset: int | None = None) -> Any:
    """One mono clip of exactly `length` samples at the codec's rate."""
    import torch
    import torchaudio

    if not path.is_file():
        raise ConfigError(f"VampNet audio file is missing: {path}")
    waveform, rate = torchaudio.load(str(path))
    if rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, rate, SAMPLE_RATE)
    waveform = waveform.mean(dim=0, keepdim=True)

    if waveform.shape[1] < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[1]))
    elif waveform.shape[1] > length:
        start = 0 if offset is None else min(offset, waveform.shape[1] - length)
        waveform = waveform[:, start : start + length]

    peak = waveform.abs().max()
    if float(peak) > 0:
        waveform = waveform / peak * 0.9
    return waveform


class VampNetManifestDataset:
    def __init__(self, config: RunConfig, *, seed: int = 0):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "vampnet")
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("VampNet manifest is empty")
        column = self.section.audio_column
        if column not in self.rows[0]:
            raise ConfigError(
                f"VampNet manifest has no '{column}' column; it needs audio and nothing "
                f"else. Columns are {', '.join(self.rows[0])}"
            )
        self.length = clip_samples(self.section.clip_seconds)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def audio_path(self, index: int) -> Path:
        return _resolve(self.manifest, self.rows[index][self.section.audio_column])

    def __getitem__(self, index: int) -> Any:
        return load_clip(
            self.audio_path(index),
            length=self.length,
            offset=self.rng.randrange(0, max(1, self.length * 4)),
        )


def collate_vampnet(items: list[Any]) -> Any:
    """Every clip is the same length, so this is a plain stack."""
    import torch

    return torch.stack(items)
