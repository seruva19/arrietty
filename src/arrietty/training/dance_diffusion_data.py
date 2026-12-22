"""Dataset for Dance Diffusion: audio, and nothing else.

There is no caption column because the model has no text encoder and no
cross-attention. A manifest for this backend needs one column.

Clips are a fixed number of samples, read from the checkpoint rather than configured,
because each released variant has its own - 4.096 s at 16 kHz for maestro, 1.365 s at
48 kHz for glitch. Files shorter than a clip are padded; longer ones are cropped, at a
random offset per epoch so one recording is not reduced to its opening seconds.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def load_clip(path: Path, *, sample_rate: int, channels: int, length: int,
              offset: int | None = None) -> Any:
    """Load one fixed-size clip, resampled and channel-matched."""
    import torch
    import torchaudio

    if not path.is_file():
        raise ConfigError(f"Dance Diffusion audio file is missing: {path}")
    waveform, rate = torchaudio.load(str(path))
    if rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, rate, sample_rate)
    if waveform.shape[0] < channels:
        waveform = waveform.repeat(channels, 1)
    waveform = waveform[:channels]

    if waveform.shape[1] < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[1]))
    elif waveform.shape[1] > length:
        start = 0 if offset is None else min(offset, waveform.shape[1] - length)
        waveform = waveform[:, start : start + length]

    # The model works in [-1, 1]; the sampler clamps to it on the way out.
    peak = waveform.abs().max()
    if float(peak) > 1.0:
        waveform = waveform / peak
    return waveform


class DanceDiffusionManifestDataset:
    def __init__(self, config: RunConfig, *, sample_rate: int, channels: int, length: int,
                 seed: int = 0):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "dance_diffusion")
        self.sample_rate = sample_rate
        self.channels = channels
        self.length = length
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Dance Diffusion manifest is empty")
        column = self.section.audio_column
        if column not in self.rows[0]:
            raise ConfigError(
                f"Dance Diffusion manifest has no '{column}' column; it needs audio and "
                f"nothing else. Columns are {', '.join(self.rows[0])}"
            )
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def audio_path(self, index: int) -> Path:
        return _resolve(self.manifest, self.rows[index][self.section.audio_column])

    def __getitem__(self, index: int) -> Any:
        offset = None
        if self.section.random_crop:
            # Drawn without knowing the file length; `load_clip` clamps it.
            offset = self.rng.randrange(0, max(1, self.length * 8))
        return load_clip(
            self.audio_path(index),
            sample_rate=self.sample_rate, channels=self.channels,
            length=self.length, offset=offset,
        )


def collate_dance_diffusion(items: list[Any]) -> Any:
    """Every clip is the same fixed size, so this is a plain stack."""
    import torch

    return torch.stack(items)
