"""Dataset for Seed-VC: audio, and nothing else.

No captions, no transcripts, no speaker labels. Voice conversion is trained by
reconstruction - the model rebuilds a clip from its own content and its own speaker
embedding - so a manifest of bare audio paths is complete.

The mel is computed by the vendored `modules/audio.mel_spectrogram`, not by anything
written here. That matters: it uses the HiFi-GAN convention of reflect-padding by
`(n_fft - hop) / 2` with `center=False`, and the vocoder was trained against exactly
that. Reimplementing it with torchaudio's centred default would shift every frame by
half a window and produce audio that is quietly worse.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.seedvc import HOP_LENGTH, N_MELS, SAMPLE_RATE

# The released preset's spectrogram parameters.
N_FFT = 1024
WIN_LENGTH = 1024
F_MIN = 0
F_MAX = 8000
# The content encoder and the speaker encoder both work at 16 kHz.
CONTENT_RATE = 16000


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def clip_samples(frames: int) -> int:
    return frames * HOP_LENGTH


def load_clip(path: Path, *, samples: int, offset: int | None = None, normalize_peak: bool = True) -> Any:
    """One mono clip of exactly `samples` at the model's 22.05 kHz."""
    import torch
    import torchaudio

    if not path.is_file():
        raise ConfigError(f"Seed-VC audio file is missing: {path}")
    waveform, rate = torchaudio.load(str(path))
    if rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, rate, SAMPLE_RATE)
    waveform = waveform.mean(dim=0)

    if waveform.shape[0] < samples:
        waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[0]))
    elif waveform.shape[0] > samples:
        start = 0 if offset is None else min(offset, waveform.shape[0] - samples)
        waveform = waveform[start : start + samples]

    peak = waveform.abs().max()
    if normalize_peak and float(peak) > 0:
        # The vendored mel function warns above 1.0, and the vocoder expects this range.
        waveform = waveform / peak * 0.95
    return waveform


def mel_of(vendor_root: Path, waveform: Any) -> Any:
    """The vendored mel, called rather than reimplemented."""
    import sys

    entry = str(vendor_root)
    sys.path.insert(0, entry)
    try:
        from modules.audio import mel_spectrogram
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
    return mel_spectrogram(
        waveform, n_fft=N_FFT, num_mels=N_MELS, sampling_rate=SAMPLE_RATE,
        hop_size=HOP_LENGTH, win_size=WIN_LENGTH, fmin=F_MIN, fmax=F_MAX, center=False,
    )


def fbank_of(waveform_16k: Any) -> Any:
    """80-bin Kaldi fbank with the mean removed, which is what CAMPPlus takes.

    Not a mel spectrogram: CAMPPlus was trained on Kaldi features and handing it the
    model's own mel would produce a speaker embedding of the right shape from the wrong
    representation.
    """
    import torchaudio.compliance.kaldi as kaldi

    features = kaldi.fbank(
        waveform_16k.unsqueeze(0), num_mel_bins=80, dither=0,
        sample_frequency=CONTENT_RATE,
    )
    return features - features.mean(dim=0, keepdim=True)


class SeedVcManifestDataset:
    def __init__(self, config: RunConfig, *, seed: int = 0):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "seedvc")
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Seed-VC manifest is empty")
        column = self.section.audio_column
        if column not in self.rows[0]:
            raise ConfigError(
                f"Seed-VC manifest has no '{column}' column; it needs audio and nothing "
                f"else - no transcripts and no speaker labels. Columns are "
                f"{', '.join(self.rows[0])}"
            )
        self.normalize_peak = not getattr(getattr(config, "vocal_options", None), "normalize_loudness", False)
        self.samples = clip_samples(self.section.clip_frames)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def audio_path(self, index: int) -> Path:
        return _resolve(self.manifest, self.rows[index][self.section.audio_column])

    def __getitem__(self, index: int) -> Any:
        return load_clip(
            self.audio_path(index),
            samples=self.samples, normalize_peak=self.normalize_peak,
            offset=self.rng.randrange(0, max(1, self.samples * 3)),
        )


def collate_seedvc(items: list[Any]) -> Any:
    import torch

    return torch.stack(items)
