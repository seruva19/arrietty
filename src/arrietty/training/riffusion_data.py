"""Dataset for Riffusion.

One example is one spectrogram image plus its caption. The input representation is not
inferred here - it is the released `SpectrogramParams`, implemented and validated by
`riffusion_spectrogram.py` before training begins.

The clip length is not a free choice: the image width times the hop is the duration,
so a 512-pixel image at a 10 ms hop is exactly 5.12 s. A file shorter than that is
padded with silence; a longer one is cropped, deterministically from the start so a
run is reproducible.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.riffusion_spectrogram import SpectrogramCodec


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class RiffusionManifestDataset:
    def __init__(self, config: RunConfig, tokenizer: Any):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "riffusion")
        self.tokenizer = tokenizer
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Riffusion manifest is empty")
        column = self.section.audio_column
        if column not in self.rows[0]:
            raise ConfigError(
                f"Riffusion manifest has no '{column}' column; columns are "
                f"{', '.join(self.rows[0])}"
            )
        # The codec is built once: InverseMelScale materialises an
        # (n_stft x n_mels) matrix, which is 8821 x 512 at the released settings.
        self.codec = SpectrogramCodec(self.section, device="cpu")

    def __len__(self) -> int:
        return len(self.rows)

    def audio_path(self, index: int) -> Path:
        return _resolve(self.manifest, self.rows[index][self.section.audio_column])

    def caption(self, index: int) -> str:
        return str(self.rows[index].get(self.section.caption_column, "") or "")

    def load_waveform(self, index: int) -> Any:
        """Mono or stereo float waveform at the configured rate, cropped or padded."""
        import torch
        import torchaudio

        path = self.audio_path(index)
        if not path.is_file():
            raise ConfigError(f"Riffusion audio file is missing: {path}")
        waveform, rate = torchaudio.load(str(path))
        if rate != self.section.sample_rate:
            waveform = torchaudio.functional.resample(waveform, rate, self.section.sample_rate)
        channels = 2 if self.section.stereo else 1
        if waveform.shape[0] < channels:
            waveform = waveform.repeat(channels, 1)
        waveform = waveform[:channels]

        # center=True in the STFT means `width` frames need (width - 1) * hop samples.
        wanted = (self.section.image_width - 1) * self.section.hop_length + 1
        if waveform.shape[1] < wanted:
            waveform = torch.nn.functional.pad(waveform, (0, wanted - waveform.shape[1]))
        return waveform[:, :wanted]

    def __getitem__(self, index: int) -> dict[str, Any]:
        import numpy as np
        import torch

        image = self.codec.image_from_audio(self.load_waveform(index))
        if image.ndim == 2:
            # The UNet takes three channels; a mono spectrogram is replicated rather
            # than zero-padded, which is what the released encoder does via PIL's
            # "L" -> "RGB" conversion.
            image = np.stack([image] * 3, axis=-1)
        # (H, W, C) uint8 -> (C, H, W) float in [-1, 1], the VAE's input range.
        pixels = torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)

        tokens = self.tokenizer(
            self.caption(index),
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixels,
            "input_ids": tokens.input_ids[0],
            "attention_mask": tokens.attention_mask[0],
        }


def collate_riffusion(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Every example is the same fixed size, so this is a plain stack."""
    import torch

    return {key: torch.stack([item[key] for item in items]) for key in items[0]}
