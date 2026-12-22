"""Dataset for Spectrogram Diffusion: a score and the recording of it.

Paired, like Pop2Piano's, but the other way round - the MIDI is the condition and the
audio is the target. One manifest row becomes several training examples, because the
decoder works one fixed 256-frame segment at a time and a piece is many segments.

The segmentation has to agree on both sides or the model learns to render the wrong
bar. `MidiProcessor` splits the score into segments of its own; each covers
`TARGET_FEATURE_LENGTH` frames at a hop of 320, so segment `i` of the audio is samples
`[i * 256 * 320, (i + 1) * 256 * 320)`. That correspondence is required of the input pair.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.training.spectrogram_diffusion_loader import midi_tokens
from arrietty.training.spectrogram_diffusion_mel import (
    SAMPLE_RATE,
    TARGET_FEATURE_LENGTH,
    MelFrontEnd,
    scale_features,
    segment_samples,
)


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def generation_midi_path(config: RunConfig) -> Path:
    """Validate the manifest contract and return generation's selected score."""
    manifest = config.dataset.manifest_csv
    assert manifest is not None
    if not manifest.is_file():
        raise ConfigError(f"Spectrogram Diffusion manifest is missing: {manifest}")
    section = config.spectrogram_diffusion
    rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
    if not rows:
        raise ConfigError("Spectrogram Diffusion manifest is empty")
    column = section.midi_column
    if column not in rows[0]:
        raise ConfigError(
            f"Spectrogram Diffusion generation manifest has no '{column}' MIDI column. "
            f"Columns are {', '.join(rows[0])}"
        )
    value = str(rows[0][section.midi_column] or "").strip()
    if not value:
        raise ConfigError("Spectrogram Diffusion generation manifest row 2 has no MIDI path")
    return _resolve(manifest, value)


class SpectrogramDiffusionDataset:
    """One item is one segment: its MIDI tokens, its target mel, and its context."""

    def __init__(self, config: RunConfig, *, device: Any = "cpu"):
        manifest = config.dataset.manifest_csv
        assert manifest is not None
        self.manifest = manifest
        self.section = getattr(config, "spectrogram_diffusion")
        self.rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
        if not self.rows:
            raise ConfigError("Spectrogram Diffusion manifest is empty")
        for column in (self.section.midi_column, self.section.audio_column):
            if column not in self.rows[0]:
                raise ConfigError(
                    f"Spectrogram Diffusion manifest has no '{column}' column; it needs a "
                    f"score and the recording of it. Columns are {', '.join(self.rows[0])}"
                )
        self.front_end = MelFrontEnd(device=device)
        self.index: list[tuple[int, int]] = []
        for row in range(len(self.rows)):
            segments = min(len(self.segments(row)), self.section.max_segments)
            self.index.extend((row, position) for position in range(segments))
        if not self.index:
            raise ConfigError("Spectrogram Diffusion found no usable segments")

    def midi_path(self, row: int) -> Path:
        return _resolve(self.manifest, self.rows[row][self.section.midi_column])

    def audio_path(self, row: int) -> Path:
        return _resolve(self.manifest, self.rows[row][self.section.audio_column])

    def segments(self, row: int) -> list[list[int]]:
        return midi_tokens(self.midi_path(row))

    def mel(self, row: int) -> Any:
        """The whole recording as log-mel, at the model's own analysis settings."""
        import torchaudio

        path = self.audio_path(row)
        if not path.is_file():
            raise ConfigError(f"Spectrogram Diffusion audio file is missing: {path}")
        waveform, rate = torchaudio.load(str(path))
        if rate != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, rate, SAMPLE_RATE)
        return self.front_end(waveform.mean(dim=0))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, Any]:
        import torch

        row, position = self.index[item]
        tokens = self.segments(row)[position]
        mel = self.mel(row)

        start = position * TARGET_FEATURE_LENGTH
        target = mel[start : start + TARGET_FEATURE_LENGTH]
        if target.shape[0] < TARGET_FEATURE_LENGTH:
            # The recording is shorter than the score; pad with the codec's floor
            # value rather than zeros, which would read as full-scale silence.
            from arrietty.training.spectrogram_diffusion_mel import MIN_VALUE

            target = torch.nn.functional.pad(
                target, (0, 0, 0, TARGET_FEATURE_LENGTH - target.shape[0]), value=MIN_VALUE
            )

        if position and self.section.context_conditioning:
            previous = mel[start - TARGET_FEATURE_LENGTH : start]
            context_frames = previous.shape[0]
            context_mask = torch.zeros(TARGET_FEATURE_LENGTH, dtype=torch.bool)
            context_mask[:context_frames] = True
            if context_frames < TARGET_FEATURE_LENGTH:
                # Keep history left-aligned; the encoder masks the padded right tail.
                previous = torch.nn.functional.pad(
                    previous, (0, 0, 0, TARGET_FEATURE_LENGTH - context_frames), value=0.0
                )
        else:
            # The first segment has no history, and the sampler tells the encoder so.
            previous = torch.full_like(target, 0.0)
            context_mask = torch.zeros(TARGET_FEATURE_LENGTH, dtype=torch.bool)

        return {
            "input_tokens": torch.tensor(tokens, dtype=torch.long),
            "target": scale_features(target),
            "context": scale_features(previous),
            "context_mask": context_mask,
        }


def collate_spectrogram_diffusion(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Every field is already fixed-size, so this is a plain stack."""
    import torch

    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


__all__ = [
    "SpectrogramDiffusionDataset",
    "collate_spectrogram_diffusion",
    "segment_samples",
]
