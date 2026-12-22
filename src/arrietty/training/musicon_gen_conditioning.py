from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from arrietty.config_base import ConfigError
from arrietty.musicon_chords import (
    PITCH_CLASSES as PITCH_CLASSES,
    QUALITY_INTERVALS as QUALITY_INTERVALS,
    _CHORD_RE as _CHORD_RE,
    chord_pitch_indices,
)


_BEAT_KERNEL = torch.tensor([0.05, 0.1, 0.3, 0.9, 0.3, 0.1, 0.05], dtype=torch.float32)


def chord_to_pitch_classes(label: str) -> torch.Tensor:
    indices = chord_pitch_indices(label)
    vector = torch.zeros(12, dtype=torch.float32)
    if indices:
        vector[list(indices)] = 1
    return vector


def chord_text_to_frames(
    chord_text: str,
    *,
    bpm: float,
    meter: int,
    duration_seconds: float,
    frame_rate: int = 50,
) -> torch.Tensor:
    if bpm <= 0 or meter <= 0 or duration_seconds <= 0:
        raise ConfigError("MusiConGen bpm, meter, and duration must be positive")
    bars = [part for part in chord_text.split() if part]
    if not bars:
        raise ConfigError("MusiConGen chord text is empty")
    chord_bars = [[token for token in bar.split(",") if token] for bar in bars]
    if not any(chord_bars):
        raise ConfigError("MusiConGen chord text contains no chord labels")
    total_frames = max(1, int(duration_seconds * frame_rate))
    frames = torch.zeros(total_frames, 12, dtype=torch.float32)
    frames_per_bar = 60.0 / bpm * meter * frame_rate
    cursor = 0
    residual = 0.0
    while cursor < total_frames:
        for chords in chord_bars:
            if not chords:
                continue
            exact = frames_per_bar / len(chords)
            for chord in chords:
                rounded = max(1, round(exact + residual))
                residual = exact + residual - rounded
                end = min(total_frames, cursor + rounded)
                frames[cursor:end] = chord_to_pitch_classes(chord)
                cursor = end
                if cursor >= total_frames:
                    break
            if cursor >= total_frames:
                break
    return frames


def chord_lab_to_frames(path: Path, *, duration_seconds: float, frame_rate: int = 50) -> torch.Tensor:
    total_frames = max(1, int(duration_seconds * frame_rate))
    frames = torch.zeros(total_frames, 12, dtype=torch.float32)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"Cannot read MusiConGen chord file: {path}") from exc
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        start, end = float(parts[0]), float(parts[1])
        begin_frame = max(0, min(total_frames, int(start * frame_rate)))
        end_frame = max(begin_frame, min(total_frames, int(math.ceil(end * frame_rate))))
        frames[begin_frame:end_frame] = chord_to_pitch_classes(parts[2])
    return frames


def rhythm_from_bpm(
    *,
    bpm: float,
    meter: int,
    duration_seconds: float,
    frame_rate: int = 50,
) -> torch.Tensor:
    if bpm <= 0 or meter <= 0 or duration_seconds <= 0:
        raise ConfigError("MusiConGen bpm, meter, and duration must be positive")
    total_frames = max(1, int(duration_seconds * frame_rate))
    gap = 60.0 / bpm * frame_rate
    beat_frames = torch.arange(0, total_frames, gap, dtype=torch.float64).round().long().unique()
    beat_frames = beat_frames[beat_frames < total_frames]
    impulses = torch.zeros(total_frames, dtype=torch.float32)
    impulses[beat_frames] = 1
    softened = F.conv1d(
        impulses.view(1, 1, -1),
        _BEAT_KERNEL.view(1, 1, -1),
        padding=_BEAT_KERNEL.numel() // 2,
    ).view(-1)
    softened[beat_frames[::meter]] += 1
    return softened.unsqueeze(-1)


def rhythm_npy_to_frames(path: Path, *, duration_seconds: float, frame_rate: int = 50) -> tuple[torch.Tensor, int]:
    try:
        events = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read MusiConGen beat file: {path}") from exc
    if events.ndim != 2 or events.shape[1] < 2 or not len(events):
        raise ConfigError(f"MusiConGen beat file must contain [time, beat] rows: {path}")
    total_frames = max(1, int(duration_seconds * frame_rate))
    beat_frames = torch.tensor(np.rint(events[:, 0] * frame_rate), dtype=torch.long)
    valid = (beat_frames >= 0) & (beat_frames < total_frames)
    beat_frames = beat_frames[valid]
    beat_numbers = torch.tensor(events[:, 1], dtype=torch.long)[valid]
    impulses = torch.zeros(total_frames, dtype=torch.float32)
    impulses[beat_frames] = 1
    softened = F.conv1d(
        impulses.view(1, 1, -1),
        _BEAT_KERNEL.view(1, 1, -1),
        padding=_BEAT_KERNEL.numel() // 2,
    ).view(-1)
    downbeats = beat_frames[beat_numbers == 1]
    softened[downbeats] += 1
    meter = int(beat_numbers.max().item())
    return softened.unsqueeze(-1), meter


def align_control_frames(control: torch.Tensor, target_frames: int) -> torch.Tensor:
    if control.ndim != 3:
        raise ValueError("control must have shape [batch, time, channels]")
    if target_frames <= 0:
        raise ValueError("target_frames must be positive")
    if control.shape[1] == target_frames:
        return control
    return F.interpolate(control.transpose(1, 2), size=target_frames, mode="nearest").transpose(1, 2)


def add_framewise_control(hidden: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    if hidden.ndim != 3 or control.ndim != 3:
        raise ValueError("hidden and control must have shape [batch, time, channels]")
    if hidden.shape[0] != control.shape[0] or hidden.shape[2] != control.shape[2]:
        raise ValueError("hidden and control batch/feature dimensions must match")
    if control.shape[1] > hidden.shape[1]:
        raise ValueError("control cannot be longer than the hidden sequence")
    result = hidden.clone()
    result[:, -control.shape[1] :] = result[:, -control.shape[1] :] + control
    return result


def fuse_musicon_gen_conditions(
    token_embeddings: torch.Tensor,
    text_prefix: torch.Tensor,
    chord_embeddings: torch.Tensor,
    rhythm_embeddings: torch.Tensor,
    *,
    chord_prefix_frames: int = 235,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the chord prefix and aligned framewise chord+rhythm control."""
    if token_embeddings.ndim != 3 or text_prefix.ndim != 3:
        raise ValueError("token_embeddings and text_prefix must be [batch, time, hidden]")
    if chord_embeddings.shape != rhythm_embeddings.shape or chord_embeddings.ndim != 3:
        raise ValueError("projected chord and rhythm embeddings must share [batch, time, hidden]")
    if token_embeddings.shape[0] != chord_embeddings.shape[0] or token_embeddings.shape[2] != chord_embeddings.shape[2]:
        raise ValueError("condition and token batch/hidden dimensions must match")
    framewise = align_control_frames(chord_embeddings + rhythm_embeddings, token_embeddings.shape[1])
    chord_prefix = align_control_frames(chord_embeddings, chord_prefix_frames)
    return torch.cat((chord_prefix, text_prefix, token_embeddings), dim=1), framewise


def run_control_injected_layers(
    layers: nn.ModuleList | list[nn.Module],
    hidden: torch.Tensor,
    framewise_control: torch.Tensor,
    *,
    injection_layers: tuple[int, ...],
) -> torch.Tensor:
    """Apply control before decoder layers 0, 4, ..., 32."""
    for index, layer in enumerate(layers):
        if index in injection_layers:
            hidden = add_framewise_control(hidden, framewise_control)
        hidden = layer(hidden)
    return hidden
