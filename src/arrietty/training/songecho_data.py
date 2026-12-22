"""Clips, melody curves and condition dropout for SongEcho.

Every clip is brought to what the release was trained on: 44.1 kHz stereo, exactly 2,097,152 samples
(47.55 s), in upstream's order - resample, random phase flip, clamp to [-1, 1], stereo, crop. Upstream
crops long files and never pads short ones (its loader would then fail to batch them); short clips are
zero-padded here. The melody curve is computed from that same prepared clip with the vendored
`compute_melody`, which reads a file path; a phase flip cannot change it, since it ranks CQT magnitudes.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.songecho import SAMPLE_RATE, WINDOW_SAMPLES


def read_rows(config: Any) -> list[dict[str, Any]]:
    section = config.songecho
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"SongEcho manifest is empty: {manifest}")
    absent = [column for column in (section.audio_column, section.caption_column) if column not in rows[0]]
    if absent:
        raise ConfigError(f"SongEcho manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")
    items = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"SongEcho row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        caption = (row.get(section.caption_column) or "").strip()
        if not caption:
            raise ConfigError(f"SongEcho row {index}: the caption is empty")
        items.append({"audio": path, "caption": caption})
    return items


def prepare_clip(source: Path, target: Path, *, rng: random.Random | None = None) -> Any:
    """Write the training window as a float WAV and return it as a (2, samples) tensor."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    data, rate = sf.read(str(source), always_2d=True, dtype="float32")
    audio = torch.from_numpy(data.T.copy())
    if rate != SAMPLE_RATE:
        audio = AF.resample(audio, rate, SAMPLE_RATE)
    if rng is not None and rng.random() < 0.5:
        audio = -audio
    audio = audio.clamp(-1, 1)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    audio = audio[:, :WINDOW_SAMPLES]
    if audio.shape[1] < WINDOW_SAMPLES:
        audio = torch.nn.functional.pad(audio, (0, WINDOW_SAMPLES - audio.shape[1]))
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), audio.T.numpy(), SAMPLE_RATE, subtype="FLOAT")
    return audio


def melody_indices(upstream: Any, clip_path: Path) -> Any:
    """(8, frames) int64 top-4 CQT bins per channel, 1-based - upstream's own function."""
    import numpy as np

    curve = np.asarray(upstream.melody.compute_melody(str(clip_path)), dtype=np.int64)
    if curve.ndim != 2 or curve.shape[0] != 8 or curve.min() < 1 or curve.max() > 128:
        raise ConfigError(f"SongEcho melody curve for {clip_path} has shape {curve.shape} and range [{curve.min()}, {curve.max()}]")
    return curve


def drop_conditions(captions: list[str], features: Any, rng: random.Random) -> list[str]:
    """Upstream's per-example dropout, applied in place to (B, width, 1024) melody features.

    10%: caption and melody both blank. 25%: melody zeroed inside a random span, or entirely; caption
    blank with 20%. 25%: melody zeroed outside a random span, or entirely; caption blank with 20%.
    The remaining 40% keep both. Guidance at inference relies on the blank cases.

    The two span ends are drawn in either order and sliced as upstream slices them, so a reversed
    "inside" span removes nothing and a reversed "outside" span removes the whole melody. That shifts
    the effective rates (both blank 16.25%, untouched 45%); it is what the released weights trained on.
    """
    frames = features.shape[-1]
    captions = list(captions)
    for i in range(len(captions)):
        draw = rng.random()
        first, second = rng.sample(range(frames), 2)
        if draw < 0.1:
            captions[i] = ""
            features[i] = 0
        elif draw < 0.35:
            if rng.random() < 0.2:
                captions[i] = ""
            if rng.random() < 0.5:
                features[i][:, first:second] = 0
            else:
                features[i][:, :] = 0
        elif draw < 0.6:
            if rng.random() < 0.2:
                captions[i] = ""
            if rng.random() < 0.5:
                features[i][:, :first] = 0
                features[i][:, second:] = 0
            else:
                features[i][:, :] = 0
    return captions
