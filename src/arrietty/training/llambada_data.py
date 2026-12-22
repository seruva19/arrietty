"""Paired vocal / accompaniment clips, prepared exactly as upstream prepares them.

Upstream's `SongGenDataset.my_process_audio`, per file: mix to mono; normalise the *whole*
file to zero mean and unit variance; crop both the raw and the normalised signal to the
window; resample the normalised signal to 16 kHz for MERT and the raw signal to 24 kHz for
EnCodec and 48 kHz for CLAP; pass each through an int16 round trip. That round trip clamps to
[-1, 1], so the unit-variance MERT input clips - which is what the released weights saw.

Two departures, both deliberate. Pairs come from one manifest row rather than two unsorted
globs over `vocal/` and `accom/`, which upstream pairs by filesystem order. And a clip
shorter than the window is padded with silence after normalisation, so batches have one
length; upstream assumes every file is at least ten seconds.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.audio_io import load_audio_tensor
from arrietty.config import ConfigError
from arrietty.configs.llambada import CLAP_SAMPLE_RATE, ENCODEC_SAMPLE_RATE, MERT_SAMPLE_RATE


def _int16_round_trip(x: Any) -> Any:
    import torch

    return (torch.clamp(x, -1.0, 1.0) * 32767.0).to(torch.int16).to(torch.float32) / 32767.0


def prepare_clip(path: Path, window_seconds: float) -> dict[str, Any]:
    """Return mono 1-D tensors: `mert` (16 kHz, normalised, clipped), `encodec` (24 kHz), `clap` (48 kHz)."""
    import torch
    from torchaudio.functional import resample

    data, rate = load_audio_tensor(path)
    if data.shape[0] > 1:
        data = data.mean(dim=0, keepdim=True)
    normalised = (data - data.mean(dim=-1, keepdim=True)) / torch.sqrt(data.var(dim=-1, keepdim=True) + 1e-7)
    length = int(window_seconds * rate)
    data, normalised = data[:, :length], normalised[:, :length]
    if data.shape[-1] < length:
        pad = length - data.shape[-1]
        data = torch.nn.functional.pad(data, (0, pad))
        normalised = torch.nn.functional.pad(normalised, (0, pad))
    return {
        "mert": _int16_round_trip(resample(normalised, rate, MERT_SAMPLE_RATE)).squeeze(0),
        "encodec": _int16_round_trip(resample(data, rate, ENCODEC_SAMPLE_RATE)).squeeze(0),
        "clap": _int16_round_trip(resample(data, rate, CLAP_SAMPLE_RATE)).squeeze(0),
    }


def clipped_fraction(mert_input: Any) -> float:
    """How much of the MERT input sits on the clamp - reported, because it is not a bug to fix."""
    return float((mert_input.abs() >= 0.99996).float().mean())


def read_pairs(config: Any) -> list[dict[str, Any]]:
    section = config.llambada
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"Llambada manifest is empty: {manifest}")
    required = [section.vocal_column, section.accompaniment_column]
    if section.clap_source == "text":
        required.append(section.caption_column)
    absent = [column for column in required if column not in rows[0]]
    if absent:
        raise ConfigError(f"Llambada manifest lacks {', '.join(absent)}; found {', '.join(sorted(rows[0]))}")

    pairs = []
    for index, row in enumerate(rows, start=1):
        paths = {}
        for key, column in (("vocal", section.vocal_column), ("accompaniment", section.accompaniment_column)):
            raw = (row.get(column) or "").strip()
            path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            if not raw or not path.is_file():
                raise ConfigError(f"Llambada row {index}: {column} is missing or not a file: {raw!r}")
            paths[key] = path
        caption = (row.get(section.caption_column) or "").strip()
        if section.clap_source == "text" and not caption:
            raise ConfigError(f"Llambada row {index}: clap_source is 'text' but the caption is empty")
        pairs.append({"vocal": paths["vocal"], "accompaniment": paths["accompaniment"], "caption": caption})
    return pairs
