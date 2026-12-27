"""Clips and descriptions for Ming-omni-tts.

A manifest row is a recording and its description. For `music` rows the description is upstream's structured BGM text,
composed from the row's genre, mood, instrument and theme with the clip's own duration (" Genre: x. Mood: x. Instrument: x.
Theme: x. Duration: 12s."), or the row's caption as written; for `sound` rows it is the caption. A `task` column may mark
each row; otherwise `default_task` applies.

Each recording is read once: mixed to mono, resampled to 44.1 kHz, cut to `max_seconds` from the start, padded to whole
LLM steps (0.32 s), and encoded by the frozen VAE encoder into posterior moments; every training step draws a fresh latent
from them, as `encode_latent` samples one each call.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.ming_omni_tts import SAMPLE_RATE, TASKS


def load_wave(path: Path, max_seconds: float) -> Any:
    """(1, T) float32 mono at 44.1 kHz, at most `max_seconds` long."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1)))[None]
    if rate != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, rate, SAMPLE_RATE)
    return wave[:, : int(max_seconds * SAMPLE_RATE)]


def row_text(row: dict[str, str], section: Any, seconds: float) -> tuple[str, str]:
    """(task, description) for one manifest row."""
    from arrietty.training.ming_omni_tts_runtime import caption_text

    task = (row.get(section.task_column) or "").strip() or section.default_task
    if task not in TASKS:
        raise ConfigError(f"Ming-omni-tts task {task!r} is not one of {', '.join(TASKS)}")
    caption = (row.get(section.caption_column) or "").strip()
    fields = {name: (row.get(getattr(section, f"{name}_column")) or "").strip() for name in ("genre", "mood", "instrument", "theme")}
    if task == "music" and any(fields.values()):
        return task, caption_text(**fields, seconds=seconds)
    if not caption:
        raise ConfigError("a Ming-omni-tts row needs a caption, or genre/mood/instrument/theme for music")
    return task, caption


def read_rows(config: Any) -> list[dict[str, str]]:
    manifest = Path(config.dataset.manifest_csv)
    if not manifest.is_file():
        raise ConfigError(f"Ming-omni-tts manifest not found: {manifest}")
    section = config.ming_omni_tts
    rows = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            value = (row.get(section.audio_column) or "").strip()
            if not value:
                raise ConfigError(f"Ming-omni-tts manifest row {index + 1} has no {section.audio_column}")
            path = Path(value)
            if not path.is_absolute():
                path = (manifest.parent / path).resolve()
            if not path.is_file():
                raise ConfigError(f"Ming-omni-tts manifest row {index + 1}: audio not found: {path}")
            rows.append({**row, "_path": str(path), "_index": str(index)})
    if not rows:
        raise ConfigError("The Ming-omni-tts manifest has no rows")
    return rows


def prepare_clips(model: Any, tokenizer: Any, config: Any, device: Any) -> list[dict[str, Any]]:
    """Moments, prompt token ids and bookkeeping for every row."""
    return [prepare_clip(model, tokenizer, config, device, row) for row in read_rows(config)]


def clip_key(row: dict[str, str], section: Any):
    from arrietty.training.encoder_cache import file_identity

    fields = ("caption", "genre", "mood", "instrument", "theme", "task")
    return file_identity(row["_path"]), [row.get(getattr(section, f"{field}_column")) for field in fields]


def prepare_clip(model: Any, tokenizer: Any, config: Any, device: Any, row: dict[str, str]) -> dict[str, Any]:
    from arrietty.training.ming_omni_tts_runtime import PROMPTS, WAVE_ALIGN, encode_moments, prompt_ids

    section = config.ming_omni_tts
    wave = load_wave(Path(row["_path"]), section.max_seconds)
    steps = -(-wave.shape[-1] // WAVE_ALIGN)
    if steps < 2:
        raise ConfigError(f"{Path(row['_path']).name} is shorter than two LLM steps (0.64 s)")
    seconds = wave.shape[-1] / SAMPLE_RATE
    task, text = row_text(row, section, seconds)
    moments = encode_moments(model, wave.to(device))[0]
    return {"path": row["_path"], "task": task, "text": text, "seconds": seconds, "moments": moments,
            "ids": prompt_ids(tokenizer, PROMPTS[task], text)}
