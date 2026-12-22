"""Recordings and lyrics for YingMusic-Singer (V1), prepared as upstream's `inference` prepares its prompt.

A manifest row is a recording of solo singing (no accompaniment; separate vocals first) and the lyrics sung in it, Chinese
and/or English. Nothing else: V1 lays the lyric phones from the first frame and learns their timing itself, so no line
onsets, notes or phone durations are needed. Clips are 2 to 30 seconds.

Per clip, once: the VAE latent (48 kHz stereo, one posterior sample), the phone tokens of the lyrics, and the MIDI note of
every latent frame (SOME's notes on harvest's voiced frames, resized to the 25 Hz latent grid as the sampler resizes them).
The VAE, SOME and the g2p front end are frozen, so these are fixed for the whole run.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.yingmusic_singer_v1 import MAX_CLIP_SECONDS, MAX_LATENT_FRAMES, MIN_CLIP_SECONDS


def read_items(config: Any) -> list[dict[str, Any]]:
    section = config.yingmusic_singer_v1
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = (section.audio_column, section.lyrics_column)
    missing = [name for name in columns if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"YingMusic-Singer manifest {manifest} lacks the columns {missing}")
    items = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        where = f"YingMusic-Singer row {index}"
        if not raw or not path.is_file():
            raise ConfigError(f"{where}: {section.audio_column} is missing or not a file: {raw!r}")
        lyrics = " ".join(str(row.get(section.lyrics_column) or "").split())
        if not lyrics:
            raise ConfigError(f"{where}: {section.lyrics_column} is empty")
        items.append({"path": path, "where": where, "lyrics": lyrics})
    if not items:
        raise ConfigError(f"YingMusic-Singer manifest {manifest} has no rows")
    return items


def prepare_clip(runtime: Any, item: dict[str, Any]) -> dict[str, Any]:
    from arrietty.training.yingmusic_singer_v1_runtime import encode_latent, frame_notes, phone_tokens, recording_seconds

    seconds = recording_seconds(item["path"])
    if not MIN_CLIP_SECONDS <= seconds <= MAX_CLIP_SECONDS:
        raise ConfigError(f"{item['where']}: {seconds:.1f} s; clips must be {MIN_CLIP_SECONDS:.0f}-{MAX_CLIP_SECONDS:.0f} s")
    x1 = encode_latent(runtime, item["path"]).cpu()
    frames = x1.shape[0]
    if frames > MAX_LATENT_FRAMES:
        raise ConfigError(f"{item['where']}: {frames} latent frames exceed the model's {MAX_LATENT_FRAMES}")
    tokens = phone_tokens(runtime, item["lyrics"]).cpu()
    if tokens.numel() > frames:
        raise ConfigError(f"{item['where']}: {tokens.numel()} lyric phones do not fit in {frames} latent frames; the DiT would cut them")
    return {"x1": x1, "tokens": tokens, "notes": frame_notes(runtime, item["path"], frames).cpu(), "seconds": seconds, "where": item["where"]}
