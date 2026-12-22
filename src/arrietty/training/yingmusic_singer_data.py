"""Recordings and lyrics for YingMusic-Singer-Plus, prepared as upstream's `prepare_input` prepares an utterance.

A manifest row is a recording of solo singing (no accompaniment; the paper separates vocals first) with its lyric lines,
`|`-separated, and each line's onset in seconds, space-separated - the sentence-level alignment the model was trained
with, as DiffRhythm's LRC files give it. Clips are 2 to 30 seconds, the range the paper keeps.

Per clip, once: the VAE latent (one posterior sample), the lyric tokens placed at their onset frames, and the melody
latent from SOME's encoder, all on the latent's 21.53 Hz grid. The VAE, SOME and the g2p front end are frozen, so these
are fixed for the whole run.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.yingmusic_singer import LATENT_RATE, MAX_CLIP_SECONDS, MAX_LATENT_FRAMES, MIN_CLIP_SECONDS


def parse_lines(lyrics: Any, starts: Any, where: str) -> tuple[list[str], list[float]]:
    lines = [line.strip() for line in str(lyrics or "").split("|")]
    if not lines or any(not line for line in lines):
        raise ConfigError(f"{where}: lyrics need one non-empty line per '|'-separated entry")
    try:
        onsets = [float(value) for value in str(starts or "").split()]
    except ValueError as exc:
        raise ConfigError(f"{where}: line onsets must be space-separated seconds ({exc})") from exc
    if len(onsets) != len(lines):
        raise ConfigError(f"{where}: {len(lines)} lyric lines but {len(onsets)} onsets")
    if any(value < 0 for value in onsets) or any(b < a for a, b in zip(onsets, onsets[1:])):
        raise ConfigError(f"{where}: line onsets must be non-negative and in order")
    return lines, onsets


def read_items(config: Any) -> list[dict[str, Any]]:
    section = config.yingmusic_singer
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = (section.audio_column, section.lyrics_column, section.line_starts_column)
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
        lines, starts = parse_lines(row[section.lyrics_column], row[section.line_starts_column], where)
        items.append({"path": path, "where": where, "lines": lines, "starts": starts})
    if not items:
        raise ConfigError(f"YingMusic-Singer manifest {manifest} has no rows")
    return items


def prepare_clip(runtime: Any, item: dict[str, Any]) -> dict[str, Any]:
    from arrietty.training.yingmusic_singer_runtime import encode_latent, load_audio, lyric_tokens, melody_latent

    wav, rate = load_audio(item["path"])
    seconds = wav.shape[1] / rate
    if not MIN_CLIP_SECONDS <= seconds <= MAX_CLIP_SECONDS:
        raise ConfigError(f"{item['where']}: {seconds:.1f} s; clips must be {MIN_CLIP_SECONDS:.0f}-{MAX_CLIP_SECONDS:.0f} s")
    if item["starts"][-1] >= seconds:
        raise ConfigError(f"{item['where']}: the last line starts at {item['starts'][-1]:.2f} s, after the {seconds:.2f} s recording")
    x1 = encode_latent(runtime, wav, rate).cpu()
    frames = x1.shape[0]
    if frames > MAX_LATENT_FRAMES:
        raise ConfigError(f"{item['where']}: {frames} latent frames exceed the model's {MAX_LATENT_FRAMES}")
    return {
        "x1": x1,
        "tokens": lyric_tokens(runtime, item["lines"], item["starts"], frames, item["where"]).cpu(),
        "midi": melody_latent(runtime, wav, rate, frames).cpu(),
        "seconds": seconds, "where": item["where"],
    }


def frames_for(seconds: float) -> int:
    return int(round(seconds * LATENT_RATE))
