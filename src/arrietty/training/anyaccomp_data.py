"""Stem pairs for AnyAccomp, prepared as upstream's training data is described: a condition stem (singing, or a solo
instrument) and the accompaniment that goes with it, both at 24 kHz mono, sliced into clips of 3-30 s.

A manifest row names the two files; they must be the same recording's stems, time-aligned. Each pair is cut into
consecutive windows of `clip_seconds`; a trailing remainder of at least 3 s is kept as a shorter clip. Per clip, once: the
condition's melodic codes (chromagram -> VQ, 50 Hz) and the accompaniment's normalised 128-bin mel, both on the same frames
(`samples // 480`, the chromagram cut to the mel as Amphion's Coco dataset cuts it). Batches pad the mel with zeros and the
codes with code 0 behind a frame mask, which upstream's decoder applies to attention and its loss to the frames.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.anyaccomp import HOP_SIZE, MIN_SECONDS, SAMPLE_RATE


def _resolve(manifest: Path, raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (manifest.parent / raw).resolve()


def read_pairs(config: Any) -> list[dict[str, Any]]:
    section = config.anyaccomp
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = (section.condition_column, section.accompaniment_column)
    missing = [name for name in columns if not rows or name not in rows[0]]
    if missing:
        raise ConfigError(f"AnyAccomp manifest {manifest} lacks the columns {missing}")
    pairs = []
    for index, row in enumerate(rows, start=1):
        where = f"AnyAccomp row {index}"
        paths = {}
        for key, column in (("condition", section.condition_column), ("accompaniment", section.accompaniment_column)):
            raw = (row.get(column) or "").strip()
            if not raw or not _resolve(manifest, raw).is_file():
                raise ConfigError(f"{where}: {column} is missing or not a file: {raw!r}")
            paths[key] = _resolve(manifest, raw)
        pairs.append({"where": where, **paths})
    return pairs


def windows(samples: int, clip_seconds: float) -> list[tuple[int, int]]:
    """Consecutive [start, end) sample ranges of `clip_seconds`, each a whole number of frames; a remainder of at least
    3 s is kept."""
    frame_samples = HOP_SIZE
    clip = int(clip_seconds * SAMPLE_RATE) // frame_samples * frame_samples
    minimum = int(MIN_SECONDS * SAMPLE_RATE)
    spans = []
    start = 0
    while start + clip <= samples:
        spans.append((start, start + clip))
        start += clip
    rest = (samples - start) // frame_samples * frame_samples
    if rest >= minimum:
        spans.append((start, start + rest))
    return spans


def prepare_pairs(runtime: Any, pairs: list[dict[str, Any]], clip_seconds: float) -> list[dict[str, Any]]:
    from arrietty.training.anyaccomp_runtime import load_audio, melodic_codes, target_mel

    clips = []
    for pair in pairs:
        condition, accompaniment = load_audio(pair["condition"]), load_audio(pair["accompaniment"])
        if abs(len(condition) - len(accompaniment)) > SAMPLE_RATE:
            raise ConfigError(f"{pair['where']}: the stems differ in length by more than a second "
                              f"({len(condition) / SAMPLE_RATE:.1f} s and {len(accompaniment) / SAMPLE_RATE:.1f} s); are they the same recording?")
        spans = windows(min(len(condition), len(accompaniment)), clip_seconds)
        if not spans:
            raise ConfigError(f"{pair['where']}: shorter than {MIN_SECONDS:g} s")
        for start, end in spans:
            frames = (end - start) // HOP_SIZE
            clips.append({
                "where": f"{pair['where']} @ {start / SAMPLE_RATE:.1f} s",
                "codes": melodic_codes(runtime, condition[start:end], frames)[0].cpu(),
                "mel": target_mel(runtime, accompaniment[start:end])[0, :frames].cpu(),
                "seconds": (end - start) / SAMPLE_RATE,
            })
    return clips


def collate(clips: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    longest = max(c["mel"].shape[0] for c in clips)
    mel = torch.zeros(len(clips), longest, clips[0]["mel"].shape[1])
    codes = torch.zeros(len(clips), longest, dtype=torch.long)
    mask = torch.zeros(len(clips), longest)
    for index, clip in enumerate(clips):
        frames = clip["mel"].shape[0]
        mel[index, :frames] = clip["mel"]
        codes[index, :frames] = clip["codes"][:frames]
        mask[index, :frames] = 1.0
    return {"mel": mel.to(device), "codes": codes.to(device), "mask": mask.to(device)}
