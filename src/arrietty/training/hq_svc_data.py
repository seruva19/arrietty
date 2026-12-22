"""Clips for HQ-SVC.

Per file, once, upstream's `get_processed_file` (see `hq_svc_runtime.features`): FACodec content features and speaker
embedding from the 16 kHz audio, the vocoder's 128-bin mel, volume and pitch from the 44.1 kHz audio, all on the mel's
frames, with unvoiced pitch filled by interpolation. Upstream has published no data loader for training; the paper drops
clips shorter than 2.1 s, which is DDSP-SVC's rule for its 2 s training windows, and HQ-SVC's synthesis follows DDSP-SVC.
So each training example is a random `clip_seconds` window of one clip, with that clip's speaker embedding and the id of
its speaker for the InfoNCE term.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.hq_svc import HOP_SIZE, SAMPLE_RATE

DEFAULT_SPEAKER = "voice"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")


def read_clips(config: Any) -> list[tuple[Path, str]]:
    section = config.hq_svc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"HQ-SVC manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"HQ-SVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append((path, (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER))
    return clips


def speaker_index(clips: list[tuple[Path, str]]) -> dict[str, int]:
    return {speaker: index for index, speaker in enumerate(sorted({speaker for _, speaker in clips}))}


def reference_files(path: Path, limit: int) -> list[Path]:
    """A file, or the audio files of a directory in name order, at most `limit` (gradio_app.py reads at most 20)."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise ConfigError(f"No reference audio under {path}")
    return files[:limit]


def crop_frames(seconds: float) -> int:
    return int(seconds * SAMPLE_RATE / HOP_SIZE)


def prepare_clip(runtime: Any, path: Path, speaker: str) -> dict[str, Any] | None:
    from arrietty.training.hq_svc_runtime import features

    data = features(runtime, path)
    if data is None:
        return None
    return {"name": path.stem, "speaker": speaker, "frames": int(data["mel"].shape[0]),
            "seconds": data["mel"].shape[0] * HOP_SIZE / SAMPLE_RATE, **data}


def sample_crop(clip: dict[str, Any], frames: int, rng: random.Random) -> dict[str, Any]:
    if clip["frames"] < frames:
        raise ConfigError(f"HQ-SVC clip {clip['name']} has {clip['frames']} frames, fewer than the {frames}-frame window")
    start = rng.randint(0, clip["frames"] - frames)
    window = slice(start, start + frames)
    return {"speaker": clip["speaker"], "spk": clip["spk"], "content": clip["content"][window], "f0": clip["f0"][window],
            "volume": clip["volume"][window], "mel": clip["mel"][window]}


def collate(crops: list[dict[str, Any]], spk2idx: dict[str, int], device: Any) -> dict[str, Any]:
    import torch

    stack = lambda key: torch.stack([crop[key] for crop in crops]).to(device)  # noqa: E731
    return {"content": stack("content"), "f0": stack("f0"), "volume": stack("volume"), "spk": stack("spk"), "mel": stack("mel"),
            "spk_id": torch.tensor([spk2idx[crop["speaker"]] for crop in crops], dtype=torch.long, device=device)}
