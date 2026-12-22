"""Clips for RIFT-SVC, prepared as upstream's `scripts/` prepare them and cropped as `SVCDataset` crops them.

Per file, once: audio resampled to 44.1 kHz mono and loudness-normalised to -18 LUFS with a 0.99 peak ceiling
(`resample_normalize_audios.py`); the log-mel and RMS; pitch on the mel frames with unvoiced frames zero; ContentVec
features at twice their rate, interpolated onto the mel frames. Each training example is one clip: a clip longer than
`max_frames` gives a random window, redrawn up to ten times while more than 90% of its frames are unvoiced; a shorter clip
is used whole and padded in the batch, where the loss masks it.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.rift_svc import SAMPLE_RATE, TARGET_LUFS

DEFAULT_SPEAKER = "voice"


def read_clips(config: Any) -> list[tuple[Path, str]]:
    section = config.rift_svc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"RIFT-SVC manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"RIFT-SVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        speaker = (row.get(section.speaker_column) or "").strip() or DEFAULT_SPEAKER
        clips.append((path, speaker))
    return clips


def speaker_index(clips: list[tuple[Path, str]]) -> dict[str, int]:
    """`prepare_data_meta.py` lists speakers sorted; `SVCDataset` numbers them in that order."""
    return {speaker: index for index, speaker in enumerate(sorted({speaker for _, speaker in clips}))}


def load_audio(path: Path) -> Any:
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, res_type="kaiser_best")
    return audio.astype(np.float32)


def normalize_loudness(audio: Any, *, block_size: float = 0.4, target: float = TARGET_LUFS) -> tuple[Any, float | None]:
    """pyloudnorm to `target` LUFS, then scaled to a 0.99 peak if it clips. Silence (no measurable loudness) is returned as is."""
    import numpy as np
    import pyloudnorm

    loudness = pyloudnorm.Meter(SAMPLE_RATE, block_size=block_size).integrated_loudness(audio)
    if not np.isfinite(loudness):
        return audio, None
    normalized = pyloudnorm.normalize.loudness(audio, loudness, target)
    peak = float(np.max(np.abs(normalized)))
    if peak > 1.0:
        normalized = normalized * (0.99 / peak)
    return normalized.astype(np.float32), float(loudness)


def features(runtime: Any, audio: Any, *, content: str) -> dict[str, Any]:
    """Mel, RMS, pitch and content features of normalised 44.1 kHz audio, all on the mel's frames."""
    import torch

    from arrietty.training.rift_svc_runtime import extract_f0, mel_and_rms

    wave = torch.from_numpy(audio).float()[None].to(runtime.device)
    mel, rms = mel_and_rms(runtime.upstream, runtime.rms, wave)
    frames = mel.shape[0]
    f0 = torch.from_numpy(extract_f0(runtime.upstream, runtime.f0_method, audio, frames, runtime.device)).float()
    if content == "train":
        cvec = runtime.contentvec.encode_train(wave, frames)
    else:
        cvec = runtime.contentvec.encode_infer(audio, frames)
    return {"mel": mel.cpu(), "rms": rms[:frames].cpu(), "f0": f0[:frames], "cvec": cvec.float().cpu(), "frames": frames}


def prepare_clip(runtime: Any, path: Path, speaker: str) -> dict[str, Any]:
    audio, _ = normalize_loudness(load_audio(path))
    return {"name": path.stem, "speaker": speaker, "seconds": len(audio) / SAMPLE_RATE, **features(runtime, audio, content="train")}


def sample_crop(clip: dict[str, Any], max_frames: int, rng: random.Random) -> dict[str, Any]:
    frames = clip["frames"]
    start = 0
    if frames > max_frames:
        for _ in range(10):
            start = rng.randint(0, frames - max_frames)
            if float((clip["f0"][start:start + max_frames] == 0).float().mean()) < 0.9:
                break
    window = slice(start, start + max_frames)
    return {"speaker": clip["speaker"], "mel": clip["mel"][window], "rms": clip["rms"][window], "f0": clip["f0"][window],
            "cvec": clip["cvec"][window], "frame_len": min(frames, max_frames)}


def collate(crops: list[dict[str, Any]], spk2idx: dict[str, int], device: Any) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    pad = lambda key: pad_sequence([crop[key] for crop in crops], batch_first=True).to(device)  # noqa: E731
    return {"mel": pad("mel"), "rms": pad("rms"), "f0": pad("f0"), "cvec": pad("cvec"),
            "spk_id": torch.tensor([spk2idx[crop["speaker"]] for crop in crops], dtype=torch.long, device=device),
            "frame_len": torch.tensor([crop["frame_len"] for crop in crops], dtype=torch.long, device=device)}
