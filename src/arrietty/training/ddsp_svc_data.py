"""Clips for DDSP-SVC, prepared as release 5.0's `preprocess.py` and `diffusion/data_loaders.py` prepare them.

Per file, once: audio at 44.1 kHz mono; volume; the vocoder's mel; ContentVec units; pitch with unvoiced frames filled by
linear interpolation. Beside those, one augmented copy: a random volume shift of 10^u for u in [-1, min(1, log10(1/peak))]
and, because the model uses pitch augmentation, a random key shift in [-5, 5] semitones - both applied when that copy's
mel and volume are computed. Training takes random 2 s crops and, per crop, picks the original or the augmented copy at
random; an augmented crop scales its pitch by the key shift and passes the shift as `aug_shift`.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.ddsp_svc import BLOCK_SIZE, SAMPLE_RATE


def read_clips(config: Any) -> list[Path]:
    section = config.ddsp_svc
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"DDSP-SVC manifest needs rows with a {section.audio_column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"DDSP-SVC row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def load_audio(path: Path) -> Any:
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def interpolate_unvoiced(f0: Any) -> Any:
    import numpy as np

    f0 = f0.copy()
    unvoiced = f0 == 0
    if (~unvoiced).any():
        f0[unvoiced] = np.interp(np.where(unvoiced)[0], np.where(~unvoiced)[0], f0[~unvoiced])
    return f0


def prepare_clip(runtime: Any, path: Path, rng: random.Random) -> dict[str, Any]:
    import numpy as np
    import torch

    audio = load_audio(path)
    audio_t = torch.from_numpy(audio).float().unsqueeze(0).to(runtime.device)
    volume = runtime.volume.extract(audio)
    with torch.no_grad():
        mel = runtime.vocoder.extract(audio_t).squeeze(0).float().cpu()
        peak = float(torch.max(torch.abs(audio_t))) + 1e-5
        log10_vol_shift = rng.uniform(-1, min(1, float(np.log10(1 / peak))))
        keyshift = rng.uniform(-5, 5)
        aug_mel = runtime.vocoder.extract(audio_t * (10**log10_vol_shift), keyshift=keyshift).squeeze(0).float().cpu()
        units = runtime.contentvec.encode(audio_t).squeeze(0).float().cpu()
    aug_volume = runtime.volume.extract(audio * (10**log10_vol_shift))
    f0 = interpolate_unvoiced(runtime.f0.extract(audio, uv_interp=False))
    frames = min(len(mel), len(units), len(f0), len(volume), len(aug_mel), len(aug_volume))
    return {
        "name": path.stem, "seconds": len(audio) / SAMPLE_RATE, "keyshift": keyshift,
        "mel": mel[:frames], "aug_mel": aug_mel[:frames], "units": units[:frames],
        "f0": torch.from_numpy(f0[:frames]).float(), "volume": torch.from_numpy(volume[:frames]).float(),
        "aug_volume": torch.from_numpy(aug_volume[:frames]).float(),
    }


def sample_crop(clip: dict[str, Any], seconds: float, rng: random.Random) -> dict[str, Any] | None:
    import torch

    if clip["seconds"] < seconds + 0.1:
        return None
    frame_resolution = BLOCK_SIZE / SAMPLE_RATE
    start = int(rng.uniform(0, clip["seconds"] - seconds - 0.1) / frame_resolution)
    length = int(seconds / frame_resolution)
    if start + length > len(clip["units"]):
        return None
    augmented = rng.choice([True, False])
    shift = clip["keyshift"] if augmented else 0.0
    window = slice(start, start + length)
    return {
        "mel": (clip["aug_mel"] if augmented else clip["mel"])[window],
        "units": clip["units"][window],
        "f0": 2 ** (shift / 12) * clip["f0"][window],
        "volume": (clip["aug_volume"] if augmented else clip["volume"])[window],
        "aug_shift": torch.tensor([[shift]], dtype=torch.float32),
    }
