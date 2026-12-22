"""Training arrays for Musika.

Per manifest file, once, upstream's `utils_encode.py` `compress_files`: the audio at 44.1 kHz stereo (a mono file is
duplicated to two channels; upstream's pydub path raised on mono and skipped the file), files longer than 5 minutes
split into 5-minute parts, each part randomly cropped to 3 hops plus a whole number of 128-frame blocks, both channels
encoded by the two-stage autoencoder, and the latent rows cut into arrays of `max_lat_len` rows (plus the last
`max_lat_len` rows) when there are more than `max_lat_len` rows - shorter parts are dropped, as upstream drops them.

Each epoch is `data.py`'s `create_dataset`: the arrays repeated to `samples_per_epoch`, shuffled, each sample a random
crop of the model's latent length, batches with the remainder dropped.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.musika import HOP, SAMPLE_RATE, SHAPE, SPLIT_SECONDS, minimum_samples


def read_audio_paths(config: Any) -> list[Path]:
    section = config.musika
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"Musika manifest needs rows with a {section.audio_column} column: {manifest}")
    paths = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"Musika row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        paths.append(path)
    return paths


def load_stereo(path: Path) -> Any:
    """(2, samples) float32 at 44.1 kHz."""
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.T
    if audio.shape[0] == 1:
        audio = np.concatenate([audio, audio])
    audio = audio[:2]
    if rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


def crop_length(samples: int) -> int:
    """utils_encode.py: 3 hops plus the whole 128-frame blocks that fit."""
    return ((samples - 3 * HOP) // (SHAPE * HOP)) * SHAPE * HOP + 3 * HOP


def parts(samples: int) -> list[tuple[int, int]]:
    """utils_encode.py's split of files longer than 5 minutes, keeping parts longer than the minimum."""
    if samples <= minimum_samples():
        return []
    limit = SPLIT_SECONDS * SAMPLE_RATE
    return [(n * limit, min((n + 1) * limit, samples)) for n in range(samples // limit + 1) if samples - n * limit > minimum_samples()]


def split_rows(rows: int, max_lat_len: int) -> list[tuple[int, int]]:
    """utils_encode.py's arrays: whole `max_lat_len` slices, then the last `max_lat_len` rows; none unless rows > max_lat_len."""
    if rows <= max_lat_len:
        return []
    return [(i * max_lat_len, (i + 1) * max_lat_len) for i in range(rows // max_lat_len)] + [(rows - max_lat_len, rows)]


def encode_file(ae: Any, wave: Any, rng: random.Random, max_lat_len: int, device: Any) -> list[Any]:
    import torch

    from arrietty.training.musika_runtime import encode_stereo

    arrays = []
    for start, end in parts(wave.shape[1]):
        part = wave[:, start:end]
        length = crop_length(part.shape[1])
        offset = rng.randint(0, part.shape[1] - length)
        with torch.no_grad():
            latents = encode_stereo(ae, torch.from_numpy(part[:, offset:offset + length]).to(device)).float().cpu()
        arrays.extend(latents[a:b].clone() for a, b in split_rows(latents.shape[0], max_lat_len))
    return arrays


def prepare_arrays(ae: Any, config: Any, device: Any, rng: random.Random) -> tuple[list[Path], list[Any], float]:
    paths = read_audio_paths(config)
    arrays, seconds = [], 0.0
    for path in paths:
        wave = load_stereo(path)
        seconds += wave.shape[1] / SAMPLE_RATE
        arrays.extend(encode_file(ae, wave, rng, config.musika.max_lat_len, device))
    return paths, arrays, seconds


def epoch_order(count: int, samples: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    """data.py `create_dataset`: arrays repeated past `samples`, shuffled, `samples` taken, full batches only."""
    if count > samples:
        order = list(range(count))
        rng.shuffle(order)
        order = order[:samples]
    else:
        order = list(range(count)) * (samples // count + 1)
        rng.shuffle(order)
        order = order[:samples]
    return [order[i:i + batch_size] for i in range(0, len(order) - batch_size + 1, batch_size)]


def crop(array: Any, latlen: int, rng: random.Random) -> Any:
    """data.py `read_npy`: a window of `latlen` rows starting uniformly in [0, max_lat_len - latlen)."""
    start = rng.randrange(0, array.shape[0] - latlen)
    return array[start:start + latlen]
