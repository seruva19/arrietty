"""Training examples for RAVE, as the fork's `scripts/preprocess.py` and `rave.dataset.get_dataset` build them.

Preprocessing (non-lazy, the default): every file is decoded to mono 16-bit PCM at the model's rate and the files are read
as one concatenated stream, cut into chunks of `2 x 131,072` samples; an incomplete last chunk is dropped. Each chunk is
stored as int16 (`floor(x * 32767)`) and read back as `int16 / 32767`. Upstream decodes and resamples with ffmpeg; here
librosa (soxr) resamples, and the quantisation is the same.

`train.py` then holds out a validation split (`split_dataset(train, 98)` with `max_residual = 1000`: 98 % for training,
at least one chunk held out, `random_split` seeded 42) and draws batches with `shuffle=True, drop_last=True`. Each draw
applies `get_dataset`'s transforms with the fork's defaults: all-pass phase mangling (`random_phase_mangle(x, 20, 2000,
0.99, sr)`) with probability 0.8, a random crop of `n_signal` samples, then 16-bit dequantisation noise.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.rave import CHUNK_SIGNAL

VALIDATION_PERCENT, MAX_RESIDUAL, SPLIT_SEED = 98, 1000, 42


def read_clips(config: Any) -> list[Path]:
    section = config.rave
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"RAVE manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"RAVE row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append(path)
    return clips


def load_audio(path: Path, sample_rate: int) -> Any:
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    return audio.astype(np.float32)


def quantise(audio: Any) -> Any:
    """`float_array_to_int16_bytes` and `AudioDataset.__getitem__`: floor to int16 (wrapping as numpy casts), back over 32767."""
    import numpy as np

    return (np.floor(audio * (2**15 - 1)).astype(np.int16).astype(np.float32) / (2**15 - 1)).astype(np.float32)


def chunk_stream(audios: list[Any], chunk: int = CHUNK_SIGNAL) -> Any:
    """`load_audio_chunk` over one group of files: one concatenated stream, full chunks only. [n, chunk] float32."""
    import numpy as np

    stream = np.concatenate(audios) if audios else np.zeros(0, dtype=np.float32)
    count = len(stream) // chunk
    return quantise(stream[:count * chunk].reshape(count, chunk))


def split_indices(count: int, percent: int = VALIDATION_PERCENT, max_residual: int | None = MAX_RESIDUAL, seed: int = SPLIT_SEED) -> tuple[list[int], list[int]]:
    """`rave.dataset.split_dataset` on `torch.utils.data.random_split` with its seeded generator: (train, validation)."""
    import torch

    first = max((percent * count) // 100, 1)
    second = count - first
    if max_residual is not None:
        second = min(max_residual, second)
        first = count - second
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[:first], order[first:first + second]


def random_phase_mangle(x: Any, sample_rate: int, rng: random.Random, min_f: float = 20, max_f: float = 2000, amp: float = 0.99) -> Any:
    """`rave.dataset.random_angle`, `pole_to_z_filter` and `lfilter`: a second-order all-pass at a log-uniform frequency."""
    import numpy as np
    from scipy.signal import lfilter

    angle = np.exp(rng.random() * (np.log(max_f) - np.log(min_f)) + np.log(min_f))
    angle = 2 * np.pi * angle / sample_rate
    z0 = amp * np.exp(1j * angle)
    a = [1, -2 * np.real(z0), abs(z0) ** 2]
    b = [abs(z0) ** 2, -2 * np.real(z0), 1]
    return lfilter(b, a, x)


def draw_example(chunk: Any, n_signal: int, sample_rate: int, allpass_p: float, rng: random.Random, np_rng: Any) -> Any:
    """`get_dataset`'s transform chain for one chunk: [1, n_signal] float32."""
    import numpy as np

    x = chunk[None].astype(np.float32)
    if rng.random() < allpass_p:
        x = random_phase_mangle(x, sample_rate, rng)
    start = rng.randint(0, x.shape[-1] - n_signal)
    x = x[..., start:start + n_signal]
    x = x + np_rng.random(x.shape) / 2**16
    return x.astype(np.float32)


def prepare_chunks(paths: list[Path], sample_rate: int) -> tuple[Any, dict[str, Any]]:
    audios = [load_audio(path, sample_rate) for path in paths]
    chunks = chunk_stream(audios)
    seconds = sum(len(a) for a in audios) / sample_rate
    if len(chunks) < 2:
        raise ConfigError(f"RAVE needs at least two {CHUNK_SIGNAL / sample_rate:.2f} s chunks (one is held out); the manifest holds {seconds:.1f} s")
    return chunks, {"clips": len(paths), "seconds": round(seconds, 1), "chunks": int(len(chunks))}


def epoch_batches(train: list[int], batch_size: int, rng: random.Random) -> list[list[int]]:
    """`DataLoader(shuffle=True, drop_last=True)` over the training split."""
    order = list(train)
    rng.shuffle(order)
    return [order[i * batch_size:(i + 1) * batch_size] for i in range(len(order) // batch_size)]
