"""Training examples for DDSP timbre transfer, as `ddsp_prepare_tfrecord` builds them with its default flags.

Per file (`prepare_tfrecord_lib.prepare_tfrecord`): load mono at 16 kHz; cut into 20 s chunks with `tf.signal.frame(...,
pad_end=True)` (so the last chunk is zero-padded to 20 s); per chunk, CREPE f0 with Viterbi at 250 frames/s on 'same'
padding (`center=False`); then `_split_example`'s windows: 4 s of audio and 1000 frames every 1 s, as many as fit
without padding. Loudness is not stored: the model's preprocessor recomputes it from each window's audio.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.ddsp_timbre import CHUNK_SECONDS, FRAME_RATE, SAMPLE_RATE


def read_clips(config: Any) -> list[Path]:
    section = config.ddsp_timbre
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or section.audio_column not in rows[0]:
        raise ConfigError(f"DDSP timbre manifest needs rows with a {section.audio_column} column: {manifest}")
    clips = []
    for index, row in enumerate(rows, start=1):
        raw = (row.get(section.audio_column) or "").strip()
        path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        if not raw or not path.is_file():
            raise ConfigError(f"DDSP timbre row {index}: {section.audio_column} is missing or not a file: {raw!r}")
        clips.append(path)
    return clips


def load_audio(path: Path) -> Any:
    import librosa
    import numpy as np

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def chunks(audio: Any, seconds: float = CHUNK_SECONDS) -> list[Any]:
    """`_chunk_audio`: non-overlapping chunks, the last zero-padded to full length."""
    import numpy as np

    size = int(seconds * SAMPLE_RATE)
    count = -(-len(audio) // size)
    padded = np.pad(audio, (0, count * size - len(audio)))
    return [padded[i * size:(i + 1) * size] for i in range(count)]


def windows(sequence: Any, rate: int, example_seconds: float, hop_seconds: float) -> list[Any]:
    """`_split_example.get_windows` with `center=False`."""
    size, hop = int(round(example_seconds * rate)), int(round(hop_seconds * rate))
    count = int((len(sequence) - size) // hop) + 1 if len(sequence) >= size else 0
    return [sequence[i * hop:i * hop + size] for i in range(count)]


def examples_from_audio(crepe: Any, audio: Any, example_seconds: float, hop_seconds: float, viterbi: bool = True) -> list[dict[str, Any]]:
    out = []
    for chunk in chunks(audio):
        f0, confidence = crepe.f0(chunk, "same", viterbi=viterbi)
        for a, f, c in zip(windows(chunk, SAMPLE_RATE, example_seconds, hop_seconds), windows(f0, FRAME_RATE, example_seconds, hop_seconds),
                           windows(confidence, FRAME_RATE, example_seconds, hop_seconds)):
            out.append({"audio": a, "f0_hz": f, "f0_confidence": c})
    return out


def prepare_examples(crepe: Any, paths: list[Path], example_seconds: float, hop_seconds: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """({audio [n, samples], f0_hz [n, frames]}, stats) over every clip in manifest order."""
    import numpy as np

    rows, seconds = [], 0.0
    for path in paths:
        audio = load_audio(path)
        seconds += len(audio) / SAMPLE_RATE
        rows.extend(examples_from_audio(crepe, audio, example_seconds, hop_seconds))
    if not rows:
        raise ConfigError(f"No DDSP timbre example: every clip is shorter than {example_seconds:g} s once chunked")
    batch = {"audio": np.stack([r["audio"] for r in rows]).astype(np.float32), "f0_hz": np.stack([r["f0_hz"] for r in rows]).astype(np.float32)}
    voiced = float(np.mean(np.stack([r["f0_confidence"] for r in rows]) > 0.5))
    return batch, {"clips": len(paths), "seconds": round(seconds, 1), "examples": len(rows), "voiced_fraction": round(voiced, 3)}


def batch_order(count: int, batch_size: int, steps: int, rng: Any) -> list[list[int]]:
    """Shuffled, repeated, batched with the remainder dropped (`dataset.shuffle().repeat().batch(drop_remainder=True)`)."""
    stream: list[int] = []
    while len(stream) < steps * batch_size:
        order = list(range(count))
        rng.shuffle(order)
        stream.extend(order)
    return [stream[i * batch_size:(i + 1) * batch_size] for i in range(steps)]
