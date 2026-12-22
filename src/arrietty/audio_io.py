"""Small audio I/O adapters that do not depend on TorchAudio's optional codecs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_audio_tensor(path: str | Path) -> tuple[Any, int]:
    """Decode audio as a contiguous float32 tensor in ``(channels, frames)`` order."""
    import soundfile
    import torch

    samples, sample_rate = soundfile.read(
        str(path), always_2d=True, dtype="float32"
    )
    return torch.from_numpy(samples.T.copy()), int(sample_rate)
