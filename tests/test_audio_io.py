from __future__ import annotations

import wave
from pathlib import Path

import pytest


def test_load_audio_tensor_returns_channels_first_normalized_float32(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("soundfile")
    from arrietty.audio_io import load_audio_tensor

    path = tmp_path / "stereo.wav"
    frames = np.asarray([[-32768, 32767], [0, 16384]], dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(22_050)
        handle.writeframes(frames.tobytes())

    audio, sample_rate = load_audio_tensor(path)

    assert sample_rate == 22_050
    assert audio.shape == (2, 2)
    assert audio.dtype == torch.float32
    assert audio.is_contiguous()
    assert audio[:, 0].tolist() == pytest.approx([-1.0, 32767 / 32768])
    assert audio[:, 1].tolist() == pytest.approx([0.0, 0.5])
