from __future__ import annotations

import wave
from pathlib import Path

from arrietty.audio_quality import inspect_audio_tree, inspect_wav
from arrietty.model_backends.registry import iter_backend_modules
from arrietty.production_specs import BACKEND_PRODUCTION_SPECS


def test_every_backend_has_a_production_profile() -> None:
    backends = {str(module.BACKEND) for module in iter_backend_modules()}
    assert set(BACKEND_PRODUCTION_SPECS) == backends


def test_audio_quality_rejects_silence(tmp_path: Path) -> None:
    target = tmp_path / "silent.wav"
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(b"\0\0" * 48000)
    report = inspect_wav(target)
    assert report["ok"] is False
    assert "audio is silent" in report["issues"]
    assert not inspect_audio_tree(tmp_path)["ok"]
