from __future__ import annotations

import builtins
import importlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from arrietty.training.runtime import _sanitized_worker_env
from arrietty.training.runtime_io import save_audio_tensor


def test_sanitized_worker_env_forces_headless_mplbackend() -> None:
    env = _sanitized_worker_env(
        {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/tmp/host",
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        }
    )
    assert "PYTHONPATH" not in env
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["MPLBACKEND"] == "Agg"


def test_save_audio_tensor_writes_wav_without_torchaudio(tmp_path: Path, monkeypatch) -> None:
    real_import = builtins.__import__

    def _forbid_torchaudio(name, *args, **kwargs):
        if name == "torchaudio" or name.startswith("torchaudio."):
            raise AssertionError("torchaudio should not be imported for WAV output")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_torchaudio)

    out_f32 = tmp_path / "stereo_f32.wav"
    wave_f32 = np.zeros((2, 2400), dtype=np.float32)
    wave_f32[0, ::10] = 0.25
    save_audio_tensor(out_f32, wave_f32, 24000)
    data, sr = sf.read(out_f32, always_2d=True)
    assert sr == 24000
    assert data.shape == (2400, 2)
    assert float(np.max(np.abs(data))) > 0.2

    out_i16 = tmp_path / "stereo_i16.wav"
    wave_i16 = (wave_f32 * 32767.0).astype(np.int16)
    save_audio_tensor(out_i16, wave_i16, 44100, subtype="PCM_16")
    info = sf.info(out_i16)
    assert info.samplerate == 44100
    assert info.channels == 2
    assert info.subtype == "PCM_16"


def test_audio_midi_module_imports_without_mido(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "arrietty.training.audio_midi", raising=False)
    monkeypatch.setitem(sys.modules, "mido", None)
    mod = importlib.import_module("arrietty.training.audio_midi")
    assert hasattr(mod, "PRESET_FILE")


def test_extract_audio_features_prefers_audio_kwarg_and_falls_back_positional() -> None:
    from arrietty.training.audio_midi import _extract_audio_features

    seen_kw: dict[str, object] = {}

    def kw_extractor(**kwargs):
        seen_kw.update(kwargs)
        return {"input_values": kwargs["audio"]}

    out_kw = _extract_audio_features(kw_extractor, [0.1, 0.2], 16000)
    assert out_kw == {"input_values": [0.1, 0.2]}
    assert seen_kw == {"audio": [0.1, 0.2], "sampling_rate": 16000, "return_tensors": "pt"}

    seen_pos: list[tuple[object, int, str]] = []

    def positional_only_extractor(raw_audio, *, sampling_rate: int, return_tensors: str):
        seen_pos.append((raw_audio, sampling_rate, return_tensors))
        return {"input_values": raw_audio}

    out_pos = _extract_audio_features(positional_only_extractor, [0.3, 0.4], 24000)
    assert out_pos == {"input_values": [0.3, 0.4]}
    assert seen_pos == [([0.3, 0.4], 24000, "pt")]
