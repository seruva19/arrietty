"""Audio decoding compatibility for SongGen on the unified datasets runtime."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any


def install_datasets_audio_decoder() -> None:
    """Use SoundFile instead of TorchCodec for datasets.Audio examples."""
    from datasets.features import Audio

    if getattr(Audio, "_arrietty_soundfile_decoder", False):
        return

    def decode_example(self: Any, value: dict[str, Any], token_per_repo_id: Any = None) -> dict[str, Any]:
        import librosa
        import soundfile as sf

        source: Any
        path = value.get("path") if isinstance(value, dict) else None
        payload = value.get("bytes") if isinstance(value, dict) else None
        if payload is not None:
            source = BytesIO(payload)
        elif path:
            source = Path(path)
        else:
            raise ValueError("datasets.Audio example contains neither path nor bytes")
        waveform, sample_rate = sf.read(source, dtype="float32", always_2d=False)
        if waveform.ndim > 1:
            waveform = waveform.T
        target_rate = getattr(self, "sampling_rate", None)
        if target_rate and sample_rate != target_rate:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=target_rate, axis=-1)
            sample_rate = target_rate
        return {"path": str(path) if path else None, "array": waveform, "sampling_rate": sample_rate}

    Audio.decode_example = decode_example
    Audio._arrietty_soundfile_decoder = True
