"""Numpy-backed loudness measurement and export normalization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

EXPORT_FORMATS = {
    "wav24": {"subtype": "PCM_24", "suffix": ".wav"},
    "wav16": {"subtype": "PCM_16", "suffix": ".wav"},
    "flac": {"subtype": "PCM_24", "suffix": ".flac"},
}


def _numpy_audio(audio: Any) -> Any:
    import numpy as np  # noqa: PLC0415 - optional audio runtime dependency

    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Audio must be a non-empty mono or multichannel sample array.")
    if not np.isfinite(data).all():
        raise ValueError("Audio contains non-finite samples.")
    return data


def _dbfs(value: float) -> float:
    import math

    return -120.0 if value <= 1.0e-12 else 20.0 * math.log10(value)


def _oversample_fft_channel(samples, factor: int = 4):
    """Band-limitedly oversample one finite channel using zero-padded FFT bins."""
    import numpy as np  # noqa: PLC0415

    count = len(samples)
    if count < 3:
        return samples
    size = count * factor
    spectrum = np.fft.fft(samples)
    padded = np.zeros(size, dtype=np.complex128)
    if count % 2 == 0:
        half = count // 2
        padded[:half] = spectrum[:half]
        padded[half] = spectrum[half] / 2.0
        padded[size - half] = spectrum[half] / 2.0
        padded[size - half + 1:] = spectrum[half + 1:]
    else:
        half = (count + 1) // 2
        padded[:half] = spectrum[:half]
        padded[size - (count // 2):] = spectrum[half:]
    return np.fft.ifft(padded).real * factor


def _true_peak_oversampled(data) -> float:
    """Estimate inter-sample peak with 4x band-limited oversampling."""
    import numpy as np  # noqa: PLC0415

    peak = float(np.max(np.abs(data)))
    if data.shape[0] < 2:
        return peak
    for channel in range(data.shape[1]):
        dense = _oversample_fft_channel(data[:, channel], factor=4)
        peak = max(peak, float(np.max(np.abs(dense))))
    return peak



def _k_weighted_audio(data, sample_rate: int):
    """Apply the standard 48 kHz BS.1770 K-weighting cascade when scipy is available."""
    if int(sample_rate) != 48_000:
        return data, False
    try:
        from scipy.signal import lfilter  # noqa: PLC0415
    except Exception:
        return data, False
    shelf_b = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    shelf_a = [1.0, -1.69076729319238, 0.73240877412682]
    highpass_b = [1.0, -2.0, 1.0]
    highpass_a = [1.0, -1.99004745483398, 0.99007225036621]
    weighted = lfilter(shelf_b, shelf_a, data, axis=0)
    weighted = lfilter(highpass_b, highpass_a, weighted, axis=0)
    return weighted, True


def _reference_integrated_loudness(data, sample_rate: int) -> float | None:
    try:
        import math

        import pyloudnorm as pyln  # noqa: PLC0415

        value = float(pyln.Meter(int(sample_rate)).integrated_loudness(data))
        return value if math.isfinite(value) else None
    except Exception:
        return None

def measure_loudness_lufs(audio: Any, sample_rate: int) -> dict[str, Any]:
    """Measure an integrated-loudness approximation, RMS, peak and true peak.

    The integrated value uses BS.1770-style 400 ms block energy and absolute/
    relative gating with the standard -0.691 offset. It intentionally avoids a
    torch or ffmpeg dependency; the lightweight Studio service uses numpy only.
    """
    import numpy as np  # noqa: PLC0415

    data = _numpy_audio(audio)
    rate = int(sample_rate)
    if rate <= 0:
        raise ValueError("sample_rate must be positive")
    reference_integrated = _reference_integrated_loudness(data, rate)
    weighted, k_weighted = _k_weighted_audio(data, rate)
    block = max(1, int(round(rate * 0.400)))
    hop = max(1, int(round(rate * 0.100)))
    block_loudness: list[float] = []
    if data.shape[0] >= block:
        for start in range(0, data.shape[0] - block + 1, hop):
            energy = float(np.sum(np.mean(weighted[start:start + block] ** 2, axis=0)))
            block_loudness.append(-0.691 + 10.0 * np.log10(max(energy, 1.0e-12)))
    else:
        energy = float(np.sum(np.mean(weighted * weighted, axis=0)))
        block_loudness.append(-0.691 + 10.0 * np.log10(max(energy, 1.0e-12)))

    values = np.asarray(block_loudness, dtype=np.float64)
    gated = values[values >= -70.0]
    if gated.size:
        preliminary = float(np.mean(gated))
        relative_gate = preliminary - 10.0
        gated = gated[gated >= relative_gate]
    integrated = reference_integrated if reference_integrated is not None else (float(np.mean(gated)) if gated.size else -120.0)

    rms = float(np.sqrt(np.mean(data * data)))
    peak = float(np.max(np.abs(data)))
    true_peak = _true_peak_oversampled(data)
    return {
        "integrated_lufs": round(integrated, 3),
        "rms_dbfs": round(_dbfs(rms), 3),
        "peak_dbfs": round(_dbfs(peak), 3),
        "true_peak_dbfs": round(_dbfs(true_peak), 3),
        "duration_seconds": round(data.shape[0] / rate, 6),
        "sample_rate": rate,
        "channels": int(data.shape[1]),
        "approximation": "bs1770" if reference_integrated is not None else ("gated-k-weighted-block-energy" if k_weighted else "gated-block-energy"),
    }


def _soft_ceiling(data: Any, ceiling_linear: float) -> Any:
    """Compress only excursions above the ceiling with a smooth tanh knee."""
    import numpy as np  # noqa: PLC0415

    if not 0.0 < ceiling_linear < 1.0:
        return data
    magnitude = np.abs(data)
    over = magnitude > ceiling_linear
    if not np.any(over):
        return data
    headroom = 1.0 - ceiling_linear
    compressed = data.copy()
    compressed[over] = np.sign(data[over]) * (
        ceiling_linear + headroom * np.tanh((magnitude[over] - ceiling_linear) / headroom)
    )
    return compressed


def normalize_audio_file(
    src: Path,
    dst: Path,
    *,
    target_lufs: float,
    export_format: str,
    peak_ceiling_db: float = -1.0,
) -> dict[str, Any]:
    """Normalize one workspace-local audio file and export PCM WAV or FLAC."""
    import math

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    source = Path(src)
    destination = Path(dst)
    fmt = EXPORT_FORMATS.get(str(export_format))
    if fmt is None:
        raise ValueError(f"Unsupported export format: {export_format}")
    audio, sample_rate = sf.read(source, always_2d=True, dtype="float64")
    before = measure_loudness_lufs(audio, sample_rate)
    gain_db = float(target_lufs) - float(before["integrated_lufs"])
    if not math.isfinite(gain_db):
        raise ValueError("Cannot normalize silence or non-finite loudness.")
    gain_linear = 10.0 ** (gain_db / 20.0)
    adjusted = audio * gain_linear

    ceiling_linear = 10.0 ** (float(peak_ceiling_db) / 20.0)
    predicted_peak = _true_peak_oversampled(adjusted)
    peak_limited = False
    if predicted_peak > ceiling_linear and predicted_peak > 0:
        adjusted = adjusted * (ceiling_linear / predicted_peak)
        gain_db = 20.0 * math.log10(max(np.max(np.abs(adjusted)) / max(np.max(np.abs(audio)), 1.0e-12), 1.0e-12))
        peak_limited = True
    adjusted = _soft_ceiling(adjusted, ceiling_linear)
    after = measure_loudness_lufs(adjusted, sample_rate)

    destination.parent.mkdir(parents=True, exist_ok=True)
    container = "FLAC" if str(export_format) == "flac" else "WAV"
    sf.write(destination, adjusted, sample_rate, subtype=str(fmt["subtype"]), format=container)
    return {
        "source": str(source),
        "destination": str(destination),
        "target_lufs": float(target_lufs),
        "gain_db": round(float(gain_db), 3),
        "peak_ceiling_db": float(peak_ceiling_db),
        "peak_limited": peak_limited,
        "export_format": str(export_format),
        "subtype": str(fmt["subtype"]),
        "before": before,
        "after": after,
    }
