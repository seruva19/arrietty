"""Deterministic CPU analysis, segmentation, metering and export for Studio audio."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import scipy

from arrietty.config_base import ConfigError


_MAX_AUDIO_SAMPLES = 240_000_000


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    try:
        with sf.SoundFile(path) as source:
            if not 0 < source.frames * source.channels <= _MAX_AUDIO_SAMPLES:
                raise ConfigError(
                    f"Audio is empty or exceeds {_MAX_AUDIO_SAMPLES // 1_000_000} million decoded samples: {path}"
                )
            samples = source.read(dtype="float32", always_2d=True)
            rate = source.samplerate
    except (OSError, sf.LibsndfileError) as exc:
        raise ConfigError(f"Cannot decode audio {path}: {exc}") from exc
    if not np.isfinite(samples).all():
        raise ConfigError(f"Audio contains non-finite samples: {path}")
    return samples, rate


def write_audio(path, samples, rate, *, subtype=None):
    if subtype is None and path.suffix.lower() in {".wav", ".flac"}:
        subtype = "PCM_24"
    try:
        sf.write(path, samples, rate, subtype=subtype)
    except (ValueError, OSError, sf.LibsndfileError) as exc:
        raise ConfigError(f"Cannot export {path.suffix.upper()} at {rate} Hz: {exc}") from exc


def _activity(samples, rate):
    starts = np.arange(0, len(samples), max(1, round(0.01 * rate)))
    energy = np.add.reduceat(np.mean(samples ** 2, axis=1), starts)
    return starts, np.sqrt(energy / np.diff(np.append(starts, len(samples))))


def onset_frames(samples, rate):
    starts, rms = _activity(samples, rate)
    flux = np.maximum(0, np.diff(rms, prepend=0))
    if not flux.max():
        return np.empty(0, dtype=int)
    indices, _ = scipy.signal.find_peaks(np.pad(flux, 1), height=0.12 * flux.max(), distance=18)
    return starts[indices - 1]


def _tempo(onsets, rate):
    intervals = np.diff(onsets) / rate
    usable = intervals[(intervals >= 0.25) & (intervals <= 1.5)]
    if usable.size < 2:
        return None
    period = float(np.median(usable))
    inliers = usable[np.abs(usable - period) < 0.12 * period]
    return round(60 / float(np.median(inliers)), 2) if inliers.size >= max(2, len(intervals) / 2) else None


def _pitch_and_key(samples, rate):
    mono = samples[:, np.argmax(np.mean(samples ** 2, axis=0))]
    stride = max(1, rate // 12000)
    if stride > 1:
        mono = scipy.signal.resample_poly(mono, 1, stride)
    rate = rate / stride
    size = min(len(mono), round(rate * 0.16))
    min_lag, max_lag = max(2, int(rate / 1600)), min(size - 2, int(rate / 50))
    if size < 32 or max_lag <= min_lag:
        return None, None
    offsets = np.unique(np.linspace(0, len(mono) - size, min(256, max(1, len(mono) // size * 2)), dtype=int))
    window = np.hanning(size)
    chroma = np.zeros(12)
    pitches = []
    for start in offsets:
        frame = mono[start:start + size].astype(float)
        frame -= frame.mean()
        if np.sqrt(np.mean(frame ** 2)) < 0.001:
            continue
        ac = scipy.signal.correlate(frame, frame, mode="full", method="fft")[size - 1:]
        peaks = scipy.signal.find_peaks(ac[:max_lag + 1])[0]
        peaks = peaks[(peaks >= min_lag) & (ac[peaks] >= 0.45 * ac[0])]
        if peaks.size:
            lag = peaks[np.flatnonzero(ac[peaks] >= 0.9 * ac[peaks].max())[0]]
            left, middle, right = ac[lag - 1:lag + 2]
            delta = 0.5 * (left - right) / (left - 2 * middle + right)
            pitches.append(rate / (lag + delta))

        spectrum = np.abs(np.fft.rfft(frame * window))
        bins = scipy.signal.find_peaks(spectrum)[0]
        bins = bins[(bins * rate / size >= 55) & (bins * rate / size <= 2200)]
        if bins.size:
            bins = bins[spectrum[bins] > spectrum[bins].max() * 0.08]
            left, middle, right = np.log(np.maximum(spectrum[bins[:, None] + [-1, 0, 1]], 1e-12)).T
            refined = bins + 0.5 * (left - right) / (left - 2 * middle + right)
            notes = np.rint(69 + 12 * np.log2(refined * rate / size / 440)).astype(int)
            np.add.at(chroma, notes % 12, spectrum[bins])

    key = None
    if np.count_nonzero(chroma > chroma.max() * 0.08) >= 3:
        profiles = {
            "major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
            "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        }
        chroma -= chroma.mean()
        _, note, mode = max(
            (float(chroma @ np.roll(profile, note)) / np.std(profile), note, mode)
            for mode, profile in profiles.items() for note in range(12)
        )
        key = f"{'C C# D D# E F F# G G# A A# B'.split()[note]} {mode}"
    return (round(float(np.median(pitches)), 2) if pitches else None), key


def analyze(samples, rate):
    f0, key = _pitch_and_key(samples, rate)
    return {"bpm": _tempo(onset_frames(samples, rate), rate), "key": key, "f0_hz": f0,
            "rms": float(np.sqrt(np.mean(samples ** 2, dtype=np.float64))),
            "peak": float(np.abs(samples).max()), "duration_sec": len(samples) / rate,
            "sample_rate_hz": rate, "channels": samples.shape[1]}


def slice_ranges(samples, rate, *, mode, min_sec, max_sec, silence_db, min_silence_sec, cues=(), beats=None):
    starts, rms = _activity(samples, rate)
    active = rms > 10 ** (silence_db / 20)
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
    regions = [(int(starts[lo]), int(starts[hi]) if hi < len(starts) else len(samples))
               for lo, hi in boundaries.reshape(-1, 2)]
    if not regions:
        return []
    merged = [regions[0]]
    for lo, hi in regions[1:]:
        if lo - merged[-1][1] < round(rate * min_silence_sec):
            merged[-1] = merged[-1][0], hi
        else:
            merged.append((lo, hi))
    if beats is None:
        beats = onset_frames(samples, rate) if mode != "silence" else np.empty(0, dtype=int)
    cues = np.asarray(cues)
    if mode == "beat":
        merged = [(0, len(samples))]
    minimum, maximum = max(1, round(rate * min_sec)), max(1, round(rate * max_sec))
    segments = []
    for lo, hi in merged:
        while hi - lo > maximum:
            limit = lo + maximum
            lower = max(lo + minimum, limit - maximum // 3)
            upper = min(limit, hi - minimum)
            candidates = cues[(cues >= lo + minimum) & (cues <= upper)]
            if not candidates.size:
                candidates = beats[(beats >= lower) & (beats <= upper)]
            end = int(candidates[-1]) if candidates.size else max(lo + minimum, upper)
            segments.append((lo, end))
            lo = end
        if hi - lo >= minimum:
            segments.append((lo, hi))
    return segments


def _biquad(rate, frequency, q, gain=None):
    k = math.tan(math.pi * frequency / rate)
    denominator = 1 + k / q + k * k
    a = [1, 2 * (k * k - 1) / denominator, (1 - k / q + k * k) / denominator]
    if gain is None:
        return [1, -2, 1], a
    high = 10 ** (gain / 20)
    band = high ** 0.4996667741545416
    return [(high + band * k / q + k * k) / denominator, 2 * (k * k - high) / denominator,
            (high - band * k / q + k * k) / denominator], a


def _numpy_biquad(samples, coefficients, rate):
    # Both K-weighting sections have decayed below double precision by 300 ms.
    # Form the impulse response from the two poles and convolve in bounded blocks.
    b, a = coefficients
    poles = np.roots(a)
    length = max(3, round(0.3 * rate))
    powers = poles[:, None] ** np.arange(1, length + 1)
    response = np.convolve(b, ((powers[0] - powers[1]) / (poles[0] - poles[1])).real)[:length]
    block = 16384
    size = 1 << (block + length - 2).bit_length()
    kernel = np.fft.rfft(response, n=size)[:, None]
    output = np.zeros(samples.shape, dtype=np.float64)
    for lo in range(0, len(samples), block):
        hi = min(len(samples), lo + block)
        end = min(len(samples), hi + length - 1)
        spectrum = np.fft.rfft(samples[lo:hi], n=size, axis=0)
        output[lo:end] += np.fft.irfft(spectrum * kernel, n=size, axis=0)[:end - lo]
    return output


def integrated_lufs(samples, rate, *, use_pyloudnorm=True):
    """BS.1770 K-weighted gated loudness for mono, stereo or L/R/C/Ls/Rs."""
    if samples.shape[1] > 5 or rate < 4000:
        raise ConfigError("Integrated LUFS requires 1–5 channels in L/R/C/Ls/Rs order and at least 4000 Hz.")
    block = round(0.4 * rate)
    if len(samples) < block:
        samples = np.pad(samples, ((0, block - len(samples)), (0, 0)))
    if use_pyloudnorm:
        try:
            import pyloudnorm
        except ImportError:
            pass
        else:
            value = float(pyloudnorm.Meter(rate, filter_class="DeMan").integrated_loudness(samples))
            return value if math.isfinite(value) else None
    shelf = _biquad(rate, 1681.974450955533, 0.7071752369554196, 3.999843853973347)
    highpass = _biquad(rate, 38.13547087602444, 0.5003270373238773)
    weighted = _numpy_biquad(_numpy_biquad(samples, shelf, rate), highpass, rate)
    weights = [1, 1, 1, 1.41, 1.41][:samples.shape[1]]
    power = np.square(weighted) @ weights
    cumulative = np.concatenate(([0.0], np.cumsum(power, dtype=np.float64)))
    start = np.arange(0, len(samples) - block + 1, max(1, round(0.1 * rate)))
    energies = (cumulative[start + block] - cumulative[start]) / block
    absolute = 10 ** ((-70 + 0.691) / 10)
    audible = energies[energies > absolute]
    if not audible.size:
        return None
    gated = audible[audible > audible.mean() / 10]
    return float(-0.691 + 10 * np.log10(gated.mean()))


def true_peak(samples):
    peak = float(np.abs(samples).max())
    for lo in range(0, len(samples), 262144):
        hi = min(len(samples), lo + 262144)
        start = max(0, lo - 32)
        oversampled = scipy.signal.resample_poly(samples[start:hi + 32], 4, 1, axis=0)
        peak = max(peak, float(np.abs(oversampled[4 * (lo - start):4 * (hi - start)]).max()))
    return peak


def apply_fades(samples, rate, fade_in_sec, fade_out_sec):
    faded = samples.copy()
    for seconds, reverse in ((fade_in_sec, False), (fade_out_sec, True)):
        length = min(len(faded), round(rate * seconds))
        if length:
            view = faded[::-1] if reverse else faded
            view[:length] *= np.linspace(0, 1, length)[:, None]
    return faded


def _postprocess_with_meta(
    samples, rate, *, target_lufs, peak_limit_dbtp, fade_in_sec, fade_out_sec,
) -> tuple[np.ndarray, bool, float]:
    faded = apply_fades(samples, rate, fade_in_sec, fade_out_sec)
    ceiling = 10 ** (peak_limit_dbtp / 20)
    loudness = integrated_lufs(faded, rate)
    gain = min(60.0, target_lufs - loudness) if loudness is not None else 0.0
    knee = 0.9 * ceiling
    limited = faded
    engaged = False
    applied_gain = 10 ** (gain / 20)
    for _ in range(4):
        applied_gain = 10 ** (gain / 20)
        scaled = faded * applied_gain
        scaled_peak = true_peak(scaled)
        if scaled_peak <= ceiling:
            limited = scaled
            engaged = False
        else:
            engaged = True
            excess = np.maximum(0.0, np.abs(scaled) - knee)
            limited = scaled - np.sign(scaled) * (
                excess - (ceiling - knee) * np.tanh(excess / max(ceiling - knee, 1e-9))
            )
            peak = true_peak(limited)
            if peak > ceiling:
                limited = limited * (ceiling / peak)
        achieved = integrated_lufs(limited, rate)
        if achieved is None or abs(target_lufs - achieved) < 0.1:
            break
        gain = min(60.0, gain + target_lufs - achieved)
    return limited, engaged, applied_gain


def postprocess(samples, rate, *, target_lufs, peak_limit_dbtp, fade_in_sec, fade_out_sec):
    limited, _engaged, _gain = _postprocess_with_meta(
        samples,
        rate,
        target_lufs=target_lufs,
        peak_limit_dbtp=peak_limit_dbtp,
        fade_in_sec=fade_in_sec,
        fade_out_sec=fade_out_sec,
    )
    return limited


def inspect(samples, rate, silence_db):
    _starts, rms = _activity(samples, rate)
    bins = np.unique(np.linspace(0, len(samples), 257, dtype=int))
    minima = np.minimum.reduceat(samples.min(axis=1), bins[:-1])
    maxima = np.maximum.reduceat(samples.max(axis=1), bins[:-1])
    size = min(len(samples), 2048)
    offsets = np.unique(np.linspace(0, len(samples) - size, 128, dtype=int))
    window = np.hanning(size) if size > 2 else np.ones(size)
    spectra = np.stack([np.mean(np.abs(np.fft.rfft(samples[lo:lo + size] * window[:, None], axis=0)) ** 2, axis=1)
                        for lo in offsets]) / (window.sum() ** 2)
    hz = np.fft.rfftfreq(size, 1 / rate)
    edges = np.linspace(0, 2595 * np.log10(1 + rate / 1400), 34)
    distance = np.abs(2595 * np.log10(1 + hz[None, :] / 700) - edges[1:-1, None]) / (edges[1] - edges[0])
    bands = np.maximum(0, 1 - distance)
    mel_power = spectra @ bands.T
    peak = true_peak(samples)
    return {"duration_sec": len(samples) / rate, "sample_rate_hz": rate, "channels": samples.shape[1],
            "sample_peak": float(np.abs(samples).max()), "true_peak_dbtp": 20 * math.log10(peak) if peak else None,
            "integrated_lufs": integrated_lufs(samples, rate),
            "clipped_frames": int(np.count_nonzero((np.abs(samples) >= 1 - 2 ** -15).any(axis=1))),
            "silence_fraction": float(np.mean(rms <= 10 ** (silence_db / 20))),
            "waveform": np.column_stack((minima, maxima)).tolist(),
            "mel_db": (10 * np.log10(np.maximum(mel_power, 1e-12))).round(1).tolist()}


def inspection_svg(summary):
    waveform = summary["waveform"]
    mel = summary["mel_db"]
    lines = []
    for i, (low, high) in enumerate(waveform):
        x = (i + 0.5) * 640 / len(waveform)
        lines.append(f'M{x:.2f} {60 - 55 * np.clip(low, -1, 1):.2f}V{60 - 55 * np.clip(high, -1, 1):.2f}')
    pixels = []
    for i, frame in enumerate(mel):
        for j, value in enumerate(frame):
            intensity = int(np.clip((value + 85) / 85, 0, 1) * 255)
            if intensity:
                pixels.append(f'<rect x="{i * 640 / len(mel):.2f}" y="{120 + (31 - j) * 5}" '
                              f'width="{640 / len(mel):.2f}" height="5" fill="#{intensity:02x}8760"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 280" role="img">'
            '<title>Waveform and mel spectrogram</title><rect width="640" height="280" fill="#181818"/>'
            f'<path d="{"".join(lines)}" stroke="#dac6a0"/>{"".join(pixels)}</svg>\n')


def _soft_limit(samples: np.ndarray, peak_limit_dbtp: float) -> tuple[np.ndarray, float, float, bool]:
    ceiling = 10 ** (peak_limit_dbtp / 20)
    pre_peak = true_peak(samples)
    if pre_peak <= ceiling:
        return samples.copy(), pre_peak, pre_peak, False
    knee = 0.9 * ceiling
    excess = np.maximum(0.0, np.abs(samples) - knee)
    limited = samples - np.sign(samples) * (excess - (ceiling - knee) * np.tanh(excess / max(ceiling - knee, 1e-9)))
    out_peak = true_peak(limited)
    if out_peak > ceiling:
        limited = limited * (ceiling / out_peak)
        out_peak = true_peak(limited)
    return limited, pre_peak, out_peak, True


def _null_test_residual_db(reference: np.ndarray, processed: np.ndarray) -> float:
    if reference.size == 0 or processed.size == 0:
        return -180.0
    ref64 = np.asarray(reference, dtype=np.float64)
    proc64 = np.asarray(processed, dtype=np.float64)
    diff_peak = float(np.max(np.abs(proc64 - ref64)))
    if diff_peak <= 0.0:
        return -180.0
    ref_peak = max(float(np.max(np.abs(ref64))), 1e-12)
    return round(20.0 * math.log10(max(diff_peak / ref_peak, 1e-9)), 3)


def mix_stems(
    stems: list[dict[str, Any]],
    *,
    target_sample_rate: int = 0,
    target_channels: int = 2,
    peak_limit_dbtp: float = -1.0,
    normalize_lufs: float | None = None,
    align_mode: str = "pad_longest",
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Resample, align, pan, gain-stage, sum and true-peak limit multiple audio stems."""
    if not stems:
        raise ConfigError("Stem Mixer requires at least one audio stem.")
    if align_mode not in {"pad_longest", "trim_shortest"}:
        raise ConfigError(f"Unsupported stem align_mode: {align_mode!r}")
    if target_channels not in {1, 2}:
        raise ConfigError("Stem Mixer target_channels must be 1 (mono) or 2 (stereo).")
    if not -30 <= peak_limit_dbtp <= 0:
        raise ConfigError("Stem Mixer peak_limit_dbtp must be between -30 and 0.")

    rate = target_sample_rate if target_sample_rate > 0 else max(int(item["rate"]) for item in stems)
    if rate < 4000 or rate > 192_000:
        raise ConfigError(f"Stem Mixer target_sample_rate must be between 4000 and 192000 Hz, got {rate}.")

    any_solo = any(bool(item.get("solo", False)) for item in stems)
    normalized_items: list[tuple[np.ndarray, int, int, float, float, bool, bool, bool, bool, str, dict[str, Any]]] = []
    lengths: list[int] = []
    for index, item in enumerate(stems):
        raw = np.asarray(item["samples"], dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[:, None]
        orig_rate = int(item["rate"])
        if orig_rate <= 0:
            raise ConfigError(f"Stem Mixer stem sample rate must be positive, got {orig_rate}.")
        gain_db = float(np.clip(float(item.get("gain_db", 0.0)), -48.0, 12.0))
        pan = float(np.clip(float(item.get("pan", 0.0)), -1.0, 1.0))
        mute = bool(item.get("mute", False))
        solo = bool(item.get("solo", False))
        invert_phase = bool(item.get("invert_phase", False))
        active = solo if any_solo else not mute
        factor = math.gcd(orig_rate, rate)
        up, down = rate // factor, orig_rate // factor
        proj_frames = math.ceil(len(raw) * up / down) if len(raw) else 0
        if active and proj_frames * target_channels > _MAX_AUDIO_SAMPLES:
            raise ConfigError(
                f"Resampled stem '{item.get('name') or f'stem_{index + 1}'}' exceeds "
                f"{_MAX_AUDIO_SAMPLES // 1_000_000} million samples ({proj_frames * target_channels})."
            )
        if proj_frames > 0:
            lengths.append(proj_frames)
        extra_meta = {
            key: item[key]
            for key in ("bus", "source_port", "source_node", "source_path", "artifact_id", "preview_url")
            if item.get(key) is not None
        }
        normalized_items.append((
            raw, orig_rate, proj_frames, gain_db, pan, mute, solo, invert_phase, active,
            str(item.get("name") or f"stem_{index + 1}"), extra_meta,
        ))

    if not lengths:
        raise ConfigError("All input stems are empty.")
    target_len = max(lengths) if align_mode == "pad_longest" else min(lengths)
    if target_len * target_channels > _MAX_AUDIO_SAMPLES:
        raise ConfigError(
            f"Stem Mixer output exceeds {_MAX_AUDIO_SAMPLES // 1_000_000} million samples "
            f"({target_len * target_channels})."
        )

    mix = np.zeros((target_len, target_channels), dtype=np.float64)
    stem_metas: list[dict[str, Any]] = []
    for raw, orig_rate, _proj_frames, gain_db, pan, mute, solo, invert_phase, active, name, extra_meta in normalized_items:
        linear_gain = 10.0 ** (gain_db / 20.0)
        sign = -1.0 if invert_phase else 1.0
        raw_peak = float(np.max(np.abs(raw))) if raw.size else 0.0
        raw_peak_dbfs = round(20.0 * math.log10(raw_peak), 3) if raw_peak > 0 else None
        raw_lufs = integrated_lufs(raw, orig_rate) if raw.size else None
        duration_sec = round(len(raw) / orig_rate, 6) if orig_rate > 0 else 0.0
        if not active or not len(raw):
            rms = float(np.sqrt(np.mean(np.square(raw, dtype=np.float32)))) * linear_gain if raw.size else 0.0
            meta = {
                "name": name,
                "bus": str(extra_meta.get("bus") or name),
                "source_sample_rate_hz": orig_rate,
                "source_channels": int(raw.shape[1]),
                "duration_sec": duration_sec,
                "gain_db": round(gain_db, 3),
                "pan": round(pan, 3),
                "mute": mute,
                "solo": solo,
                "invert_phase": invert_phase,
                "active": active,
                "rms": round(rms, 6),
                "rms_dbfs": round(20.0 * math.log10(rms), 3) if rms > 0 else None,
                "peak_dbfs": raw_peak_dbfs,
                "integrated_lufs": round(raw_lufs, 3) if raw_lufs is not None else None,
            }
            for key, value in extra_meta.items():
                meta.setdefault(key, value)
            stem_metas.append(meta)
            continue

        audio = raw.astype(np.float64, copy=False)
        if orig_rate != rate:
            factor = math.gcd(orig_rate, rate)
            audio = scipy.signal.resample_poly(audio, rate // factor, orig_rate // factor, axis=0)

        if target_channels == 1:
            if audio.shape[1] > 1:
                audio = audio.mean(axis=1, keepdims=True)
        else:
            if audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif audio.shape[1] > 2:
                audio = audio[:, :2]
            angle = (pan + 1.0) * (math.pi / 4.0)
            left_gain = math.cos(angle) * math.sqrt(2.0)
            right_gain = math.sin(angle) * math.sqrt(2.0)
            audio = np.column_stack((audio[:, 0] * left_gain, audio[:, 1] * right_gain))

        scaled = audio * (linear_gain * sign)
        rms = float(np.sqrt(np.mean(scaled ** 2))) if scaled.size else 0.0
        span = min(target_len, len(scaled))
        mix[:span] += scaled[:span]
        meta = {
            "name": name,
            "bus": str(extra_meta.get("bus") or name),
            "source_sample_rate_hz": orig_rate,
            "source_channels": int(raw.shape[1]),
            "duration_sec": duration_sec,
            "gain_db": round(gain_db, 3),
            "pan": round(pan, 3),
            "mute": mute,
            "solo": solo,
            "invert_phase": invert_phase,
            "active": active,
            "rms": round(rms, 6),
            "rms_dbfs": round(20.0 * math.log10(rms), 3) if rms > 0 else None,
            "peak_dbfs": raw_peak_dbfs,
            "integrated_lufs": round(raw_lufs, 3) if raw_lufs is not None else None,
        }
        for key, value in extra_meta.items():
            meta.setdefault(key, value)
        stem_metas.append(meta)

    if normalize_lufs is not None:
        limited_raw, limiter_engaged, applied_gain = _postprocess_with_meta(
            mix.astype(np.float32),
            rate,
            target_lufs=float(normalize_lufs),
            peak_limit_dbtp=peak_limit_dbtp,
            fade_in_sec=0.0,
            fade_out_sec=0.0,
        )
        limited = limited_raw.astype(np.float64)
        out_peak = true_peak(limited)
        linear_reference = (mix.astype(np.float32) * applied_gain).astype(np.float32)
    else:
        limited, _pre_peak, out_peak, limiter_engaged = _soft_limit(mix, peak_limit_dbtp)
        linear_reference = mix.astype(np.float32)

    result = limited.astype(np.float32)
    null_test_residual_db = _null_test_residual_db(linear_reference, result)
    lufs = integrated_lufs(result, rate)
    report: dict[str, Any] = {
        "sample_rate_hz": rate,
        "channels": target_channels,
        "duration_sec": round(len(result) / rate, 6),
        "align_mode": align_mode,
        "peak_limit_dbtp": float(peak_limit_dbtp),
        "normalize_lufs": float(normalize_lufs) if normalize_lufs is not None else None,
        "integrated_lufs": round(lufs, 3) if lufs is not None else None,
        "true_peak_dbtp": round(20 * math.log10(out_peak), 3) if out_peak > 0 else None,
        "limiter_engaged": limiter_engaged,
        "null_test_residual_db": null_test_residual_db,
        "bus_count": len(stem_metas),
        "active_stems": [meta["name"] for meta in stem_metas if meta["active"]],
        "stems": stem_metas,
    }
    return result, rate, report


def inspect_audio_visual(
    samples: np.ndarray,
    rate: int,
    silence_db: float = -45.0,
    *,
    waveform_bins: int = 512,
    mel_frames: int = 256,
    mel_bands: int = 64,
) -> dict[str, Any]:
    """Compute a compact (~18-24 KB JSON) waveform, 64-band uint8 mel spectrogram and loudness summary."""
    if samples.ndim == 1:
        samples = samples[:, None]
    total = len(samples)
    if total == 0:
        raise ConfigError("Cannot compute visual inspection for empty audio.")

    # 512 min/max waveform peak pairs quantized to int8 [-127, 127] (1024 bytes raw).
    wf_edges = np.linspace(0, total, waveform_bins + 1, dtype=int)
    mono_min = samples.min(axis=1)
    mono_max = samples.max(axis=1)
    wf_pairs = np.empty((waveform_bins, 2), dtype=np.int8)
    for idx in range(waveform_bins):
        lo, hi = int(wf_edges[idx]), int(wf_edges[idx + 1])
        if hi <= lo:
            lo = min(lo, total - 1)
            hi = lo + 1
        wf_pairs[idx, 0] = int(np.rint(np.clip(float(mono_min[lo:hi].min()), -1.0, 1.0) * 127.0))
        wf_pairs[idx, 1] = int(np.rint(np.clip(float(mono_max[lo:hi].max()), -1.0, 1.0) * 127.0))

    # 256 x 64 log-mel spectrogram quantized to uint8 [0, 255] over [-85 dB, 0 dB] (16384 bytes raw).
    fft_size = min(total, 2048)
    offsets = np.linspace(0, max(0, total - fft_size), mel_frames, dtype=int)
    window = np.hanning(fft_size) if fft_size > 2 else np.ones(fft_size)
    win_norm = float(window.sum() ** 2) or 1.0
    spectra = np.stack([
        np.mean(np.abs(np.fft.rfft(samples[lo:lo + fft_size] * window[:, None], axis=0)) ** 2, axis=1)
        for lo in offsets
    ]) / win_norm
    hz = np.fft.rfftfreq(fft_size, 1.0 / rate)
    mel_edges = np.linspace(0.0, 2595.0 * np.log10(1.0 + rate / 1400.0), mel_bands + 2)
    step = float(mel_edges[1] - mel_edges[0]) or 1.0
    mel_hz = 2595.0 * np.log10(1.0 + hz[None, :] / 700.0)
    filterbank = np.maximum(0.0, 1.0 - np.abs(mel_hz - mel_edges[1:-1, None]) / step)
    mel_power = spectra @ filterbank.T
    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-12))
    mel_min_db, mel_max_db = -85.0, 0.0
    mel_u8 = np.rint(np.clip((mel_db - mel_min_db) / (mel_max_db - mel_min_db), 0.0, 1.0) * 255.0).astype(np.uint8)

    _starts, rms_frames = _activity(samples, rate)
    rms_linear = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    rms_db = round(20.0 * math.log10(rms_linear), 2) if rms_linear > 0 else None
    peak = true_peak(samples)
    true_peak_dbtp = round(20.0 * math.log10(peak), 2) if peak > 0 else None
    lufs = integrated_lufs(samples, rate)
    lufs_rounded = round(lufs, 2) if lufs is not None else None

    silence_lin = 10.0 ** (silence_db / 20.0)
    active_rms = rms_frames[rms_frames > silence_lin]
    if active_rms.size >= 4:
        active_db = 20.0 * np.log10(np.maximum(active_rms, 1e-12))
        dynamic_range_db: float | None = round(float(np.percentile(active_db, 95) - np.percentile(active_db, 10)), 2)
    elif true_peak_dbtp is not None and lufs_rounded is not None:
        dynamic_range_db = round(max(0.0, true_peak_dbtp - lufs_rounded), 2)
    else:
        dynamic_range_db = None

    return {
        "version": 1,
        "duration_sec": round(total / rate, 4),
        "sample_rate_hz": int(rate),
        "channels": int(samples.shape[1]),
        "sample_peak": round(float(np.abs(samples).max()), 6),
        "true_peak_dbtp": true_peak_dbtp,
        "integrated_lufs": lufs_rounded,
        "rms_db": rms_db,
        "dynamic_range_db": dynamic_range_db,
        "clipped_frames": int(np.count_nonzero((np.abs(samples) >= 1 - 2 ** -15).any(axis=1))),
        "silence_fraction": round(float(np.mean(rms_frames <= silence_lin)), 4),
        "waveform_bins": waveform_bins,
        "waveform_peaks_i8_b64": base64.b64encode(wf_pairs.tobytes()).decode("ascii"),
        "mel_frames": mel_frames,
        "mel_bands": mel_bands,
        "mel_db_min": mel_min_db,
        "mel_db_max": mel_max_db,
        "mel_uint8_b64": base64.b64encode(mel_u8.tobytes()).decode("ascii"),
    }
