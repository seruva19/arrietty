"""Pure NumPy/SciPy/SoundFile DSP effect primitives and audio export bundler."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import scipy

from arrietty import audio_dsp
from arrietty.config import ConfigError


def _as_2d_f64(samples: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ConfigError(f"Expected 1D or 2D audio array, got shape {arr.shape!r}.")
    return arr, False


def _as_2d_f32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    return arr[:, None] if arr.ndim == 1 else arr


def _restore_shape(arr: np.ndarray, was_1d: bool) -> np.ndarray:
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return clean[:, 0] if was_1d else clean


def _validate_rate(rate: int) -> int:
    sr = int(rate)
    if sr < 4000 or sr > 192_000:
        raise ConfigError(f"Audio sample rate must be between 4000 and 192000 Hz, got {sr}.")
    return sr


def _rbj_biquad_sos(kind: str, freq_hz: float, rate: int, gain_db: float, q: float) -> np.ndarray:
    """Return a single 1x6 second-order section from the RBJ Audio EQ Cookbook."""
    nyquist = 0.5 * rate
    fc = min(max(float(freq_hz), 10.0), nyquist * 0.92)
    qv = max(float(q), 0.1)
    w0 = 2.0 * math.pi * fc / rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * qv)
    a_amp = 10.0 ** (float(gain_db) / 40.0)

    if kind == "bell":
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif kind == "low_shelf":
        sqrt_a = math.sqrt(max(a_amp, 1e-12))
        beta = 2.0 * sqrt_a * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta
    elif kind == "high_shelf":
        sqrt_a = math.sqrt(max(a_amp, 1e-12))
        beta = 2.0 * sqrt_a * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta
    else:
        raise ConfigError(f"Unsupported EQ filter kind: {kind!r}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def parametric_eq(
    samples: np.ndarray,
    rate: int,
    *,
    hpf_hz: float = 0.0,
    lpf_hz: float = 0.0,
    low_freq_hz: float = 100.0,
    low_gain_db: float = 0.0,
    low_q: float = 0.707,
    mid1_freq_hz: float = 500.0,
    mid1_gain_db: float = 0.0,
    mid1_q: float = 1.0,
    mid2_freq_hz: float = 2500.0,
    mid2_gain_db: float = 0.0,
    mid2_q: float = 1.0,
    high_freq_hz: float = 8000.0,
    high_gain_db: float = 0.0,
    high_q: float = 0.707,
    output_gain_db: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """4-band parametric EQ (Low/High shelf + 2x Bell biquad SOS + optional HPF/LPF)."""
    sr = _validate_rate(rate)
    data, was_1d = _as_2d_f64(samples)
    if len(data) == 0:
        raise ConfigError("Audio EQ requires non-empty audio.")

    sections: list[np.ndarray] = []
    active_bands: list[str] = []
    nyquist = 0.5 * sr

    if hpf_hz > 0.0:
        cutoff = min(max(float(hpf_hz), 10.0), nyquist * 0.90)
        sections.append(scipy.signal.butter(2, cutoff / nyquist, btype="highpass", output="sos"))
        active_bands.append("hpf")
    if lpf_hz > 0.0:
        cutoff = min(max(float(lpf_hz), 20.0), nyquist * 0.95)
        sections.append(scipy.signal.butter(2, cutoff / nyquist, btype="lowpass", output="sos"))
        active_bands.append("lpf")

    for name, kind, freq, gain, q in (
        ("low_shelf", "low_shelf", low_freq_hz, low_gain_db, low_q),
        ("bell_1", "bell", mid1_freq_hz, mid1_gain_db, mid1_q),
        ("bell_2", "bell", mid2_freq_hz, mid2_gain_db, mid2_q),
        ("high_shelf", "high_shelf", high_freq_hz, high_gain_db, high_q),
    ):
        if abs(float(gain)) >= 1e-4:
            sections.append(_rbj_biquad_sos(kind, freq, sr, gain, q))
            active_bands.append(name)

    processed = data.copy()
    if sections:
        sos = np.vstack(sections)
        processed = scipy.signal.sosfilt(sos, processed, axis=0)

    if abs(float(output_gain_db)) >= 1e-4:
        processed = processed * (10.0 ** (float(output_gain_db) / 20.0))

    out = _restore_shape(processed, was_1d)
    out_2d = _as_2d_f32(out)
    lufs = audio_dsp.integrated_lufs(out_2d, sr)
    peak = audio_dsp.true_peak(out_2d)
    report = {
        "sample_rate_hz": sr,
        "channels": int(data.shape[1]),
        "duration_sec": round(len(data) / sr, 6),
        "active_bands": active_bands,
        "output_gain_db": round(float(output_gain_db), 3),
        "integrated_lufs": round(lufs, 3) if lufs is not None else None,
        "true_peak_dbtp": round(20.0 * math.log10(peak), 3) if peak > 0 else None,
    }
    return out, report


def _smooth_envelope(detector: np.ndarray, rate: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """Fast vectorized attack/release envelope via block-rate smoothing + interpolation."""
    n = len(detector)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    hop = max(1, min(64, int(round(rate * 0.001))))
    pad = (-n) % hop
    padded = np.pad(detector, (0, pad), mode="edge") if pad else detector
    blocks = padded.reshape(-1, hop).max(axis=1)

    block_rate = rate / hop
    a_att = math.exp(-1.0 / max(block_rate * max(attack_ms, 0.1) * 0.001, 1e-6))
    a_rel = math.exp(-1.0 / max(block_rate * max(release_ms, 1.0) * 0.001, 1e-6))
    env_blocks = np.empty_like(blocks)
    prev = float(blocks[0])
    for i, val in enumerate(blocks):
        coeff = a_att if val > prev else a_rel
        prev = coeff * prev + (1.0 - coeff) * float(val)
        env_blocks[i] = prev

    if hop == 1:
        return env_blocks[:n]
    xp = np.arange(len(env_blocks), dtype=np.float64) * hop
    x = np.arange(n, dtype=np.float64)
    return np.interp(x, xp, env_blocks)


def dynamics_process(
    samples: np.ndarray,
    rate: int,
    *,
    threshold_db: float = -18.0,
    ratio: float = 3.0,
    knee_db: float = 6.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    makeup_gain_db: float = 0.0,
    limiter_enabled: bool = True,
    peak_limit_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Feed-forward soft-knee compressor + lookahead true-peak limiter with GR telemetry."""
    sr = _validate_rate(rate)
    data, was_1d = _as_2d_f64(samples)
    if len(data) == 0:
        raise ConfigError("Audio Dynamics requires non-empty audio.")
    ratio_v = max(float(ratio), 1.0)
    knee_v = max(float(knee_db), 0.0)

    linked_abs = np.max(np.abs(data), axis=1)
    env = _smooth_envelope(linked_abs, sr, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-9))

    over = env_db - float(threshold_db)
    gr_db = np.zeros_like(over)
    if ratio_v > 1.0001:
        slope = 1.0 / ratio_v - 1.0
        if knee_v > 1e-4:
            half = 0.5 * knee_v
            in_knee = (over > -half) & (over < half)
            above = over >= half
            gr_db[in_knee] = slope * ((over[in_knee] + half) ** 2) / (2.0 * knee_v)
            gr_db[above] = slope * over[above]
        else:
            above = over > 0.0
            gr_db[above] = slope * over[above]

    comp_gain = np.power(10.0, (gr_db + float(makeup_gain_db)) / 20.0)
    processed = data * comp_gain[:, None]

    max_gr_db = float(-np.min(gr_db)) if gr_db.size else 0.0
    mean_gr_db = float(-np.mean(gr_db)) if gr_db.size else 0.0
    compressor_engaged = max_gr_db > 0.05

    limiter_engaged = False
    if limiter_enabled:
        ceiling = 10.0 ** (float(peak_limit_dbtp) / 20.0)
        pre_peak = audio_dsp.true_peak(processed)
        if pre_peak > ceiling:
            win = max(1, int(round(sr * max(float(lookahead_ms), 0.5) * 0.001)))
            peak_env = scipy.ndimage.maximum_filter1d(np.max(np.abs(processed), axis=1), size=win, mode="nearest")
            smooth_peak = _smooth_envelope(peak_env, sr, attack_ms=0.5, release_ms=max(release_ms * 0.5, 25.0))
            lim_gain = np.minimum(1.0, ceiling / np.maximum(smooth_peak, 1e-9))
            processed = processed * lim_gain[:, None]
            processed, _pre, _out_p, safety_engaged = audio_dsp._soft_limit(processed, float(peak_limit_dbtp))
            limiter_engaged = True or safety_engaged

    out = _restore_shape(processed, was_1d)
    out_2d = _as_2d_f32(out)
    lufs = audio_dsp.integrated_lufs(out_2d, sr)
    out_peak = audio_dsp.true_peak(out_2d)
    report = {
        "sample_rate_hz": sr,
        "channels": int(data.shape[1]),
        "duration_sec": round(len(data) / sr, 6),
        "threshold_db": round(float(threshold_db), 3),
        "ratio": round(ratio_v, 3),
        "knee_db": round(knee_v, 3),
        "makeup_gain_db": round(float(makeup_gain_db), 3),
        "max_gain_reduction_db": round(max_gr_db, 3),
        "mean_gain_reduction_db": round(mean_gr_db, 3),
        "compressor_engaged": compressor_engaged,
        "limiter_enabled": bool(limiter_enabled),
        "limiter_engaged": limiter_engaged,
        "peak_limit_dbtp": round(float(peak_limit_dbtp), 3),
        "integrated_lufs": round(lufs, 3) if lufs is not None else None,
        "true_peak_dbtp": round(20.0 * math.log10(out_peak), 3) if out_peak > 0 else None,
    }
    return out, report


def _phase_vocoder_1d(x: np.ndarray, stretch: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Time-stretch a 1D signal by `stretch` (>1 = slower/longer, <1 = faster/shorter)."""
    if abs(stretch - 1.0) < 1e-5 or len(x) == 0:
        return x.copy()
    target_len = max(1, int(round(len(x) * stretch)))
    if len(x) < 64:
        if len(x) == 1:
            return np.full(target_len, x[0], dtype=np.float64)
        src_grid = np.arange(len(x), dtype=np.float64)
        dst_grid = np.linspace(0.0, len(x) - 1.0, target_len, dtype=np.float64)
        return np.interp(dst_grid, src_grid, x)
    win_len = min(n_fft, 1 << int(math.floor(math.log2(len(x)))))
    win_len = max(64, win_len)
    hop_len = max(16, win_len // 4)
    _, _, spec = scipy.signal.stft(x, nperseg=win_len, noverlap=win_len - hop_len, window="hann")
    n_bins, n_frames = spec.shape
    if n_frames < 2:
        src_grid = np.arange(len(x), dtype=np.float64)
        dst_grid = np.linspace(0.0, len(x) - 1.0, target_len, dtype=np.float64)
        return np.interp(dst_grid, src_grid, x)

    out_frames = max(2, int(round(n_frames * stretch)))
    time_steps = np.linspace(0.0, n_frames - 1.0001, out_frames, dtype=np.float64)
    omega = 2.0 * math.pi * hop_len * np.arange(n_bins, dtype=np.float64) / win_len

    out_spec = np.empty((n_bins, out_frames), dtype=np.complex128)
    phase_acc = np.angle(spec[:, 0])
    for idx, t in enumerate(time_steps):
        i0 = int(math.floor(t))
        i1 = min(i0 + 1, n_frames - 1)
        frac = t - i0
        mag = (1.0 - frac) * np.abs(spec[:, i0]) + frac * np.abs(spec[:, i1])
        if idx == 0:
            out_spec[:, 0] = mag * np.exp(1j * phase_acc)
            continue
        delta = np.angle(spec[:, i1]) - np.angle(spec[:, i0]) - omega
        delta = delta - 2.0 * math.pi * np.round(delta / (2.0 * math.pi))
        phase_acc = phase_acc + omega + delta
        out_spec[:, idx] = mag * np.exp(1j * phase_acc)

    _, reconstructed = scipy.signal.istft(out_spec, nperseg=win_len, noverlap=win_len - hop_len, window="hann")
    if len(reconstructed) >= target_len:
        return reconstructed[:target_len]
    return np.pad(reconstructed, (0, target_len - len(reconstructed)), mode="constant")


def time_pitch_process(
    samples: np.ndarray,
    rate: int,
    *,
    tempo_ratio: float = 1.0,
    pitch_semitones: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Independent time-stretch (`tempo_ratio`: >1 faster, <1 slower) and pitch-shift (`pitch_semitones`)."""
    sr = _validate_rate(rate)
    data, was_1d = _as_2d_f64(samples)
    if len(data) == 0:
        raise ConfigError("Audio Time/Pitch requires non-empty audio.")
    if not 0.25 <= float(tempo_ratio) <= 4.0:
        raise ConfigError("tempo_ratio must be between 0.25 and 4.0.")
    if not -24.0 <= float(pitch_semitones) <= 24.0:
        raise ConfigError("pitch_semitones must be between -24 and +24.")

    t_ratio = float(tempo_ratio)
    p_semi = float(pitch_semitones)
    if abs(t_ratio - 1.0) < 1e-4 and abs(p_semi) < 1e-4:
        out = _restore_shape(data, was_1d)
        return out, {
            "sample_rate_hz": sr,
            "channels": int(data.shape[1]),
            "input_duration_sec": round(len(data) / sr, 6),
            "output_duration_sec": round(len(data) / sr, 6),
            "tempo_ratio": round(t_ratio, 4),
            "pitch_semitones": round(p_semi, 3),
            "bypassed": True,
        }

    pitch_factor = 2.0 ** (p_semi / 12.0)
    # Tempo ratio > 1 means faster (shorter output): base length scale is 1 / tempo_ratio.
    # Pitch shift up by pitch_factor via resampling shortens by pitch_factor, so vocoder compensates by * pitch_factor.
    vocoder_stretch = pitch_factor / t_ratio
    max_samples = int(getattr(audio_dsp, "MAX_SAMPLES", 240_000_000))
    projected_vocoder_frames = int(math.ceil(len(data) * vocoder_stretch))
    projected_final_frames = int(math.ceil(len(data) / t_ratio))
    # Also guard both input and output STFT complex128 buffers (~ (n_fft/2 + 1) * (frames/hop) * 16 bytes <= ~512 MB -> <= 16M frames/ch)
    if max(len(data), projected_vocoder_frames, projected_final_frames) * data.shape[1] > max_samples:
        raise ConfigError(
            "Audio Time/Pitch projected output exceeds the safe sample limit "
            f"({max_samples:,} samples). Shorten the clip or reduce the stretch factor."
        )
    if max(len(data), projected_vocoder_frames) > 16_000_000:
        raise ConfigError(
            "Audio Time/Pitch intermediate phase-vocoder buffer exceeds safe memory limit. "
            "Use a shorter audio segment or smaller tempo/pitch stretch."
        )
    stretched_cols = [_phase_vocoder_1d(data[:, ch], vocoder_stretch) for ch in range(data.shape[1])]
    min_len = min(len(col) for col in stretched_cols)
    stretched = np.column_stack([col[:min_len] for col in stretched_cols])

    if abs(p_semi) >= 1e-4:
        frac = Fraction(1.0 / pitch_factor).limit_denominator(512)
        processed = scipy.signal.resample_poly(stretched, frac.numerator, frac.denominator, axis=0)
    else:
        processed = stretched

    out = _restore_shape(processed, was_1d)
    return out, {
        "sample_rate_hz": sr,
        "channels": int(data.shape[1]),
        "input_duration_sec": round(len(data) / sr, 6),
        "output_duration_sec": round(len(processed) / sr, 6),
        "tempo_ratio": round(t_ratio, 4),
        "pitch_semitones": round(p_semi, 3),
        "bypassed": False,
    }


def _equal_power_concat(a: np.ndarray, b: np.ndarray, xfade_frames: int) -> np.ndarray:
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    n = min(max(0, int(xfade_frames)), len(a) // 2, len(b) // 2)
    if n <= 1:
        return np.vstack((a, b))
    theta = np.linspace(0.0, 0.5 * math.pi, n, dtype=np.float64)[:, None]
    fade_out = np.cos(theta)
    fade_in = np.sin(theta)
    blended = a[-n:] * fade_out + b[:n] * fade_in
    return np.vstack((a[:-n], blended, b[n:]))


def edit_stitch_audio(
    clips: list[tuple[np.ndarray, int]],
    *,
    trim_start_sec: float = 0.0,
    trim_end_sec: float = 0.0,
    crossfade_sec: float = 0.05,
    loop_count: int = 1,
    seamless_loop: bool = False,
    fade_in_sec: float = 0.0,
    fade_out_sec: float = 0.0,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Trim, equal-power crossfade/concat multiple clips, and optionally create a seamless loop."""
    if not clips:
        raise ConfigError("Audio Edit/Stitch requires at least one audio clip.")
    if loop_count < 1 or loop_count > 64:
        raise ConfigError("loop_count must be between 1 and 64.")

    rate = _validate_rate(clips[0][1])
    first_2d, was_1d = _as_2d_f64(clips[0][0])
    target_ch = first_2d.shape[1]
    max_samples = int(getattr(audio_dsp, "MAX_SAMPLES", 240_000_000))

    # Preflight projected resampled & looped sample count before allocating large buffers.
    projected_frames = 0
    for raw_arr, clip_sr in clips:
        sr = _validate_rate(clip_sr)
        n_frames = len(raw_arr)
        if n_frames == 0:
            continue
        projected_frames += int(math.ceil(n_frames * (rate / sr)))
    if projected_frames * target_ch > max_samples:
        raise ConfigError(
            f"Audio Edit/Stitch total input exceeds safe sample limit ({max_samples:,} samples)."
        )
    trim_start_frames = max(0, int(round(max(float(trim_start_sec), 0.0) * rate)))
    trim_end_frames = int(round(float(trim_end_sec) * rate)) if float(trim_end_sec) > 0.0 else projected_frames
    est_seg_frames = max(1, min(projected_frames, trim_end_frames) - trim_start_frames)
    if est_seg_frames * loop_count * target_ch > max_samples:
        raise ConfigError(
            f"Audio Edit/Stitch looped output ({loop_count}x) exceeds safe sample limit ({max_samples:,} samples)."
        )

    prepared: list[np.ndarray] = []
    for raw_arr, clip_sr in clips:
        sr = _validate_rate(clip_sr)
        arr, _ = _as_2d_f64(raw_arr)
        if len(arr) == 0:
            continue
        if sr != rate:
            g = math.gcd(sr, rate)
            arr = scipy.signal.resample_poly(arr, rate // g, sr // g, axis=0)
        if arr.shape[1] != target_ch:
            if target_ch == 1:
                arr = arr.mean(axis=1, keepdims=True)
            elif arr.shape[1] == 1:
                arr = np.repeat(arr, target_ch, axis=1)
            else:
                arr = arr[:, :target_ch]
        prepared.append(arr)

    if not prepared:
        raise ConfigError("Audio Edit/Stitch received only empty clips.")

    xfade_frames = int(round(max(float(crossfade_sec), 0.0) * rate))
    stitched = prepared[0]
    for nxt in prepared[1:]:
        stitched = _equal_power_concat(stitched, nxt, xfade_frames)

    start_idx = max(0, int(round(max(float(trim_start_sec), 0.0) * rate)))
    end_idx = int(round(float(trim_end_sec) * rate)) if float(trim_end_sec) > 0.0 else len(stitched)
    end_idx = min(len(stitched), max(start_idx + 1, end_idx))
    if start_idx >= len(stitched):
        raise ConfigError("trim_start_sec exceeds audio duration.")
    segment = stitched[start_idx:end_idx].copy()

    if seamless_loop and len(segment) > 4:
        seam = min(max(2, xfade_frames or int(round(0.05 * rate))), len(segment) // 4)
        theta = np.linspace(0.0, 0.5 * math.pi, seam, dtype=np.float64)[:, None]
        # Fold tail onto head so loop wrap is phase/amplitude continuous.
        segment[:seam] = segment[:seam] * np.sin(theta) + segment[-seam:] * np.cos(theta)
        segment = segment[:-seam]

    if loop_count > 1:
        loop_xfade = 0 if seamless_loop else min(max(0, xfade_frames), len(segment) // 2)
        final_len = len(segment) * loop_count - max(0, loop_xfade) * (loop_count - 1)
        if final_len * target_ch > max_samples:
            raise ConfigError(
                f"Audio Edit/Stitch looped output ({loop_count}x) exceeds safe sample limit ({max_samples:,} samples)."
            )
        if loop_xfade <= 1:
            segment = np.tile(segment, (loop_count, 1))
        else:
            out_buf = np.empty((final_len, target_ch), dtype=np.float64)
            step = len(segment) - loop_xfade
            theta = np.linspace(0.0, 0.5 * math.pi, loop_xfade, dtype=np.float64)[:, None]
            fade_out = np.cos(theta)
            fade_in = np.sin(theta)
            out_buf[: len(segment)] = segment
            for idx_loop in range(1, loop_count):
                pos = idx_loop * step
                out_buf[pos : pos + loop_xfade] = (
                    out_buf[pos : pos + loop_xfade] * fade_out + segment[:loop_xfade] * fade_in
                )
                out_buf[pos + loop_xfade : pos + len(segment)] = segment[loop_xfade:]
            segment = out_buf

    fin = min(len(segment), int(round(max(float(fade_in_sec), 0.0) * rate)))
    if fin > 1:
        segment[:fin] *= np.linspace(0.0, 1.0, fin, dtype=np.float64)[:, None]
    fout = min(len(segment), int(round(max(float(fade_out_sec), 0.0) * rate)))
    if fout > 1:
        segment[-fout:] *= np.linspace(1.0, 0.0, fout, dtype=np.float64)[:, None]

    out = _restore_shape(segment, was_1d)
    report = {
        "sample_rate_hz": rate,
        "channels": int(target_ch),
        "input_clips": len(prepared),
        "loop_count": int(loop_count),
        "seamless_loop": bool(seamless_loop),
        "duration_sec": round(len(segment) / rate, 6),
    }
    return out, rate, report


def mid_side_process(
    samples: np.ndarray,
    rate: int,
    *,
    mid_gain_db: float = 0.0,
    side_gain_db: float = 0.0,
    stereo_width: float = 1.0,
    mono_bass_hz: float = 0.0,
    output_gain_db: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mid/Side gain, stereo width, and optional mono-bass crossover (high-passing Side)."""
    sr = _validate_rate(rate)
    data, was_1d = _as_2d_f64(samples)
    if len(data) == 0:
        raise ConfigError("Audio Mid/Side requires non-empty audio.")

    width = max(0.0, min(float(stereo_width), 3.0))
    out_gain = 10.0 ** (float(output_gain_db) / 20.0)

    if data.shape[1] == 1:
        mid_gain = 10.0 ** (float(mid_gain_db) / 20.0)
        processed = data * (mid_gain * out_gain)
        out = _restore_shape(processed, was_1d)
        return out, {
            "sample_rate_hz": sr,
            "channels": 1,
            "input_was_mono": True,
            "stereo_width": round(width, 3),
            "mono_bass_hz": round(float(mono_bass_hz), 2),
            "stereo_correlation": 1.0,
            "duration_sec": round(len(data) / sr, 6),
        }

    left = data[:, 0]
    right = data[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    mid = mid * (10.0 ** (float(mid_gain_db) / 20.0))
    side = side * ((10.0 ** (float(side_gain_db) / 20.0)) * width)

    if mono_bass_hz > 0.0:
        nyquist = 0.5 * sr
        cutoff = min(max(float(mono_bass_hz), 20.0), nyquist * 0.85)
        sos = scipy.signal.butter(4, cutoff / nyquist, btype="highpass", output="sos")
        side = scipy.signal.sosfilt(sos, side)

    out_l = (mid + side) * out_gain
    out_r = (mid - side) * out_gain
    if data.shape[1] > 2:
        processed = np.column_stack((out_l, out_r, data[:, 2:] * out_gain))
    else:
        processed = np.column_stack((out_l, out_r))

    denom = math.sqrt(float(np.sum(out_l * out_l) * np.sum(out_r * out_r)))
    corr = float(np.sum(out_l * out_r) / denom) if denom > 1e-12 else 1.0
    out = _restore_shape(processed, was_1d)
    return out, {
        "sample_rate_hz": sr,
        "channels": int(processed.shape[1]),
        "input_was_mono": False,
        "stereo_width": round(width, 3),
        "mono_bass_hz": round(float(mono_bass_hz), 2),
        "stereo_correlation": round(max(-1.0, min(1.0, corr)), 4),
        "duration_sec": round(len(processed) / sr, 6),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_audio_file(
    samples: np.ndarray,
    rate: int,
    dest_stem: Path,
    fmt: str,
    bitrate_kbps: int = 192,
) -> tuple[Path, str, bool, str | None]:
    """Write audio in wav_16/wav_24/wav_32f/flac/mp3/opus with safe fallback if ffmpeg is absent."""
    fmt_key = fmt.strip().lower()
    if fmt_key == "wav_16":
        target = dest_stem.with_suffix(".wav")
        sf.write(target, samples, rate, subtype="PCM_16")
        return target, "wav_16", False, None
    if fmt_key == "wav_24":
        target = dest_stem.with_suffix(".wav")
        sf.write(target, samples, rate, subtype="PCM_24")
        return target, "wav_24", False, None
    if fmt_key == "wav_32f":
        target = dest_stem.with_suffix(".wav")
        sf.write(target, samples, rate, subtype="FLOAT")
        return target, "wav_32f", False, None
    if fmt_key == "flac":
        target = dest_stem.with_suffix(".flac")
        sf.write(target, samples, rate, format="FLAC", subtype="PCM_24")
        return target, "flac", False, None
    if fmt_key in {"mp3", "opus"}:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            suffix = ".mp3" if fmt_key == "mp3" else ".opus"
            codec = "libmp3lame" if fmt_key == "mp3" else "libopus"
            target = dest_stem.with_suffix(suffix)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)
            try:
                sf.write(tmp_wav, samples, rate, subtype="FLOAT")
                cmd = [
                    ffmpeg, "-y", "-v", "error", "-i", str(tmp_wav),
                    "-c:a", codec, "-b:a", f"{int(bitrate_kbps)}k", str(target),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if proc.returncode == 0 and target.is_file() and target.stat().st_size > 0:
                    return target, fmt_key, False, None
                reason = f"ffmpeg {codec} encoding failed: {(proc.stderr or '').strip()[:160]}"
            except (OSError, subprocess.SubprocessError) as exc:
                reason = f"ffmpeg {codec} error: {exc}"
            finally:
                tmp_wav.unlink(missing_ok=True)
            # Clean up any partial or zero-byte output before writing fallback file.
            target.unlink(missing_ok=True)
        else:
            reason = f"ffmpeg not found on PATH for {fmt_key} export"
        fallback_target = dest_stem.with_suffix(".flac" if fmt_key == "opus" else ".wav")
        if fmt_key == "opus":
            sf.write(fallback_target, samples, rate, format="FLAC", subtype="PCM_24")
            return fallback_target, "flac", True, reason
        sf.write(fallback_target, samples, rate, subtype="PCM_24")
        return fallback_target, "wav_24", True, reason
    raise ConfigError(f"Unsupported export format: {fmt!r}")


_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def _sanitize_export_stem(raw: str, fallback: str, max_len: int = 64) -> str:
    clean = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw).strip("._-")
    clean = clean[:max_len].strip("._-") or fallback
    if clean.upper() in _WINDOWS_RESERVED_NAMES:
        clean = f"track_{clean}"
    return clean[:max_len]


def export_audio_bundle(
    tracks: list[dict[str, Any]],
    output_dir: Path,
    *,
    export_format: str = "wav_24",
    bitrate_kbps: int = 192,
    create_zip: bool = True,
    bundle_name: str = "audio-bundle",
    check_cancelled: Any = None,
) -> tuple[Path, Path | None, Path, dict[str, Any]]:
    """Export one or more audio tracks (WAV 16/24/32f, FLAC, MP3, Opus) + manifest.json + optional ZIP.

    Each track dict may supply either in-memory `{"samples", "rate"}` or a streaming `{"path"}` so
    large collections are decoded and encoded one file at a time without holding every track in RAM.
    """
    if not tracks:
        raise ConfigError("Audio Export Bundle requires at least one audio input.")
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_bundle = _sanitize_export_stem(bundle_name, "audio-bundle", max_len=64)

    exported_entries: list[dict[str, Any]] = []
    exported_files: list[Path] = []
    used_names_folded: set[str] = set()

    for idx, item in enumerate(tracks, 1):
        if callable(check_cancelled):
            check_cancelled()
        if "samples" in item and item["samples"] is not None:
            arr = np.nan_to_num(np.asarray(item["samples"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            sr = _validate_rate(item["rate"])
        elif item.get("path"):
            arr, sr = audio_dsp.read_audio(Path(item["path"]))
            arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            sr = _validate_rate(sr)
        else:
            raise ConfigError(f"Export Bundle track #{idx} is missing audio samples or file path.")

        raw_name = str(item.get("name") or f"track_{idx:02d}")
        clean_name = _sanitize_export_stem(raw_name, f"track_{idx:02d}", max_len=64)
        unique_name = clean_name
        suffix_num = 2
        while unique_name.casefold() in used_names_folded:
            suffix = f"_{suffix_num}"
            unique_name = f"{clean_name[: max(1, 64 - len(suffix))]}{suffix}"
            suffix_num += 1
        used_names_folded.add(unique_name.casefold())

        target, actual_fmt, fallback_used, fallback_reason = _encode_audio_file(
            arr, sr, output_dir / unique_name, export_format, bitrate_kbps=bitrate_kbps,
        )
        if callable(check_cancelled):
            check_cancelled()
        arr_2d = _as_2d_f32(arr)
        lufs = audio_dsp.integrated_lufs(arr_2d, sr)
        peak = audio_dsp.true_peak(arr_2d)
        ch = 1 if arr.ndim == 1 else int(arr.shape[1])
        exported_files.append(target)
        exported_entries.append({
            "name": unique_name,
            "file": target.name,
            "requested_format": export_format,
            "actual_format": actual_fmt,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "sample_rate_hz": sr,
            "channels": ch,
            "duration_sec": round(len(arr) / sr, 6),
            "integrated_lufs": round(lufs, 3) if lufs is not None else None,
            "true_peak_dbtp": round(20.0 * math.log10(peak), 3) if peak > 0 else None,
            "size_bytes": target.stat().st_size,
            "sha256": _sha256_file(target),
        })

    manifest = {
        "bundle_name": safe_bundle,
        "requested_format": export_format,
        "track_count": len(exported_entries),
        "tracks": exported_entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    zip_path: Path | None = None
    if create_zip:
        zip_path = output_dir / f"{safe_bundle}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in exported_files:
                zf.write(file_path, arcname=file_path.name)
            zf.write(manifest_path, arcname="manifest.json")
        manifest["zip_file"] = zip_path.name
        manifest["zip_size_bytes"] = zip_path.stat().st_size
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return exported_files[0], zip_path, manifest_path, manifest
