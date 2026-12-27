"""Sample-exact Python DAW Master Bounce engine with dry parity math and studio FX."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import scipy
import soundfile as sf

from arrietty import audio_dsp
from arrietty.audio_dsp_fx import dynamics_process
from arrietty.config_base import ConfigError
from arrietty.daw_project import (
    DawClip,
    DawProjectDocument,
    DawTrack,
    resolve_project_read_path,
)

_MUTE_FLOOR_DB = -59.5
_MAX_TAIL_SEC = 8.0
_TRUNCATION_FADE_SEC = 0.020


@dataclass(frozen=True, slots=True)
class DawBounceReport:
    output_path: str
    format: Literal["wav", "flac"]
    sample_rate_hz: int
    channels: int
    duration_sec: float
    integrated_lufs: float | None
    true_peak_dbtp: float | None
    clipped: bool
    tail_truncated: bool
    rendered_tracks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "format": self.format,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "duration_sec": self.duration_sec,
            "integrated_lufs": self.integrated_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "clipped": self.clipped,
            "tail_truncated": self.tail_truncated,
            "rendered_tracks": self.rendered_tracks,
        }


def sec_to_frames(sec: float, sr: int) -> int:
    """Round seconds to sample frames using Python banker's rounding (matches golden fixture)."""
    if not math.isfinite(sec):
        raise ConfigError(f"sec must be finite, got {sec!r}")
    if sr <= 0:
        raise ConfigError(f"sr must be > 0, got {sr!r}")
    return int(round(float(sec) * int(sr)))


def db_to_linear_muted(db: float) -> float:
    """Unified dB-to-linear conversion with hard mute floor at <= -59.5 dB."""
    val = float(db)
    if val <= _MUTE_FLOOR_DB:
        return 0.0
    return float(10.0 ** (val / 20.0))


def _db_array_to_linear_muted(db_arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(db_arr, dtype=np.float64)
    out = np.power(10.0, arr / 20.0)
    return np.where(arr <= _MUTE_FLOOR_DB, 0.0, out)


def compute_pan_gains(pan: float) -> tuple[float, float]:
    """Equal-power stereo balance pan gains: L = cos(angle)*sqrt(2), R = sin(angle)*sqrt(2)."""
    clamped = max(-1.0, min(1.0, float(pan)))
    angle = (clamped + 1.0) * (math.pi / 4.0)
    s2 = math.sqrt(2.0)
    return (math.cos(angle) * s2, math.sin(angle) * s2)


def _compute_pan_gains_array(pan_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clamped = np.clip(np.asarray(pan_arr, dtype=np.float64), -1.0, 1.0)
    angle = (clamped + 1.0) * (math.pi / 4.0)
    s2 = math.sqrt(2.0)
    return (np.cos(angle) * s2, np.sin(angle) * s2)


def hann_fade_in(n: int) -> np.ndarray:
    """Exact-endpoint Hann fade-in: n<=0 -> empty, n==1 -> [0.0], n>=2 -> [0.0 .. 1.0]."""
    count = int(n)
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    if count == 1:
        return np.array([0.0], dtype=np.float64)
    idx = np.arange(count, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(math.pi * idx / float(count - 1)))


def hann_fade_out(n: int) -> np.ndarray:
    """Exact-endpoint Hann fade-out: n<=0 -> empty, n==1 -> [0.0], n>=2 -> [1.0 .. 0.0]."""
    count = int(n)
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    if count == 1:
        return np.array([0.0], dtype=np.float64)
    idx = np.arange(count, dtype=np.float64)
    return 0.5 * (1.0 + np.cos(math.pi * idx / float(count - 1)))


def eval_automation_curve(
    points: Sequence[tuple[float, float]],
    query_times: np.ndarray | Sequence[float] | float,
) -> np.ndarray:
    """Piecewise-linear interpolation with step-discontinuity semantics for duplicate timestamps.

    For duplicate timestamps at ``t``:
    - Query ``x < t`` interpolates into the *first* point at ``t``.
    - Query ``x >= t`` evaluates starting from the *last* point at ``t``.
    Out-of-range queries clamp to the first / last point value.
    """
    pts = [(float(t), float(v)) for t, v in points]
    if not pts:
        raise ConfigError("eval_automation_curve requires at least one point")

    q_arr = np.asarray(query_times, dtype=np.float64)
    scalar = q_arr.ndim == 0
    q_1d = q_arr.reshape(-1)

    # Collapse consecutive points at identical timestamps into (t, first_val, last_val)
    uniq_t: list[float] = []
    first_v: list[float] = []
    last_v: list[float] = []
    for t_val, v_val in pts:
        if uniq_t and t_val == uniq_t[-1]:
            last_v[-1] = v_val
        else:
            if uniq_t and t_val < uniq_t[-1]:
                raise ConfigError("Automation points must have non-decreasing timestamps")
            uniq_t.append(t_val)
            first_v.append(v_val)
            last_v.append(v_val)

    ut = np.asarray(uniq_t, dtype=np.float64)
    fv = np.asarray(first_v, dtype=np.float64)
    lv = np.asarray(last_v, dtype=np.float64)

    n_u = len(ut)
    if n_u == 1:
        out = np.where(q_1d < ut[0], fv[0], lv[0])
        return out.reshape(()) if scalar else out.reshape(q_arr.shape)

    # idx = number of unique timestamps <= q (right-insertion index)
    idx = np.searchsorted(ut, q_1d, side="right")
    out = np.empty_like(q_1d, dtype=np.float64)

    mask_before = idx == 0
    mask_after = idx >= n_u
    mask_mid = (~mask_before) & (~mask_after)

    if np.any(mask_before):
        out[mask_before] = fv[0]
    if np.any(mask_after):
        out[mask_after] = lv[-1]
    if np.any(mask_mid):
        i_left = idx[mask_mid] - 1
        i_right = idx[mask_mid]
        t0 = ut[i_left]
        t1 = ut[i_right]
        v0 = lv[i_left]
        v1 = fv[i_right]
        alpha = (q_1d[mask_mid] - t0) / (t1 - t0)
        out[mask_mid] = v0 + alpha * (v1 - v0)

    return out.reshape(()) if scalar else out.reshape(q_arr.shape)


def _to_stereo_f64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    ch = arr.shape[1]
    if ch == 1:
        return np.repeat(arr, 2, axis=1)
    if ch == 2:
        return arr
    # Deterministic stereo fold-down for >2 channels
    left = arr[:, 0].copy()
    right = arr[:, 1].copy()
    c_weight = 1.0 / math.sqrt(2.0)
    for idx in range(2, ch):
        if idx == 2:
            left += c_weight * arr[:, idx]
            right += c_weight * arr[:, idx]
        elif idx % 2 == 1:
            right += c_weight * arr[:, idx]
        else:
            left += c_weight * arr[:, idx]
    norm = 1.0 + c_weight * max(0, ch - 2) * 0.5
    return np.stack([left / norm, right / norm], axis=1)


def _rbj_eq_sos(sr: int, eq_low_db: float, eq_mid_db: float, eq_high_db: float) -> np.ndarray | None:
    sections: list[list[float]] = []
    nyq_cap = 0.45 * float(sr)

    def _add_low_shelf(freq: float, gain_db: float, q: float = 0.70710678) -> None:
        if abs(gain_db) < 1e-4:
            return
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * min(freq, nyq_cap) / float(sr)
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cw + two_sqrt_a_alpha)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cw - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cw + two_sqrt_a_alpha
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cw - two_sqrt_a_alpha
        sections.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])

    def _add_peaking(freq: float, gain_db: float, q: float = 1.0) -> None:
        if abs(gain_db) < 1e-4:
            return
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * min(freq, nyq_cap) / float(sr)
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / a_amp
        sections.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])

    def _add_high_shelf(freq: float, gain_db: float, q: float = 0.70710678) -> None:
        if abs(gain_db) < 1e-4:
            return
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * min(freq, nyq_cap) / float(sr)
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw + two_sqrt_a_alpha)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cw + two_sqrt_a_alpha
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cw - two_sqrt_a_alpha
        sections.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])

    _add_low_shelf(120.0, eq_low_db)
    _add_peaking(1200.0, eq_mid_db)
    _add_high_shelf(8000.0, eq_high_db)
    if not sections:
        return None
    return np.asarray(sections, dtype=np.float64)


def _apply_channel_strip(buf: np.ndarray, sr: int, track: DawTrack) -> np.ndarray:
    out = buf
    strip = track.channel_strip
    sos = _rbj_eq_sos(sr, strip.eq_low_db, strip.eq_mid_db, strip.eq_high_db)
    if sos is not None and len(out) > 0:
        out = scipy.signal.sosfilt(sos, out, axis=0)
    if strip.comp_ratio > 1.0 and len(out) > 0:
        comp_out, _ = dynamics_process(
            out,
            sr,
            threshold_db=strip.comp_threshold_db,
            ratio=strip.comp_ratio,
            knee_db=6.0,
            attack_ms=10.0,
            release_ms=120.0,
            makeup_gain_db=0.0,
            limiter_enabled=False,
        )
        out = np.asarray(comp_out, dtype=np.float64)
    return out


def generate_reverb_ir(sr: int, decay_sec: float = 1.6) -> np.ndarray:
    """Deterministic seeded stereo reverb impulse response shared by Python bounce & WebAudio."""
    rate = int(sr)
    if rate <= 0:
        raise ConfigError(f"sr must be > 0, got {sr!r}")
    decay = max(0.1, min(8.0, float(decay_sec)))
    ir_len = max(64, int(round(min(decay * 1.5, _MAX_TAIL_SEC) * rate)))
    rng = np.random.default_rng(seed=20260601)
    noise = rng.standard_normal((ir_len, 2)).astype(np.float64)
    t = np.arange(ir_len, dtype=np.float64) / float(rate)
    # RT60 decay envelope (-60 dB at decay_sec) + smooth 4 ms onset
    env = np.exp(-6.907755278982137 * t / decay)
    onset_n = min(ir_len, max(2, int(round(0.004 * rate))))
    env[:onset_n] *= hann_fade_in(onset_n)
    ir = noise * env[:, None]

    # Gentle 1-pole LPF damping (~4.5 kHz) for warm natural stereo tail
    cutoff = min(4500.0, 0.42 * float(rate))
    b, a = scipy.signal.butter(1, cutoff / (0.5 * float(rate)), btype="low")
    ir = scipy.signal.lfilter(b, a, ir, axis=0)
    # Normalize each channel to unit L2 energy so convolution preserves broadband RMS (~0 dB wet gain at 0 dB send)
    ch_l2 = np.sqrt(np.sum(ir ** 2, axis=0))
    for ch in range(ir.shape[1]):
        if ch_l2[ch] > 1e-12:
            ir[:, ch] = ir[:, ch] / ch_l2[ch]
    return ir.astype(np.float32)


def _apply_tempo_delay(
    buf: np.ndarray,
    sr: int,
    *,
    bpm: float,
    delay_subdivision: float,
    delay_feedback: float,
) -> np.ndarray:
    n_frames = len(buf)
    if n_frames == 0 or not np.any(buf):
        return np.zeros_like(buf)
    delay_samples = max(1, int(round((60.0 / float(bpm)) * float(delay_subdivision) * float(sr))))
    fb = max(0.0, min(0.85, float(delay_feedback)))

    # 1-pole HPF (~150 Hz) in feedback loop
    fc = min(150.0, 0.4 * float(sr))
    alpha = 1.0 / (1.0 + 2.0 * math.pi * fc / float(sr))

    out = np.zeros((n_frames, 2), dtype=np.float64)
    # Ping-pong subtle stereo offset (L at delay_samples, R at delay_samples + 10ms)
    r_offset = max(1, int(round(0.010 * sr)))
    d_l = delay_samples
    d_r = delay_samples + r_offset

    # Block-wise causal feedback computation (fast, vectorized per delay_samples block)
    # First wet tap is input delayed by d_l / d_r
    if d_l < n_frames:
        out[d_l:, 0] += buf[: n_frames - d_l, 0]
    if d_r < n_frames:
        out[d_r:, 1] += buf[: n_frames - d_r, 1]

    if fb > 1e-6:
        b_hp = np.array([alpha, -alpha], dtype=np.float64)
        a_hp = np.array([1.0, -alpha], dtype=np.float64)
        # Iterate echo taps until level < 1e-4 or past buffer end
        tap_l = out[:, 0].copy()
        tap_r = out[:, 1].copy()
        max_taps = min(64, int(math.ceil(n_frames / max(1, d_l))) + 1)
        for _ in range(max_taps):
            tap_l = scipy.signal.lfilter(b_hp, a_hp, tap_l) * fb
            tap_r = scipy.signal.lfilter(b_hp, a_hp, tap_r) * fb
            next_l = np.zeros(n_frames, dtype=np.float64)
            next_r = np.zeros(n_frames, dtype=np.float64)
            if d_l < n_frames:
                next_l[d_l:] = tap_l[: n_frames - d_l]
            if d_r < n_frames:
                next_r[d_r:] = tap_r[: n_frames - d_r]
            if float(np.max(np.abs(next_l))) < 1e-7 and float(np.max(np.abs(next_r))) < 1e-7:
                break
            out[:, 0] += next_l
            out[:, 1] += next_r
            tap_l = next_l
            tap_r = next_r

    return out


def _read_audio_clip_frames(
    clip: DawClip,
    *,
    project_root: Path,
    slug: str,
    target_sr: int,
) -> np.ndarray:
    clip_frames = max(1, sec_to_frames(clip.duration_sec, target_sr))
    take = clip.active_take
    if take is None or not take.audio_path:
        return np.zeros((clip_frames, 2), dtype=np.float64)

    wav_path = resolve_project_read_path(project_root, slug, take.audio_path)
    if not wav_path.is_file():
        raise ConfigError(f"Clip {clip.id!r} audio file not found: {take.audio_path!r}")

    info = sf.info(str(wav_path))
    src_sr = int(info.samplerate)
    total_src_frames = int(info.frames)
    if src_sr <= 0 or total_src_frames <= 0:
        return np.zeros((clip_frames, 2), dtype=np.float64)

    if src_sr == target_sr:
        start_f = max(0, sec_to_frames(clip.offset_sec, src_sr))
        if start_f >= total_src_frames:
            return np.zeros((clip_frames, 2), dtype=np.float64)
        read_n = min(clip_frames, total_src_frames - start_f)
        raw, _ = sf.read(str(wav_path), start=start_f, frames=read_n, dtype="float64", always_2d=True)
        stereo = _to_stereo_f64(raw)
        if len(stereo) < clip_frames:
            padded = np.zeros((clip_frames, 2), dtype=np.float64)
            padded[: len(stereo)] = stereo
            return padded
        return stereo[:clip_frames]

    # Resample with +/- 50 ms margin crop to avoid resampling entire multi-minute files
    margin_sec = 0.05
    crop_start_sec = max(0.0, clip.offset_sec - margin_sec)
    crop_end_sec = clip.offset_sec + clip.duration_sec + margin_sec
    src_start = max(0, int(math.floor(crop_start_sec * src_sr)))
    src_end = min(total_src_frames, int(math.ceil(crop_end_sec * src_sr)))
    if src_start >= src_end:
        return np.zeros((clip_frames, 2), dtype=np.float64)

    raw, _ = sf.read(str(wav_path), start=src_start, frames=src_end - src_start, dtype="float64", always_2d=True)
    stereo = _to_stereo_f64(raw)
    g = math.gcd(target_sr, src_sr)
    up = target_sr // g
    down = src_sr // g
    resampled = scipy.signal.resample_poly(stereo, up, down, axis=0)
    crop_offset_sec = clip.offset_sec - (src_start / float(src_sr))
    rel_start = max(0, sec_to_frames(crop_offset_sec, target_sr))
    sliced = resampled[rel_start : rel_start + clip_frames]
    if len(sliced) < clip_frames:
        padded = np.zeros((clip_frames, 2), dtype=np.float64)
        padded[: len(sliced)] = sliced
        return padded
    return sliced


def _synth_midi_clip_frames(clip: DawClip, target_sr: int) -> np.ndarray:
    """Lightweight deterministic pure-NumPy triangle/sine synth for inline MIDI takes."""
    clip_frames = max(1, sec_to_frames(clip.duration_sec, target_sr))
    out = np.zeros((clip_frames, 2), dtype=np.float64)
    take = clip.active_take
    if take is None or not take.notes:
        return out

    for note in take.notes:
        pitch = float(note.get("pitch", 60))
        velocity = max(0.0, min(127.0, float(note.get("velocity", 100))))
        n_start = float(note.get("start_sec", note.get("start", 0.0))) - clip.offset_sec
        n_dur = float(note.get("duration_sec", note.get("duration", 0.25)))
        if n_dur <= 0.0 or velocity <= 0.0:
            continue
        f0 = max(0, sec_to_frames(n_start, target_sr))
        f1 = min(clip_frames, sec_to_frames(n_start + n_dur, target_sr))
        if f1 <= f0:
            continue
        length = f1 - f0
        freq = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        t = np.arange(length, dtype=np.float64) / float(target_sr)
        phase = freq * t
        tri = 2.0 * np.abs(2.0 * (phase - np.floor(phase + 0.5))) - 1.0
        wave = 0.65 * np.sin(2.0 * math.pi * phase) + 0.35 * tri
        env = np.ones(length, dtype=np.float64)
        att = min(length, max(1, int(round(0.008 * target_sr))))
        rel = min(length, max(1, int(round(0.025 * target_sr))))
        env[:att] *= hann_fade_in(att)
        env[-rel:] *= hann_fade_out(rel)
        amp = 0.22 * (velocity / 127.0)
        mono = wave * env * amp
        out[f0:f1, 0] += mono
        out[f0:f1, 1] += mono
    return out


def _apply_clip_gain_and_fades(buf: np.ndarray, clip: DawClip, sr: int) -> np.ndarray:
    clip_frames = len(buf)
    if clip_frames == 0:
        return buf
    gain = db_to_linear_muted(clip.gain_db)
    if gain == 0.0:
        return np.zeros_like(buf)
    out = buf * gain

    n_in = max(0, sec_to_frames(clip.fade_in_sec, sr))
    n_out = max(0, sec_to_frames(clip.fade_out_sec, sr))
    if n_in + n_out > clip_frames and (n_in + n_out) > 0:
        total = n_in + n_out
        n_in = int(round(n_in * clip_frames / float(total)))
        n_out = clip_frames - n_in

    if n_in > 0:
        out[:n_in] *= hann_fade_in(n_in)[:, None]
    if n_out > 0:
        out[clip_frames - n_out :] *= hann_fade_out(n_out)[:, None]
    return out


def _compute_tail_budget(
    doc: DawProjectDocument,
    *,
    has_reverb_send: bool,
    has_delay_send: bool,
) -> tuple[float, bool]:
    reverb_tail = doc.reverb_decay_sec * 1.5 if has_reverb_send else 0.0
    delay_tail = 0.0
    if has_delay_send:
        delay_step = (60.0 / float(doc.bpm)) * float(doc.delay_subdivision)
        if doc.delay_feedback > 0.0:
            n_echoes = math.ceil(math.log(1e-3) / math.log(max(doc.delay_feedback, 1e-3)))
            delay_tail = delay_step * max(1, n_echoes)
        else:
            delay_tail = delay_step
    raw_tail = max(reverb_tail, delay_tail)
    truncated = raw_tail > _MAX_TAIL_SEC
    return (min(raw_tail, _MAX_TAIL_SEC), truncated)


def render_daw_project(
    doc: DawProjectDocument,
    *,
    project_root: Path,
    output_path: Path,
    fmt: str = "wav",
    sample_rate_hz: int | None = None,
    render_midi: bool = True,
) -> DawBounceReport:
    """Render ``doc`` to a stereo 24-bit WAV or FLAC master bounce following exact SPEC signal order."""
    out_fmt = str(fmt).strip().lower()
    if out_fmt not in ("wav", "flac"):
        raise ConfigError(f"Unsupported bounce format {fmt!r}; expected 'wav' or 'flac'")
    sr = int(sample_rate_hz if sample_rate_hz is not None else doc.sample_rate_hz)
    if not (8000 <= sr <= 192000):
        raise ConfigError(f"sample_rate_hz must be in 8000..192000, got {sr}")

    content_tracks = [t for t in doc.tracks if t.kind in ("audio", "midi")]
    return_tracks = {t.send_bus: t for t in doc.tracks if t.kind == "send_return" and t.send_bus is not None}
    any_solo = any(t.solo for t in content_tracks)

    def _is_track_audible(trk: DawTrack) -> bool:
        if any_solo:
            return trk.solo
        return not trk.mute

    # Compute timeline end across all audible content clips
    max_content_frames = 0
    has_reverb_send = False
    has_delay_send = False
    active_tracks: list[DawTrack] = []

    for trk in content_tracks:
        if trk.kind == "midi" and not render_midi:
            continue
        if not _is_track_audible(trk):
            continue
        active_tracks.append(trk)
        for clip in trk.clips:
            end_f = sec_to_frames(clip.start_sec, sr) + max(1, sec_to_frames(clip.duration_sec, sr))
            if end_f > max_content_frames:
                max_content_frames = end_f

        rev_lane = trk.get_automation_lane("send_reverb")
        if rev_lane and rev_lane.points:
            if any(v > _MUTE_FLOOR_DB for _t, v in rev_lane.points):
                has_reverb_send = True
        elif trk.sends.reverb_db > _MUTE_FLOOR_DB:
            has_reverb_send = True

        del_lane = trk.get_automation_lane("send_delay")
        if del_lane and del_lane.points:
            if any(v > _MUTE_FLOOR_DB for _t, v in del_lane.points):
                has_delay_send = True
        elif trk.sends.delay_db > _MUTE_FLOOR_DB:
            has_delay_send = True

    tail_sec, tail_truncated = (
        _compute_tail_budget(doc, has_reverb_send=has_reverb_send, has_delay_send=has_delay_send)
        if max_content_frames > 0
        else (0.0, False)
    )
    tail_frames = sec_to_frames(tail_sec, sr)
    total_frames = max_content_frames + tail_frames

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if total_frames <= 0:
        # Empty/silent project -> write 100 ms silent stereo file and report None LUFS/true peak
        silent_frames = max(1, int(round(0.1 * sr)))
        master_buf = np.zeros((silent_frames, 2), dtype=np.float64)
        sf.write(str(out_path), master_buf.astype(np.float32), sr, subtype="PCM_24", format=out_fmt.upper())
        return DawBounceReport(
            output_path=str(out_path),
            format=out_fmt,  # type: ignore[arg-type]
            sample_rate_hz=sr,
            channels=2,
            duration_sec=round(silent_frames / float(sr), 6),
            integrated_lufs=None,
            true_peak_dbtp=None,
            clipped=False,
            tail_truncated=False,
            rendered_tracks=0,
        )

    master_buf = np.zeros((total_frames, 2), dtype=np.float64)
    reverb_send_buf = np.zeros((total_frames, 2), dtype=np.float64)
    delay_send_buf = np.zeros((total_frames, 2), dtype=np.float64)
    sample_times = np.arange(total_frames, dtype=np.float64) / float(sr)

    rendered_tracks = 0
    for trk in active_tracks:
        track_buf = np.zeros((total_frames, 2), dtype=np.float64)
        for clip in trk.clips:
            start_f = sec_to_frames(clip.start_sec, sr)
            if clip.kind == "audio":
                raw_clip = _read_audio_clip_frames(clip, project_root=project_root, slug=doc.slug, target_sr=sr)
            else:
                raw_clip = _synth_midi_clip_frames(clip, sr)
            processed_clip = _apply_clip_gain_and_fades(raw_clip, clip, sr)
            end_f = min(total_frames, start_f + len(processed_clip))
            if end_f > start_f:
                track_buf[start_f:end_f] += processed_clip[: end_f - start_f]

        # 1. 3-Band EQ -> 2. Compressor
        track_buf = _apply_channel_strip(track_buf, sr, trk)

        # 3. Track Volume Automation & Phase Invert
        vol_lane = trk.get_automation_lane("volume")
        if vol_lane and vol_lane.points:
            vol_db = eval_automation_curve(vol_lane.points, sample_times)
            vol_lin = _db_array_to_linear_muted(vol_db)
            track_buf *= vol_lin[:, None]
        else:
            track_buf *= db_to_linear_muted(trk.gain_db)

        if trk.invert_phase:
            track_buf = -track_buf

        # 4. Post-fader Send Taps (Solo/Mute gate already applied above)
        rev_lane = trk.get_automation_lane("send_reverb")
        if rev_lane and rev_lane.points:
            rev_lin = _db_array_to_linear_muted(eval_automation_curve(rev_lane.points, sample_times))
            reverb_send_buf += track_buf * rev_lin[:, None]
        else:
            rev_gain = db_to_linear_muted(trk.sends.reverb_db)
            if rev_gain > 0.0:
                reverb_send_buf += track_buf * rev_gain

        del_lane = trk.get_automation_lane("send_delay")
        if del_lane and del_lane.points:
            del_lin = _db_array_to_linear_muted(eval_automation_curve(del_lane.points, sample_times))
            delay_send_buf += track_buf * del_lin[:, None]
        else:
            del_gain = db_to_linear_muted(trk.sends.delay_db)
            if del_gain > 0.0:
                delay_send_buf += track_buf * del_gain

        # 5. Stereo Balance Pan -> Master Bus
        pan_lane = trk.get_automation_lane("pan")
        if pan_lane and pan_lane.points:
            pan_vals = eval_automation_curve(pan_lane.points, sample_times)
            pan_l, pan_r = _compute_pan_gains_array(pan_vals)
            master_buf[:, 0] += track_buf[:, 0] * pan_l
            master_buf[:, 1] += track_buf[:, 1] * pan_r
        else:
            pan_l, pan_r = compute_pan_gains(trk.pan)
            master_buf[:, 0] += track_buf[:, 0] * pan_l
            master_buf[:, 1] += track_buf[:, 1] * pan_r

        rendered_tracks += 1

    # Process Reverb Return Bus (solo-safe)
    if np.any(reverb_send_buf):
        rev_ret = return_tracks.get("reverb")
        if rev_ret is None or not rev_ret.mute:
            ir = generate_reverb_ir(sr, doc.reverb_decay_sec).astype(np.float64)
            wet_l = scipy.signal.fftconvolve(reverb_send_buf[:, 0], ir[:, 0], mode="full")[:total_frames]
            wet_r = scipy.signal.fftconvolve(reverb_send_buf[:, 1], ir[:, 1], mode="full")[:total_frames]
            wet_rev = np.stack([wet_l, wet_r], axis=1)
            if rev_ret is not None:
                wet_rev = _apply_channel_strip(wet_rev, sr, rev_ret)
                wet_rev *= db_to_linear_muted(rev_ret.gain_db)
                if rev_ret.invert_phase:
                    wet_rev = -wet_rev
                rl, rr = compute_pan_gains(rev_ret.pan)
                wet_rev[:, 0] *= rl
                wet_rev[:, 1] *= rr
            master_buf += wet_rev

    # Process Delay Return Bus (solo-safe)
    if np.any(delay_send_buf):
        del_ret = return_tracks.get("delay")
        if del_ret is None or not del_ret.mute:
            wet_del = _apply_tempo_delay(
                delay_send_buf,
                sr,
                bpm=doc.bpm,
                delay_subdivision=doc.delay_subdivision,
                delay_feedback=doc.delay_feedback,
            )
            if del_ret is not None:
                wet_del = _apply_channel_strip(wet_del, sr, del_ret)
                wet_del *= db_to_linear_muted(del_ret.gain_db)
                if del_ret.invert_phase:
                    wet_del = -wet_del
                dl, dr = compute_pan_gains(del_ret.pan)
                wet_del[:, 0] *= dl
                wet_del[:, 1] *= dr
            master_buf += wet_del

    # Master gain (no auto-normalization!)
    master_buf *= db_to_linear_muted(doc.master_gain_db)

    if tail_truncated:
        fade_n = min(total_frames, max(2, sec_to_frames(_TRUNCATION_FADE_SEC, sr)))
        master_buf[total_frames - fade_n :] *= hann_fade_out(fade_n)[:, None]

    clipped = bool(np.any(np.abs(master_buf) > 1.0))

    # Measure telemetry on unclipped float64 buffer (never -inf/NaN)
    peak_lin = float(audio_dsp.true_peak(master_buf)) if np.any(master_buf) else 0.0
    true_peak_dbtp: float | None = (
        round(20.0 * math.log10(peak_lin), 3) if (peak_lin > 0.0 and math.isfinite(peak_lin)) else None
    )
    lufs_raw = audio_dsp.integrated_lufs(master_buf, sr) if np.any(master_buf) else None
    integrated_lufs: float | None = (
        round(float(lufs_raw), 3) if (lufs_raw is not None and math.isfinite(lufs_raw)) else None
    )

    sf.write(str(out_path), master_buf.astype(np.float32), sr, subtype="PCM_24", format=out_fmt.upper())
    return DawBounceReport(
        output_path=str(out_path),
        format=out_fmt,  # type: ignore[arg-type]
        sample_rate_hz=sr,
        channels=2,
        duration_sec=round(total_frames / float(sr), 6),
        integrated_lufs=integrated_lufs,
        true_peak_dbtp=true_peak_dbtp,
        clipped=clipped,
        tail_truncated=tail_truncated,
        rendered_tracks=rendered_tracks,
    )
