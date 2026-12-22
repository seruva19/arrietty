"""Signal-level music and pitch reward measurements."""

import math

import numpy as np

from arrietty.training import music_dataset_prep as dsp


def dsp_scores(audio):
    wave = audio.numpy()
    level = dsp.integrated_lufs(wave)
    peak = 20 * math.log10(max(dsp.true_peak(wave), 1e-8))
    left, right = wave - wave.mean(1, keepdims=True)
    correlation = float(np.clip(left @ right / max(1e-12, np.linalg.norm(left) * np.linalg.norm(right)), -1, 1))
    rms, flux = dsp.analyze_frames(wave)
    silence = float(np.mean(rms < 1e-3))
    parts = min(8, max(1, len(flux) // 400))
    tempos = [dsp.estimate_bpm(x) for x in np.array_split(flux, parts)]
    keys = [dsp.estimate_key(x) for x in np.array_split(wave, parts, axis=1)]
    tempo = float(np.exp(-np.std(tempos) / 20)) if min(tempos) else 0.0
    key = max((keys.count(k) for k in keys if k != "unknown"), default=0) / parts
    safe = math.exp(-max(0.0, peak + 1))
    stereo = max(0.0, 1 - max(0.15 - correlation, correlation - 0.95, 0.0) * 4)
    scores = {
        "dsp_loudness": math.exp(-abs(level + 14) / 6) * safe,
        "dsp_stereo": stereo * (1 - silence),
        "dsp_structure": (1 - silence) * (0.5 + 0.25 * (tempo + key)),
    }
    return scores, dict(
        lufs=max(-160.0, level),
        true_peak_db=peak,
        peak_safety=safe,
        correlation=correlation,
        silence_ratio=silence,
        bpm_stability=tempo,
        key_stability=key,
    )


def _pitch_contour(wave):
    """Normalized autocorrelation at 12 kHz, 60 ms windows and 20 ms hops."""
    mono = wave.mean(0).numpy()
    mono = mono[:len(mono) // 4 * 4].reshape(-1, 4).mean(1)
    pitches = []
    for pos in range(0, len(mono) - 719, 240):
        frame = mono[pos:pos + 720].astype(np.float64)
        frame -= frame.mean()
        pitch = 0.0
        if frame @ frame > 720e-6:
            corr = np.correlate(frame, frame, "full")[719:906]
            energy = np.r_[0, np.cumsum(frame ** 2)]
            lag = np.arange(len(corr))
            corr /= np.sqrt(np.maximum(energy[720-lag] * (energy[-1] - energy[lag]), 1e-18))
            peaks = np.flatnonzero((corr[1:-1] >= corr[:-2]) & (corr[1:-1] > corr[2:])) + 1
            peaks = peaks[peaks >= 10]
            if len(peaks) and corr[peaks].max() > 0.65:
                period = peaks[corr[peaks] >= 0.95 * corr[peaks].max()][0]
                left, center, right = corr[period - 1:period + 2]
                shift = 0.5 * (left - right) / (left - 2 * center + right)
                pitch = 12000 / (period + shift)
        pitches.append(pitch)
    contour = np.asarray(pitches)
    voiced = contour > 0
    if not voiced.any():
        return 0.0, 0.0, 0.0
    adjacent = voiced[1:] & voiced[:-1]
    jumps = np.abs(np.diff(np.log2(contour.clip(min=1))))[adjacent] * 12
    consistency = np.exp(-np.maximum(jumps - 0.5, 0) / 3).mean() if len(jumps) else 0
    return float(np.median(contour[voiced])), float(voiced.mean()), float(consistency)
