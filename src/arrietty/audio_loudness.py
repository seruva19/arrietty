"""Core-safe (NumPy-only) BS.1770 integrated LUFS and 4x oversampled true-peak helpers."""

from __future__ import annotations

import math
import numpy as np

RATE = 48000


def _k_weight(samples):
    # Evaluate the two BS.1770 biquads at 48 kHz. Zero padding lets the IIR tail decay.
    stages = (
        ((1.53512485958697, -2.69169618940638, 1.19839281085285),
         (1, -1.69065929318241, 0.73248077421585)),
        ((1, -2, 1), (1, -1.99004745483398, 0.99007225036621)),
    )
    size, stride = 65536, 49152
    z = np.exp((-2j * np.pi / size) * np.arange(size // 2 + 1))
    response = 1
    for b, a in stages:
        response *= (b[0] + z * (b[1] + z * b[2])) / (a[0] + z * (a[1] + z * a[2]))
    # Overlap-add bounds temporary FFT storage even for two-minute chunks.
    weighted = np.zeros_like(samples)
    for begin in range(0, samples.shape[-1], stride):
        data = samples[..., begin:begin + stride]
        block = np.fft.irfft(np.fft.rfft(data, size) * response, size)
        target = weighted[..., begin:begin + size]
        target += block[..., :target.shape[-1]]
    return weighted


def integrated_lufs(waveform) -> float:
    """Stereo K-weighted 400 ms energy with absolute and relative gating."""
    samples = np.asarray(waveform, dtype=np.float64)
    power = np.sum(_k_weight(samples) ** 2, axis=0)
    block = min(len(power), 19200)
    sums = np.r_[0, power.cumsum()]
    energy = (sums[block::4800] - sums[:-block:4800]) / block
    audible = energy[energy > 10 ** ((-70 + 0.691) / 10)]
    if not len(audible):
        return -math.inf
    return -0.691 + 10 * math.log10(audible[audible >= audible.mean() / 10].mean())


def true_peak(waveform) -> float:
    """Four-times oversampling via three fractional-delay windowed sinc phases."""
    samples = np.asarray(waveform)
    peak = float(np.abs(samples).max())
    for fraction in (0.25, 0.5, 0.75):
        taps = np.sinc(np.arange(-24, 25) - fraction) * np.kaiser(49, 8)
        taps = (taps / taps.sum()).astype(np.float32)
        for channel in samples:
            peak = max(peak, float(np.max(np.abs(np.convolve(channel, taps, "same")))))
    return peak
