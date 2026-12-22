"""The mel front-end Spectrogram Diffusion was trained on.

The analysis frontend follows upstream's `MelGAN` codec and `Audio2Mel`: a
640-sample window within a 1024-point FFT, using magnitude features.

* `tf.signal.stft(..., pad_end=True)` pads the tail only; centred transforms pad
  both ends and shift the frames.
* `tf.signal.linear_to_mel_weight_matrix` uses HTK-scaled triangular filters with no
  area normalisation: `mel_scale="htk", norm=None`.
"""

from __future__ import annotations

import math
from typing import Any

# Upstream `MelGAN` codec: 128 dims at 16 kHz, hop 320.
SAMPLE_RATE = 16000
HOP_LENGTH = 320
N_MELS = 128
# Upstream `Audio2Mel`: a 640-sample window zero-padded into a 1024-point FFT.
WIN_LENGTH = 640
N_FFT = 1024
F_MIN = 0.0
F_MAX = float(SAMPLE_RATE // 2)

# The clip applied before the log, and the range the network sees after scaling.
CLIP_MIN = 1e-5
CLIP_MAX = 1e8
MIN_VALUE = math.log(CLIP_MIN)
MAX_VALUE = 4.0

# One decoder segment, fixed by the pipeline.
TARGET_FEATURE_LENGTH = 256


def segment_samples(frames: int = TARGET_FEATURE_LENGTH) -> int:
    """How much audio one segment of mel frames covers."""
    return frames * HOP_LENGTH


class MelFrontEnd:
    """Audio -> log-mel features, in the space the decoder was trained on."""

    def __init__(self, device: Any = "cpu") -> None:
        import torchaudio

        self.device = device
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH, f_min=F_MIN, f_max=F_MAX, n_mels=N_MELS,
            power=1.0, mel_scale="htk", norm=None, center=False,
        ).to(device)

    def __call__(self, waveform: Any) -> Any:
        """(..., samples) -> (..., frames, n_mels) log-mel, unscaled."""
        import torch

        waveform = waveform.to(self.device)
        # `pad_end=True` in the original: pad the tail so the last partial frame is
        # kept, rather than centring, which would shift every frame.
        remainder = (waveform.shape[-1] - WIN_LENGTH) % HOP_LENGTH
        if remainder:
            waveform = torch.nn.functional.pad(waveform, (0, HOP_LENGTH - remainder))
        mel = self.transform(waveform)
        return torch.log(torch.clamp(mel, CLIP_MIN, CLIP_MAX)).transpose(-1, -2)


def scale_features(features: Any, output_range: tuple[float, float] = (-1.0, 1.0)) -> Any:
    """Log-mel -> the network's range. Mirrors the pipeline's own `scale_features`."""
    import torch

    minimum, maximum = output_range
    clipped = torch.clamp(features, MIN_VALUE, MAX_VALUE)
    zero_one = (clipped - MIN_VALUE) / (MAX_VALUE - MIN_VALUE)
    return zero_one * (maximum - minimum) + minimum


def scale_to_features(outputs: Any, input_range: tuple[float, float] = (-1.0, 1.0)) -> Any:
    """The inverse, mirroring the pipeline's `scale_to_features`."""
    minimum, maximum = input_range
    zero_one = (outputs - minimum) / (maximum - minimum)
    return zero_one * (MAX_VALUE - MIN_VALUE) + MIN_VALUE
