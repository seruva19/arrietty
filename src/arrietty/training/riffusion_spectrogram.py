"""Audio to spectrogram image and back.

This is the whole idea of the backend: Riffusion's "images" are mel spectrograms, so
this module is the model's input contract, not a utility. Every constant here comes
from the released `SpectrogramParams` and `image_util`, and getting one wrong produces
audio that is noise while every other check still passes.

The conversion is written natively against torchaudio rather than vendoring upstream's
`SpectrogramConverter`, because that class cannot run in the unified environment:
it passes `max_iter`, `tolerance_loss`, `tolerance_change` and `sgdargs` to
`InverseMelScale`, and torchaudio 2.x removed all four when it replaced the iterative
SGD inversion with a least-squares solve. The native path retains the released
spectrogram parameters and uint8 image quantization around that replacement.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _transforms(section: Any, device: Any) -> dict[str, Any]:
    """Build the four torchaudio transforms the conversion needs.

    Kept in one place because `n_stft` has to agree across three of them; a mismatch
    there is silent and produces a shape error only at the inverse.
    """
    import torch
    import torchaudio

    n_stft = section.n_fft // 2 + 1
    mel_kwargs = dict(
        n_mels=section.num_frequencies,
        sample_rate=section.sample_rate,
        f_min=float(section.min_frequency),
        f_max=float(section.max_frequency),
        norm=None,
        mel_scale="htk",
    )
    return {
        "spectrogram": torchaudio.transforms.Spectrogram(
            n_fft=section.n_fft, hop_length=section.hop_length, win_length=section.win_length,
            pad=0, window_fn=torch.hann_window, power=None, normalized=False,
            center=True, pad_mode="reflect", onesided=True,
        ).to(device),
        "mel": torchaudio.transforms.MelScale(n_stft=n_stft, **mel_kwargs).to(device),
        "inverse_mel": torchaudio.transforms.InverseMelScale(n_stft=n_stft, **mel_kwargs).to(device),
        "griffin_lim": torchaudio.transforms.GriffinLim(
            n_fft=section.n_fft, n_iter=section.num_griffin_lim_iters,
            win_length=section.win_length, hop_length=section.hop_length,
            window_fn=torch.hann_window, power=1.0, momentum=0.99, length=None, rand_init=True,
        ).to(device),
    }


class SpectrogramCodec:
    """Converts between waveforms and the uint8 images the UNet is trained on."""

    def __init__(self, section: Any, device: Any = "cpu") -> None:
        self.section = section
        self.device = device
        self._transforms = _transforms(section, device)

    # --- audio -> image ---

    def mel_amplitudes(self, waveform: Any) -> Any:
        """(channels, samples) -> (channels, num_frequencies, frames)."""
        import torch

        complex_spectrogram = self._transforms["spectrogram"](waveform.to(self.device))
        return self._transforms["mel"](torch.abs(complex_spectrogram))

    def image_from_audio(self, waveform: Any) -> np.ndarray:
        """(channels, samples) -> uint8 (height, image_width), origin at the bottom.

        The encode normalises by the observed peak, so the absolute scale of the input
        waveform does not matter - int16-range and [-1, 1] produce the same image.

        The frame axis is forced to `image_width` here rather than left to the caller.
        With `center=True` the STFT emits `floor(samples / hop) + 1` frames, so audio
        of exactly the nominal duration yields one frame too many - an off-by-one that
        the UNet would reject only after the VAE, in a shape error that says nothing
        about its cause.
        """
        import numpy as np

        amplitudes = self.mel_amplitudes(waveform).detach().cpu().numpy()
        width = self.section.image_width
        frames = amplitudes.shape[-1]
        if frames > width:
            amplitudes = amplitudes[..., :width]
        elif frames < width:
            amplitudes = np.pad(amplitudes, ((0, 0), (0, 0), (0, width - frames)))
        return image_from_spectrogram(amplitudes, power=self.section.power_for_image)

    # --- image -> audio ---

    def audio_from_image(self, image: np.ndarray) -> Any:
        """uint8 (height, width[, channels]) -> (channels, samples) float waveform."""
        import torch

        amplitudes = spectrogram_from_image(
            image, power=self.section.power_for_image,
            stereo=self.section.stereo, max_value=self.section.max_value,
        )
        linear = self._transforms["inverse_mel"](torch.from_numpy(amplitudes).to(self.device))
        waveform = self._transforms["griffin_lim"](linear)
        peak = waveform.abs().max()
        if float(peak) > 0:
            waveform = waveform / peak
        return waveform


def image_from_spectrogram(spectrogram: np.ndarray, power: float = 0.25) -> np.ndarray:
    """(channels, frequency, time) amplitudes -> uint8 (frequency, time) image.

    Four steps, in the released order: normalise by the peak, apply the power curve
    that preserves contrast in the quiet parts, invert so that loud is dark, and flip
    so that low frequencies sit at the bottom.
    """
    peak = float(np.max(spectrogram))
    data = spectrogram / peak if peak > 0 else spectrogram
    data = np.power(data, power) * 255.0
    data = (255.0 - data).astype(np.uint8)
    if data.shape[0] == 1:
        image = data[0]
    elif data.shape[0] == 2:
        image = np.stack([np.zeros_like(data[0]), data[0], data[1]], axis=-1)
    else:
        raise ValueError(f"Riffusion supports mono or stereo spectrograms, got {data.shape[0]} channels")
    return np.flipud(image).copy()


def spectrogram_from_image(
    image: np.ndarray, power: float = 0.25, stereo: bool = False, max_value: float = 30e6
) -> np.ndarray:
    """uint8 image -> (channels, frequency, time) amplitudes; the inverse of the above.

    `max_value` is a fixed constant rather than the true peak because the decoder has
    no way to know it. That makes the result a scaled version of the original, which
    is harmless: the waveform is normalised at the end.
    """
    data = np.asarray(image)
    data = np.flipud(data).astype(np.float32)
    if data.ndim == 2:
        channels = data[None, :, :]
    elif stereo:
        # Green and blue, as the stereo encoding writes them; red is left zero.
        channels = data.transpose(2, 0, 1)[[1, 2], :, :]
    else:
        channels = data.transpose(2, 0, 1)[0:1, :, :]
    channels = (255.0 - channels) / 255.0
    return np.power(channels, 1.0 / power) * max_value
