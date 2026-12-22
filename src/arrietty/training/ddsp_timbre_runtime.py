"""DDSP's solo-instrument autoencoder restated in PyTorch, with its signal processing and CREPE front end.

Upstream (magenta/ddsp at the pinned commit, TensorFlow) is the reference; each function names what it restates and
keeps its numerical conventions, which differ from PyTorch's defaults in ways that matter:

* `nn.Fc`: Dense -> Keras LayerNormalization (epsilon 1e-3, not 1e-5) -> leaky ReLU with slope 0.2 (`tf.nn.leaky_relu`).
* Keras GRU (`reset_after=True`, sigmoid gates) is PyTorch's GRU with the gates reordered; the conversion lives in
  `ddsp_timbre_assets.torch_state`.
* `core.resample` (linear) is `tf.compat.v1.image.resize` with `align_corners=False` and no half-pixel centres: source
  position `i * in / out` in float32, clamped at the last frame. `F.interpolate` would shift every envelope.
* `core.upsample_with_windows`: overlap-add of periodic Hann windows (TF's default) after repeating the last frame.
* `core.frequency_filter`: zero-phase IR from `irfft` (TF's `irfft` divides by n, as `torch.fft.irfft` does), periodic
  Hann window, `fft_convolve` with frames of `ceil(len / frames)` samples, crop starting at `(ir_size - 1) // 2 - 1`.
* `effects.Reverb`: a learned 48000-tap IR whose first tap is zeroed, convolved in one FFT frame, added to the dry signal.
* `spectral_ops.compute_loudness`: centre-padded 512-sample STFT, A-weighted power (librosa's curve), mean over bins,
  10 log10 with a floor of -80 dB (`power_to_db`). `F0LoudnessPreprocessor` recomputes it from the audio every call.
* `spectral_ops.compute_mag` for the loss: `tf.signal.stft` with `pad_end=True` (ceil(len / hop) frames), 75 % overlap.
* CREPE: `spectral_ops.compute_f0` pads, then crepe 0.0.12 predicts at 4 ms on frames normalised by their own mean and
  standard deviation (a frame of zeros becomes NaN there and decodes to 0 Hz with confidence 0), then crepe's Viterbi
  (hmmlearn's MultinomialHMM on the per-frame argmax) and the local weighted average around the path. The network is
  torchcrepe's port of the same weights.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

N_HARMONICS, N_NOISE_BANDS = 60, 65
REVERB_LENGTH = 48_000
SAMPLE_RATE, FRAME_RATE, HOP = 16_000, 250, 64
DB_RANGE, F0_RANGE = 80.0, 127.0
FFT_SIZES = (2048, 1024, 512, 256, 128, 64)
CREPE_FRAME = 1024
LOG10 = math.log(10.0)


def _torch():
    import torch

    return torch


# ------------------------------------------------------------------------------------------------ core.py

def exp_sigmoid(x, exponent: float = 10.0, max_value: float = 2.0, threshold: float = 1e-7):
    torch = _torch()
    return max_value * torch.pow(torch.sigmoid(x), torch.tensor(math.log(exponent), dtype=x.dtype, device=x.device)) + threshold


def hz_to_midi(frequencies):
    """`core.hz_to_midi`: 12 (log2 f - log2 440) + 69, with 0 for f <= 0 (logs through `safe_log`, eps 1e-5)."""
    torch = _torch()
    safe = torch.where(frequencies <= 0.0, torch.full_like(frequencies, 1e-5), frequencies)
    log2 = torch.log(torch.tensor(2.0, dtype=frequencies.dtype, device=frequencies.device))
    notes = 12.0 * (torch.log(safe) / log2 - torch.log(torch.tensor(440.0, device=frequencies.device)) / log2) + 69.0
    return torch.where(frequencies <= 0.0, torch.zeros_like(notes), notes)


def resample_linear(x, n_timesteps: int):
    """`core.resample(x, n, method='linear', add_endpoint=True)` for [batch, time, channels]."""
    torch = _torch()
    frames = x.shape[1]
    if frames == n_timesteps:
        return x
    scale = torch.tensor(frames / n_timesteps, dtype=torch.float32)  # TF computes the scale and positions in float32
    position = torch.arange(n_timesteps, dtype=torch.float32) * scale
    lower = torch.floor(position)
    upper = torch.clamp(torch.ceil(position), max=frames - 1).long()
    lerp = (position - lower).to(x.device, x.dtype)[None, :, None]
    lower = torch.clamp(lower.long(), min=0)
    top, bottom = x[:, lower.to(x.device)], x[:, upper.to(x.device)]
    return top + (bottom - top) * lerp


def hann(length: int, device=None, dtype=None):
    """`tf.signal.hann_window(length)`: periodic."""
    torch = _torch()
    return torch.hann_window(length, periodic=True, device=device, dtype=dtype or torch.float32)


def overlap_and_add(frames, hop: int):
    """`tf.signal.overlap_and_add` for [..., n_frames, frame_length]."""
    torch = _torch()
    *lead, n_frames, length = frames.shape
    flat = frames.reshape(-1, n_frames, length).transpose(1, 2)  # [b, length, n_frames]
    out = torch.nn.functional.fold(flat, output_size=(1, (n_frames - 1) * hop + length), kernel_size=(1, length), stride=(1, hop))
    return out.reshape(*lead, -1)


def upsample_with_windows(x, n_timesteps: int):
    """`core.upsample_with_windows(x, n, add_endpoint=True)` for [batch, frames, channels]."""
    torch = _torch()
    x = torch.cat([x, x[:, -1:, :]], dim=1)
    frames = x.shape[1]
    intervals = frames - 1
    if n_timesteps % intervals:
        raise ValueError(f"{n_timesteps} samples are not a multiple of {intervals} frames")
    hop = n_timesteps // intervals
    window = hann(2 * hop, device=x.device, dtype=x.dtype)
    windowed = x.permute(0, 2, 1)[..., None] * window  # [b, c, frames, window]
    out = overlap_and_add(windowed, hop).permute(0, 2, 1)
    return out[:, hop:-hop, :]


def angular_cumsum(omega, chunk_size: int = 1000):
    """`core.angular_cumsum` for [batch, time, channels]: per-chunk cumulative sums with offsets wrapped to [0, 2 pi)."""
    torch = _torch()
    batch, time = omega.shape[:2]
    remainder = time % chunk_size
    if remainder:
        omega = torch.nn.functional.pad(omega, (0, 0, 0, chunk_size - remainder))
    length = omega.shape[1]
    chunks = omega.reshape(batch, length // chunk_size, chunk_size, -1)
    phase = torch.cumsum(chunks, dim=2)
    two_pi = 2.0 * math.pi
    offsets = torch.remainder(phase[:, :, -1:, :], two_pi)
    offsets = torch.nn.functional.pad(offsets, (0, 0, 0, 0, 1, 0))[:, :-1]
    offsets = torch.remainder(torch.cumsum(offsets, dim=1), two_pi)
    phase = torch.remainder(phase + offsets, two_pi).reshape(batch, length, -1)
    return phase[:, :time] if remainder else phase


def harmonic_synthesis(f0_hz, amplitudes, harmonic_distribution, n_samples: int, sample_rate: int = SAMPLE_RATE,
                       angular: bool = False):
    """`synths.Harmonic.get_signal` -> `core.harmonic_synthesis` -> `core.oscillator_bank` (sum of sinusoids)."""
    torch = _torch()
    n_harmonics = harmonic_distribution.shape[-1]
    ratios = torch.linspace(1.0, float(n_harmonics), n_harmonics, device=f0_hz.device, dtype=f0_hz.dtype)
    frequencies = resample_linear(f0_hz * ratios, n_samples)
    amps = upsample_with_windows(amplitudes * harmonic_distribution, n_samples)
    amps = torch.where(frequencies >= sample_rate / 2.0, torch.zeros_like(amps), amps)
    omegas = frequencies * (2.0 * math.pi) / float(sample_rate)
    phases = angular_cumsum(omegas) if angular else torch.cumsum(omegas, dim=1)
    return torch.sum(amps * torch.sin(phases), dim=-1)


def harmonic_controls(amps, harmonic_distribution, f0_hz, sample_rate: int = SAMPLE_RATE):
    """`synths.Harmonic.get_controls`: exp-sigmoid scaling, harmonics at or above Nyquist removed, renormalised."""
    torch = _torch()
    amplitudes = exp_sigmoid(amps)
    distribution = exp_sigmoid(harmonic_distribution)
    n = distribution.shape[-1]
    freqs = f0_hz * torch.linspace(1.0, float(n), n, device=f0_hz.device, dtype=f0_hz.dtype)
    distribution = torch.where(freqs >= sample_rate / 2.0, torch.zeros_like(distribution), distribution)
    total = distribution.sum(dim=-1, keepdim=True)
    distribution = distribution / torch.where(total == 0.0, torch.full_like(total, 1e-7), total)
    return amplitudes, distribution


def fft_convolve(audio, impulse_response, delay_compensation: int = -1):
    """`core.fft_convolve(audio, ir, padding='same')` for audio [batch, samples] and ir [batch, (frames,) ir_size]."""
    torch = _torch()
    batch, audio_size = audio.shape
    if impulse_response.dim() == 2:
        impulse_response = impulse_response[:, None, :]
    if impulse_response.shape[0] == 1 and batch > 1:
        impulse_response = impulse_response.expand(batch, -1, -1)
    _, n_ir_frames, ir_size = impulse_response.shape
    frame_size = int(math.ceil(audio_size / n_ir_frames))
    n_frames = -(-audio_size // frame_size)
    padded = torch.nn.functional.pad(audio, (0, n_frames * frame_size - audio_size))
    frames = padded.reshape(batch, n_frames, frame_size)
    if n_frames != n_ir_frames:
        raise ValueError(f"{n_frames} audio frames for {n_ir_frames} impulse responses")
    fft_size = int(2 ** math.ceil(math.log2(ir_size + frame_size - 1)))
    product = torch.fft.rfft(frames, n=fft_size) * torch.fft.rfft(impulse_response, n=fft_size)
    out = overlap_and_add(torch.fft.irfft(product, n=fft_size), frame_size)
    crop = out.shape[-1] - audio_size
    start = (ir_size - 1) // 2 - 1 if delay_compensation < 0 else delay_compensation
    return out[:, start:out.shape[-1] - (crop - start)]


def frequency_filter(audio, magnitudes):
    """`core.frequency_filter(audio, magnitudes, window_size=0)`: linear-phase FIR per frame from band magnitudes."""
    torch = _torch()
    ir = torch.fft.irfft(torch.complex(magnitudes, torch.zeros_like(magnitudes)), n=2 * (magnitudes.shape[-1] - 1))
    size = ir.shape[-1]
    window = torch.roll(hann(size, device=ir.device, dtype=ir.dtype), size // 2)
    ir = torch.roll(window * ir, size // 2, dims=-1)
    return fft_convolve(audio, ir)


def reverb(audio, ir):
    """`effects.Reverb(trainable=True, add_dry=True)`."""
    torch = _torch()
    ir = ir[None, :].expand(audio.shape[0], -1)
    ir = torch.cat([torch.zeros_like(ir[:, :1]), ir[:, 1:]], dim=1)
    return fft_convolve(audio, ir, delay_compensation=0) + audio


# ------------------------------------------------------------------------------------------------ spectral_ops.py

def stft_magnitude(audio, frame_size: int, overlap: float = 0.75, pad_end: bool = True):
    """|`spectral_ops.stft`| : `tf.signal.stft` with a periodic Hann window and fft_length = frame_size (a power of 2)."""
    torch = _torch()
    hop = int(frame_size * (1.0 - overlap))
    length = audio.shape[-1]
    if pad_end:
        n_frames = -(-length // hop)
        audio = torch.nn.functional.pad(audio, (0, max(0, (n_frames - 1) * hop + frame_size - length)))
    frames = audio.unfold(-1, frame_size, hop)
    return torch.abs(torch.fft.rfft(frames * hann(frame_size, device=audio.device, dtype=audio.dtype), n=frame_size))


_A_WEIGHTS: dict[tuple[int, int], Any] = {}


def a_weighting(sample_rate: int, n_fft: int):
    import librosa
    import numpy as np

    key = (sample_rate, n_fft)
    if key not in _A_WEIGHTS:
        db = librosa.A_weighting(librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft))
        _A_WEIGHTS[key] = (10.0 ** (db / 10.0)).astype(np.float32)
    return _A_WEIGHTS[key]


def compute_loudness(audio, sample_rate: int = SAMPLE_RATE, frame_rate: int = FRAME_RATE, n_fft: int = 512):
    """`spectral_ops.compute_loudness(..., use_tf=True, padding='center')` for [batch, samples] -> [batch, frames]."""
    torch = _torch()
    hop = sample_rate // frame_rate
    padded = torch.nn.functional.pad(audio, (n_fft // 2, n_fft // 2))
    power = stft_magnitude(padded, n_fft, overlap=1.0 - hop / n_fft, pad_end=False) ** 2
    weights = torch.from_numpy(a_weighting(sample_rate, n_fft)).to(audio.device, audio.dtype)
    mean = (power * weights).mean(dim=-1)
    db = 10.0 * torch.log10(torch.clamp(mean, min=10 ** (-DB_RANGE / 10.0)))
    return torch.clamp(db, min=-DB_RANGE)


def safe_log(x, eps: float = 1e-5):
    torch = _torch()
    return torch.log(torch.where(x <= 0.0, torch.full_like(x, eps), x))


def spectral_loss(target, value, fft_sizes=FFT_SIZES):
    """`losses.SpectralLoss` as the operative config sets it: L1 on magnitudes plus L1 on log magnitudes, six scales."""
    loss = 0.0
    for size in fft_sizes:
        t, v = stft_magnitude(target, size), stft_magnitude(value, size)
        loss = loss + (t - v).abs().mean() + (safe_log(t) - safe_log(v)).abs().mean()
    return loss


# ------------------------------------------------------------------------------------------------ the model

def build_autoencoder(state: dict | None = None, device=None):
    """`models.Autoencoder` with `decoders.RnnFcDecoder(512 GRU, 3 x 512 Fc per stack)` and the processor group
    Harmonic(60) + FilteredNoise(65 bands, initial bias -5) -> Add -> Reverb(48000, trainable)."""
    torch = _torch()
    nn = torch.nn

    class Fc(nn.Module):
        def __init__(self, n_in: int, ch: int = 512):
            super().__init__()
            self.dense = nn.Linear(n_in, ch)
            self.norm = nn.LayerNorm(ch, eps=1e-3)

        def forward(self, x):
            return nn.functional.leaky_relu(self.norm(self.dense(x)), 0.2)

    def stack(n_in: int) -> nn.Sequential:
        return nn.Sequential(Fc(n_in), Fc(512), Fc(512))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_stacks = nn.ModuleList([stack(1), stack(1)])  # ld_scaled, f0_scaled
            self.rnn = nn.GRU(1024, 512, batch_first=True)
            self.out_stack = stack(1536)
            self.dense_out = nn.Linear(512, 1 + N_HARMONICS + N_NOISE_BANDS)

        def forward(self, ld_scaled, f0_scaled):
            inputs = [self.input_stacks[0](ld_scaled), self.input_stacks[1](f0_scaled)]
            x, _ = self.rnn(torch.cat(inputs, dim=-1))
            x = self.dense_out(self.out_stack(torch.cat(inputs + [x], dim=-1)))
            return torch.split(x, [1, N_HARMONICS, N_NOISE_BANDS], dim=-1)

    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Decoder()
            self.reverb_ir = nn.Parameter(torch.zeros(REVERB_LENGTH))

        def preprocess(self, audio, f0_hz, time_steps: int, loudness_db=None):
            """`F0LoudnessPreprocessor`: loudness recomputed from the audio (`compute_loudness=True`, the default the
            releases use) unless given, both resampled to `time_steps`, then scaled."""
            loudness = compute_loudness(audio) if loudness_db is None else loudness_db
            loudness = resample_linear(loudness[..., None], time_steps)
            f0 = resample_linear(f0_hz[..., None], time_steps)
            return f0, loudness, hz_to_midi(f0) / F0_RANGE, loudness / DB_RANGE + 1.0

        def forward(self, audio, f0_hz, noise, time_steps: int | None = None, angular: bool = False, loudness_db=None):
            """audio [b, n], f0_hz [b, frames], noise [b, n] uniform in [-1, 1) (upstream draws it inside the synth).
            `loudness_db` [b, frames] replaces the loudness computed from `audio` (probes of the conditioning only)."""
            n_samples = audio.shape[-1]
            time_steps = time_steps or f0_hz.shape[1]
            f0, loudness, f0_scaled, ld_scaled = self.preprocess(audio, f0_hz, time_steps, loudness_db)
            amps, distribution, noise_mags = self.decoder(ld_scaled, f0_scaled)
            amplitudes, distribution = harmonic_controls(amps, distribution, f0)
            harmonic = harmonic_synthesis(f0, amplitudes, distribution, n_samples, angular=angular)
            filtered = frequency_filter(noise, exp_sigmoid(noise_mags - 5.0))
            dry = filtered + harmonic
            wet = reverb(dry, self.reverb_ir)
            return {"audio_synth": wet, "harmonic": harmonic, "filtered_noise": filtered, "amplitudes": amplitudes,
                    "harmonic_distribution": distribution, "noise_magnitudes": exp_sigmoid(noise_mags - 5.0),
                    "f0_hz": f0, "loudness_db": loudness, "f0_scaled": f0_scaled, "ld_scaled": ld_scaled}

    model = Autoencoder()
    if state is not None:
        model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
    return model.to(device) if device is not None else model


class KerasAdam:
    """`tf.keras.optimizers.Adam` as the checkpoints were trained with (the legacy optimizer that wrote the m/v slots):
    lr_t = lr sqrt(1 - b2^t) / (1 - b1^t); var -= lr_t m / (sqrt(v) + epsilon), epsilon 1e-7 unscaled; the learning
    rate is `ExponentialDecay(lr, 10000, 0.98)` of the iteration count before the update."""

    def __init__(self, named_parameters: dict, learning_rate: float, decay_steps: int = 10_000, decay_rate: float = 0.98,
                 beta_1: float = 0.9, beta_2: float = 0.999, epsilon: float = 1e-7):
        torch = _torch()
        self.params = named_parameters
        self.lr0, self.decay_steps, self.decay_rate = learning_rate, decay_steps, decay_rate
        self.b1, self.b2, self.eps = beta_1, beta_2, epsilon
        self.m = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.v = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.iterations = 0

    def load_slots(self, slots: dict, iterations: int) -> None:
        torch = _torch()
        for key, param in self.params.items():
            self.m[key] = torch.as_tensor(slots[f"exp_avg.{key}"]).to(param.device, param.dtype).clone()
            self.v[key] = torch.as_tensor(slots[f"exp_avg_sq.{key}"]).to(param.device, param.dtype).clone()
        self.iterations = int(iterations)

    def learning_rate(self) -> float:
        return self.lr0 * self.decay_rate ** (self.iterations / self.decay_steps)

    def step(self) -> float:
        torch = _torch()
        lr = self.learning_rate()
        t = self.iterations + 1
        lr_t = lr * math.sqrt(1.0 - self.b2 ** t) / (1.0 - self.b1 ** t)
        with torch.no_grad():
            for key, param in self.params.items():
                if param.grad is None:
                    continue
                g = param.grad
                self.m[key].mul_(self.b1).add_(g, alpha=1.0 - self.b1)
                self.v[key].mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
                param.sub_(lr_t * self.m[key] / (self.v[key].sqrt() + self.eps))
        self.iterations = t
        return lr

    def slots(self) -> dict:
        state = {f"exp_avg.{k}": v.detach().float().cpu().contiguous() for k, v in self.m.items()}
        state.update({f"exp_avg_sq.{k}": v.detach().float().cpu().contiguous() for k, v in self.v.items()})
        return state


def clip_by_global_norm(parameters, clip_norm: float) -> float:
    """`tf.clip_by_global_norm`: every gradient scaled by clip_norm / max(global_norm, clip_norm)."""
    torch = _torch()
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
    scale = clip_norm / torch.maximum(norm, torch.tensor(clip_norm, device=norm.device))
    for g in grads:
        g.mul_(scale)
    return float(norm)


# ------------------------------------------------------------------------------------------------ CREPE

class Crepe:
    """`spectral_ops.compute_f0` on crepe 0.0.12's decoding, with torchcrepe's port of the CREPE full network."""

    def __init__(self, device, weights: Path | None = None, batch_frames: int = 2048):
        torch = _torch()
        import torchcrepe

        from arrietty.assets.ddsp_timbre import crepe_weights

        self.device = device
        self.model = torchcrepe.Crepe("full")
        self.model.load_state_dict(torch.load(str(weights or crepe_weights()), map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.batch_frames = batch_frames
        self._transition = None

    def activation(self, padded):
        """crepe `get_activation(center=False, step_size=4)` on already padded 16 kHz audio: [frames, 360]."""
        import numpy as np

        torch = _torch()
        audio = np.asarray(padded, dtype=np.float32)
        n_frames = 1 + int((len(audio) - CREPE_FRAME) / HOP)
        frames = np.lib.stride_tricks.as_strided(audio, shape=(CREPE_FRAME, n_frames), strides=(audio.itemsize, HOP * audio.itemsize))
        frames = frames.transpose().copy()
        frames -= np.mean(frames, axis=1)[:, None]
        std = np.std(frames, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            frames /= std[:, None]
        silent = ~np.isfinite(frames).all(axis=1)
        frames[silent] = 0.0
        out = []
        with torch.no_grad():
            for start in range(0, n_frames, self.batch_frames):
                batch = torch.from_numpy(frames[start:start + self.batch_frames]).to(self.device)
                out.append(self.model(batch).float().cpu().numpy())
        activation = np.concatenate(out) if out else np.zeros((0, 360), dtype=np.float32)
        activation[silent] = np.nan  # crepe's Keras model sees NaN input for these frames
        return activation

    def viterbi_path(self, activation):
        """hmmlearn 0.2.7 `MultinomialHMM(360).predict` on the argmax observations, as crepe sets it up."""
        import numpy as np

        if self._transition is None:
            xx, yy = np.meshgrid(range(360), range(360))
            transition = np.maximum(12 - abs(xx - yy), 0)
            transition = transition / np.sum(transition, axis=1)[:, None]
            emission = np.eye(360) * 0.1 + np.ones((360, 360)) * (0.9 / 360)
            with np.errstate(divide="ignore"):
                self._transition = (np.log(transition), np.log(emission), np.log(np.ones(360) / 360))
        log_t, log_e, log_start = self._transition
        observations = np.argmax(activation, axis=1)  # a NaN row gives index 0, as in crepe
        n = len(observations)
        lattice = np.empty((n, 360))
        lattice[0] = log_start + log_e[:, observations[0]]
        back = np.empty((n, 360), dtype=np.int64)
        for t in range(1, n):
            scores = lattice[t - 1][:, None] + log_t
            back[t] = np.argmax(scores, axis=0)
            lattice[t] = scores[back[t], np.arange(360)] + log_e[:, observations[t]]
        path = np.empty(n, dtype=np.int64)
        path[-1] = int(np.argmax(lattice[-1]))
        for t in range(n - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    @staticmethod
    def local_average_cents(activation, path):
        import numpy as np

        mapping = np.linspace(0, 7180, 360) + 1997.3794084376191
        cents = np.empty(len(path))
        for i, center in enumerate(path):
            start, end = max(0, center - 4), min(360, center + 5)
            salience = activation[i, start:end]
            cents[i] = np.sum(salience * mapping[start:end]) / np.sum(salience)
        return cents

    def f0(self, audio, padding: str, viterbi: bool = True):
        """(f0_hz, confidence) float32 at 250 frames/s; padding 'same' (data preparation) or 'center' (the colab)."""
        import numpy as np

        audio = np.asarray(audio, dtype=np.float32)
        if padding == "center":
            padded = np.pad(audio, (CREPE_FRAME // 2, CREPE_FRAME // 2))
        elif padding == "same":
            n_frames = -(-len(audio) // HOP)
            padded = np.pad(audio, (0, (n_frames - 1) * HOP + CREPE_FRAME - len(audio)))
        else:
            raise ValueError(padding)
        activation = self.activation(padded)
        with np.errstate(invalid="ignore"):
            confidence = activation.max(axis=1)
            if viterbi:
                cents = self.local_average_cents(activation, self.viterbi_path(activation))
            else:
                centers = np.argmax(activation, axis=1)
                cents = self.local_average_cents(activation, centers)
            frequency = 10 * 2 ** (cents / 1200)
        frequency[np.isnan(frequency)] = 0
        return frequency.astype(np.float32), np.nan_to_num(confidence.astype(np.float32))
