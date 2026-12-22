"""DDSP-Piano v2 (`configs/maestro-v2.gin`) restated in PyTorch.

Upstream (lrenault/ddsp-piano at the pinned commit, TensorFlow on magenta/ddsp 3.7.0) is the reference. The DDSP signal
processing is imported from the `ddsp_timbre` backend's restatement (linear and windowed resampling, angular cumsum, FFT
convolution, the filtered-noise FIR, exp-sigmoid, the spectral loss, legacy Keras Adam), which is implemented there; what is
new here restates `ddsp_piano/modules`:

* `FiLMContextNetwork`: 2-layer Fc stacks on the voices' (pitch / 128, velocity) and on the pedals, Dense(64) leaky ReLU ->
  GRU(64) -> Dense(64) -> LayerNorm -> leaky ReLU, then FiLM from a 32-d piano-model embedding, then a 2-layer Fc stack.
  `nn.Fc` is Dense -> Keras LayerNormalization (epsilon 1e-3) -> leaky ReLU 0.2.
* `Parallelizer`: voices become batch rows in (voice, batch) order; the context and piano id are shared across voices.
* `NoteRelease` (`F0ProcessorCell`): a released pitch is held for `release_duration * 250` frames unless another starts.
* `JointParametricInharmTuning` (frozen, per piano model): inharmonicity exp(a_b p + b_b) + exp(a_t p + b_t) and the
  Railsback detuning around a reference pitch.
* `MonophonicDeepNetwork`: three 3-layer Fc(64) stacks (extended pitch / 128, conditioning, context), GRU(192), a 3-layer
  Fc(64) stack on everything, Dense(225) split into amplitude 1, partial distribution 128 and noise bands 96.
* `MultiInharmonic`: exp-sigmoid controls, partial k at k f0 sqrt(1 + B k^2), partials at or above Nyquist removed and the
  distribution renormalised, silenced when f0 <= 20 Hz; cosine oscillators, plain cumsum when training and angular
  cumsum at inference (`%inference`); `DynamicSizeFilteredNoise` with the -5 initial bias and fresh uniform noise per
  voice; voices summed as `MultiAdd` sums them.
* `MultiInstrumentFeedbackDelayReverb` + `FeedbackDelayNetwork`: the 2 s impulse response of an 8-line FDN (fixed
  delays, Householder-like mixing, per-line allpass chains, one-pole reverberation-time filters) evaluated on 24001
  frequencies in complex float32 and inverted per frequency, plus a 200-tap early response; `effects.Reverb` with the
  first tap masked and the dry signal added.
"""

from __future__ import annotations

import math
from typing import Any

from arrietty.training.ddsp_timbre_runtime import (
    angular_cumsum,
    exp_sigmoid,
    fft_convolve,
    frequency_filter,
    resample_linear,
    upsample_with_windows,
)

SAMPLE_RATE, FRAME_RATE = 24_000, 250
HOP = SAMPLE_RATE // FRAME_RATE
N_SYNTHS, N_PIANO_MODELS = 16, 10
N_HARMONICS, N_NOISE_BANDS = 128, 96
CONTEXT_DIM = 32
MIDI_NORM = 128.0
MIN_FREQUENCY = 20.0
NOISE_INITIAL_BIAS = -5.0
FDN_DELAYS = (233.0, 311.0, 421.0, 461.0, 587.0, 613.0, 789.0, 891.0)
FDN_LINES, EARLY_IR_LENGTH = 8, 200
TUNING_NAMES = ("alpha_b", "beta_b", "alpha_t", "beta_t", "pitch_ref", "K", "alpha")


def _torch():
    import torch

    return torch


def midi_to_hz(notes):
    """`core.midi_to_hz`: 440 * 2 ** ((notes - 69) / 12)."""
    torch = _torch()
    return 440.0 * torch.pow(torch.tensor(2.0, dtype=notes.dtype, device=notes.device), (notes - 69.0) / 12.0)


def note_release(active_pitch, release_duration: float, frame_rate: int = FRAME_RATE):
    """`sub_modules.NoteRelease` / `F0ProcessorCell` in float32 numpy: [rows, frames, 1] -> [rows, frames, 1]."""
    import numpy as np

    pitch = np.asarray(active_pitch, dtype=np.float32)[..., 0]
    threshold = np.float32(release_duration) * np.float32(frame_rate)
    one, zero = np.float32(1.0), np.float32(0.0)
    previous = np.zeros(pitch.shape[0], dtype=np.float32)
    steps = np.zeros(pitch.shape[0], dtype=np.float32)
    out = np.empty_like(pitch)
    for t in range(pitch.shape[1]):
        note = pitch[:, t]
        activity = np.minimum(np.maximum(note - zero, zero), one)
        end = np.minimum(np.maximum(steps - threshold, zero), one)
        held = activity * note + (one - activity) * previous * (one - end)
        steps = (steps + one) * (one - activity) * (one - end)
        previous = held
        out[:, t] = held
    return out[..., None]


def inharmonic_controls(amplitudes, harmonic_distribution, inharm_coef, f0_hz, sample_rate: int = SAMPLE_RATE):
    """`inharm_synth.MultiInharmonic.get_controls` for one substring: (amplitudes, distribution, harmonic_shifts)."""
    torch = _torch()
    inharm_coef = torch.clamp(inharm_coef, min=0.0)
    amplitudes = exp_sigmoid(amplitudes)
    distribution = exp_sigmoid(harmonic_distribution)
    n = distribution.shape[-1]
    ratios = torch.linspace(1.0, float(n), n, device=f0_hz.device, dtype=f0_hz.dtype)
    factor = torch.sqrt(torch.pow(ratios, 2) * inharm_coef + 1.0)
    frequencies = f0_hz * ratios * factor
    shifts = factor - 1.0
    distribution = torch.where(frequencies >= sample_rate / 2.0, torch.zeros_like(distribution), distribution)
    amplitudes = amplitudes * (f0_hz > MIN_FREQUENCY).to(amplitudes.dtype)
    total = distribution.sum(dim=-1, keepdim=True)
    distribution = distribution / torch.where(total == 0.0, torch.full_like(total, 1e-7), total)
    return amplitudes / 1.0, distribution, shifts


def inharmonic_signal(amplitudes, distribution, shifts, f0_hz, n_samples: int, sample_rate: int = SAMPLE_RATE, angular: bool = False):
    """`inharm_synth.harmonic_synthesis` -> `cos_oscillator_bank`."""
    torch = _torch()
    n = distribution.shape[-1]
    ratios = torch.linspace(1.0, float(n), n, device=f0_hz.device, dtype=f0_hz.dtype)
    frequencies = f0_hz * ratios
    frequencies = frequencies * (1.0 + shifts)
    frequency_envelopes = resample_linear(frequencies, n_samples)
    amplitude_envelopes = upsample_with_windows(amplitudes * distribution, n_samples)
    amplitude_envelopes = torch.where(frequency_envelopes >= sample_rate / 2.0, torch.zeros_like(amplitude_envelopes), amplitude_envelopes)
    omegas = frequency_envelopes * (2.0 * math.pi) / float(sample_rate)
    phases = angular_cumsum(omegas) if angular else torch.cumsum(omegas, dim=1)
    return torch.sum(amplitude_envelopes * torch.cos(phases), dim=-1)


def fdn_impulse_response(input_gain, output_gain, gain_allpass, delays_allpass, time_rev_0_sec, alpha_tone, early_ir,
                         sample_rate: int = SAMPLE_RATE):
    """`FeedbackDelayNetwork.get_ir` per batch row (as `tf.vectorized_map` applies it): [b, 2 * sample_rate]."""
    torch = _torch()
    real = input_gain.dtype  # float32 as upstream; float64 only in diagnostics
    device = input_gain.device
    cplx = torch.complex(torch.zeros(1, dtype=real), torch.zeros(1, dtype=real)).dtype  # float32 parts = TF's complex64

    def c(x):
        return torch.complex(x, torch.zeros_like(x))

    freq_points = int(2 * sample_rate)
    bins = freq_points // 2 + 1
    delays = torch.tensor(FDN_DELAYS, dtype=real, device=device)
    mixing = -1 * torch.eye(FDN_LINES, dtype=real, device=device) + 0.5 * torch.ones(FDN_LINES, FDN_LINES, dtype=real, device=device)
    minus_j = torch.tensor(-1j, dtype=cplx, device=device)
    plus_j = torch.tensor(1j, dtype=cplx, device=device)
    wk = c((2 * math.pi) * torch.arange(bins, dtype=real, device=device) / freq_points)

    z_d = torch.stack([torch.exp(minus_j * wk * c(torch.floor(delays[d]))) for d in range(FDN_LINES)], dim=1)
    d_eta = c(delays - torch.floor(delays))
    eta = (1 - d_eta) / (1 + d_eta)
    allpass_interp = torch.stack([(eta[d] + torch.exp(minus_j * wk)) / (1 + eta[d] * torch.exp(minus_j * wk)) for d in range(FDN_LINES)], dim=1)
    diag_delay = torch.diag_embed(z_d * allpass_interp)  # [bins, 8, 8]

    delay_sec = (delays + torch.sum(delays_allpass, dim=-1)) / torch.tensor(float(sample_rate), dtype=real, device=device)  # [b, 8]
    k = torch.pow(torch.tensor(10.0, dtype=real, device=device), -3 * delay_sec / time_rev_0_sec)
    kpi = torch.pow(torch.tensor(10.0, dtype=real, device=device), -3 * delay_sec / (alpha_tone * time_rev_0_sec))
    g = 2 * k * kpi / (k + kpi)
    p = (k - kpi) / (k + kpi)
    z_tiled = torch.exp(minus_j * wk)[None, :, None]
    filter_matrix = torch.diag_embed(c(g)[:, None, :] / (1 - c(p)[:, None, :] * z_tiled + 1e-8))  # [b, bins, 8, 8]

    gains = c(gain_allpass)[:, None]  # [b, 1, 8, 4]
    z_delays = torch.exp(plus_j * wk[None, :, None, None] * c(delays_allpass)[:, None])
    allpass = torch.diag_embed(torch.prod((1 + gains * z_delays) / (gains + z_delays), dim=-1))

    feedback = torch.matmul(torch.matmul(filter_matrix, c(mixing)), allpass)
    eye = torch.eye(FDN_LINES, dtype=cplx, device=device)
    inverse = torch.linalg.inv(eye - torch.matmul(feedback, diag_delay))
    transfer = torch.matmul(c(output_gain)[:, None, None, :], torch.matmul(torch.matmul(diag_delay, inverse), c(input_gain)[:, None, :, None]))
    late = torch.fft.irfft(transfer[..., 0, 0], n=freq_points, dim=-1)
    early = torch.nn.functional.pad(early_ir, (0, max(0, late.shape[-1] - early_ir.shape[-1])))
    return early[:, :late.shape[-1]] + late


def reverb(audio, ir):
    """`effects.Reverb(trainable=False, add_dry=True)` with a per-row impulse response [b, ir_size]."""
    torch = _torch()
    ir = torch.cat([torch.zeros_like(ir[:, :1]), ir[:, 1:]], dim=1)
    return fft_convolve(audio, ir, delay_compensation=0) + audio


def uniform_noise(shape: tuple[int, int], device: Any, generator: Any = None) -> Any:
    """`tf.random.uniform(shape, -1, 1)`, the draw inside `DynamicSizeFilteredNoise.get_signal`."""
    torch = _torch()
    return torch.rand(shape, device=device, generator=generator) * 2.0 - 1.0


_CLASSES: dict[str, Any] = {}


def _classes() -> dict[str, Any]:
    if _CLASSES:
        return _CLASSES
    torch = _torch()
    nn = torch.nn
    F = nn.functional

    class Fc(nn.Module):
        def __init__(self, n_in: int, ch: int):
            super().__init__()
            self.dense = nn.Linear(n_in, ch)
            self.norm = nn.LayerNorm(ch, eps=1e-3)

        def forward(self, x):
            return F.leaky_relu(self.norm(self.dense(x)), 0.2)

    def fc_stack(n_in: int, ch: int, layers: int) -> nn.Sequential:
        return nn.Sequential(*[Fc(n_in if i == 0 else ch, ch) for i in range(layers)])

    class ContextNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.conditioning_head = fc_stack(2 * N_SYNTHS, 32, 2)
            self.pedal_head = fc_stack(4, 16, 2)
            self.piano_id_head = nn.Embedding(N_PIANO_MODELS, 32)
            self.main_dense0 = nn.Linear(48, 64)
            self.main_gru = nn.GRU(64, 64, batch_first=True)
            self.main_dense2 = nn.Linear(64, 64)
            self.main_norm = nn.LayerNorm(64, eps=1e-3)
            self.film = nn.Linear(32, 128)
            self.output_layer = fc_stack(64, CONTEXT_DIM, 2)

        def forward(self, conditioning, pedal, piano_model):
            b, t = conditioning.shape[:2]
            scale = torch.tensor([MIDI_NORM, 1.0], dtype=conditioning.dtype, device=conditioning.device)
            x = (conditioning / scale).reshape(b, t, -1)
            x = torch.cat([self.conditioning_head(x), self.pedal_head(pedal)], dim=-1)
            x = F.leaky_relu(self.main_dense0(x), 0.2)
            x, _ = self.main_gru(x)
            x = F.leaky_relu(self.main_norm(self.main_dense2(x)), 0.2)
            coef, bias = torch.split(self.film(self.piano_id_head(piano_model)), 64, dim=-1)
            return self.output_layer(x * coef + bias)

    class MonophonicNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_stacks = nn.ModuleList([fc_stack(1, 64, 3), fc_stack(2, 64, 3), fc_stack(CONTEXT_DIM, 64, 3)])
            self.gru = nn.GRU(192, 192, batch_first=True)
            self.out_stack = fc_stack(384, 64, 3)
            self.dense_out = nn.Linear(64, 1 + N_HARMONICS + N_NOISE_BANDS)

        def forward(self, conditioning, extended_pitch, context):
            scale = torch.tensor([MIDI_NORM, 1.0], dtype=conditioning.dtype, device=conditioning.device)
            inputs = [self.input_stacks[0](extended_pitch / MIDI_NORM), self.input_stacks[1](conditioning / scale), self.input_stacks[2](context)]
            x, _ = self.gru(torch.cat(inputs, dim=-1))
            x = self.dense_out(self.out_stack(torch.cat(inputs + [x], dim=-1)))
            return torch.split(x, [1, N_HARMONICS, N_NOISE_BANDS], dim=-1)

    class Tuning(nn.Module):
        """`JointParametricInharmTuning`: frozen (buffers), indexed by piano model."""

        def __init__(self):
            super().__init__()
            for name in TUNING_NAMES:
                self.register_buffer(name, torch.zeros(N_PIANO_MODELS, 1))

        def inharm(self, pitch, pm):
            return torch.exp(self.alpha_b[pm] * pitch + self.beta_b[pm]) + torch.exp(self.alpha_t[pm] * pitch + self.beta_t[pm])

        def forward(self, extended_pitch, piano_model):
            reference = self.pitch_ref[piano_model]
            inharm = self.inharm(extended_pitch, piano_model)
            ratio = midi_to_hz(extended_pitch) / midi_to_hz(reference)
            rho = 1.0 + self.K[piano_model] * ((1.0 - torch.tanh((extended_pitch - reference) / self.alpha[piano_model])) / 2.0)
            detuning = 1.0 + self.inharm(reference, piano_model) * (ratio * rho) ** 2
            detuning = detuning / (1.0 + inharm * rho ** 2)
            return midi_to_hz(extended_pitch) * torch.sqrt(detuning), inharm

    class FdnReverb(nn.Module):
        """`MultiInstrumentFeedbackDelayReverb`: per-piano-model FDN parameters as embeddings."""

        def __init__(self):
            super().__init__()
            self.input_gain = nn.Embedding(N_PIANO_MODELS, FDN_LINES)
            self.output_gain = nn.Embedding(N_PIANO_MODELS, FDN_LINES)
            self.gain_allpass = nn.Embedding(N_PIANO_MODELS, 4 * FDN_LINES)
            self.delays_allpass = nn.Embedding(N_PIANO_MODELS, 4 * FDN_LINES)
            self.time_rev_0_sec = nn.Embedding(N_PIANO_MODELS, 1)
            self.alpha_tone = nn.Embedding(N_PIANO_MODELS, 1)
            self.early_ir = nn.Embedding(N_PIANO_MODELS, EARLY_IR_LENGTH)

        def forward(self, piano_model):
            pm = piano_model[..., 0]

            def split4(e):
                return torch.stack(torch.split(e, e.shape[-1] // 4, dim=-1), dim=-1)

            return fdn_impulse_response(self.input_gain(pm), self.output_gain(pm), split4(self.gain_allpass(pm)),
                                        split4(self.delays_allpass(pm)), F.relu(self.time_rev_0_sec(pm)),
                                        torch.sigmoid(self.alpha_tone(pm)), self.early_ir(pm))

    class PianoModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.context_network = ContextNetwork()
            self.monophonic_network = MonophonicNetwork()
            self.tuning = Tuning()
            self.reverb_model = FdnReverb()
            self.register_buffer("release_duration", torch.tensor(1.1))

        def controls(self, conditioning, pedal, piano_model):
            """Everything before the processor group, voices unparallelised to [voice, batch, frames, channels]."""
            b, t, n = conditioning.shape[:3]
            context = self.context_network(conditioning, pedal, piano_model)
            reverb_ir = self.reverb_model(piano_model)
            voices = conditioning.permute(2, 0, 1, 3).reshape(n * b, t, 2)
            voice_context = context.unsqueeze(0).expand(n, b, t, context.shape[-1]).reshape(n * b, t, -1)
            voice_piano = piano_model.unsqueeze(0).expand(n, b, piano_model.shape[-1]).reshape(n * b, -1)
            released = note_release(voices[..., 0:1].detach().float().cpu().numpy(), float(self.release_duration))
            extended = torch.from_numpy(released).to(device=voices.device, dtype=voices.dtype)
            f0_hz, inharm_coef = self.tuning(extended, voice_piano)
            amplitudes, distribution, magnitudes = self.monophonic_network(voices, extended, voice_context)

            def per_voice(x):
                return x.reshape(n, b, t, x.shape[-1])

            return {"context": context, "reverb_ir": reverb_ir, "extended_pitch": per_voice(extended), "f0_hz": per_voice(f0_hz),
                    "inharm_coef": per_voice(inharm_coef), "amplitudes": per_voice(amplitudes),
                    "harmonic_distribution": per_voice(distribution), "magnitudes": per_voice(magnitudes)}

        def forward(self, conditioning, pedal, piano_model, noise=None, generator=None, angular: bool = False):
            """conditioning [b, t, 16, 2], pedal [b, t, 4], piano_model [b, 1] long; `noise` a list of 16 [b, t * 96]
            uniform draws (upstream draws them inside each voice's noise synth), else drawn here."""
            c = self.controls(conditioning, pedal, piano_model)
            n, b, t = c["f0_hz"].shape[:3]
            n_samples = t * HOP
            dry = None
            for i in range(n):
                amplitudes, distribution, shifts = inharmonic_controls(c["amplitudes"][i], c["harmonic_distribution"][i],
                                                                       c["inharm_coef"][i], c["f0_hz"][i])
                harmonic = inharmonic_signal(amplitudes, distribution, shifts, c["f0_hz"][i], n_samples, angular=angular)
                draw = noise[i] if noise is not None else uniform_noise((b, n_samples), conditioning.device, generator)
                filtered = frequency_filter(draw, exp_sigmoid(c["magnitudes"][i] + NOISE_INITIAL_BIAS))
                dry = (filtered + harmonic) if dry is None else (dry + filtered) + harmonic
            c["dry"] = dry
            c["audio_synth"] = reverb(dry, c["reverb_ir"])
            return c

        def trainable_named_parameters(self) -> dict[str, Any]:
            return {k: v for k, v in self.named_parameters() if v.requires_grad}

    _CLASSES.update(PianoModel=PianoModel)
    return _CLASSES


def build_piano_model(state: dict | None = None, device=None):
    torch = _torch()
    model = _classes()["PianoModel"]()
    if state is not None:
        model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=True)
    return model.to(device) if device is not None else model
