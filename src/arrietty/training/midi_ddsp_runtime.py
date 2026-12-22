"""MIDI-DDSP (magenta/midi-ddsp) restated in PyTorch: notes -> expression controls -> synthesis parameters -> audio.

Upstream (TensorFlow, ddsp 3.2.0) is the reference; the DDSP signal processing (harmonic and filtered-noise synthesis,
FFT convolution, the multi-scale spectral loss, Keras Adam) is imported from the `ddsp_timbre` restatement documented
in vendor/DDSP. What is MIDI-DDSP's own and restated here, with the conventions that
differ from PyTorch defaults:

* `ddsp.training.nn.Normalize('layer')` is not a per-frame LayerNorm: it takes mean and variance over every non-batch
  axis of the tensor it is given (time and channels), epsilon 1e-5 inside the root. Upstream applies it to whole
  sequences under teacher forcing and to one frame at a time in autoregressive sampling; both are kept.
* `nn.Fc` is Dense -> Keras LayerNormalization (epsilon 1e-3) -> leaky ReLU 0.2; BatchNormalization epsilon 1e-3,
  momentum 0.99. Keras GRU is `reset_after=True` (gates reordered on conversion); Keras LSTM keeps PyTorch's gate order
  with a single bias. Keras recurrent `dropout` is one input mask per sequence (per direction for Bidirectional).
* DDSP Inference (`MelF0LDEncoder`): `tf.signal.stft(128, 64, fft 1024, pad_end)` magnitudes through
  `linear_to_mel_weight_matrix(64 bins, 40 Hz - 8 kHz)` and `safe_log`; an 8-layer CNN pooling only the mel axis;
  f0 as MIDI / 127 and loudness / 80; a bidirectional LSTM; three linear heads.
* Note expression controls (`interpretable_conditioning.py`): pooled over note regions opened by onsets (at most 100);
  the vibrato spectrum indexes its bins with `linspace(0, 250, frames)`, not the rfft's own bin frequencies (upstream's
  arithmetic, kept).
* Synthesis Generator (`rnn_synth_params`): f0 as 201 bins of deviation from the note in [-1, 1] semitone, predicted by
  a two-layer GRU over a bidirectional GRU of the conditioning, teacher-forced with input dropout 0.5 in training and
  top-p (0.95) sampled in generation; amplitudes, harmonic distribution and noise from 20 dilated convolutions.
* Per-instrument reverb impulse responses, faded by exp(-4 t) after the first second when not training.
* Expression Generator: bidirectional GRU over (pitch, duration, instrument) per note, two-layer GRU autoregression.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arrietty.training.ddsp_timbre_runtime import (
    exp_sigmoid,
    fft_convolve,
    frequency_filter,
    harmonic_controls,
    harmonic_synthesis,
    hann,
    hz_to_midi,
    safe_log,
    spectral_loss as spectral_loss,
)

SAMPLE_RATE, FRAME_RATE, HOP = 16_000, 250, 64
SEQUENCE_FRAMES = 1000
NUM_INST = 20
N_HARMONICS, N_NOISE = 60, 65
REVERB_LENGTH = 48_000
F0_BINS = 201
MAX_REGIONS = 100
DB_RANGE, F0_RANGE = 80.0, 127.0
CONDITIONING_KEYS = ("volume", "vol_fluc", "vibrato", "brightness", "attack", "vol_peak_pos")
# URMP ids (`instrument_name_utils`): the 13 instruments the release was trained on; guitar (13) has no data.
INSTRUMENTS = ("violin", "viola", "cello", "double bass", "flute", "oboe", "clarinet", "saxophone", "bassoon", "trumpet",
               "horn", "trombone", "tuba")
URMP_ABBREVIATIONS = ("vn", "va", "vc", "db", "fl", "ob", "cl", "sax", "bn", "tpt", "hn", "tbn", "tba")
MIDI_PROGRAMS = (40, 41, 42, 43, 73, 68, 71, 66, 70, 56, 60, 57, 58)  # zero-based General MIDI program per instrument


# ------------------------------------------------------------------------------------------------ small ops

def safe_divide(numerator, denominator, eps: float = 1e-7):
    return numerator / torch.where(denominator == 0.0, torch.full_like(denominator, eps), denominator)


def divide_no_nan(numerator, denominator):
    safe = torch.where(denominator == 0.0, torch.ones_like(denominator), denominator)
    return torch.where(denominator == 0.0, torch.zeros_like(numerator * safe), numerator / safe)


def midi_to_hz(notes, zero_silence: bool = False):
    hz = 440.0 * torch.pow(2.0, (notes - 69.0) / 12.0)
    return torch.where(notes == 0.0, torch.zeros_like(hz), hz) if zero_silence else hz


def amplitude_to_db(amplitude):
    """`core.amplitude_to_db(use_tf=True)`: 10 log10 of power floored at 1e-8, range 80 dB."""
    power = torch.clamp(amplitude * amplitude, min=1e-8)
    return torch.clamp(10.0 * torch.log(power) / math.log(10.0), min=-DB_RANGE)


def mel_matrix(num_mel: int = 64, num_bins: int = 513, sample_rate: int = SAMPLE_RATE, lower: float = 40.0,
               upper: float = 8000.0):
    """`tf.signal.linear_to_mel_weight_matrix` (HTK mel, the DC bin zeroed), in float32 like TF."""
    f32 = np.float32

    def to_mel(hz):
        return f32(1127.0) * np.log(f32(1.0) + np.asarray(hz, dtype=f32) / f32(700.0))

    linear = np.linspace(0.0, sample_rate / 2.0, num_bins).astype(f32)[1:]
    bins_mel = to_mel(linear)[:, None]
    edges = np.linspace(to_mel(lower), to_mel(upper), num_mel + 2).astype(f32)
    low, center, high = edges[None, :-2], edges[None, 1:-1], edges[None, 2:]
    weights = np.maximum(f32(0.0), np.minimum((bins_mel - low) / (center - low), (high - bins_mel) / (high - center)))
    return np.pad(weights, ((1, 0), (0, 0))).astype(f32)


def log_mel(audio, matrix, win: int = 128, hop: int = HOP, n_fft: int = 1024):
    """`audio_io.tf_log_mel`: pad_end STFT (periodic Hann 128, FFT 1024), mel projection, `safe_log`."""
    length = audio.shape[-1]
    frames = -(-length // hop)
    padded = F.pad(audio, (0, (frames - 1) * hop + win - length))
    windows = padded.unfold(-1, win, hop) * hann(win, device=audio.device, dtype=audio.dtype)
    return safe_log(torch.fft.rfft(windows, n=n_fft).abs() @ matrix)


# ------------------------------------------------------------------------------------------------ Keras layers

class Fc(nn.Module):
    def __init__(self, n_in: int, ch: int):
        super().__init__()
        self.dense = nn.Linear(n_in, ch)
        self.norm = nn.LayerNorm(ch, eps=1e-3)

    def forward(self, x):
        return F.leaky_relu(self.norm(self.dense(x)), 0.2)


class FcStackOut(nn.Module):
    def __init__(self, n_in: int, ch: int, layers: int, n_out: int):
        super().__init__()
        self.stack = nn.ModuleList([Fc(n_in if i == 0 else ch, ch) for i in range(layers)])
        self.dense_out = nn.Linear(ch, n_out)

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        return self.dense_out(x)


class Normalize(nn.Module):
    """`nn.Normalize('layer')`: moments over all non-batch axes of the given tensor, then a learned scale and shift."""

    def __init__(self, ch: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(ch))
        self.shift = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        dims = tuple(range(1, x.dim()))
        mean = x.mean(dim=dims, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=dims, keepdim=True)
        return (x - mean) / torch.sqrt(var + 1e-5) * self.scale + self.shift


def _input_dropout(x, p: float, training: bool):
    if not training or p <= 0.0:
        return x
    mask = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) >= p).to(x.dtype) / (1.0 - p)
    return x * mask


class KerasGRU(nn.Module):
    def __init__(self, n_in: int, units: int, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(n_in, units, batch_first=True)
        self.dropout = dropout

    def forward(self, x, state=None, training: bool = False):
        out, last = self.gru(_input_dropout(x, self.dropout, training), None if state is None else state[None])
        return out, last[0]


class KerasLSTM(nn.Module):
    def __init__(self, n_in: int, units: int):
        super().__init__()
        self.lstm = nn.LSTM(n_in, units, batch_first=True)

    def forward(self, x, state=None, training: bool = False):
        out, _ = self.lstm(x)
        return out, None


class Bidirectional(nn.Module):
    def __init__(self, forward_layer: nn.Module, backward_layer: nn.Module):
        super().__init__()
        self.forward_layer = forward_layer
        self.backward_layer = backward_layer

    def forward(self, x, training: bool = False):
        ahead, _ = self.forward_layer(x, training=training)
        behind, _ = self.backward_layer(torch.flip(x, dims=[1]), training=training)
        return torch.cat([ahead, torch.flip(behind, dims=[1])], dim=-1)


class KerasBatchNorm(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.register_buffer("running_mean", torch.zeros(ch))
        self.register_buffer("running_var", torch.ones(ch))
        self.momentum = 0.01  # PyTorch's convention for Keras momentum 0.99; recalibration sets 1 / (k + 1)

    def forward(self, x, training: bool):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, training, self.momentum, 1e-3)


# ------------------------------------------------------------------------------------------------ DDSP Inference

class ConvBlock(nn.Module):
    def __init__(self, n_in: int, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(n_in, ch, 3, padding=1, bias=False)
        self.bn1 = KerasBatchNorm(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = KerasBatchNorm(ch)

    def forward(self, x, bn_training: bool):
        x = F.relu(self.bn1(self.conv1(x), bn_training))
        x = F.relu(self.bn2(self.conv2(x), bn_training))
        return F.avg_pool2d(x, (1, 2))  # pool (1, 2), 'same' on an even mel axis


class Cnn8(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1, self.conv_block2 = ConvBlock(1, 64), ConvBlock(64, 128)
        self.conv_block3, self.conv_block4 = ConvBlock(128, 256), ConvBlock(256, 512)

    def forward(self, mel, training: bool, bn_training: bool):
        x = mel[:, None]  # NCHW with H = time, W = mel (TF's NHWC)
        for block in (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4):
            x = F.dropout(block(x, bn_training), 0.2, training)
        return x.permute(0, 2, 3, 1).reshape(x.shape[0], x.shape[2], -1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = Cnn8()
        self.z_fc = nn.Linear(2048, 256)
        self.f0_ld_fc = nn.Linear(2, 256)
        self.rnn = Bidirectional(KerasLSTM(640, 256), KerasLSTM(640, 256))
        self.instrument_emb = nn.Embedding(NUM_INST, 128)
        self.register_buffer("mel_weights", torch.from_numpy(mel_matrix()), persistent=False)

    def forward(self, audio, f0_hz, loudness_db, instrument_id, training: bool, bn_training: bool):
        z = self.z_fc(self.cnn(log_mel(audio, self.mel_weights), training, bn_training))
        instrument = self.instrument_emb(instrument_id)[:, None].expand(-1, z.shape[1], -1)
        x = self.f0_ld_fc(torch.cat([hz_to_midi(f0_hz) / F0_RANGE, loudness_db / DB_RANGE], dim=-1))
        return self.rnn(torch.cat([x, z, instrument], dim=-1), training=training)


class HarmonicHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.harmonic_amp_fc = nn.Linear(512, 1)
        self.harmonic_distribution_fc = nn.Linear(512, N_HARMONICS)
        self.noise_mag_fc = nn.Linear(512, N_NOISE)


class SynthCoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = HarmonicHeads()

    def forward(self, audio, f0_hz, loudness_db, instrument_id, training: bool = False, bn_training: bool | None = None):
        z = self.encoder(audio, f0_hz, loudness_db, instrument_id, training, training if bn_training is None else bn_training)
        return {"f0_hz": f0_hz, "amplitudes": self.decoder.harmonic_amp_fc(z),
                "harmonic_distribution": self.decoder.harmonic_distribution_fc(z), "noise_magnitudes": self.decoder.noise_mag_fc(z)}


# ------------------------------------------------------------------------------------------------ synthesis

def synthesize(params: dict, noise, angular: bool = False) -> dict:
    """`get_process_group`: Harmonic(60) + FilteredNoise(65 bands, bias -5, window 257 >= its 128-tap IR) -> Add.
    `noise` [batch, samples] replaces the uniform draw inside `FilteredNoise.get_signal`."""
    f0 = params["f0_hz"]
    amplitudes, distribution = harmonic_controls(params["amplitudes"], params["harmonic_distribution"], f0)
    magnitudes = exp_sigmoid(params["noise_magnitudes"] - 5.0)
    n_samples = f0.shape[1] * HOP
    harmonic = harmonic_synthesis(f0, amplitudes, distribution, n_samples, angular=angular)
    return {"f0_hz": f0, "amplitudes": amplitudes, "harmonic_distribution": distribution, "noise_magnitudes": magnitudes,
            "signal": frequency_filter(noise, magnitudes) + harmonic}


def harm_controls_db(controls: dict) -> tuple:
    """`extract_harm_controls(log_scale=True)`: (f0, amplitudes dB, harmonic distribution, noise magnitudes dB)."""
    return controls["f0_hz"], amplitude_to_db(controls["amplitudes"]), controls["harmonic_distribution"], amplitude_to_db(controls["noise_magnitudes"])


class ReverbModules(nn.Module):
    def __init__(self):
        super().__init__()
        self.magnitudes_embedding = nn.Embedding(NUM_INST, REVERB_LENGTH)
        decay = torch.exp(-4.0 * torch.linspace(0.0, 1.0, REVERB_LENGTH - 16000))
        self.register_buffer("decay", torch.cat([torch.ones(16000), decay]), persistent=False)

    def forward(self, audio, instrument_id, training: bool):
        ir = self.magnitudes_embedding(instrument_id)
        if not training:
            ir = ir * self.decay
        ir = torch.cat([torch.zeros_like(ir[:, :1]), ir[:, 1:]], dim=1)  # `Reverb._mask_dry_ir`
        return fft_convolve(audio, ir, delay_compensation=0) + audio


# ------------------------------------------------------------------------------------------------ note expression controls

def note_mask_from_onset(q_pitch, onsets, max_regions: int = MAX_REGIONS):
    """`nn.get_note_mask_from_onset`: [batch, time, regions]; region 0 also holds a note held over from before."""
    if q_pitch.dim() == 3:
        q_pitch = q_pitch[..., 0]
    edges = torch.cat([torch.ones_like(onsets[:, :1]), onsets[:, 1:]], dim=1).to(torch.int64)
    index = torch.cumsum(edges, dim=1) - 1
    mask = (index[..., None] == torch.arange(max_regions, device=onsets.device)).to(torch.float32)
    return mask * (q_pitch > 0.0).to(torch.float32)[..., None]


def note_moments(x, mask, return_std: bool = True):
    squeeze = x.dim() == 2
    if squeeze:
        x = x[..., None]
    m = mask[..., None]
    lengths = m.sum(dim=1)
    mean = safe_divide((x[:, :, None, :] * m).sum(dim=1), lengths)
    std = safe_divide((((x[:, :, None, :] - mean[:, None]) * m) ** 2).sum(dim=1), lengths) ** 0.5
    if squeeze:
        mean, std = mean[..., 0], std[..., 0]
    return (mean, std) if return_std else mean


def pool_over_notes(x, mask, return_std: bool = True):
    mean, std = note_moments(x, mask)
    pooled = (mean[:, None] * mask[..., None]).sum(dim=2)
    return (pooled, (std[:, None] * mask[..., None]).sum(dim=2)) if return_std else pooled


def note_index(mask):
    return torch.cumsum(mask, dim=1) * (mask != 0).to(mask.dtype)


def vibrato_feature(pitch_deviation, mask, interval: float = 0.004, min_note_length: int = 50):
    """`get_vibrato_feature` -> frame-wise vibrato extent [batch, time, 1]."""
    batch, frames = pitch_deviation.shape[:2]
    masked = mask * pitch_deviation
    masked = mask * (masked - pool_over_notes(pitch_deviation, mask, return_std=False))
    lengths = mask.sum(dim=1, keepdim=True)
    ratio = note_index(mask) / lengths
    window = torch.clamp(0.5 * (1 - torch.cos(2 * math.pi * ratio / 0.5)) + ((ratio > 0.25) & (ratio < 0.75)).to(ratio.dtype), 0, 1)
    flat = (masked * window).permute(0, 2, 1).reshape(-1, frames)
    spectrum = divide_no_nan(torch.fft.rfft(flat).abs(), lengths.reshape(-1, 1))
    rate_index = torch.argmax(spectrum, dim=-1)
    rate = torch.linspace(0, int(1 / interval), frames, dtype=torch.float64, device=flat.device)[rate_index].to(torch.float32)
    extent = torch.nan_to_num(spectrum.gather(1, rate_index[:, None])[:, 0], nan=0.0)
    flat_lengths = lengths.reshape(-1)
    keep = (rate >= 3) & (rate <= 9) & (flat_lengths > min_note_length) & (rate > divide_no_nan(torch.ones_like(flat_lengths), flat_lengths * interval))
    extent = keep.to(extent.dtype) * extent
    return (extent.reshape(batch, 1, -1) * mask).sum(dim=-1, keepdim=True)


def amplitudes_max_position(amplitude, mask):
    masked = mask * amplitude + (mask == 0).to(mask.dtype) * -1000.0
    lengths = note_index(mask).max(dim=1, keepdim=True).values
    peak = torch.argmax(masked, dim=1) - torch.argmax(mask, dim=1)
    position = divide_no_nan(peak[:, None, :].to(torch.float32), lengths)
    return (position * mask).sum(dim=-1, keepdim=True)


def attack_level(noise_level, mask):
    index = note_index(mask)
    mean = note_moments(noise_level, ((index > 0) & (index <= 10)).to(mask.dtype), return_std=False)
    return (mean[:, None] * mask[..., None]).sum(dim=2)


def conditioning_from_controls(f0, amps_db, distribution, noise_db, q_pitch, onsets) -> dict:
    """`ExpressionMidiDecoder.gen_cond_dict`: the six note expression controls, scaled as upstream scales them."""
    deviation = hz_to_midi(midi_to_hz(q_pitch, zero_silence=True)) - hz_to_midi(f0)
    deviation = torch.where(deviation.abs() > 2.0, torch.zeros_like(deviation), deviation)
    bins = torch.linspace(1, distribution.shape[-1], distribution.shape[-1], device=distribution.device)
    brightness = (distribution * bins).mean(dim=-1, keepdim=True)
    noise_level = noise_db.mean(dim=-1, keepdim=True)
    mask = note_mask_from_onset(q_pitch, onsets)
    volume, fluctuation = pool_over_notes(amps_db, mask)
    brightness = pool_over_notes(brightness, mask, return_std=False)
    attack = attack_level(noise_level, mask)
    vibrato = vibrato_feature(deviation, mask)
    peak = amplitudes_max_position(amps_db, mask)
    return {
        "volume": torch.where(volume == 0.0, torch.zeros_like(volume), volume / 60 + 1.5),
        "vol_fluc": fluctuation * (2.5 / 60),
        "vibrato": vibrato * 10,
        "brightness": brightness * 5,
        "attack": torch.where(attack == 0.0, torch.zeros_like(attack), attack / 40 + 2.625),
        "vol_peak_pos": peak,
    }


def relative_position(q_pitch, onsets):
    mask = note_mask_from_onset(q_pitch, onsets)
    index = note_index(mask)
    lengths = index.max(dim=1, keepdim=True).values * (index > 0).to(index.dtype)
    return divide_no_nan(index.sum(dim=-1, keepdim=True), lengths.sum(dim=-1, keepdim=True))


# ------------------------------------------------------------------------------------------------ Synthesis Generator

def f0_bins_onehot(f0_hz, q_pitch):
    """`MidiExpreToF0AutoregDecoder.preprocess`: deviation from the note clipped to [-1, 1], 0.01 steps, truncated."""
    deviation = torch.clamp((hz_to_midi(f0_hz) - q_pitch)[..., -1], -1.0, 1.0) + 1.0
    return F.one_hot((deviation / 0.01).to(torch.int64), F0_BINS).to(torch.float32)


def f0_midi_from_bins(index, q_pitch):
    return (index.to(torch.float64) / 100 - 1).to(torch.float32)[..., None] + q_pitch


def top_p_logits(logits, p: float = 0.95):
    """`synth_params_decoder.top_p_sample` for [n, classes]."""
    ordered = torch.sort(logits, dim=-1, descending=True).values
    probs = torch.softmax(ordered, dim=-1)
    before = torch.cat([torch.zeros_like(probs[:, :1]), torch.cumsum(probs, dim=-1)[:, :-1]], dim=-1)
    floor = torch.where(before < p, ordered, torch.full_like(ordered, 1000.0)).min(dim=-1, keepdim=True).values
    return torch.where(logits < floor, torch.full_like(logits, -1e10), logits)


def top_p_sampler(generator=None, p: float = 0.95) -> Callable:
    def sample(logits):
        return torch.multinomial(torch.softmax(top_p_logits(logits.float(), p), dim=-1), 1, generator=generator)[:, 0]
    return sample


def argmax_sampler(logits):
    return torch.argmax(logits, dim=-1)


class DilatedConvStack(nn.Module):
    def __init__(self, n_in: int, ch: int = 128, layers_per_stack: int = 5, stacks: int = 4):
        super().__init__()
        self.conv_in = nn.Conv1d(n_in, ch, 3, padding=1)
        self.layers = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=2 ** (i % layers_per_stack), padding=2 ** (i % layers_per_stack))
                                     for i in range(layers_per_stack * stacks)])
        self.norms = nn.ModuleList([Normalize(ch) for _ in range(layers_per_stack * stacks)])

    def forward(self, x):
        x = self.conv_in(x.transpose(1, 2))
        for layer, norm in zip(self.layers, self.norms):
            x = x + norm(layer(F.relu(x)).transpose(1, 2)).transpose(1, 2)
        return x.transpose(1, 2)


class HarmonicDecoder(nn.Module):
    """`MidiExpreToSynthDecoder`: dilated convolutions -> Normalize -> Dense(126) split 1 / 60 / 65."""

    def __init__(self):
        super().__init__()
        self.net = DilatedConvStack(384)
        self.norm = Normalize(128)
        self.dense_out = nn.Linear(128, 1 + N_HARMONICS + N_NOISE)

    def forward(self, z):
        amplitudes, distribution, noise = torch.split(self.dense_out(self.norm(self.net(z))), [1, N_HARMONICS, N_NOISE], dim=-1)
        return {"amplitudes": amplitudes, "harmonic_distribution": distribution, "noise_magnitudes": noise}


class F0Decoder(nn.Module):
    """`MidiExpreToF0AutoregDecoder(nhid=256)`."""

    def __init__(self):
        super().__init__()
        self.birnn = Bidirectional(KerasGRU(320, 256, 0.5), KerasGRU(320, 256, 0.5))
        self.rnn1 = KerasGRU(512 + F0_BINS, 256, 0.5)
        self.rnn2 = KerasGRU(256, 256, 0.5)
        self.norm = Normalize(256)
        self.dense_out = nn.Linear(256, F0_BINS)

    def teacher_force(self, z, target, training: bool, input_dropout: bool = True):
        shifted = torch.cat([torch.zeros_like(target[:, :1]), target[:, :-1]], dim=1)
        if input_dropout:  # upstream applies it on every teacher-forced call, training or not
            shifted = shifted * (torch.rand(shifted.shape[0], shifted.shape[1], 1, device=z.device) > 0.5).to(shifted.dtype)
        x, _ = self.rnn1(torch.cat([self.birnn(z, training=training), shifted], dim=-1), training=training)
        x, _ = self.rnn2(x, training=training)
        return self.dense_out(self.norm(x))

    @torch.no_grad()
    def autoregressive(self, z, sampler: Callable):
        cond = self.birnn(z)
        previous = torch.zeros(z.shape[0], 1, F0_BINS, device=z.device)
        state1 = state2 = None
        indices = []
        for i in range(cond.shape[1]):
            x, state1 = self.rnn1(torch.cat([cond[:, i:i + 1], previous], dim=-1), state1)
            x, state2 = self.rnn2(x, state2)
            index = sampler(self.dense_out(self.norm(x))[:, 0])
            previous = F.one_hot(index, F0_BINS).to(torch.float32)[:, None]
            indices.append(index)
        return torch.stack(indices, dim=1)


class SynthDecoder(nn.Module):
    """`MidiToSynthAutoregDecoder`."""

    def __init__(self):
        super().__init__()
        self.q_pitch_emb = nn.Linear(1, 64)
        self.midi_to_f0 = F0Decoder()
        self.midi_f0_to_harmonic = HarmonicDecoder()

    def params(self, z, f0_midi):
        return self.midi_f0_to_harmonic(torch.cat([z, self.q_pitch_emb(f0_midi / 127)], dim=-1))


class MidiDecoder(nn.Module):
    """`ExpressionMidiDecoder(position_code='index_length', multi_instrument=True)`."""

    def __init__(self):
        super().__init__()
        self.z_preconditioning_stack = FcStackOut(10, 512, 5, 256)
        self.instrument_emb = nn.Embedding(NUM_INST, 64)
        self.decoder = SynthDecoder()

    def precondition(self, conditioning: dict, q_pitch, onsets, offsets, instrument_id):
        z = torch.cat([conditioning[k] for k in CONDITIONING_KEYS]
                      + [q_pitch / 127, onsets.to(torch.float32)[..., None], offsets.to(torch.float32)[..., None],
                         relative_position(q_pitch, onsets)], dim=-1)
        z = self.z_preconditioning_stack(z)
        return torch.cat([z, self.instrument_emb(instrument_id)[:, None].expand(-1, z.shape[1], -1)], dim=-1)


class SynthesisGenerator(nn.Module):
    """`MIDIExpressionAE`: DDSP Inference (synth_coder) + Synthesis Generator (midi_decoder) + per-instrument reverb."""

    def __init__(self):
        super().__init__()
        self.synth_coder = SynthCoder()
        self.midi_decoder = MidiDecoder()
        self.reverb_module = ReverbModules()

    def run_synth_coder(self, batch: dict, noise, training: bool, bn_training: bool | None = None):
        params = self.synth_coder(batch["audio"], batch["f0_hz"], batch["loudness_db"], batch["instrument_id"], training, bn_training)
        controls = synthesize(params, noise)
        return params, controls, self.reverb_module(controls["signal"], batch["instrument_id"], training)

    def teacher_forced(self, batch: dict, conditioning: dict, controls_f0, noise, training: bool, input_dropout: bool = True) -> dict:
        """The Synthesis Generator branch of `MIDIExpressionAE.call(training=True)` (f0 teacher-forced, ground-truth f0
        into the synthesiser)."""
        q_pitch = batch["midi"].to(torch.float32)[..., None]
        z = self.midi_decoder.precondition({k: v.detach() for k, v in conditioning.items()}, q_pitch, batch["onsets"],
                                           batch["offsets"], batch["instrument_id"])
        logits = self.midi_decoder.decoder.midi_to_f0.teacher_force(z, f0_bins_onehot(controls_f0, q_pitch), training, input_dropout)
        pred = self.midi_decoder.decoder.params(z, hz_to_midi(controls_f0))
        pred["f0_hz"] = controls_f0
        return {"z": z, "logits": logits, "params_pred": pred}

    @torch.no_grad()
    def generate(self, conditioning: dict, q_pitch, onsets, offsets, instrument_id, noise, sampler: Callable, angular: bool = True) -> dict:
        """`gen_audio_from_cond_dict`: f0 sampled frame by frame, then synthesis parameters, synthesis and reverb."""
        z = self.midi_decoder.precondition(conditioning, q_pitch, onsets, offsets, instrument_id)
        index = self.midi_decoder.decoder.midi_to_f0.autoregressive(z, sampler)
        f0_midi = f0_midi_from_bins(index, q_pitch)
        pred = self.midi_decoder.decoder.params(z, f0_midi)
        pred["f0_hz"] = midi_to_hz(f0_midi, zero_silence=True)
        controls = synthesize(pred, noise, angular=angular)
        audio = self.reverb_module(controls["signal"], instrument_id, training=False)
        return {"audio": audio, "controls": controls, "f0_index": index, "f0_midi": f0_midi}


def f0_cross_entropy(logits, f0_hz, q_pitch):
    """`ReconLossGroup` loss_f0: sparse softmax cross-entropy on (clip(deviation, -1, 1) + 1) * 100."""
    target = ((torch.clamp((hz_to_midi(f0_hz) - q_pitch)[..., -1], -1.0, 1.0) + 1.0) * 100).to(torch.int64)
    return F.cross_entropy(logits.reshape(-1, F0_BINS).float(), target.reshape(-1))


# ------------------------------------------------------------------------------------------------ discriminator (GAN)

def _pad_same(x, kernel: int, stride: int):
    length = x.shape[-1]
    total = max((-(-length // stride) - 1) * stride + kernel - length, 0)
    return F.pad(x, (total // 2, total - total // 2)), (total // 2, total - total // 2)


class Conv1dSame(nn.Module):
    def __init__(self, n_in: int, n_out: int, kernel: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(n_in, n_out, kernel, stride)
        self.kernel, self.stride = kernel, stride
        nn.init.normal_(self.conv.weight, 0.0, 0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.conv(_pad_same(x, self.kernel, self.stride)[0])


def avg_pool_same(x, pool: int = 4, stride: int = 2):
    padded, pads = _pad_same(x, pool, stride)
    count = F.avg_pool1d(F.pad(torch.ones_like(x[:1, :1]), pads), pool, stride)
    return F.avg_pool1d(padded, pool, stride) / count


class DBlock(nn.Module):
    def __init__(self, cond_in: int, spec_in: int, nhid: int):
        super().__init__()
        self.cond_input_conv = Conv1dSame(cond_in, nhid, 3, 2)
        self.spec_input_conv = Conv1dSame(spec_in, nhid, 3, 2)
        self.cond_output_conv = Conv1dSame(nhid, nhid, 3)
        self.spec_output_conv = Conv1dSame(nhid, nhid, 3)
        self.cond_layer_norm = nn.LayerNorm(nhid, eps=1e-3)
        self.spec_layer_norm = nn.LayerNorm(nhid, eps=1e-3)

    def forward(self, cond, spec):  # channels first
        cond_in = self.cond_input_conv(cond)
        spec_in = self.spec_input_conv(spec) + cond_in
        cond_out = self.cond_output_conv(F.leaky_relu(cond_in, 0.2)) + cond_in
        spec_out = self.spec_output_conv(F.leaky_relu(spec_in, 0.2)) + spec_in
        return (self.cond_layer_norm(cond_out.transpose(1, 2)).transpose(1, 2),
                self.spec_layer_norm(spec_out.transpose(1, 2)).transpose(1, 2))


class NLayerDiscriminator(nn.Module):
    def __init__(self, cond_in: int, spec_in: int, nhid: int, blocks: int = 4):
        super().__init__()
        self.dblock = nn.ModuleDict({str(i): DBlock(cond_in if i == 0 else nhid, spec_in if i == 0 else nhid, nhid) for i in range(blocks)})
        self.out_proj = Conv1dSame(2 * nhid, 1, 3)

    def forward(self, cond, spec):
        maps = []
        for block in self.dblock.values():
            cond, spec = block(cond, spec)
            maps.append(spec)
        maps.append(self.out_proj(torch.cat([cond, spec], dim=1)))
        return maps


class Discriminator(nn.Module):
    """`discriminator.Discriminator(num_D=3, num_dblock=4, nhid=256)`, freshly initialised as upstream's trainer does."""

    def __init__(self, cond_in: int = 320, spec_in: int = 2 + N_HARMONICS + N_NOISE, nhid: int = 256, scales: int = 3):
        super().__init__()
        self.model = nn.ModuleDict({f"disc_{i}": NLayerDiscriminator(cond_in, spec_in, nhid) for i in range(scales)})

    def forward(self, cond, spec):  # [batch, time, channels]
        cond, spec = cond.transpose(1, 2), spec.transpose(1, 2)
        results = []
        for disc in self.model.values():
            results.append(disc(cond, spec))
            cond, spec = avg_pool_same(cond), avg_pool_same(spec)
        return results


def disc_inputs(z, synth_params: dict, params_pred: dict):
    """`GANLossHelper.get_disc_input` (sg_z=True); f0 enters as `hz_to_midi(f0_hz / 127)`, as upstream writes it."""
    def stack(p):
        return torch.cat([hz_to_midi(p["f0_hz"] / F0_RANGE), p["amplitudes"], p["harmonic_distribution"], p["noise_magnitudes"]], dim=-1)
    return z.detach(), stack(synth_params).detach(), stack(params_pred)


def disc_loss(fake, real):
    return sum(torch.mean(s[-1] ** 2) for s in fake) + sum(torch.mean((s[-1] - 1) ** 2) for s in real)


def gen_loss(fake, real, recon, lambda_recon: float = 1.0, lambda_g: float = 1.0, lambda_feat: float = 10.0):
    adversarial = sum(torch.mean((s[-1] - 1) ** 2) for s in fake)
    weight = (1.0 / len(fake)) * (4.0 / (4 + 1))
    feature = sum(weight * torch.mean(torch.abs(f[j] - r[j].detach())) for f, r in zip(fake, real) for j in range(len(f) - 1))
    return lambda_recon * recon + lambda_g * adversarial + lambda_feat * feature, adversarial, lambda_feat * feature


# ------------------------------------------------------------------------------------------------ Expression Generator

class LangModelOutputLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_out = FcStackOut(128, 128, 2, len(CONDITIONING_KEYS))


class ExpressionGenerator(nn.Module):
    """`ExpressionGenerator(n_out=6, nhid=128)`."""

    def __init__(self):
        super().__init__()
        self.pitch_emb = nn.Embedding(128, 64)
        self.duration_emb = nn.Linear(1, 64)
        self.instrument_emb = nn.Embedding(NUM_INST, 64)
        self.birnn = Bidirectional(KerasGRU(192, 128, 0.5), KerasGRU(192, 128, 0.5))
        self.rnn1 = KerasGRU(256 + len(CONDITIONING_KEYS), 128, 0.5)
        self.rnn2 = KerasGRU(128, 128, 0.5)
        self.norm = Normalize(128)
        self.dense_out = LangModelOutputLayer()

    def encode_cond(self, pitch, length, instrument_id, training: bool):
        cond = torch.cat([self.pitch_emb(pitch), self.duration_emb(length),
                          self.instrument_emb(instrument_id)[:, None].expand(-1, pitch.shape[1], -1)], dim=-1)
        return self.birnn(cond, training=training)

    @torch.no_grad()
    def autoregressive(self, pitch, length, instrument_id):
        cond = self.encode_cond(pitch, length, instrument_id, False)
        previous = torch.zeros(pitch.shape[0], 1, len(CONDITIONING_KEYS), device=pitch.device)
        state1 = state2 = None
        outputs = []
        for i in range(cond.shape[1]):
            x, state1 = self.rnn1(torch.cat([cond[:, i:i + 1], previous], dim=-1), state1)
            x, state2 = self.rnn2(x, state2)
            previous = self.dense_out.dense_out(self.norm(x)) * (pitch[:, i:i + 1, None] != 0).to(torch.float32)
            outputs.append(previous)
        return torch.cat(outputs, dim=1)

    def teacher_force(self, pitch, length, instrument_id, target, training: bool, input_dropout: bool = True):
        shifted = torch.cat([torch.zeros_like(target[:, :1]), target[:, :-1]], dim=1)
        if input_dropout:
            shifted = shifted * (torch.rand(shifted.shape[0], shifted.shape[1], 1, device=target.device) > 0.5).to(shifted.dtype)
        x, _ = self.rnn1(torch.cat([self.encode_cond(pitch, length, instrument_id, training), shifted], dim=-1), training=training)
        x, _ = self.rnn2(x, training=training)
        return self.dense_out.dense_out(self.norm(x))  # raw_output (the MSE target; `output` masks rests)


def expression_mse(target, raw_output):
    """`train_expression_generator.mse_loss`: keras MSE (mean over controls), then the batch mean."""
    return torch.mean(torch.mean((target - raw_output) ** 2, dim=-1))
