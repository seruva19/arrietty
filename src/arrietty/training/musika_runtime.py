"""Musika's networks and signal path, restated in PyTorch from upstream's TensorFlow `models.py`, `layers.py` and `utils.py`.

Tensors are NCHW with a height of 1, where upstream is NHWC with a height of 1; every Keras layer maps to one module
and every weight converts by a fixed permutation, so the released h5 files load strictly. The upstream TensorFlow 2.10
contract is documented in vendor/Musika/UPSTREAM_NOTICE.md; the restatement reproduces:

* Keras `padding="same"`: the extra padding goes after the signal (a 4-tap stride-1 convolution pads 1 before, 2 after;
  a 3-tap stride-2 convolution on an even length pads 0 before, 1 after), and a same-padded transposed convolution keeps
  samples `(k - s) // 2` onwards of the full output.
* `Flatten` reads NHWC, so channels are moved last before flattening; `pixel_shuffle` interleaves channels pairwise.
* `AddNoise` draws one normal value per position (shared across channels) scaled by a learned scalar; decoders and the
  generator all carry it, so `noise_source` can make those draws deterministic.
* The decoder's `g` and `g33` branches reach no output, so Keras never saved them; they are left out here.
* `tf.signal.inverse_stft` uses `irfft`: the negative frequencies are the conjugate mirror of bins 1..511.
* Each generator call runs the two halves of its coordinate sequence independently (upstream splits them into the batch).
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

from arrietty.configs.musika import (
    BASE_CHANNELS,
    COORDDEPTH,
    HOP,
    LATDEPTH,
    MU_RESCALE,
    N_FFT,
    SHAPE,
    SIGMA_RESCALE,
    TIME_COMPRESSION,
)

SQRT_HALF = math.sqrt(0.5)
BINS = N_FFT // 2 + 1


def same_padding(width: int, kernel: int, stride: int) -> tuple[int, int]:
    out = -(-width // stride)
    total = max((out - 1) * stride + kernel - width, 0)
    return total // 2, total - total // 2


class Conv(nn.Conv2d):
    """Keras `Conv2D` with a (1, k) kernel."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, padding: str = "same", bias: bool = True):
        super().__init__(cin, cout, (1, kernel), (1, stride), bias=bias)
        self.same = padding == "same"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.same:
            left, right = same_padding(x.shape[-1], self.kernel_size[1], self.stride[1])
            if left or right:
                x = F.pad(x, (left, right))
        return super().forward(x)


class ConvT(nn.ConvTranspose2d):
    """Keras `Conv2DTranspose` with `padding="same"`: output length is input length x stride."""

    def __init__(self, cin: int, cout: int, kernel: int = 4, stride: int = 2):
        super().__init__(cin, cout, (1, kernel), (1, stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = super().forward(x)
        width = x.shape[-1] * self.stride[1]
        left = (full.shape[-1] - width) // 2
        return full[..., left:left + width]


class AddNoise(nn.Module):
    """layers.AddNoise: x + b * N(0, 1) with one draw per (batch, height, width), shared over channels."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.source: Callable[[tuple[int, ...], torch.Tensor], torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (x.shape[0], 1, x.shape[2], x.shape[3])
        noise = self.source(shape, x) if self.source is not None else torch.randn(shape, device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class Unit(nn.Module):
    """models.py `conv_util` with `bnorm=False`: convolution, optional noise, swish."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, *, padding: str = "same", upsample: bool = False,
                 noise: bool = False):
        super().__init__()
        self.conv = ConvT(cin, cout, kernel, stride) if upsample else Conv(cin, cout, kernel, stride, padding)
        self.noise = AddNoise() if noise else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.noise is not None:
            x = self.noise(x)
        return F.silu(x)


def pixel_shuffle(x: torch.Tensor, factor: int = 2) -> torch.Tensor:
    n, c, h, w = x.shape
    y = x.permute(0, 2, 3, 1).reshape(n, h, w, c // factor, factor).permute(0, 1, 2, 4, 3).reshape(n, h, w * factor, c // factor)
    return y.permute(0, 3, 1, 2)


def adain(x: torch.Tensor, emb: torch.Tensor, conv: nn.Module) -> torch.Tensor:
    """models.py `adain`: divide by the population std over time, multiply by a 1x1 projection of the coordinates."""
    std = torch.sqrt(torch.mean(torch.square(x - x.mean(dim=-1, keepdim=True)), dim=-1, keepdim=True))
    return x / (std + 1e-5) * conv(emb)


def _flatten_nhwc(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)


# ----------------------------------------------------------------------------------------------------------------- AE

class Encoder(nn.Module):
    """build_encoder: per STFT frame, 513 normalised dB bins -> 64 (tanh)."""

    KERAS = [("conv2d", f"units.{i}.conv") for i in range(5)] + [("conv2d", "out")]

    def __init__(self) -> None:
        super().__init__()
        self.units = nn.ModuleList([Unit(BINS if i == 0 else HOP * 4, HOP * 4, 1, padding="valid") for i in range(5)])
        self.out = Conv(HOP * 4, HOP // 4, 1, padding="valid")

    def forward(self, spec: torch.Tensor) -> torch.Tensor:  # (B, frames, 513) -> (B, frames, 64)
        x = spec.transpose(1, 2).unsqueeze(2)
        for unit in self.units:
            x = unit(x)
        return torch.tanh(self.out(x)).squeeze(2).transpose(1, 2)


class Encoder2(nn.Module):
    """build_encoder2: 16 frames of 64-d first-stage latents -> one 64-d latent (tanh)."""

    KERAS = [("conv2d", f"units.{i}.conv") for i in range(7)] + [("cbottle", "bottle")]

    def __init__(self) -> None:
        super().__init__()
        h = HOP
        spec = [(h // 4, h, 3, 1, "same"), (h, h + h // 2, 3, 2, "valid"), (h + h // 2, h + h // 2, 3, 1, "same"),
                (h + h // 2, h * 2, 3, 2, "valid"), (h * 2, h * 2, 3, 1, "same"), (h * 2, h * 3, 3, 1, "valid"), (h * 3, h * 3, 1, 1, "valid")]
        self.units = nn.ModuleList([Unit(cin, cout, k, s, padding=p) for cin, cout, k, s, p in spec])
        self.bottle = Conv(h * 3, LATDEPTH, 1, padding="valid")

    def forward(self, frames: torch.Tensor) -> torch.Tensor:  # (B, 16 n, 64) -> (B, n, 64)
        b, t, d = frames.shape
        x = frames.reshape(b * (t // TIME_COMPRESSION), TIME_COMPRESSION, d).transpose(1, 2).unsqueeze(2)
        for unit in self.units:
            x = unit(x)
        return torch.tanh(self.bottle(x)).reshape(b, t // TIME_COMPRESSION, LATDEPTH)


class Decoder2(nn.Module):
    """build_decoder2: 4 latents -> 64 frames of 64-d first-stage latents."""

    KERAS = [("conv2d", "units.0.conv"), ("add_noise", "units.0.noise"), ("conv2d_transpose", "units.1.conv"), ("add_noise", "units.1.noise"),
             ("conv2d", "units.2.conv"), ("add_noise", "units.2.noise"), ("conv2d_transpose", "units.3.conv"), ("add_noise", "units.3.noise"),
             ("conv2d", "units.4.conv"), ("add_noise", "units.4.noise"), ("conv2d_transpose", "units.5.conv"), ("add_noise", "units.5.noise"),
             ("conv2d_transpose", "units.6.conv"), ("add_noise", "units.6.noise"), ("cout", "out")]

    def __init__(self) -> None:
        super().__init__()
        h = HOP
        spec = [(LATDEPTH, h * 3, 3, 1, False), (h * 3, h * 2 + h // 2, 4, 2, True), (h * 2 + h // 2, h * 2 + h // 2, 3, 1, False),
                (h * 2 + h // 2, h * 2, 4, 2, True), (h * 2, h * 2, 3, 1, False), (h * 2, h + h // 2, 4, 2, True), (h + h // 2, h, 4, 2, True)]
        self.units = nn.ModuleList([Unit(cin, cout, k, s, upsample=up, noise=True) for cin, cout, k, s, up in spec])
        self.out = Conv(h, h // 4, 1)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:  # (N, 4, 64) -> (N, 64, 64)
        x = latents.transpose(1, 2).unsqueeze(2)
        for unit in self.units:
            x = unit(x)
        return self.out(x).squeeze(2).transpose(1, 2)


class Decoder(nn.Module):
    """build_decoder: 64 frames of first-stage latents -> 64 frames of normalised dB magnitude and phase / pi (clipped)."""

    KERAS = [("conv2d", "g0.conv"), ("add_noise", "g0.noise"), ("conv2d", "g1.conv"), ("add_noise", "g1.noise"), ("conv2d", "g2.conv"),
             ("add_noise", "g2.noise"), ("conv2d", "g3.conv"), ("add_noise", "g3.noise"), ("conv2d_transpose", "g22.conv"), ("add_noise", "g22.noise"),
             ("conv2d_transpose", "g11.conv"), ("add_noise", "g11.noise"), ("conv2d_transpose", "g00.conv"), ("add_noise", "g00.noise"),
             ("conv2d", "spec_out"), ("conv2d_transpose", "p1.conv"), ("add_noise", "p1.noise"), ("conv2d_transpose", "p2.conv"),
             ("add_noise", "p2.noise"), ("conv2d", "phase_out")]

    def __init__(self) -> None:
        super().__init__()
        h = HOP
        self.g0 = Unit(h // 4, h * 3, 3, 1, noise=True)
        self.g1 = Unit(h * 3, h * 3, 3, 2, noise=True)
        self.g2 = Unit(h * 3, h * 2, 3, 2, noise=True)
        self.g3 = Unit(h * 2, h, 3, 2, noise=True)
        self.g22 = Unit(h, h * 2, 4, 2, upsample=True, noise=True)
        self.g11 = Unit(h * 2, h * 3, 4, 2, upsample=True, noise=True)
        self.g00 = Unit(h * 3, h * 3, 4, 2, upsample=True, noise=True)
        self.spec_out = Conv(h * 3, BINS, 1)
        self.p1 = Unit(h * 2, h * 3, 4, 2, upsample=True, noise=True)
        self.p2 = Unit(h * 3, h * 3, 4, 2, upsample=True, noise=True)
        self.phase_out = Conv(h * 3, BINS, 1)

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # (N, 64, 64) -> 2 x (N, 64, 513)
        x = frames.transpose(1, 2).unsqueeze(2)
        g0 = self.g0(x)
        g1 = self.g1(g0)
        g2 = self.g2(g1)
        g3 = self.g3(g2)
        g22 = self.g22(g3)
        g11 = self.g11(g22 + g2)
        g00 = self.g00(g11 + g1)
        spec = torch.clamp(self.spec_out(g00 + g0), -1.0, 1.0)
        p = self.p2(self.p1(g22) + g11)
        phase = torch.clamp(self.phase_out(p + g00), -1.0, 1.0)
        return spec.squeeze(2).transpose(1, 2), phase.squeeze(2).transpose(1, 2)


# ------------------------------------------------------------------------------------------------------ GAN networks

class Generator(nn.Module):
    """build_generator: interpolated coordinates (B, latlen, 128) -> latents of both channels (B, latlen, 128)."""

    def __init__(self, small: bool = False, base: int = BASE_CHANNELS) -> None:
        super().__init__()
        dim = LATDEPTH * 2
        self.small, self.dim, self.base = small, dim, base
        layers = self.layers = nn.ModuleDict()
        layers["00d"] = nn.Linear(dim * 2, 4 * base * 7)
        layers["00n"] = AddNoise()
        layers["00ai"] = Conv(dim, base * 7, 1)

        def block(name: str, cin: int, cout: int, *, up: bool = False, kernel: int = 4) -> None:
            layers[name + "c"] = ConvT(cin, cout, 4, 2) if up else Conv(cin, cout, kernel, 1)
            layers[name + "r"] = AddNoise()
            layers[name + "ai"] = Conv(dim, cout, 1)

        if small:
            block("0_small", base * 7, base * 6, kernel=1)
            block("1_small", base * 6, base * 6, kernel=1)
            layers["res1c_small"] = Conv(base * 7, base * 6, 1)
        else:
            block("0", base * 7, base * 6, up=True)
            block("1", base * 6, base * 6)
            layers["res1c"] = Conv(base * 7 // 2, base * 6, 1)
        block("2", base * 6, base * 5, up=True)
        block("3", base * 5, base * 5)
        layers["res2c"] = Conv(base * 6 // 2, base * 5, 1)
        block("4", base * 5, base * 4, up=True)
        block("5", base * 4, base * 4)
        layers["res3c"] = Conv(base * 5 // 2, base * 4, 1)
        block("6", base * 4, base * 3, up=True)
        block("7", base * 3, base * 3)
        layers["res4c"] = Conv(base * 4 // 2, base * 3, 1)
        block("8", base * 3, base * 2, up=True)
        layers["9c"] = Conv(base * 2, dim, 4)

    def _unit(self, x: torch.Tensor, name: str, emb: torch.Tensor) -> torch.Tensor:
        layers = self.layers
        return F.silu(adain(layers[name + "r"](layers[name + "c"](x)), emb, layers[name + "ai"]))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        layers = self.layers
        halves = torch.cat(coords.chunk(2, dim=1), dim=0)  # the two halves of every sequence, as separate items
        pools = [halves.transpose(1, 2).unsqueeze(2)]
        for _ in range(5 if self.small else 6):
            pools.append(F.avg_pool2d(pools[-1], (1, 2)))
        top, style = (pools[5], pools[4]) if self.small else (pools[6], pools[5])
        g = layers["00d"](_flatten_nhwc(top)).reshape(halves.shape[0], 1, 4, self.base * 7).permute(0, 3, 1, 2)
        g = F.silu(adain(layers["00n"](g), style, layers["00ai"]))
        if self.small:
            g1 = self._unit(g, "0_small", pools[4]) * SQRT_HALF
            g1 = self._unit(g1, "1_small", pools[4]) * SQRT_HALF
            g1 = g1 + layers["res1c_small"](g)
        else:
            g1 = self._unit(g, "0", pools[4]) * SQRT_HALF
            g1 = self._unit(g1, "1", pools[4]) * SQRT_HALF
            g1 = g1 + layers["res1c"](pixel_shuffle(g))
        g2 = self._unit(g1, "2", pools[3]) * SQRT_HALF
        g2 = self._unit(g2, "3", pools[3]) * SQRT_HALF + layers["res2c"](pixel_shuffle(g1))
        g3 = self._unit(g2, "4", pools[2]) * SQRT_HALF
        g3 = self._unit(g3, "5", pools[2]) * SQRT_HALF + layers["res3c"](pixel_shuffle(g2))
        g4 = self._unit(g3, "6", pools[1]) * SQRT_HALF
        g4 = self._unit(g4, "7", pools[1]) * SQRT_HALF + layers["res4c"](pixel_shuffle(g3))
        g5 = self._unit(g4, "8", pools[0])
        out = layers["9c"](g5)
        return torch.cat(out.chunk(2, dim=0), dim=-1).squeeze(2).transpose(1, 2)


class Critic(nn.Module):
    """build_critic: latents (B, latlen, 128) -> one unbounded score per sequence."""

    def __init__(self, small: bool = False, base: int = BASE_CHANNELS) -> None:
        super().__init__()
        dim = LATDEPTH * 2
        layers = self.layers = nn.ModuleDict()
        layers["1c"] = Conv(dim, base * 3, 4, 2)
        self.blocks = []

        def block(name: str, cin: int, cout: int, kernel_2: int = 4) -> None:
            layers[name + "c0"] = Conv(cin, cin, kernel_2, 1)
            layers[name + "c1"] = Conv(cin, cout, 4, 2)
            if cin != cout:
                layers[name + "c3"] = Conv(cin, cout, 1, bias=False)
            self.blocks.append(name)

        block("2", base * 3, base * 4)
        block("3", base * 4, base * 5)
        block("4", base * 5, base * 6)
        block("5", base * 6, base * 7)
        if not small:
            block("6", base * 7, base * 7, kernel_2=1)
        layers["7c"] = Conv(base * 7, base * 7, 3)
        layers["7d"] = nn.Linear(4 * base * 7, 1)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        layers = self.layers
        x = F.leaky_relu(layers["1c"](latents.transpose(1, 2).unsqueeze(2)), 0.2)
        for name in self.blocks:
            y = F.leaky_relu(layers[name + "c0"](x), 0.2) * SQRT_HALF
            y = F.leaky_relu(layers[name + "c1"](y), 0.2) * SQRT_HALF
            x = F.avg_pool2d(x, (1, 2))  # AveragePooling2D "same" on an even length
            if name + "c3" in layers:
                x = layers[name + "c3"](x)
            x = y + x
        x = F.leaky_relu(layers["7c"](x), 0.2)
        return layers["7d"](_flatten_nhwc(x))


# ------------------------------------------------------------------------------------------------- Keras conversion

_AUTO = re.compile(r"^(conv2d_transpose|conv2d|add_noise|dense)(?:_(\d+))?$")


def _torch_layout(array: Any) -> torch.Tensor:
    tensor = torch.from_numpy(array.copy())
    if tensor.dim() == 4:  # Conv2D (kh, kw, in, out) and Conv2DTranspose (kh, kw, out, in) both permute to torch's order
        return tensor.permute(3, 2, 0, 1).contiguous()
    if tensor.dim() == 2:  # Dense (in, out)
        return tensor.t().contiguous()
    return tensor


def _module_weights(module: nn.Module) -> list[str]:
    names = [name for name, _ in module.named_parameters(recurse=False)]
    return [n for n in ("weight", "bias") if n in names]


def keras_mapping(model: nn.Module, layer_names: list[str]) -> dict[str, str]:
    """Keras layer name -> module path.

    Generator and critic: by position, as Keras' `load_weights` reads an h5 file (the released techno files carry
    different layer names from the code, which Keras never compares). The autoencoder's auto-named layers: per class in
    creation order (their numeric suffix), which is how the released files name them."""
    if isinstance(model, (Generator, Critic)):
        paths = [f"layers.{key}" for key, module in model.layers.items() if any(True for _ in module.parameters(recurse=False))]
        if len(paths) != len(layer_names):
            raise ValueError(f"{type(model).__name__}: {len(layer_names)} Keras layers with weights for {len(paths)} modules")
        return dict(zip(layer_names, paths))
    order: list[tuple[str, str]] = type(model).KERAS
    auto: dict[str, list[tuple[int, str]]] = {}
    mapping = {}
    for name in layer_names:
        match = _AUTO.match(name)
        if match:
            auto.setdefault(match.group(1), []).append((int(match.group(2) or 0), name))
        else:
            mapping[name] = next(path for kind, path in order if kind == name)
    for kind, names in auto.items():
        paths = [path for k, path in order if k == kind]
        if len(paths) != len(names):
            raise ValueError(f"{type(model).__name__}: {len(names)} Keras {kind} layers for {len(paths)} modules")
        for (_, name), path in zip(sorted(names), paths):
            mapping[name] = path
    return mapping


def keras_state(model: nn.Module, layers: list[tuple[str, list[Any]]]) -> tuple[dict[str, torch.Tensor], list[str]]:
    """(state dict, parameter names in Keras weight order) from h5 layers [(layer name, [arrays in weight order])]."""
    mapping = keras_mapping(model, [name for name, _ in layers])
    state, order = {}, []
    for name, arrays in layers:
        module = model.get_submodule(mapping[name])
        for weight, array in zip(_module_weights(module), arrays, strict=True):
            key = f"{mapping[name]}.{weight}"
            state[key] = _torch_layout(array)
            order.append(key)
    return state, order


def read_h5_layers(path: Any) -> list[tuple[str, list[Any]]]:
    import h5py

    def text(value: Any) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    out = []
    with h5py.File(str(path), "r") as handle:
        for name in (text(n) for n in handle.attrs["layer_names"]):
            group = handle[name]
            weights = [text(w) for w in group.attrs["weight_names"]]
            if weights:
                out.append((name, [group[w][()] for w in weights]))
    return out


# ----------------------------------------------------------------------------------------------------- signal path

def wave_to_spec(wave: torch.Tensor) -> torch.Tensor:
    """utils.py `wv2spec`: |STFT|^2 in dB (floor 1e-10), normalised by (x + 25) / 75; (..., samples) -> (..., frames, 513)."""
    lead = wave.shape[:-1]
    window = torch.hann_window(N_FFT, periodic=True, device=wave.device, dtype=wave.dtype)
    stft = torch.stft(wave.reshape(-1, wave.shape[-1]), N_FFT, HOP, N_FFT, window=window, center=False, return_complex=True)
    power = stft.real.square() + stft.imag.square()
    spec = (10.0 * torch.log10(torch.clamp(power, min=1e-10)) - MU_RESCALE) / SIGMA_RESCALE
    return spec.transpose(1, 2).reshape(*lead, -1, BINS)


def _inverse_window(device: Any) -> torch.Tensor:
    forward = torch.hann_window(N_FFT, periodic=True, device=device)
    overlaps = -(-N_FFT // HOP)
    denom = F.pad(forward.square(), (0, overlaps * HOP - N_FFT)).reshape(overlaps, HOP).sum(0, keepdim=True)
    return forward / denom.repeat(overlaps, 1).reshape(-1)[:N_FFT]


def spec_to_wave(spec: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """utils.py `conc_tog_specphase`: (frames, 513) magnitude and phase -> samples, by `tf.signal.inverse_stft`."""
    amplitude = torch.sqrt(torch.pow(10.0, 0.1 * (spec.float() * SIGMA_RESCALE + MU_RESCALE)) + 1e-7)
    stft = torch.polar(amplitude, phase.float() * math.pi)
    full = torch.cat([stft, stft[:, 1:N_FFT // 2].flip(-1).conj()], dim=-1)
    frames = torch.fft.ifft(full, dim=-1).real * _inverse_window(spec.device)
    length = (frames.shape[0] - 1) * HOP + N_FFT
    return F.fold(frames.t().unsqueeze(0), output_size=(1, length), kernel_size=(1, N_FFT), stride=(1, HOP)).flatten()


def encode_channel(ae: Any, wave: torch.Tensor, block: int = 64) -> torch.Tensor:
    """One channel whose length is k x 32768 + 768 samples -> (8 k, 64) latents (utils_encode.py's two stages)."""
    spec = wave_to_spec(wave)
    frames = torch.cat([ae.enc(spec[i:i + block * SHAPE].unsqueeze(0))[0] for i in range(0, spec.shape[0], block * SHAPE)])
    return ae.enc2(frames[: (frames.shape[0] // SHAPE) * SHAPE].unsqueeze(0))[0]


def encode_stereo(ae: Any, wave: torch.Tensor) -> torch.Tensor:
    """(2, samples) -> (rows, 128): both channels' latents side by side, as utils_encode.py concatenates them."""
    return torch.cat([encode_channel(ae, wave[channel]) for channel in range(2)], dim=-1)


def decode_channel(ae: Any, latents: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """utils.py `decode_waveform` for one channel: (rows, 64) with rows divisible by 8 -> samples."""
    windows = latents[: (latents.shape[0] // 8) * 8].reshape(-1, 4, LATDEPTH)
    frames = torch.cat([ae.dec2(windows[i:i + batch]) for i in range(0, windows.shape[0], batch)])
    specs, phases = [], []
    for i in range(0, frames.shape[0], batch):
        s, p = ae.dec(frames[i:i + batch])
        specs.append(s)
        phases.append(p)
    return spec_to_wave(torch.cat(specs).reshape(-1, BINS), torch.cat(phases).reshape(-1, BINS))


def decode_stereo(ae: Any, latents: torch.Tensor) -> torch.Tensor:
    """(rows, 128) -> (2, samples), clipped to [-1, 1] as `generate_waveform` clips."""
    return torch.clamp(torch.stack([decode_channel(ae, latents[:, c * LATDEPTH:(c + 1) * LATDEPTH]) for c in range(2)]), -1.0, 1.0)


# --------------------------------------------------------------------------------------------------- coordinates

def _linspace(start: torch.Tensor, stop: torch.Tensor, num: int) -> torch.Tensor:
    steps = torch.arange(num, device=start.device, dtype=start.dtype) / (num - 1)
    return start.unsqueeze(-2) + (stop - start).unsqueeze(-2) * steps.unsqueeze(-1)


def center_coordinate(x: torch.Tensor) -> torch.Tensor:
    return ((x + torch.roll(x, -1, dims=-2)) / 2.0)[:, :-1, :]


def training_coordinates(batch: int, latlen: int, generator: torch.Generator | None, device: Any,
                         draws: dict[str, torch.Tensor] | None = None, fac: int | None = None) -> torch.Tensor:
    """train.py's per-batch coordinates: three anchors sharing a style vector, 2 x 1.5 latlen interpolated steps, centred,
    cropped at one of three offsets so the middle anchor sits inside the generator's window."""
    coordlen = latlen // 2 * 3

    def normal(key: str) -> torch.Tensor:
        if draws is not None:
            return draws[key].to(device)
        return torch.randn(batch, COORDDEPTH, generator=generator, device="cpu").to(device)

    style = normal("style")
    left, centre, right = (torch.cat([normal(k), style], -1) for k in ("left", "centre", "right"))
    total = torch.cat([_linspace(left, centre, coordlen + 1)[:, :-1], _linspace(centre, right, coordlen + 1)], dim=1)
    total = center_coordinate(total)
    if fac is None:
        fac = int(torch.randint(0, coordlen // (latlen // 2), (), generator=generator))
    start = latlen // 4 + fac * (latlen // 2)
    return total[:, start:start + latlen]


def truncated_normal(shape: tuple[int, ...], bound: float, generator: torch.Generator | None) -> torch.Tensor:
    out = torch.empty(shape)
    remaining = torch.ones(shape, dtype=torch.bool)
    while remaining.any():
        draw = torch.randn(shape, generator=generator)
        out = torch.where(remaining, draw, out)
        remaining = out.abs() > bound
    return out


def generation_coordinates(chunks: int, latlen: int, truncation: float, generator: torch.Generator | None) -> torch.Tensor:
    """utils.py `get_noise_interp_multi`: `chunks` consecutive coordinate windows of one piece, (chunks, latlen, 128)."""
    coordlen = latlen // 2 * 3
    style = truncated_normal((1, COORDDEPTH), truncation, generator)
    anchors = [torch.cat([truncated_normal((1, COORDDEPTH), truncation, generator), style], -1)
               for _ in range(3 + (chunks - 1) // (coordlen // latlen))]
    rls = torch.cat([_linspace(anchors[k], anchors[k + 1], coordlen + 1)[:, :-1] for k in range(len(anchors) - 1)], dim=1)
    rls = center_coordinate(rls)[:, latlen // 4:, :]
    rls = rls[:, : (rls.shape[1] // latlen) * latlen, :]
    return torch.cat(rls.split(latlen, dim=1)[:chunks], dim=0)


def set_noise(modules: list[nn.Module], source: Callable | None) -> None:
    for module in modules:
        for sub in module.modules():
            if isinstance(sub, AddNoise):
                sub.source = source


def build_autoencoder(state: dict[str, dict[str, torch.Tensor]] | None, device: Any) -> SimpleNamespace:
    ae = SimpleNamespace(enc=Encoder(), enc2=Encoder2(), dec=Decoder(), dec2=Decoder2())
    for name in ("enc", "enc2", "dec", "dec2"):
        module = getattr(ae, name)
        if state is not None:
            module.load_state_dict(state[name], strict=True)
        setattr(ae, name, module.to(device).eval().requires_grad_(False))
    return ae


__all__ = ["AddNoise", "Critic", "Decoder", "Decoder2", "Encoder", "Encoder2", "Generator", "build_autoencoder", "center_coordinate",
           "decode_stereo", "encode_stereo", "generation_coordinates", "keras_state", "read_h5_layers", "set_noise", "spec_to_wave",
           "training_coordinates", "wave_to_spec"]
