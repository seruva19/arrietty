"""PyTorch restatement of Magenta NSynth's `baseline/models/ae_configs/nfft_1024.py`.

The released baseline is a deterministic, pitch-conditioned spectral autoencoder. It is unrelated to the separately
released autoregressive WaveNet checkpoint, which this module deliberately does not implement.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

ENCODER = (
    ("0", 1, 128, (5, 5), (2, 2)), ("1", 128, 128, (4, 4), (2, 2)),
    ("2", 128, 128, (4, 4), (2, 2)), ("3", 128, 256, (4, 4), (2, 2)),
    ("4", 256, 256, (4, 4), (2, 2)), ("5", 256, 256, (4, 4), (2, 2)),
    ("6", 256, 512, (4, 4), (2, 2)), ("7", 512, 512, (4, 4), (2, 2)),
    ("7_1", 512, 512, (4, 4), (2, 1)), ("8", 512, 1024, (1, 1), (1, 1)),
    ("z", 1024, 1984, (1, 1), (1, 1)),
)
DECODER = (
    ("0", 2112, 1024, (1, 1), (1, 1)), ("1", 1024, 512, (4, 4), (2, 2)),
    ("2", 512, 512, (4, 4), (2, 2)), ("3", 512, 256, (4, 4), (2, 2)),
    ("4", 256, 256, (4, 4), (2, 2)), ("5", 256, 256, (4, 4), (2, 2)),
    ("6", 256, 128, (4, 4), (2, 2)), ("7", 128, 128, (4, 4), (2, 2)),
    ("8", 128, 128, (5, 5), (2, 2)), ("8_1", 128, 128, (5, 5), (2, 1)),
)


def _same_pad(size: int, kernel: int, stride: int) -> tuple[int, int]:
    output = math.ceil(size / stride)
    total = max((output - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


def _match_size(value: Any, height: int, width: int) -> Any:
    import torch.nn.functional as functional

    crop_h, crop_w = max(0, value.shape[-2] - height), max(0, value.shape[-1] - width)
    top, left = crop_h // 2, crop_w // 2
    value = value[..., top:top + height, left:left + width]
    return functional.pad(value, (0, max(0, width - value.shape[-1]), 0, max(0, height - value.shape[-2])))


def build_model() -> Any:
    import torch
    from torch import nn
    import torch.nn.functional as functional

    class TFBatchNorm(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.beta = nn.Parameter(torch.zeros(channels))
            self.register_buffer("moving_mean", torch.zeros(channels))
            self.register_buffer("moving_variance", torch.ones(channels))

        def forward(self, value):
            if self.training:
                mean = value.mean((0, 2, 3))
                variance = (value - mean[None, :, None, None]).square().mean((0, 2, 3))
                self.moving_mean.mul_(0.999).add_(mean.detach(), alpha=0.001)
                self.moving_variance.mul_(0.999).add_(variance.detach(), alpha=0.001)
            else:
                mean, variance = self.moving_mean, self.moving_variance
            # `tf_slim.batch_norm` defaults to scale=False: the checkpoint has beta but no gamma.
            return (value - mean[None, :, None, None]) * torch.rsqrt(variance[None, :, None, None] + 0.001) \
                + self.beta[None, :, None, None]

    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels, kernel, stride, *, transpose=False, activate=True, norm=True):
            super().__init__()
            self.kernel, self.stride, self.transpose, self.activate = kernel, stride, transpose, activate
            if transpose:
                self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel, stride=stride, bias=not norm)
            else:
                self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride=stride, bias=not norm)
            self.norm = TFBatchNorm(out_channels) if norm else None

        def forward(self, value):
            if self.transpose:
                height, width = value.shape[-2] * self.stride[0], value.shape[-1] * self.stride[1]
                value = _match_size(self.conv(value), height, width)
            else:
                top, bottom = _same_pad(value.shape[-2], self.kernel[0], self.stride[0])
                left, right = _same_pad(value.shape[-1], self.kernel[1], self.stride[1])
                value = self.conv(functional.pad(value, (left, right, top, bottom)))
            if self.norm is not None:
                value = self.norm(value)
            return functional.leaky_relu(value, 0.1) if self.activate else value

    class NSynthBaseline(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ModuleList([ConvBlock(a, b, k, s, activate=name != "z") for name, a, b, k, s in ENCODER])
            self.pitch_embedding = nn.Embedding(128, 128)
            self.decoder = nn.ModuleList([ConvBlock(a, b, k, s, transpose=True) for name, a, b, k, s in DECODER])
            self.magnitude = ConvBlock(128, 1, (1, 1), (1, 1), activate=False, norm=False)

        def encode(self, value):
            for layer in self.encoder:
                value = layer(value)
            return value

        def decode(self, latent, pitch):
            embedding = self.pitch_embedding(pitch).reshape(-1, 128, 1, 1)
            value = torch.cat((latent, embedding), dim=1)
            for layer in self.decoder:
                value = layer(value)
            return torch.sigmoid(self.magnitude(value))

        def forward(self, value, pitch):
            return self.decode(self.encode(value), pitch)

    return NSynthBaseline()


def frequency_weighted_mask(*, device: Any = None) -> Any:
    import numpy as np
    import torch

    frequencies = np.fft.rfftfreq(1024, 1.0 / 16_000)
    cutoff = int(np.where(frequencies >= 4000)[0][0])
    values = np.concatenate((np.linspace(10.0, 1.0, cutoff), np.ones(512 - cutoff))).astype("float32")
    return torch.from_numpy(values).reshape(1, 1, 512, 1).to(device)


def reconstruction_loss(model: Any, inputs: Any, pitches: Any) -> Any:
    prediction = model(inputs, pitches)
    return (frequency_weighted_mask(device=inputs.device) * (inputs - prediction).square()).mean()


def _tf_name(scope: str, name: str, suffix: str) -> str:
    return f"{scope}/{name}_Layer/{name}/{suffix}"


def convert_checkpoint(weights: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert every released model tensor and reject incomplete/ambiguous mappings."""
    import torch

    remaining = dict(weights)
    state: dict[str, Any] = {}
    optimizer: dict[str, Any] = {}
    trainable: list[tuple[str, str, tuple[int, ...]]] = []

    def take(name: str):
        if name not in remaining:
            raise ValueError(f"NSynth checkpoint is missing {name}")
        return remaining.pop(name)

    def block(prefix: str, index: int, scope: str, name: str, *, transpose: bool):
        array = take(_tf_name(scope, name, "weights"))
        axes = (3, 2, 0, 1) if transpose else (3, 2, 0, 1)
        target = f"{prefix}.{index}.conv.weight"
        state[target] = torch.from_numpy(array.transpose(axes)).float()
        trainable.append((_tf_name(scope, name, "weights"), target, axes))
        bn = _tf_name(scope, name, "BatchNorm")
        for source, destination in (("beta", "beta"), ("moving_mean", "moving_mean"),
                                    ("moving_variance", "moving_variance")):
            tf_key = f"{bn}/{source}"
            torch_key = f"{prefix}.{index}.norm.{destination}"
            state[torch_key] = torch.from_numpy(take(tf_key)).float()
            if source == "beta":
                trainable.append((tf_key, torch_key, (0,)))

    for index, (name, *_rest) in enumerate(ENCODER):
        block("encoder", index, "encoder", name, transpose=False)
    pitch_key = "decoder/PitchEmbedding/embedding_weights"
    state["pitch_embedding.weight"] = torch.from_numpy(take(pitch_key)).float()
    trainable.append((pitch_key, "pitch_embedding.weight", (0, 1)))
    for index, (name, *_rest) in enumerate(DECODER):
        block("decoder", index, "decoder", name, transpose=True)
    mag = take(_tf_name("decoder", "mag", "weights"))
    mag_weight = _tf_name("decoder", "mag", "weights")
    state["magnitude.conv.weight"] = torch.from_numpy(mag.transpose(3, 2, 0, 1)).float()
    trainable.append((mag_weight, "magnitude.conv.weight", (3, 2, 0, 1)))
    mag_bias = _tf_name("decoder", "mag", "biases")
    state["magnitude.conv.bias"] = torch.from_numpy(take(mag_bias)).float()
    trainable.append((mag_bias, "magnitude.conv.bias", (0,)))
    for tf_key, torch_key, axes in trainable:
        for slot, label in (("Adam", "m"), ("Adam_1", "v")):
            value = take(f"{tf_key}/{slot}")
            if len(axes) > 1:
                value = value.transpose(axes)
            optimizer[f"{label}.{torch_key}"] = torch.from_numpy(value).float()
    # The released baseline was saved from inside ``name_scope("Optimizer")``.
    # Its beta powers therefore differ from many TF1 checkpoints (including
    # Magenta's GANSynth bundles), which keep these tensors at the root.
    optimizer["beta1_power"] = torch.as_tensor(take("Optimizer/beta1_power")).reshape(1).float()
    optimizer["beta2_power"] = torch.as_tensor(take("Optimizer/beta2_power")).reshape(1).float()
    optimizer["global_step"] = torch.as_tensor(take("global_step")).reshape(1).to(torch.int64)
    if remaining:
        raise ValueError(f"Unmapped NSynth checkpoint tensors: {sorted(remaining)[:8]}")
    return state, optimizer


def tf_to_torch(weights: dict[str, Any]) -> dict[str, Any]:
    """Compatibility helper for callers interested only in model tensors."""
    return convert_checkpoint(weights)[0]


class TFAdam:
    """TensorFlow 1 Adam with restorable slot tensors and beta powers."""

    def __init__(self, named_parameters, learning_rate: float, *, state: dict[str, Any] | None = None):
        import torch

        self.parameters = list(named_parameters)
        self.learning_rate, self.beta1, self.beta2, self.epsilon = learning_rate, 0.5, 0.999, 1e-8
        self.m, self.v = {}, {}
        for name, parameter in self.parameters:
            self.m[name] = state[f"m.{name}"].to(parameter.device).clone() if state else torch.zeros_like(parameter)
            self.v[name] = state[f"v.{name}"].to(parameter.device).clone() if state else torch.zeros_like(parameter)
        self.beta1_power = float(state["beta1_power"][0]) if state else self.beta1
        self.beta2_power = float(state["beta2_power"][0]) if state else self.beta2
        self.global_step = int(state["global_step"][0]) if state else 0

    def zero_grad(self) -> None:
        for _, parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        import torch

        rate = self.learning_rate * math.sqrt(1.0 - self.beta2_power) / (1.0 - self.beta1_power)
        with torch.no_grad():
            for name, parameter in self.parameters:
                gradient = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                self.m[name].mul_(self.beta1).add_(gradient, alpha=1.0 - self.beta1)
                self.v[name].mul_(self.beta2).addcmul_(gradient, gradient, value=1.0 - self.beta2)
                parameter.sub_(rate * self.m[name] / (self.v[name].sqrt() + self.epsilon))
        self.beta1_power *= self.beta1
        self.beta2_power *= self.beta2
        self.global_step += 1

    def state(self) -> dict[str, Any]:
        import torch

        result = {"beta1_power": torch.tensor([self.beta1_power]), "beta2_power": torch.tensor([self.beta2_power]),
                  "global_step": torch.tensor([self.global_step], dtype=torch.int64)}
        for name, _ in self.parameters:
            result[f"m.{name}"] = self.m[name].detach().float().cpu()
            result[f"v.{name}"] = self.v[name].detach().float().cpu()
        return result


def load_state(model: Any, state: dict[str, Any]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"NSynth state mismatch: missing {missing[:6]}, unexpected {unexpected[:6]}")


def read_checkpoint(prefix: Path, wanted=lambda name: True) -> dict[str, Any]:
    from arrietty.training.musicvae_runtime import read_checkpoint as read_tensorflow_checkpoint

    return read_tensorflow_checkpoint(prefix, wanted)
