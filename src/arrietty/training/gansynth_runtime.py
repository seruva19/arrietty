"""GANSynth restated in PyTorch, with a TensorFlow-free reader for the released checkpoints.

Upstream is `magenta/models/gansynth` (TensorFlow 1 graph code: `lib/networks.py`, `lib/layers.py`,
`lib/network_functions.py`, `lib/model.py`, `lib/train_util.py`, `lib/specgrams_helper.py`, `lib/spectral_ops.py`,
`lib/data_normalizer.py`, with the losses of `tensorflow_gan` 2.1). The released checkpoints are the paper's best
configuration, `configs/mel_prog_hires.py` (their `experiment.json` repeats it): a progressive GAN over 4 s of 16 kHz
audio represented as a 128 x 1024 mel log-magnitude + mel instantaneous-frequency image, generator and discriminator
of 7 blocks, trained through all 13 progressive stages to 11,000,000 images, so the stored `global_step` puts
`progress` at its maximum (6.0) and only the full-resolution output and input paths carry weight.

What the TensorFlow graph computes, restated:

* Every convolution and dense layer is `custom_conv2d` / `custom_dense` with the equalised learning rate trick: the
  stored kernel is multiplied at run time by `sqrt(2 / ((1 + slope^2) fan_in))` (slope 0 for the hidden convolutions,
  1 for `to_rgb` and the dense heads), then the bias is added.
* Generator: z (256) and a one-hot pitch (61, MIDI 24..84) concatenated, pixel-normalised as a 1 x 1 image, zero-padded
  to 3 x 31 and a VALID 2 x 16 convolution to 2 x 16 x 256; every block is nearest-neighbour 2x upscaling and two 3 x 3
  convolutions, each followed by leaky ReLU (0.2) then pixel norm; `to_rgb` is a 1 x 1 convolution to 2 channels with
  tanh. Block outputs are blended by `progress`; the result is denormalised, (x - b) / a with a = (0.0661371661726,
  0.8), b = (0.113718730221, 0).
* Discriminator: the input is normalised, clip(a x + b, -1, 1); `from_rgb` (1 x 1, leaky ReLU), per block two 3 x 3
  convolutions and 2x average pooling; the last block appends the minibatch standard deviation (one scalar for the
  whole batch: the mean over positions and channels of sqrt(population variance over the batch + 1e-6)) as a
  channel, a 3 x 3 and a VALID 2 x 16 convolution; `logits` is a dense layer to 1 (the Wasserstein score) and
  `classification_logits` a dense layer to 61 (the auxiliary pitch classifier) on the same features.
* Spectrograms (`SpecgramsHelper`, 2048-sample Hann frames, hop 512, 3072 samples of padding in front, DC bin dropped):
  log(|STFT| + 1e-6) and instantaneous frequency (unwrapped phase difference over time / pi), both warped to 1024 mel
  bins by upstream's own mel matrix (minimum band width 1.5 bins): log(|X|^2 M + 1e-6) and the frequency derivative of
  (cumulative phase) M. The inverse uses the matrix's normalised transpose, integrates the frequency back to phase
  and runs `tf.signal.inverse_stft` (the `irfft` convention and the window-sum normalised Hann window).

The corresponding TensorFlow architecture and conversion contract are documented in vendor/GANSynth/UPSTREAM_NOTICE.md.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16_000
AUDIO_LENGTH = 64_000
N_FFT, HOP = 2048, 512
TIME_FRAMES, FREQ_BINS = 128, 1024
PAD_LEFT = HOP * (TIME_FRAMES - 1) + N_FFT - AUDIO_LENGTH  # 3072: all STFT padding goes in front
MIN_PITCH, MAX_PITCH = 24, 84
NUM_PITCHES = MAX_PITCH - MIN_PITCH + 1  # 61
LATENT_SIZE = 256
NUM_BLOCKS = 7
START_H, START_W = 2, 16
FINAL_PROGRESS = float(NUM_BLOCKS - 1)
MAG_A, MAG_B, P_A, P_B = 0.0661371661726, 0.113718730221, 0.8, 0.0  # specgrams_prespecified_normalizer
LOG_EPS = 1.0e-6
PIXEL_NORM_EPS = 1.0e-8
LEAKY_SLOPE = 0.2

# datasets.NSynthTfdsDataset.get_pitch_counts: the GANSynth subset's pitch histogram, which generator labels are drawn from
PITCH_COUNTS = {
    24: 551, 25: 545, 26: 561, 27: 550, 28: 549, 29: 578, 30: 547, 31: 628, 32: 626, 33: 630, 34: 670, 35: 668, 36: 751,
    37: 768, 38: 788, 39: 801, 40: 821, 41: 871, 42: 873, 43: 860, 44: 873, 45: 844, 46: 883, 47: 865, 48: 1058, 49: 1036,
    50: 1094, 51: 1065, 52: 1186, 53: 1200, 54: 1187, 55: 1346, 56: 1273, 57: 1320, 58: 1263, 59: 1283, 60: 1349,
    61: 1285, 62: 1281, 63: 1332, 64: 1286, 65: 1301, 66: 1220, 67: 1300, 68: 1209, 69: 1257, 70: 1288, 71: 1223,
    72: 1258, 73: 1183, 74: 1178, 75: 1125, 76: 1171, 77: 1089, 78: 1024, 79: 1081, 80: 966, 81: 1043, 82: 991, 83: 959,
    84: 977,
}


@dataclass(frozen=True, slots=True)
class Hparams:
    """`configs/mel_prog_hires.py` + `model.set_flags` defaults, as the released `experiment.json` records them."""

    generator_learning_rate: float = 8e-4
    discriminator_learning_rate: float = 8e-4
    adam_beta1: float = 0.0
    adam_beta2: float = 0.99
    adam_epsilon: float = 1e-8  # tf.train.AdamOptimizer default
    gradient_penalty_weight: float = 10.0
    gradient_penalty_target: float = 1.0
    real_score_penalty_weight: float = 0.001
    generator_ac_loss_weight: float = 10.0
    discriminator_ac_loss_weight: float = 10.0
    ema_decay: float = 0.999
    batch_size: int = 8
    fmap_base: int = 4096
    fmap_decay: float = 1.0
    fmap_max: int = 256


HPARAMS = Hparams()


def num_filters(block_id: int, hp: Hparams = HPARAMS) -> int:
    return int(min(hp.fmap_base / math.pow(2.0, block_id * hp.fmap_decay), hp.fmap_max))


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow tensor-bundle reader (checkpoint V2). The GANSynth index is written by TensorFlow 1.x with Snappy-compressed
# table blocks, so the reader carries a Snappy decoder. No TensorFlow needed.

_TABLE_MAGIC = 0xDB4775248B80FB57
_DTYPES = {1: "<f4", 2: "<f8", 3: "<i4", 9: "<i8"}


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def snappy_decompress(buf: bytes) -> bytes:
    """A raw Snappy block (the format LevelDB tables use for compressed blocks)."""
    expected, pos = _varint(buf, 0)
    out = bytearray()
    while pos < len(buf):
        tag = buf[pos]
        pos += 1
        kind = tag & 3
        if kind == 0:  # literal
            length = tag >> 2
            if length >= 60:
                extra = length - 59
                length = int.from_bytes(buf[pos:pos + extra], "little")
                pos += extra
            length += 1
            out += buf[pos:pos + length]
            pos += length
            continue
        if kind == 1:
            length, offset = ((tag >> 2) & 7) + 4, ((tag >> 5) << 8) | buf[pos]
            pos += 1
        elif kind == 2:
            length, offset = (tag >> 2) + 1, int.from_bytes(buf[pos:pos + 2], "little")
            pos += 2
        else:
            length, offset = (tag >> 2) + 1, int.from_bytes(buf[pos:pos + 4], "little")
            pos += 4
        if offset <= 0 or offset > len(out):
            raise ValueError("corrupt Snappy block")
        for _ in range(length):  # copies may overlap their own output
            out.append(out[-offset])
    if len(out) != expected:
        raise ValueError(f"Snappy block decoded to {len(out)} bytes, header says {expected}")
    return bytes(out)


def _block_entries(block: bytes):
    (restarts,) = struct.unpack_from("<I", block, len(block) - 4)
    limit = len(block) - 4 - 4 * restarts
    pos, key = 0, b""
    while pos < limit:
        shared, pos = _varint(block, pos)
        unshared, pos = _varint(block, pos)
        length, pos = _varint(block, pos)
        key = key[:shared] + block[pos:pos + unshared]
        pos += unshared
        yield key, block[pos:pos + length]
        pos += length


def _read_block(data: bytes, offset: int, size: int) -> bytes:
    kind = data[offset + size]
    if kind == 0:
        return data[offset:offset + size]
    if kind == 1:
        return snappy_decompress(data[offset:offset + size])
    raise ValueError(f"unsupported checkpoint index block compression {kind}")


def _proto_fields(buf: bytes):
    pos = 0
    while pos < len(buf):
        tag, pos = _varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 2:
            length, pos = _varint(buf, pos)
            value, pos = buf[pos:pos + length], pos + length
        elif wire == 5:
            value, pos = struct.unpack_from("<I", buf, pos)[0], pos + 4
        elif wire == 1:
            value, pos = struct.unpack_from("<Q", buf, pos)[0], pos + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, value


def read_checkpoint_index(prefix: Path) -> dict[str, dict[str, Any]]:
    """Tensor name -> {dtype, shape, shard, offset, size} from `<prefix>.index`."""
    data = Path(f"{prefix}.index").read_bytes()
    footer = data[-48:]
    if struct.unpack("<Q", footer[-8:])[0] != _TABLE_MAGIC:
        raise ValueError(f"{prefix}.index is not a TensorFlow checkpoint index")
    pos = 0
    _, pos = _varint(footer, pos)
    _, pos = _varint(footer, pos)  # metaindex handle (unused)
    index_offset, pos = _varint(footer, pos)
    index_size, pos = _varint(footer, pos)
    entries: dict[str, dict[str, Any]] = {}
    for _, handle in _block_entries(_read_block(data, index_offset, index_size)):
        offset, p = _varint(handle, 0)
        size, _ = _varint(handle, p)
        for key, value in _block_entries(_read_block(data, offset, size)):
            if not key:  # the BundleHeaderProto
                continue
            entry = {"dtype": 0, "shape": [], "shard": 0, "offset": 0, "size": 0}
            for field, item in _proto_fields(value):
                if field == 1:
                    entry["dtype"] = item
                elif field == 2:
                    for sub, dim in _proto_fields(item):
                        if sub == 2:
                            entry["shape"].append(dict(_proto_fields(dim)).get(1, 0))
                elif field == 3:
                    entry["shard"] = item
                elif field == 4:
                    entry["offset"] = item
                elif field == 5:
                    entry["size"] = item
            entries[key.decode()] = entry
    return entries


def read_checkpoint(prefix: Path, wanted=lambda name: True) -> dict[str, Any]:
    """The tensors of a single-shard TensorFlow V2 checkpoint whose names pass `wanted`, as numpy arrays."""
    import numpy as np

    index = read_checkpoint_index(prefix)
    out = {}
    with open(f"{prefix}.data-00000-of-00001", "rb") as handle:
        for name, entry in sorted(index.items()):
            if not wanted(name):
                continue
            if entry["shard"] != 0 or entry["dtype"] not in _DTYPES:
                raise ValueError(f"{name}: unsupported shard {entry['shard']} or dtype {entry['dtype']}")
            handle.seek(entry["offset"])
            raw = handle.read(entry["size"])
            out[name] = np.frombuffer(raw, dtype=_DTYPES[entry["dtype"]]).reshape(entry["shape"]).copy()
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The networks

def he_scale(fan_in: int, slope: float) -> float:
    """layers.he_initializer_scale."""
    return math.sqrt(2.0 / ((1.0 + slope ** 2) * fan_in))


def _modules():
    import torch
    import torch.nn.functional as F
    from torch import nn

    def pixel_norm(x):
        return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + PIXEL_NORM_EPS)

    def upscale(x, scale: int):
        return x if scale == 1 else x.repeat_interleave(scale, dim=2).repeat_interleave(scale, dim=3)

    def downscale(x, scale: int):
        return x if scale == 1 else F.avg_pool2d(x, scale)

    class WSConv(nn.Module):
        """layers.custom_conv2d: kernel x he_scale, then bias; SAME (stride 1) or VALID."""

        def __init__(self, cin: int, cout: int, kernel: tuple[int, int], slope: float, padding: str = "same"):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(cout, cin, *kernel))
            self.bias = nn.Parameter(torch.zeros(cout))
            self.scale = he_scale(kernel[0] * kernel[1] * cin, slope)
            self.padding = padding

        def forward(self, x):
            if self.padding == "same":
                kh, kw = self.weight.shape[2:]
                x = F.pad(x, ((kw - 1) // 2, kw // 2, (kh - 1) // 2, kh // 2))
            return F.conv2d(x, self.weight) * self.scale + self.bias[None, :, None, None]

    class WSDense(nn.Module):
        """layers.custom_dense (he slope 1)."""

        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(cout, cin))
            self.bias = nn.Parameter(torch.zeros(cout))
            self.scale = he_scale(cin, 1.0)

        def forward(self, x):
            return F.linear(x, self.weight) * self.scale + self.bias

    def act_g(x):
        return pixel_norm(F.leaky_relu(x, LEAKY_SLOPE))

    def act_d(x):
        return F.leaky_relu(x, LEAKY_SLOPE)

    def generator_alpha(block_id: int, progress: float) -> float:
        return max(0.0, min(progress - (block_id - 2), block_id - progress))

    def discriminator_alpha(block_id: int, progress: float) -> float:
        return min(max(block_id - progress, 0.0), 1.0)

    class GeneratorBlock(nn.Module):
        def __init__(self, block_id: int):
            super().__init__()
            filters = num_filters(block_id)
            if block_id == 1:
                self.conv0 = WSConv(LATENT_SIZE + NUM_PITCHES, filters, (START_H, START_W), 0.0, "valid")
            else:
                self.conv0 = WSConv(num_filters(block_id - 1), filters, (3, 3), 0.0)
            self.conv1 = WSConv(filters, filters, (3, 3), 0.0)
            self.to_rgb = WSConv(filters, 2, (1, 1), 1.0)

    class Generator(nn.Module):
        """networks.generator + network_functions.generator_fn_specgram: (z, one-hot pitch) -> mel specgram (B, 2, 128, 1024)."""

        def __init__(self, progress: float = FINAL_PROGRESS):
            super().__init__()
            self.blocks = nn.ModuleList([GeneratorBlock(b) for b in range(1, NUM_BLOCKS + 1)])
            self.progress = progress
            self.register_buffer("norm_a", torch.tensor([MAG_A, P_A]).view(1, 2, 1, 1), persistent=False)
            self.register_buffer("norm_b", torch.tensor([MAG_B, P_B]).view(1, 2, 1, 1), persistent=False)

        def forward(self, z, one_hot):
            x = torch.cat([z, one_hot], dim=1)[:, :, None, None]
            x = pixel_norm(x)
            x = F.pad(x, (START_W - 1, START_W - 1, START_H - 1, START_H - 1))
            out = None
            for index, block in enumerate(self.blocks):
                block_id = index + 1
                if block_id > 1:
                    x = upscale(x, 2)
                x = act_g(block.conv0(x))
                x = act_g(block.conv1(x))
                alpha = generator_alpha(block_id, self.progress)
                if alpha > 0.0:
                    lod = upscale(torch.tanh(block.to_rgb(x)), 2 ** (NUM_BLOCKS - block_id))
                    out = lod * alpha if out is None else out + lod * alpha
                elif block_id > self.progress + 1:
                    break
            return (out - self.norm_b) / self.norm_a

    class DiscriminatorBlock(nn.Module):
        def __init__(self, block_id: int):
            super().__init__()
            self.from_rgb = WSConv(2, num_filters(block_id), (1, 1), 0.0)
            if block_id == 1:
                self.conv0 = WSConv(num_filters(1) + 1, num_filters(1), (3, 3), 0.0)
                self.conv1 = WSConv(num_filters(1), num_filters(0), (START_H, START_W), 0.0, "valid")
                self.logits = WSDense(num_filters(0), 1)
            else:
                self.conv0 = WSConv(num_filters(block_id), num_filters(block_id), (3, 3), 0.0)
                self.conv1 = WSConv(num_filters(block_id), num_filters(block_id - 1), (3, 3), 0.0)

    class Discriminator(nn.Module):
        """networks.discriminator + discriminator_fn_specgram: mel specgram -> (score (B, 1), pitch logits (B, 61))."""

        def __init__(self, progress: float = FINAL_PROGRESS):
            super().__init__()
            self.blocks = nn.ModuleList([DiscriminatorBlock(b) for b in range(1, NUM_BLOCKS + 1)])
            self.classification_logits = WSDense(num_filters(0), NUM_PITCHES)
            self.progress = progress
            self.register_buffer("norm_a", torch.tensor([MAG_A, P_A]).view(1, 2, 1, 1), persistent=False)
            self.register_buffer("norm_b", torch.tensor([MAG_B, P_B]).view(1, 2, 1, 1), persistent=False)

        def forward(self, images):
            x0 = torch.clamp(self.norm_a * images + self.norm_b, -1.0, 1.0)

            def from_rgb(block_id):
                block = self.blocks[block_id - 1]
                return act_d(block.from_rgb(downscale(x0, 2 ** (NUM_BLOCKS - block_id))))

            x = from_rgb(NUM_BLOCKS)
            for block_id in range(NUM_BLOCKS, 1, -1):
                block = self.blocks[block_id - 1]
                x = act_d(block.conv0(x))
                x = act_d(block.conv1(x))
                x = downscale(x, 2)
                alpha = discriminator_alpha(block_id - 1, self.progress)
                if alpha > 0.0:
                    x = alpha * from_rgb(block_id - 1) + (1.0 - alpha) * x
            block = self.blocks[0]
            # tf.nn.moments uses stop_gradient(mean) in its squared-difference
            # variance path. Values and first derivatives are unchanged, but
            # matching that Hessian matters for the outer WGAN-GP gradient.
            stddev = minibatch_stddev(x)
            x = torch.cat([x, stddev.expand(x.shape[0], 1, x.shape[2], x.shape[3])], dim=1)
            x = act_d(block.conv0(x))
            x = act_d(block.conv1(x))
            features = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
            return block.logits(features), self.classification_logits(features)

    return Generator, Discriminator


def minibatch_stddev(x):
    """Scalar minibatch statistic with TensorFlow `tf.nn.moments`' second-order semantics."""
    import torch

    mean = x.mean(dim=0, keepdim=True)
    variance = torch.mean((x - mean.detach()) ** 2, dim=0)
    return torch.mean(torch.sqrt(variance + 1e-6))


def build_generator(progress: float = FINAL_PROGRESS):
    return _modules()[0](progress)


def build_discriminator(progress: float = FINAL_PROGRESS):
    return _modules()[1](progress)


def pitch_one_hot(pitches, device=None):
    """MIDI pitches (24..84) -> one-hot labels in upstream's sorted-pitch order."""
    import torch

    index = torch.as_tensor([int(p) - MIN_PITCH for p in pitches], dtype=torch.long, device=device)
    if bool(((index < 0) | (index >= NUM_PITCHES)).any()):
        raise ValueError(f"GANSynth pitches must be within MIDI {MIN_PITCH}..{MAX_PITCH}")
    return torch.nn.functional.one_hot(index, NUM_PITCHES).float()


def sample_generator_pitches(batch: int, generator=None) -> list[int]:
    """datasets.provide_one_hot_labels: pitches drawn in proportion to the GANSynth subset's pitch counts."""
    import torch

    counts = torch.tensor([PITCH_COUNTS[p] for p in range(MIN_PITCH, MAX_PITCH + 1)], dtype=torch.float64)
    draws = torch.multinomial(counts / counts.sum(), batch, replacement=True, generator=generator)
    return [int(i) + MIN_PITCH for i in draws]


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow names -> the two state dicts

GEN_PREFIX = "Generator/progressive_gan_generator/"
DIS_PREFIX = "Discriminator/progressive_gan_discriminator/"
CLS_PREFIX = "Discriminator/discriminator_cond/classification_logits/"


def _torch_layout(array):
    import numpy as np
    import torch

    if array.ndim == 4:  # [kh, kw, in, out] -> [out, in, kh, kw]
        return torch.from_numpy(np.ascontiguousarray(array.transpose(3, 2, 0, 1)))
    if array.ndim == 2:  # dense [in, out] -> [out, in]
        return torch.from_numpy(np.ascontiguousarray(array.T))
    return torch.from_numpy(np.ascontiguousarray(array))


def tf_names() -> dict[str, dict[str, str]]:
    """{"generator"|"discriminator": {torch name: TF variable name}} for every parameter."""
    gen, dis = {}, {}
    for block_id in range(1, NUM_BLOCKS + 1):
        g, d = f"{GEN_PREFIX}progressive_gan_block_{block_id}/", f"{DIS_PREFIX}progressive_gan_block_{block_id}/"
        layers = ["conv0", "conv1", "to_rgb"]
        for layer in layers:
            gen[f"blocks.{block_id - 1}.{layer}.weight"] = f"{g}{layer}/conv2d/kernel"
            gen[f"blocks.{block_id - 1}.{layer}.bias"] = f"{g}{layer}/bias"
        for layer in ["from_rgb", "conv0", "conv1"]:
            dis[f"blocks.{block_id - 1}.{layer}.weight"] = f"{d}{layer}/conv2d/kernel"
            dis[f"blocks.{block_id - 1}.{layer}.bias"] = f"{d}{layer}/bias"
    dis["blocks.0.logits.weight"] = f"{DIS_PREFIX}progressive_gan_block_1/logits/dense/kernel"
    dis["blocks.0.logits.bias"] = f"{DIS_PREFIX}progressive_gan_block_1/logits/bias"
    dis["classification_logits.weight"] = f"{CLS_PREFIX}dense/kernel"
    dis["classification_logits.bias"] = f"{CLS_PREFIX}bias"
    return {"generator": gen, "discriminator": dis}


EMA_SUFFIX = "/ExponentialMovingAverage"
ADAM_PREFIX = "progressive_gan_train_ops/"
GLOBAL_STEP, TRAIN_TIME = "global_step", "Variable"
POWERS = {f"{net}.beta{k}_power": f"progressive_gan_train_ops/{net}_train/beta{k}_power"
          for net in ("generator", "discriminator") for k in (1, 2)}


def convert_checkpoint(weights: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every tensor of the release -> {generator, generator_ema, discriminator, optimizer} state dicts.

    Raises when a checkpoint tensor is left unmapped or a parameter has no tensor, so nothing is silently dropped."""
    import torch

    remaining = dict(weights)
    names = tf_names()
    out: dict[str, dict[str, Any]] = {"generator": {}, "generator_ema": {}, "discriminator": {}, "optimizer": {}}

    def take(name):
        if name not in remaining:
            raise KeyError(f"checkpoint tensor missing: {name}")
        return remaining.pop(name)

    for net, mapping in names.items():
        for key, tf_name in mapping.items():
            out[net][key] = _torch_layout(take(tf_name))
            out["optimizer"][f"{net}.m.{key}"] = _torch_layout(take(f"{ADAM_PREFIX}{tf_name}/Adam"))
            out["optimizer"][f"{net}.v.{key}"] = _torch_layout(take(f"{ADAM_PREFIX}{tf_name}/Adam_1"))
            if net == "generator":
                out["generator_ema"][key] = _torch_layout(take(tf_name + EMA_SUFFIX))
    for key, tf_name in POWERS.items():
        out["optimizer"][key] = torch.tensor([float(take(tf_name))], dtype=torch.float32)
    out["optimizer"]["global_step"] = torch.tensor([int(take(GLOBAL_STEP))], dtype=torch.int64)
    out["optimizer"]["train_time"] = torch.tensor([float(take(TRAIN_TIME))], dtype=torch.float32)
    if remaining:
        raise KeyError(f"unmapped checkpoint tensors: {sorted(remaining)[:6]}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Spectral path (specgrams_helper.SpecgramsHelper with spec_shape (128, 1024), overlap 0.75, mel_downscale 1)

def mel_to_hertz(mel):
    import numpy as np

    return 700.0 * (np.exp(np.asarray(mel) / 1127.0) - 1.0)


def hertz_to_mel(hertz):
    import numpy as np

    return 1127.0 * np.log(1.0 + np.asarray(hertz) / 700.0)


def linear_to_mel_weight_matrix(num_mel_bins=FREQ_BINS, num_spectrogram_bins=FREQ_BINS, sample_rate=SAMPLE_RATE,
                                lower_edge_hertz=0.0, upper_edge_hertz=SAMPLE_RATE / 2.0):
    """spectral_ops.linear_to_mel_weight_matrix, float64, [spectrogram bins, mel bins]."""
    import numpy as np

    bands_to_zero = 1
    nyquist_hertz = sample_rate / 2.0
    linear_frequencies = np.linspace(0.0, nyquist_hertz, num_spectrogram_bins)[bands_to_zero:, np.newaxis]
    band_edges_mel = np.linspace(hertz_to_mel(lower_edge_hertz), hertz_to_mel(upper_edge_hertz), num_mel_bins + 2)
    lower_edge_mel = band_edges_mel[0:-2]
    center_mel = band_edges_mel[1:-1]
    upper_edge_mel = band_edges_mel[2:]
    freq_res = nyquist_hertz / float(num_spectrogram_bins)
    freq_th = 1.5 * freq_res
    for i in range(0, num_mel_bins):
        center_hz = mel_to_hertz(center_mel[i])
        lower_hz = mel_to_hertz(lower_edge_mel[i])
        upper_hz = mel_to_hertz(upper_edge_mel[i])
        if upper_hz - lower_hz < freq_th:
            rhs = 0.5 * freq_th / (center_hz + 700.0)
            dm = 1127.0 * np.log(rhs + np.sqrt(1.0 + rhs ** 2))
            lower_edge_mel[i] = center_mel[i] - dm
            upper_edge_mel[i] = center_mel[i] + dm
    lower_edge_hz = mel_to_hertz(lower_edge_mel)[np.newaxis, :]
    center_hz = mel_to_hertz(center_mel)[np.newaxis, :]
    upper_edge_hz = mel_to_hertz(upper_edge_mel)[np.newaxis, :]
    lower_slopes = (linear_frequencies - lower_edge_hz) / (center_hz - lower_edge_hz)
    upper_slopes = (upper_edge_hz - linear_frequencies) / (upper_edge_hz - center_hz)
    mel_weights_matrix = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    return np.pad(mel_weights_matrix, [[bands_to_zero, 0], [0, 0]], "constant")


def mel_to_linear_matrix():
    """SpecgramsHelper._mel_to_linear_matrix: the transpose normalised by the column sums of M M^T."""
    import numpy as np

    m = linear_to_mel_weight_matrix()
    m_t = np.transpose(m)
    p = np.matmul(m, m_t)
    d = [1.0 / x if np.abs(x) > 1.0e-8 else x for x in np.sum(p, axis=0)]
    return np.matmul(m_t, np.diag(d))


_MATRICES: dict[Any, Any] = {}


def _matrix(kind: str, device, dtype):
    import torch

    key = (kind, str(device), dtype)
    if key not in _MATRICES:
        array = linear_to_mel_weight_matrix() if kind == "l2mel" else mel_to_linear_matrix()
        _MATRICES[key] = torch.tensor(array.astype("float32"), device=device, dtype=dtype)  # tf.to_float
    return _MATRICES[key]


def _diff(x, dim: int):
    return x.narrow(dim, 1, x.shape[dim] - 1) - x.narrow(dim, 0, x.shape[dim] - 1)


def unwrap(p, dim: int):
    """spectral_ops.unwrap, literally: every step's correction is kept (upstream computes the |dd| < pi mask and never uses it)."""
    import torch

    pi = torch.tensor(math.pi, dtype=p.dtype, device=p.device)
    dd = _diff(p, dim)
    ddmod = torch.remainder(dd + pi, 2.0 * pi) - pi
    idx = (ddmod == -pi) & (dd > 0)
    ddmod = torch.where(idx, torch.ones_like(ddmod) * pi, ddmod)
    ph_correct = ddmod - dd
    ph_cumsum = torch.cumsum(ph_correct, dim=dim)
    shape = list(p.shape)
    shape[dim] = 1
    ph_cumsum = torch.cat([torch.zeros(shape, dtype=p.dtype, device=p.device), ph_cumsum], dim=dim)
    return p + ph_cumsum


def instantaneous_frequency(phase_angle, dim: int):
    """spectral_ops.instantaneous_frequency (use_unwrap=True): [first phase, diff(unwrap(phase))] / pi."""
    import torch

    dphase = _diff(unwrap(phase_angle, dim), dim)
    return torch.cat([phase_angle.narrow(dim, 0, 1), dphase], dim=dim) / math.pi


def _window(device):
    import torch

    return torch.hann_window(N_FFT, periodic=True, device=device, dtype=torch.float32)


def waves_to_stfts(waves):
    """(B, 64000) float32 -> complex (B, 128, 1024): 3072 samples of front padding, frames without centring, DC dropped."""
    import torch
    import torch.nn.functional as F

    padded = F.pad(waves, (PAD_LEFT, 0))
    frames = padded.unfold(-1, N_FFT, HOP) * _window(waves.device)
    return torch.fft.rfft(frames, dim=-1)[..., 1:]


def stfts_to_waves(stfts):
    """tf.signal.inverse_stft with inverse_stft_window_fn, after restoring a zero DC bin; (B, 128, 1024) -> (B, 64000)."""
    import torch
    import torch.nn.functional as F

    full = F.pad(stfts, (1, 0))  # DC in front, no Nyquist padding: 1025 bins
    spectrum = torch.cat([full, full[..., 1:N_FFT // 2].flip(-1).conj()], dim=-1)
    frames = torch.fft.ifft(spectrum, dim=-1).real
    window = _window(stfts.device)
    overlaps = -(-N_FFT // HOP)
    denom = F.pad(window.square(), (0, overlaps * HOP - N_FFT)).reshape(overlaps, HOP).sum(0, keepdim=True)
    frames = frames * (window / denom.repeat(overlaps, 1).reshape(-1)[:N_FFT])
    batch, count = frames.shape[0], frames.shape[1]
    length = (count - 1) * HOP + N_FFT
    waves = F.fold(frames.transpose(1, 2), output_size=(1, length), kernel_size=(1, N_FFT), stride=(1, HOP))
    return waves.reshape(batch, length)[:, PAD_LEFT:]


def waves_to_melspecgrams(waves):
    """DataMelHelper.waves_to_data: (B, 64000) -> (B, 2, 128, 1024) mel log |X|^2 and mel instantaneous frequency."""
    import torch

    stfts = waves_to_stfts(waves.float())
    logmag = torch.log(stfts.abs() + LOG_EPS)
    p = instantaneous_frequency(torch.angle(stfts), dim=1)
    mag2 = torch.exp(2.0 * logmag)
    phase_angle = torch.cumsum(p * math.pi, dim=1)
    l2mel = _matrix("l2mel", waves.device, torch.float32)
    logmelmag2 = torch.log(mag2 @ l2mel + LOG_EPS)
    mel_p = instantaneous_frequency(phase_angle @ l2mel, dim=1)
    return torch.stack([logmelmag2, mel_p], dim=1)


def melspecgrams_to_waves(melspecgrams):
    """DataMelHelper.data_to_waves: (B, 2, 128, 1024) -> (B, 64000)."""
    import torch

    data = melspecgrams.float()
    logmelmag2, mel_p = data[:, 0], data[:, 1]
    mel2l = _matrix("mel2l", data.device, torch.float32)
    mag2 = torch.exp(logmelmag2) @ mel2l
    logmag = 0.5 * torch.log(mag2 + LOG_EPS)
    mel_phase_angle = torch.cumsum(mel_p * math.pi, dim=1)
    p = instantaneous_frequency(mel_phase_angle @ mel2l, dim=1)
    mag = torch.exp(logmag)
    phase_angle = torch.cumsum(p * math.pi, dim=1)
    stfts = torch.complex(mag, torch.zeros_like(mag)) * torch.complex(torch.cos(phase_angle), torch.sin(phase_angle))
    return stfts_to_waves(stfts)


def crop_or_pad(wave, length: int = AUDIO_LENGTH):
    """spectral_ops.crop_or_pad for one mono wave: the larger half of any padding in front, then the first `length` samples."""
    import numpy as np

    wave = np.asarray(wave, dtype=np.float32)
    pad = max(0, length - wave.shape[0])
    right = int(pad / 2.0)
    left = pad - right
    return np.pad(wave, (left, right))[:length]


# ---------------------------------------------------------------------------------------------------------------------
# Losses (train_util.define_loss, model.Model._compute_ac_loss, tensorflow_gan's Wasserstein losses and penalty)

def discriminator_loss(discriminator, real, real_one_hot, fake, alpha, hp: Hparams = HPARAMS) -> tuple[Any, dict[str, Any]]:
    """mean D(fake) - mean D(real) + gp_weight mean((|grad D(interp)| / target - 1)^2)
    + real_score_penalty_weight mean(D(real)^2) + ac_weight CE(classifier(real), real labels).

    Each call of the discriminator sees one homogeneous batch (real, fake, interpolates), as upstream's separate graph
    calls do, so the minibatch standard deviation feature matches."""
    import torch
    import torch.nn.functional as F

    fake = fake.detach()
    real_score, real_class = discriminator(real)
    fake_score, _ = discriminator(fake)
    interpolates = (real + alpha * (fake - real)).detach().requires_grad_(True)
    interp_score, _ = discriminator(interpolates)
    gradients = torch.autograd.grad(interp_score.sum(), interpolates, create_graph=True)[0]
    slopes = torch.sqrt(gradients.square().sum(dim=(1, 2, 3)))
    penalty = torch.mean((slopes / hp.gradient_penalty_target - 1.0) ** 2)
    wasserstein = fake_score.mean() - real_score.mean()
    real_score_penalty = torch.mean(real_score ** 2)
    ac = F.cross_entropy(real_class, real_one_hot.argmax(-1))
    loss = (wasserstein + hp.gradient_penalty_weight * penalty + hp.real_score_penalty_weight * real_score_penalty
            + hp.discriminator_ac_loss_weight * ac)
    return loss, {"d_wasserstein": wasserstein.detach(), "gradient_penalty": penalty.detach(),
                  "real_score_penalty": real_score_penalty.detach(), "real_ac_loss": ac.detach(),
                  "real_score": real_score.detach().mean(), "fake_score_d": fake_score.detach().mean()}


def generator_loss(discriminator, fake, fake_one_hot, hp: Hparams = HPARAMS) -> tuple[Any, dict[str, Any]]:
    """-mean D(fake) + ac_weight CE(classifier(fake), requested labels)."""
    import torch.nn.functional as F

    fake_score, fake_class = discriminator(fake)
    ac = F.cross_entropy(fake_class, fake_one_hot.argmax(-1))
    wasserstein = -fake_score.mean()
    return wasserstein + hp.generator_ac_loss_weight * ac, {"g_wasserstein": wasserstein.detach(), "fake_ac_loss": ac.detach(),
                                                            "fake_score": fake_score.detach().mean()}


class TFAdam:
    """`tf.train.AdamOptimizer` (TF1) over named parameters with the release's slots and beta powers.

    lr_t = lr sqrt(1 - beta2_power) / (1 - beta1_power); m = b1 m + (1 - b1) g; v = b2 v + (1 - b2) g^2;
    w -= lr_t m / (sqrt(v) + eps); then beta powers *= beta. A parameter the loss does not reach (the blended-out
    progressive paths) gets a zero gradient, as TensorFlow gives it, so its slots decay exactly as upstream's."""

    def __init__(self, named_params, lr: float, beta1: float, beta2: float, epsilon: float, *, state=None, prefix: str = ""):
        import torch

        self.params = list(named_params)
        self.lr, self.beta1, self.beta2, self.epsilon = lr, beta1, beta2, epsilon
        self.m, self.v = {}, {}
        for name, param in self.params:
            if state is not None:
                self.m[name] = state[f"{prefix}.m.{name}"].to(param.device, param.dtype).clone()
                self.v[name] = state[f"{prefix}.v.{name}"].to(param.device, param.dtype).clone()
            else:
                self.m[name], self.v[name] = torch.zeros_like(param), torch.zeros_like(param)
        self.beta1_power = float(state[f"{prefix}.beta1_power"][0]) if state is not None else beta1
        self.beta2_power = float(state[f"{prefix}.beta2_power"][0]) if state is not None else beta2

    def step(self) -> None:
        import torch

        lr_t = self.lr * math.sqrt(1.0 - self.beta2_power) / (1.0 - self.beta1_power)
        with torch.no_grad():
            for name, param in self.params:
                grad = param.grad if param.grad is not None else torch.zeros_like(param)
                m, v = self.m[name], self.v[name]
                m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                param.sub_(lr_t * m / (v.sqrt() + self.epsilon))
        self.beta1_power *= self.beta1
        self.beta2_power *= self.beta2

    def zero_grad(self) -> None:
        for _, param in self.params:
            param.grad = None

    def state(self, prefix: str) -> dict[str, Any]:
        import torch

        out = {f"{prefix}.beta1_power": torch.tensor([self.beta1_power], dtype=torch.float32),
               f"{prefix}.beta2_power": torch.tensor([self.beta2_power], dtype=torch.float32)}
        for name, _ in self.params:
            out[f"{prefix}.m.{name}"] = self.m[name].detach().float().cpu()
            out[f"{prefix}.v.{name}"] = self.v[name].detach().float().cpu()
        return out


class GeneratorEMA:
    """tf.train.ExponentialMovingAverage(0.999) over the generator's variables, continued from the release's averages."""

    def __init__(self, generator, decay: float, shadow: dict[str, Any] | None = None):
        self.decay = decay
        params = dict(generator.named_parameters())
        self.shadow = {name: (shadow[name].to(p.device, p.dtype).clone() if shadow is not None else p.detach().clone())
                       for name, p in params.items()}

    def update(self, generator) -> None:
        import torch

        with torch.no_grad():
            for name, param in generator.named_parameters():
                self.shadow[name].sub_((self.shadow[name] - param) * (1.0 - self.decay))


def load_state(module, state: dict[str, Any]) -> None:
    import torch

    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    missing, unexpected = module.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise KeyError(f"GANSynth weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")
