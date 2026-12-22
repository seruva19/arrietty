"""Music Transformer / Piano Transformer (Magenta score2perf on tensor2tensor) restated in PyTorch, with a
TensorFlow-free reader for the released checkpoints.

Upstream: `magenta/models/score2perf` (problems, encoders) and tensor2tensor 1.15.7 `models/transformer.py`,
`layers/transformer_layers.py`, `layers/common_attention.py`, `layers/common_layers.py`, `layers/modalities.py`,
`utils/adafactor.py`, `utils/learning_rate.py`. The released checkpoints are loaded by the Piano Transformer colab with
`hparams_set=transformer_tpu`, `num_hidden_layers=16`, `sampling_method=random`; the colab states they use absolute
(sinusoidal) positions, not the paper's relative attention, and the checkpoints carry no relative-embedding variable.

What the tensor2tensor graph computes, restated:

* `symbol_bottom`: embedding * sqrt(hidden) (`multiply_embedding_mode=sqrt_depth`), zeroed where the id is 0 (padding).
  The unconditional model shares one table between target embedding and softmax (`symbol_modality_310_512/shared`);
  the melody model has separate `input_emb` (92), `target_emb` and `softmax` (310) tables, because T2TModel unsets
  `shared_embedding_and_softmax_weights` when input and target vocabularies differ.
* `symbol_top`: logits = h @ table^T, no bias.
* Positions: `get_timing_signal_1d` - concat(sin, cos) over 256 geometric timescales 1..1e4 (not interleaved).
* Pre-norm blocks (`layer_preprocess_sequence=n`, `layer_postprocess_sequence=da`): x + dropout(f(layer_norm(x))), and a
  final layer norm on the encoder and decoder stacks. `layer_norm_compute`: (x - mean) * rsqrt(var + 1e-6) * scale + bias.
* Multihead attention: dense q, k, v, output_transform without bias, 8 heads of 64, q scaled by 64^-0.5, additive bias
  -1e9 (causal for the decoder, padding for the encoder and encoder-decoder attention).
* FFN: dense 2048 + ReLU (`conv1`), dense 512 (`conv2`), both with bias.
* Decoder input: targets embedded, shifted right by one (zeros first), timing added, dropout.
  Encoder input (melody model): inputs embedded + `target_space_embedding[target_space_id]` (id 0, GENERIC) + timing.
* Dropout in training (`update_hparams_for_tpu`): 0.1 everywhere; the residual dropout shares its mask across the length
  axis, the ReLU dropout too, attention dropout across batch and heads; the embedding dropout has no broadcast.
* Loss (`padded_cross_entropy`): label-smoothed cross-entropy minus its normalising constant, summed over non-pad
  targets, divided by max(1, number of non-pad targets).
* Optimiser (`transformer_tpu`): Adafactor (factored second moments, beta1 0, decay 1 - (step + 1)^-0.8, update clipping
  1.0, update scaled by max(rms(param), 1e-3)) at learning rate `rsqrt(max(step, 10000))`; no gradient clipping, no weight
  decay. Factored slots are kept in the checkpoint's own orientation (rows of the TensorFlow kernel).
* Decoding (`_fast_decode` / `fast_decode`): the primer ("partial targets") is forced, then tokens are sampled from
  softmax(logits / temperature) until `decode_length` tokens or every row emitted EOS (id 1).

The tensor2tensor architecture and checkpoint-conversion contract are documented in
vendor/MusicTransformer/UPSTREAM_NOTICE.md.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PAD_ID, EOS_ID = 0, 1
LARGE_NEGATIVE = -1e9  # common_attention.large_compatible_negative(float32)


@dataclass(frozen=True, slots=True)
class VariantSpec:
    checkpoint: str
    has_inputs: bool
    num_layers: int = 16
    hidden_size: int = 512
    filter_size: int = 2048
    num_heads: int = 8
    target_vocab: int = 310
    input_vocab: int = 92
    shared_embedding_and_softmax: bool = True
    dropout: float = 0.1
    norm_epsilon: float = 1e-6
    warmup_steps: int = 10_000


SPECS = {
    "piano-transformer-unconditional": VariantSpec("unconditional_model_16", False),
    "piano-transformer-melody": VariantSpec("melody_conditioned_model_16", True, shared_embedding_and_softmax=False),
}


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow tensor-bundle reader (checkpoint V2). The index is a LevelDB-format table whose blocks may be
# Snappy-compressed (these checkpoints' are); a small Snappy decoder is included, so no TensorFlow or python-snappy.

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
    """Raw Snappy block format (literal and copy elements)."""
    length, pos = _varint(buf, 0)
    out = bytearray()
    while pos < len(buf):
        tag = buf[pos]
        pos += 1
        kind = tag & 3
        if kind == 0:
            size = tag >> 2
            if size >= 60:
                extra = size - 59
                size = int.from_bytes(buf[pos:pos + extra], "little")
                pos += extra
            size += 1
            out += buf[pos:pos + size]
            pos += size
            continue
        if kind == 1:
            size, offset = 4 + ((tag >> 2) & 7), ((tag >> 5) << 8) | buf[pos]
            pos += 1
        elif kind == 2:
            size, offset = (tag >> 2) + 1, int.from_bytes(buf[pos:pos + 2], "little")
            pos += 2
        else:
            size, offset = (tag >> 2) + 1, int.from_bytes(buf[pos:pos + 4], "little")
            pos += 4
        if offset <= 0 or offset > len(out):
            raise ValueError("corrupt snappy block")
        for _ in range(size):
            out.append(out[-offset])
    if len(out) != length:
        raise ValueError("corrupt snappy block (length)")
    return bytes(out)


def _read_block(data: bytes, offset: int, size: int) -> bytes:
    kind = data[offset + size]
    raw = data[offset:offset + size]
    if kind == 0:
        return raw
    if kind == 1:
        return snappy_decompress(raw)
    raise ValueError(f"unsupported checkpoint index block compression {kind}")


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
    _, pos = _varint(footer, pos)
    index_offset, pos = _varint(footer, pos)
    index_size, pos = _varint(footer, pos)
    entries: dict[str, dict[str, Any]] = {}
    for _, handle in _block_entries(_read_block(data, index_offset, index_size)):
        offset, p = _varint(handle, 0)
        size, _ = _varint(handle, p)
        for key, value in _block_entries(_read_block(data, offset, size)):
            if not key:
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


def model_variable(name: str) -> bool:
    return name.startswith("transformer/")


def optimizer_slot(name: str) -> bool:
    return name.startswith("training/transformer/") and ("/Adafactor" in name)


# ---------------------------------------------------------------------------------------------------------------------
# The model


def timing_signal(length: int, channels: int, start: int = 0, device=None):
    """`common_attention.get_timing_signal_1d` -> [1, length, channels] (float32)."""
    import torch

    num = channels // 2
    increment = math.log(1.0e4 / 1.0) / max(num - 1, 1)
    inv = torch.exp(torch.arange(num, dtype=torch.float32, device=device) * -increment)
    position = torch.arange(start, start + length, dtype=torch.float32, device=device)
    scaled = position[:, None] * inv[None, :]
    signal = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)
    if channels % 2:
        signal = torch.nn.functional.pad(signal, (0, 1))
    return signal[None]


def broadcast_dropout(x, rate: float, broadcast_dims: tuple[int, ...], training: bool, generator=None):
    """`common_layers.dropout_with_broadcast_dims`: one keep mask shared along `broadcast_dims`, scaled by 1 / keep."""
    import torch

    if not training or rate <= 0.0:
        return x
    keep = 1.0 - rate
    shape = list(x.shape)
    for dim in broadcast_dims:
        shape[dim] = 1
    mask = (torch.rand(shape, device=x.device, generator=generator) < keep).to(x.dtype)
    return x * mask / keep


def build_model(spec: VariantSpec):
    import torch
    import torch.nn.functional as F
    from torch import nn

    d, heads = spec.hidden_size, spec.num_heads
    depth = d // heads

    def norm() -> nn.LayerNorm:
        return nn.LayerNorm(d, eps=spec.norm_epsilon)

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.output_transform = nn.Linear(d, d, bias=False)

        def split(self, x):
            b, t, _ = x.shape
            return x.view(b, t, heads, depth).transpose(1, 2)

        def attend(self, q, k, v, bias, training: bool, generator):
            if training and spec.dropout > 0.0:
                logits = torch.matmul(q * depth ** -0.5, k.transpose(-1, -2))
                if bias is not None:
                    logits = logits + bias
                weights = torch.softmax(logits.float(), dim=-1).to(q.dtype)
                weights = broadcast_dropout(weights, spec.dropout, (0, 1), True, generator)
                return torch.matmul(weights, v)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=depth ** -0.5)

        def forward(self, x, memory, bias, *, training=False, generator=None, cache=None, static_kv=None):
            q = self.split(self.q(x))
            if static_kv is not None:
                k, v = static_kv
            else:
                source = x if memory is None else memory
                k, v = self.split(self.k(source)), self.split(self.v(source))
                if cache is not None:
                    if "k" in cache:
                        k = torch.cat([cache["k"], k], dim=2)
                        v = torch.cat([cache["v"], v], dim=2)
                    cache["k"], cache["v"] = k, v
            out = self.attend(q, k, v, bias, training, generator)
            b, _, t, _ = out.shape
            return self.output_transform(out.transpose(1, 2).reshape(b, t, d))

    class Block(nn.Module):
        def __init__(self, cross: bool) -> None:
            super().__init__()
            self.self_attention_norm = norm()
            self.self_attention = Attention()
            if cross:
                self.encdec_attention_norm = norm()
                self.encdec_attention = Attention()
            self.ffn_norm = norm()
            self.conv1 = nn.Linear(d, spec.filter_size)
            self.conv2 = nn.Linear(spec.filter_size, d)

        def residual(self, x, y, training, generator):
            return x + broadcast_dropout(y, spec.dropout, (1,), training, generator)

        def forward(self, x, bias, *, memory=None, memory_bias=None, training=False, generator=None, cache=None):
            y = self.self_attention(self.self_attention_norm(x), None, bias, training=training, generator=generator, cache=cache)
            x = self.residual(x, y, training, generator)
            if memory is not None:
                static = (cache["k_encdec"], cache["v_encdec"]) if cache is not None and "k_encdec" in cache else None
                y = self.encdec_attention(self.encdec_attention_norm(x), memory, memory_bias, training=training,
                                          generator=generator, static_kv=static)
                x = self.residual(x, y, training, generator)
            h = F.relu(self.conv1(self.ffn_norm(x)))
            h = broadcast_dropout(h, spec.dropout, (1,), training, generator)
            return self.residual(x, self.conv2(h), training, generator)

    class MusicTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spec = spec
            if spec.shared_embedding_and_softmax:
                self.shared = nn.Parameter(torch.zeros(spec.target_vocab, d))
            else:
                self.target_emb = nn.Parameter(torch.zeros(spec.target_vocab, d))
                self.softmax = nn.Parameter(torch.zeros(spec.target_vocab, d))
            if spec.has_inputs:
                self.input_emb = nn.Parameter(torch.zeros(spec.input_vocab, d))
                self.target_space_embedding = nn.Parameter(torch.zeros(32, d))
                self.encoder = nn.ModuleList(Block(False) for _ in range(spec.num_layers))
                self.encoder_norm = norm()
            self.decoder = nn.ModuleList(Block(spec.has_inputs) for _ in range(spec.num_layers))
            self.decoder_norm = norm()

        @property
        def target_table(self):
            return self.shared if spec.shared_embedding_and_softmax else self.target_emb

        @property
        def softmax_table(self):
            return self.shared if spec.shared_embedding_and_softmax else self.softmax

        @staticmethod
        def embed(ids, table):
            x = F.embedding(ids, table) * (d ** 0.5)
            return x * (ids != PAD_ID).unsqueeze(-1).to(x.dtype)

        def encode(self, inputs, *, training=False, generator=None):
            """inputs [batch, length] melody ids -> (encoder output, padding bias [batch, 1, 1, length])."""
            x = self.embed(inputs, self.input_emb)
            bias = (inputs == PAD_ID)[:, None, None, :].to(x.dtype) * LARGE_NEGATIVE
            x = x + self.target_space_embedding[0] + timing_signal(inputs.size(1), d, device=x.device).to(x.dtype)
            x = broadcast_dropout(x, spec.dropout, (), training, generator)
            for block in self.encoder:
                x = block(x, bias, training=training, generator=generator)
            return self.encoder_norm(x), bias

        def forward(self, targets, inputs=None, *, training=False, generator=None):
            """Teacher-forced logits [batch, length, vocab] for `targets` [batch, length]."""
            memory = memory_bias = None
            if spec.has_inputs:
                if inputs is None:
                    raise ValueError("the melody-conditioned model needs inputs")
                memory, memory_bias = self.encode(inputs, training=training, generator=generator)
            length = targets.size(1)
            x = F.pad(self.embed(targets, self.target_table), (0, 0, 1, 0))[:, :-1]
            x = x + timing_signal(length, d, device=x.device).to(x.dtype)
            x = broadcast_dropout(x, spec.dropout, (), training, generator)
            causal = torch.triu(torch.full((length, length), LARGE_NEGATIVE, device=x.device, dtype=x.dtype), 1)[None, None]
            for block in self.decoder:
                x = block(x, causal, memory=memory, memory_bias=memory_bias, training=training, generator=generator)
            return torch.matmul(self.decoder_norm(x), self.softmax_table.t())

        @torch.no_grad()
        def generate(self, primer, max_new_tokens: int, *, inputs=None, temperature: float = 1.0, top_k: int = -1,
                     generator=None, stop_at_eos: bool = True):
            """`fast_decode` with forced partial targets: primer [batch, P] (P may be 0) -> new tokens [batch, <= max_new]."""
            device = self.target_table.device
            batch = primer.size(0) if primer is not None else (inputs.size(0) if inputs is not None else 1)
            memory = memory_bias = None
            caches = [dict() for _ in range(spec.num_layers)]
            if spec.has_inputs:
                memory, memory_bias = self.encode(inputs)
                for block, cache in zip(self.decoder, caches):
                    attn = block.encdec_attention
                    cache["k_encdec"], cache["v_encdec"] = attn.split(attn.k(memory)), attn.split(attn.v(memory))
            prime_len = 0 if primer is None else primer.size(1)

            def run(x_in, start):
                length = x_in.size(1)
                x = x_in + timing_signal(length, d, start=start, device=device).to(x_in.dtype)
                bias = None
                if length > 1:
                    total = start + length
                    bias = torch.triu(torch.full((total, total), LARGE_NEGATIVE, device=device, dtype=x.dtype), 1)[None, None, start:, :]
                for block, cache in zip(self.decoder, caches):
                    x = block(x, bias, memory=memory, memory_bias=memory_bias, cache=cache)
                return torch.matmul(self.decoder_norm(x[:, -1]), self.softmax_table.t())

            if prime_len:
                shifted = F.pad(self.embed(primer, self.target_table), (0, 0, 1, 0))
                logits = run(shifted[:, :prime_len], 0)
                last = primer[:, -1:]
                x_next = self.embed(last, self.target_table)
            else:
                x_next = torch.zeros(batch, 1, d, device=device)
            position = prime_len
            outputs = []
            finished = torch.zeros(batch, dtype=torch.bool, device=device)
            for _ in range(max_new_tokens):
                logits = run(x_next, position).float()
                if temperature <= 0.0:
                    token = logits.argmax(-1)
                else:
                    scaled = logits / temperature
                    if top_k > 0:
                        kth = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
                        scaled = torch.where(scaled < kth, torch.full_like(scaled, -float("inf")), scaled)
                    token = torch.multinomial(torch.softmax(scaled, -1), 1, generator=generator)[:, 0]
                outputs.append(token)
                finished |= token == EOS_ID
                if stop_at_eos and bool(finished.all()):
                    break
                position += 1
                x_next = self.embed(token[:, None], self.target_table)
            if not outputs:
                return torch.zeros(batch, 0, dtype=torch.long, device=device)
            return torch.stack(outputs, dim=1)

    return MusicTransformer()


# ---------------------------------------------------------------------------------------------------------------------
# Loss, learning rate, Adafactor


def padded_cross_entropy(logits, labels, label_smoothing: float = 0.0):
    """`common_layers.padded_cross_entropy` + `smoothing_cross_entropy`: (sum of losses, number of non-pad labels)."""
    import torch

    vocab = logits.size(-1)
    confidence = 1.0 - label_smoothing
    low = label_smoothing / (vocab - 1)
    normalizing = -(confidence * math.log(confidence) + (vocab - 1) * low * math.log(low + 1e-20)) if confidence > 0 else 0.0
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    gold = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    xent = -(confidence * gold + low * (log_probs.sum(-1) - gold)) - normalizing
    weights = (labels != PAD_ID).float()
    return (xent * weights).sum(), weights.sum()


def model_loss(numerator, denominator):
    import torch

    return numerator / torch.clamp(denominator, min=1.0)


def learning_rate(step: int, warmup_steps: int, constant: float = 1.0) -> float:
    """`learning_rate_schedule` with `transformer_tpu`'s schedule string "rsqrt_decay" (times an optional constant)."""
    return constant * max(float(step), float(warmup_steps)) ** -0.5


class Adafactor:
    """`utils/adafactor.AdafactorOptimizer` with `adafactor_optimizer_from_hparams(transformer_tpu)` settings.

    `oriented` maps each parameter to True when its tensor is the transpose of the TensorFlow variable (dense kernels);
    the second-moment rows / columns are then kept in TensorFlow's orientation, so the checkpoint's slots load as-is.
    """

    def __init__(self, named_params: list[tuple[str, Any, bool]], memory_exponent: float = 0.8, clipping_threshold: float = 1.0,
                 epsilon1: float = 1e-30, epsilon2: float = 1e-3) -> None:
        import torch

        self.entries = []
        for name, param, transposed in named_params:
            shape = tuple(param.t().shape) if transposed else tuple(param.shape)
            if len(shape) >= 2:
                state = {"vr": torch.zeros(shape[:-1], device=param.device), "vc": torch.zeros(shape[:-2] + shape[-1:], device=param.device)}
            else:
                state = {"v": torch.zeros(shape, device=param.device)}
            self.entries.append((name, param, transposed, state))
        self.memory_exponent = memory_exponent
        self.clipping_threshold = clipping_threshold
        self.epsilon1, self.epsilon2 = epsilon1, epsilon2

    def load_slots(self, slots: dict[str, Any]) -> int:
        import torch

        loaded = 0
        for name, param, _, state in self.entries:
            for key in state:
                value = slots.get(f"{name}::{key}")
                if value is not None:
                    tensor = torch.as_tensor(value, dtype=torch.float32, device=param.device)
                    if tuple(tensor.shape) != tuple(state[key].shape):
                        raise ValueError(f"Adafactor slot {name}::{key} has shape {tuple(tensor.shape)}, expected {tuple(state[key].shape)}")
                    state[key] = tensor.clone()
                    loaded += 1
        return loaded

    def zero_grad(self) -> None:
        for _, param, _, _ in self.entries:
            param.grad = None

    def step(self, lr: float, step_num: int) -> None:
        import torch

        decay = 1.0 - (float(step_num) + 1.0) ** -self.memory_exponent
        mixing = 1.0 - decay
        with torch.no_grad():
            for _, param, transposed, state in self.entries:
                if param.grad is None:
                    continue
                grad = param.grad.float()
                value = param.detach().float()
                if transposed:
                    grad, value = grad.t(), value.t()
                grad_squared = grad * grad + self.epsilon1
                scale = lr * max(float(value.pow(2).mean().sqrt()), self.epsilon2)
                if "vr" in state:
                    state["vr"] = decay * state["vr"] + mixing * grad_squared.mean(-1)
                    state["vc"] = decay * state["vc"] + mixing * grad_squared.mean(-2)
                    r_factor = torch.rsqrt(state["vr"] / state["vr"].mean(-1, keepdim=True))
                    c_factor = torch.rsqrt(state["vc"])
                    update = grad * r_factor.unsqueeze(-1) * c_factor.unsqueeze(-2)
                else:
                    state["v"] = decay * state["v"] + mixing * grad_squared
                    update = grad * torch.rsqrt(state["v"])
                denominator = max(1.0, float(update.pow(2).mean().sqrt()) / self.clipping_threshold)
                update = update / denominator
                if transposed:
                    update = update.t()
                param.sub_((scale * update).to(param.dtype))


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow names <-> this module's state dict


def tf_names(spec: VariantSpec) -> dict[str, tuple[str, bool]]:
    """torch parameter name -> (TensorFlow variable name, transposed)."""
    names: dict[str, tuple[str, bool]] = {}
    modality = f"transformer/symbol_modality_{spec.target_vocab}_{spec.hidden_size}"
    if spec.shared_embedding_and_softmax:
        names["shared"] = (f"{modality}/shared/weights_0", False)
    else:
        names["target_emb"] = (f"{modality}/target_emb/weights_0", False)
        names["softmax"] = (f"{modality}/softmax/weights_0", False)

    def norm(prefix: str, target: str) -> None:
        names[f"{target}.weight"] = (f"{prefix}/layer_prepostprocess/layer_norm/layer_norm_scale", False)
        names[f"{target}.bias"] = (f"{prefix}/layer_prepostprocess/layer_norm/layer_norm_bias", False)

    def block(stack: str, index: int, cross: bool) -> None:
        base, target = f"transformer/body/{stack}/layer_{index}", f"{stack}.{index}"
        attentions = [("self_attention", "self_attention")] + ([("encdec_attention", "encdec_attention")] if cross else [])
        for scope, module in attentions:
            norm(f"{base}/{scope}", f"{target}.{module}_norm")
            for part in ("q", "k", "v", "output_transform"):
                names[f"{target}.{module}.{part}.weight"] = (f"{base}/{scope}/multihead_attention/{part}/kernel", True)
        norm(f"{base}/ffn", f"{target}.ffn_norm")
        for conv in ("conv1", "conv2"):
            names[f"{target}.{conv}.weight"] = (f"{base}/ffn/{conv}/kernel", True)
            names[f"{target}.{conv}.bias"] = (f"{base}/ffn/{conv}/bias", False)

    if spec.has_inputs:
        names["input_emb"] = (f"transformer/symbol_modality_{spec.input_vocab}_{spec.hidden_size}/input_emb/weights_0", False)
        names["target_space_embedding"] = ("transformer/body/target_space_embedding/kernel", False)
        for i in range(spec.num_layers):
            block("encoder", i, False)
        norm("transformer/body/encoder", "encoder_norm")
    for i in range(spec.num_layers):
        block("decoder", i, spec.has_inputs)
    norm("transformer/body/decoder", "decoder_norm")
    return names


def tf_to_torch(spec: VariantSpec, weights: dict[str, Any]) -> dict[str, Any]:
    """Every model variable mapped onto `build_model(spec)`; raises on anything left over or missing."""
    import numpy as np

    remaining = {k: v for k, v in weights.items() if model_variable(k)}
    state = {}
    for target, (source, transposed) in tf_names(spec).items():
        if source not in remaining:
            raise KeyError(f"checkpoint variable missing: {source}")
        value = remaining.pop(source)
        state[target] = np.ascontiguousarray(value.T if transposed else value)
    if remaining:
        raise KeyError(f"unmapped checkpoint variables: {sorted(remaining)[:6]}")
    return state


def tf_slots_to_named(spec: VariantSpec, weights: dict[str, Any]) -> dict[str, Any]:
    """Adafactor slots `training/<var>/Adafactor[_1]` -> `<torch name>::vr|vc|v` (TensorFlow orientation)."""
    by_source = {source: target for target, (source, _) in tf_names(spec).items()}
    slots = {}
    for name, value in weights.items():
        if not optimizer_slot(name):
            continue
        variable, _, slot = name[len("training/"):].rpartition("/")
        target = by_source.get(variable)
        if target is None:
            raise KeyError(f"optimizer slot for an unknown variable: {name}")
        factored = f"training/{variable}/Adafactor_1" in weights
        key = ("vr" if slot == "Adafactor" else "vc") if factored else "v"
        slots[f"{target}::{key}"] = value
    return slots


def load_state(model: Any, state: dict[str, Any]) -> None:
    import torch

    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise KeyError(f"Music Transformer weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")


def transposed_names(spec: VariantSpec) -> set[str]:
    return {target for target, (_, transposed) in tf_names(spec).items() if transposed}
