"""MusicVAE / GrooVAE restated in PyTorch, with a TensorFlow-free reader for the released checkpoints.

Upstream is `magenta/models/music_vae` (TensorFlow 1 graph code: `base_model.py`, `lstm_models.py`, `lstm_utils.py`,
`magenta/contrib/rnn.py`). The two released models provisioned here share one architecture, `MusicVAE(
BidirectionalLstmEncoder(), <decoder>)`, and differ in sizes, decoder head and hyperparameters (`configs.py`):

* `cat-mel_2bar_big`: 90-way one-hot melody events (no event, note off, MIDI pitches 21..108), encoder BiLSTM 2048,
  z 512, decoder 3 x LSTM 2048, `CategoricalLstmDecoder` (softmax cross-entropy), KL weight annealed to 0.5
  (`beta_rate` 0.99999), no free bits, scheduled sampling on an inverse-sigmoid schedule (rate 1000).
* `groovae_2bar_humanize`: 27 values per 16th note (hit, velocity, offset for 9 drum classes), encoder BiLSTM 512,
  z 256, decoder 2 x LSTM 256, `GrooveLstmDecoder` (log loss on hits, squared error on sigmoid velocities and tanh
  offsets), KL weight 0.2 with 48 free bits, input dropout keep 0.3, teacher forcing.

What the TensorFlow graph computes, restated:

* Every recurrent layer is a `LSTMBlockCell`: one kernel over `concat(x, h)` of shape [in + H, 4H], one bias [4H],
  gates in the order i, j (candidate), f, o, and `forget_bias` 1.0 added to f before the sigmoid. PyTorch's LSTM orders
  gates i, f, g, o and splits the kernel into input and recurrent halves; the forget bias is folded into `bias_ih` and
  `bias_hh` is zero and frozen, so the trainable count equals TensorFlow's.
* Each cell is wrapped in `DropoutWrapper(input_keep_prob)`: dropout on the layer input at every step (a fresh mask per
  step), separately for the forward and backward encoder cells (`dropout_placement="cell_inputs"`). The released GrooVAE
  was not trained that way: its checkpoint still carries the cuDNN `opaque_kernel` tensors of the `use_cudnn` code of
  spring 2019, where `CudnnLSTM(dropout=1 - keep)` drops the outputs of every decoder layer but the last and the
  single-layer encoder cells get none (`dropout_placement="between_decoder_layers"`, the GrooVAE default here). At the
  released checkpoint uses the cuDNN placement, exposed here as
  `dropout_placement="between_decoder_layers"`.
* Encoder: `stack_bidirectional_dynamic_rnn`; the embedding is concat(final forward h, final backward h). `mu` is a dense
  layer, `sigma` a dense layer with softplus.
* Decoder: the initial state is `tanh(dense(z))` split into the flat state sizes of the `MultiRNNCell`, i.e.
  (c0, h0, c1, h1, ...). Every step reads concat(previous output, z); the first previous output is zeros. A dense
  `output_projection` gives the logits.

The TensorFlow architecture and checkpoint-conversion contract are documented in
vendor/MusicVAE/UPSTREAM_NOTICE.md.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORGET_BIAS = 1.0


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """`configs.py`'s hyperparameters for one released checkpoint (plus `lstm_models.get_default_hparams`)."""

    config_name: str
    kind: str  # "melody" | "groove"
    depth: int
    enc_rnn_size: tuple[int, ...]
    dec_rnn_size: tuple[int, ...]
    z_size: int
    max_seq_len: int = 32
    free_bits: float = 0.0
    max_beta: float = 1.0
    beta_rate: float = 0.0
    dropout_keep_prob: float = 1.0
    sampling_schedule: str = "constant"
    sampling_rate: float = 0.0
    learning_rate: float = 1e-3
    decay_rate: float = 0.9999
    min_learning_rate: float = 1e-5
    grad_clip: float = 1.0
    grad_norm_clip_to_zero: float = 10000.0
    batch_size: int = 512
    dropout_placement: str = "cell_inputs"  # or "between_decoder_layers" (the cuDNN code GrooVAE was trained with)


SPECS = {
    "musicvae-cat-mel-2bar-big": VariantSpec(
        "cat-mel_2bar_big", "melody", 90, (2048,), (2048, 2048, 2048), 512, free_bits=0.0, max_beta=0.5,
        beta_rate=0.99999, sampling_schedule="inverse_sigmoid", sampling_rate=1000.0),
    "groovae-2bar-humanize": VariantSpec(
        "groovae_2bar_humanize", "groove", 27, (512,), (256, 256), 256, free_bits=48.0, max_beta=0.2, beta_rate=0.0,
        dropout_keep_prob=0.3, dropout_placement="between_decoder_layers"),
}


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow tensor-bundle reader (checkpoint V2: `<prefix>.index` is a LevelDB-format table of BundleEntryProto,
# `<prefix>.data-00000-of-00001` holds the raw little-endian tensor bytes). No TensorFlow needed.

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
    if data[offset + size] != 0:
        raise ValueError("compressed checkpoint index blocks are not supported")
    return data[offset:offset + size]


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


def model_variable(name: str) -> bool:
    """The variables the upstream graph restores: no optimizer slots, no Adam powers, no stale cuDNN opaque params."""
    return not ("Adam" in name or name.endswith("_power") or "opaque_kernel" in name or name == "global_step")


# ---------------------------------------------------------------------------------------------------------------------
# The model


def build_model(spec: VariantSpec):
    import torch
    import torch.nn.functional as F
    from torch import nn

    def lstm_layer(input_size: int, units: int) -> nn.LSTM:
        layer = nn.LSTM(input_size, units, batch_first=True)
        with torch.no_grad():
            layer.bias_hh_l0.zero_()
        layer.bias_hh_l0.requires_grad_(False)  # LSTMBlockCell has one bias; the forget bias is folded into bias_ih
        return layer

    class MusicVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spec = spec
            depth, z = spec.depth, spec.z_size
            self.enc_fw, self.enc_bw = nn.ModuleList(), nn.ModuleList()
            size = depth
            for units in spec.enc_rnn_size:
                self.enc_fw.append(lstm_layer(size, units))
                self.enc_bw.append(lstm_layer(size, units))
                size = 2 * units
            self.mu = nn.Linear(size, z)
            self.sigma = nn.Linear(size, z)
            self.z_to_initial_state = nn.Linear(z, 2 * sum(spec.dec_rnn_size))
            self.dec = nn.ModuleList()
            size = depth + z
            for units in spec.dec_rnn_size:
                self.dec.append(lstm_layer(size, units))
                size = units
            self.output_projection = nn.Linear(size, depth)

        # --- encoder ---
        def _drop(self, x):
            keep = spec.dropout_keep_prob
            return F.dropout(x, p=1.0 - keep, training=self.training) if keep < 1.0 else x

        def encode(self, x, lengths=None):
            """(batch, time, depth) float -> (mu, sigma), each (batch, z_size)."""
            batch, steps, _ = x.shape
            if lengths is None:
                lengths = torch.full((batch,), steps, dtype=torch.long, device=x.device)
            full = bool((lengths == steps).all())
            ar = torch.arange(steps, device=x.device)[None, :]
            # reverse each sequence inside its own length, as `tf.reverse_sequence` does for the backward cells
            rev_index = torch.where(ar < lengths[:, None], lengths[:, None] - 1 - ar, ar)
            last = (lengths - 1).clamp(min=0)
            seq = x
            h_fw = h_bw = None
            for fw, bw in zip(self.enc_fw, self.enc_bw):
                if spec.dropout_placement == "cell_inputs":
                    fw_in, bw_in = self._drop(seq), self._drop(seq)
                else:
                    fw_in, bw_in = seq, seq
                bw_in = bw_in.gather(1, rev_index[:, :, None].expand_as(bw_in))
                if full:
                    out_fw, (h_fw, _) = fw(fw_in)
                    out_bw, (h_bw, _) = bw(bw_in)
                else:
                    pack = lambda t: nn.utils.rnn.pack_padded_sequence(t, lengths.cpu(), batch_first=True, enforce_sorted=False)  # noqa: E731
                    unpack = lambda p: nn.utils.rnn.pad_packed_sequence(p, batch_first=True, total_length=steps)[0]  # noqa: E731
                    packed_fw, (h_fw, _) = fw(pack(fw_in))
                    packed_bw, (h_bw, _) = bw(pack(bw_in))
                    out_fw, out_bw = unpack(packed_fw), unpack(packed_bw)
                out_bw = out_bw.gather(1, rev_index[:, :, None].expand_as(out_bw))
                seq = torch.cat([out_fw, out_bw], dim=-1)
            del last
            embedding = torch.cat([h_fw[-1], h_bw[-1]], dim=-1)
            return self.mu(embedding), F.softplus(self.sigma(embedding))

        # --- decoder ---
        def initial_state(self, z):
            flat = torch.tanh(self.z_to_initial_state(z))
            states, start = [], 0
            for units in spec.dec_rnn_size:
                c, h = flat[:, start:start + units], flat[:, start + units:start + 2 * units]
                states.append((h[None].contiguous(), c[None].contiguous()))
                start += 2 * units
            return states

        def _run(self, inputs, states):
            seq = inputs
            new_states = []
            between = spec.dropout_placement == "between_decoder_layers"
            for index, (layer, state) in enumerate(zip(self.dec, states)):
                seq, state = layer(seq if between else self._drop(seq), state)
                if between and index + 1 < len(self.dec):
                    seq = self._drop(seq)
                new_states.append(state)
            return self.output_projection(seq), new_states

        def teacher_forced(self, targets, z):
            """Logits for every step given the true previous outputs (`TrainingHelper`)."""
            x_input = F.pad(targets[:, :-1], (0, 0, 1, 0))
            z_rep = z[:, None, :].expand(-1, targets.size(1), -1)
            logits, _ = self._run(torch.cat([x_input, z_rep], dim=-1), self.initial_state(z))
            return logits

        def scheduled(self, targets, z, probability: float, generator=None):
            """`ScheduledOutputTrainingHelper`: at each step after the first, each row reads a sample of its own previous
            output with `probability`, the true previous output otherwise."""
            if probability <= 0.0:
                return self.teacher_forced(targets, z)
            batch, steps, depth = targets.shape
            states = self.initial_state(z)
            prev = torch.zeros(batch, depth, device=targets.device, dtype=targets.dtype)
            outputs = []
            for t in range(steps):
                logits, states = self._run(torch.cat([prev, z], dim=-1)[:, None, :], states)
                logits = logits[:, 0]
                outputs.append(logits)
                if t + 1 < steps:
                    use = torch.rand(batch, device=targets.device, generator=generator) < probability
                    truth = targets[:, t]
                    if bool(use.any()):
                        sampled = self.sample_step(logits.detach(), 1.0, generator)
                        prev = torch.where(use[:, None], sampled, truth)
                    else:
                        prev = truth
            return torch.stack(outputs, dim=1)

        def sample_step(self, logits, temperature: float, generator=None):
            """`CategoricalLstmDecoder._sample` / `GrooveLstmDecoder._sample`."""
            if spec.kind == "melody":
                if temperature <= 0:
                    index = logits.argmax(-1)
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    index = torch.multinomial(probs, 1, generator=generator)[:, 0]
                return F.one_hot(index, spec.depth).to(logits.dtype)
            hits, velocities, offsets = logits.chunk(3, dim=-1)
            if temperature <= 0:
                hit = (hits > 0).to(logits.dtype)
            else:
                hit = (torch.rand(hits.shape, device=hits.device, generator=generator) < torch.sigmoid(hits / temperature)).to(logits.dtype)
            return torch.cat([hit, torch.sigmoid(velocities), torch.tanh(offsets)], dim=-1)

        def decode(self, z, steps: int | None = None, temperature: float = 1.0, generator=None):
            """`BaseLstmDecoder.sample`: free-running decoding from zeros; returns (samples, logits)."""
            steps = steps or spec.max_seq_len
            batch = z.size(0)
            states = self.initial_state(z)
            prev = torch.zeros(batch, spec.depth, device=z.device, dtype=z.dtype)
            samples, all_logits = [], []
            for _ in range(steps):
                logits, states = self._run(torch.cat([prev, z], dim=-1)[:, None, :], states)
                logits = logits[:, 0]
                prev = self.sample_step(logits, temperature, generator)
                samples.append(prev)
                all_logits.append(logits)
            return torch.stack(samples, dim=1), torch.stack(all_logits, dim=1)

    return MusicVAE()


# ---------------------------------------------------------------------------------------------------------------------
# Losses (`base_model._compute_model_loss`, `CategoricalLstmDecoder` / `GrooveLstmDecoder._flat_reconstruction_loss`)

LOG_LOSS_EPSILON = 1e-7  # tf.losses.log_loss default


def step_losses(spec: VariantSpec, logits, targets):
    """Unreduced reconstruction loss per (batch, time) step."""
    import torch
    import torch.nn.functional as F

    if spec.kind == "melody":
        return F.cross_entropy(logits.transpose(1, 2), targets.argmax(-1), reduction="none")
    out_hits, out_vel, out_off = logits.chunk(3, dim=-1)
    t_hits, t_vel, t_off = targets.chunk(3, dim=-1)
    p = torch.sigmoid(out_hits)
    hits = -t_hits * torch.log(p + LOG_LOSS_EPSILON) - (1 - t_hits) * torch.log(1 - p + LOG_LOSS_EPSILON)
    velocities = (torch.sigmoid(out_vel) - t_vel) ** 2
    offsets = (torch.tanh(out_off) - t_off) ** 2
    return hits.sum(-1) + velocities.sum(-1) + offsets.sum(-1)


def kl_divergence(mu, sigma):
    """KL(N(mu, diag sigma^2) || N(0, I)) in nats, per row."""
    import torch

    return 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * torch.log(sigma)).sum(-1)


def sampling_probability(spec: VariantSpec, step: int, training: bool) -> float:
    """`lstm_utils.get_sampling_probability` (evaluation of a scheduled model reads its own samples: probability 1)."""
    if spec.sampling_schedule == "constant" and spec.sampling_rate == 0:
        return 0.0
    if not training:
        return 1.0
    k = spec.sampling_rate
    if spec.sampling_schedule == "constant":
        return float(k)
    if spec.sampling_schedule == "inverse_sigmoid":
        return 1.0 - k / (k + math.exp(min(step / k, 700.0)))
    if spec.sampling_schedule == "exponential":
        return 1.0 - k ** step
    raise ValueError(spec.sampling_schedule)


def kl_beta(spec: VariantSpec, step: int) -> float:
    return (1.0 - spec.beta_rate ** step) * spec.max_beta


def learning_rate(spec: VariantSpec, base: float, step: int) -> float:
    return (base - spec.min_learning_rate) * spec.decay_rate ** step + spec.min_learning_rate


def elbo_terms(model: Any, inputs, targets, lengths=None, *, sample_z: bool, probability: float = 0.0, generator=None):
    """Per-row reconstruction loss (summed over valid steps), KL (nats), and the logits."""
    import torch

    spec = model.spec
    mu, sigma = model.encode(inputs, lengths)
    z = mu + sigma * torch.randn(mu.shape, device=mu.device, generator=generator) if sample_z else mu
    logits = model.scheduled(targets, z, probability, generator)
    per_step = step_losses(spec, logits, targets)
    if lengths is not None:
        mask = torch.arange(targets.size(1), device=targets.device)[None, :] < lengths[:, None]
        per_step = per_step * mask
    return per_step.sum(-1), kl_divergence(mu, sigma), logits, mu, sigma


def model_loss(model: Any, inputs, targets, lengths, step: int, *, generator=None):
    """`base_model._compute_model_loss` + `MusicVAE.train`'s objective: mean r_loss + beta * mean(max(KL - free nats, 0))."""
    import torch

    spec = model.spec
    probability = sampling_probability(spec, step, model.training)
    r_loss, kl, _, _, _ = elbo_terms(model, inputs, targets, lengths, sample_z=True, probability=probability, generator=generator)
    free_nats = spec.free_bits * math.log(2.0)
    kl_cost = torch.clamp(kl - free_nats, min=0.0)
    beta = kl_beta(spec, step)
    loss = r_loss.mean() + beta * kl_cost.mean()
    return loss, {"r_loss": float(r_loss.mean().detach()), "kl_bits": float((kl.mean() / math.log(2.0)).detach()), "kl_beta": beta,
                  "sampling_probability": probability}


class TFAdam:
    """`tf.train.AdamOptimizer` (TF1): lr_t = lr * sqrt(1 - b2^t) / (1 - b1^t); v <- v - lr_t * m / (sqrt(v) + eps)."""

    def __init__(self, params, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> None:
        import torch

        self.params = [p for p in params if p.requires_grad]
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self, lr: float) -> None:
        import torch

        self.t += 1
        lr_t = lr * math.sqrt(1 - self.beta2 ** self.t) / (1 - self.beta1 ** self.t)
        with torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                m.mul_(self.beta1).add_(p.grad, alpha=1 - self.beta1)
                v.mul_(self.beta2).addcmul_(p.grad, p.grad, value=1 - self.beta2)
                p.sub_(lr_t * m / (v.sqrt() + self.epsilon))

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


def clip_gradients(params, spec: VariantSpec) -> float:
    """`music_vae_train.py` global-norm clipping: scale to `grad_clip`, or zero every gradient when the norm reaches
    `grad_norm_clip_to_zero`."""
    import torch

    grads = [p.grad for p in params if p.grad is not None]
    norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads)))
    with torch.no_grad():
        if not norm < spec.grad_norm_clip_to_zero:
            for g in grads:
                g.zero_()
        elif norm > spec.grad_clip:
            for g in grads:
                g.mul_(spec.grad_clip / norm)
    return norm


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow names -> this module's state dict


def _lstm_block_to_torch(kernel, bias, input_size: int):
    """LSTMBlockCell kernel [in + H, 4H] (gates i, j, f, o) + bias -> nn.LSTM weight_ih, weight_hh, bias_ih, bias_hh."""
    import numpy as np

    units = kernel.shape[1] // 4
    if kernel.shape[0] != input_size + units:
        raise ValueError(f"kernel {kernel.shape} does not fit input {input_size} and {units} units")
    w = kernel.T  # [4H, in + H]
    i, j, f, o = np.split(w, 4, axis=0)
    w = np.concatenate([i, f, j, o], axis=0)
    bi, bj, bf, bo = np.split(bias, 4)
    b = np.concatenate([bi, bf + FORGET_BIAS, bj, bo])
    return (np.ascontiguousarray(w[:, :input_size]), np.ascontiguousarray(w[:, input_size:]), b.astype(np.float32),
            np.zeros_like(b, dtype=np.float32))


def tf_to_torch(spec: VariantSpec, weights: dict[str, Any]) -> dict[str, Any]:
    """Every model variable of the checkpoint mapped onto `build_model(spec)`; raises on anything left over."""
    remaining = {k: v for k, v in weights.items() if model_variable(k)}
    state: dict[str, Any] = {}

    def take(name):
        return remaining.pop(name)

    def dense(prefix, target):
        state[f"{target}.weight"] = take(f"{prefix}/kernel").T.copy()
        state[f"{target}.bias"] = take(f"{prefix}/bias")

    def lstm(prefix, target, input_size):
        w_ih, w_hh, b_ih, b_hh = _lstm_block_to_torch(take(f"{prefix}/kernel"), take(f"{prefix}/bias"), input_size)
        state[f"{target}.weight_ih_l0"], state[f"{target}.weight_hh_l0"] = w_ih, w_hh
        state[f"{target}.bias_ih_l0"], state[f"{target}.bias_hh_l0"] = b_ih, b_hh

    size = spec.depth
    for layer, units in enumerate(spec.enc_rnn_size):
        for direction, target in (("fw", "enc_fw"), ("bw", "enc_bw")):
            lstm(f"encoder/cell_{layer}/bidirectional_rnn/{direction}/multi_rnn_cell/cell_0/lstm_cell", f"{target}.{layer}", size)
        size = 2 * units
    dense("encoder/mu", "mu")
    dense("encoder/sigma", "sigma")
    dense("decoder/z_to_initial_state", "z_to_initial_state")
    size = spec.depth + spec.z_size
    for layer, units in enumerate(spec.dec_rnn_size):
        lstm(f"decoder/multi_rnn_cell/cell_{layer}/lstm_cell", f"dec.{layer}", size)
        size = units
    dense("decoder/output_projection", "output_projection")
    if remaining:
        raise KeyError(f"unmapped checkpoint variables: {sorted(remaining)[:6]}")
    return state


def load_state(model: Any, state: dict[str, Any]) -> None:
    import torch

    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise KeyError(f"MusicVAE weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")


def tensorflow_parameter_count(weights: dict[str, Any]) -> int:
    return int(sum(v.size for k, v in weights.items() if model_variable(k)))
