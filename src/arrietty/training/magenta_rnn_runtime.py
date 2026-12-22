"""PyTorch statement of Magenta's event-sequence RNN and a reader for its `.mag` generator bundles.

The network is `magenta/models/shared/events_rnn_graph.py` (`make_rnn_cell` + `tf.nn.dynamic_rnn` + `tf_slim` linear):
a stack of `BasicLSTMCell`s (forget bias 1.0, gates i, j, f, o from one kernel over [input, h]), each wrapped in
`DropoutWrapper(output_keep_prob)`, then one linear layer to the class logits. Inputs are the encoder/decoder's vectors
(one-hot events, or the lookback encoding's 121 features). No attention, no residual connections: the bundles restated
here were trained without either (their checkpoints hold no such variables).

A `.mag` file is a `GeneratorBundle` protobuf (`generator_details`, `checkpoint_file`, `metagraph_file`,
`bundle_details`). Its single `checkpoint_file` is a TensorFlow V1 checkpoint: a LevelDB-format table whose empty key
holds `SavedTensorSliceMeta` and whose other entries hold `SavedSlice`s with the tensor data. Both are read here without
TensorFlow or generated protobuf classes.
"""

from __future__ import annotations

import math
import struct
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

FORGET_BIAS = 1.0


@dataclass(frozen=True, slots=True)
class VariantSpec:
    name: str
    bundle_id: str  # generator_details.id inside the bundle
    family: str  # "performance" | "melody"
    encoding: str  # "one_hot" | "lookback"
    input_size: int
    num_classes: int
    layers: tuple[int, ...]
    tf_names: str  # "legacy" (TF 0.12: RNN/MultiRNNCell/Cell0/BasicLSTMCell/Linear/Matrix) | "modern"
    dropout_keep_prob: float  # the config's training value (generation always uses 1.0)
    clip_norm: float
    batch_size: int
    num_velocity_bins: int = 0


SPECS = {
    "performance-rnn-dynamics": VariantSpec("performance-rnn-dynamics", "performance_with_dynamics", "performance", "one_hot",
                                            388, 388, (512, 512, 512), "modern", 1.0, 3.0, 64, 32),
    "performance-rnn": VariantSpec("performance-rnn", "performance", "performance", "one_hot",
                                   356, 356, (512, 512, 512), "modern", 1.0, 3.0, 64, 0),
    "melody-rnn-basic": VariantSpec("melody-rnn-basic", "basic_rnn", "melody", "one_hot",
                                    38, 38, (512, 512), "legacy", 0.5, 5.0, 128),
    "melody-rnn-lookback": VariantSpec("melody-rnn-lookback", "lookback_rnn", "melody", "lookback",
                                       121, 40, (512, 512), "legacy", 0.5, 5.0, 128),
}


# ---------------------------------------------------------------------------------------------------------------------
# protobuf wire format and the LevelDB table


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def proto_fields(buf: bytes):
    """(field number, wire type, value) triples; varints as int, length-delimited and fixed-width values as bytes."""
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
            value, pos = buf[pos:pos + 4], pos + 4
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def parse_bundle(data: bytes) -> dict[str, Any]:
    """`GeneratorBundle`: 1 generator_details {1 id, 2 description}, 2 checkpoint_file (repeated), 3 metagraph_file,
    4 bundle_details {1 description}."""
    out: dict[str, Any] = {"id": "", "description": "", "checkpoint_files": [], "metagraph_bytes": 0, "bundle_description": ""}
    for field, _, value in proto_fields(data):
        if field == 1:
            for sub, _, item in proto_fields(value):
                out["id" if sub == 1 else "description"] = item.decode("utf-8") if sub in (1, 2) else out.get("id")
        elif field == 2:
            out["checkpoint_files"].append(value)
        elif field == 3:
            out["metagraph_bytes"] = len(value)
        elif field == 4:
            for sub, _, item in proto_fields(value):
                if sub == 1:
                    out["bundle_description"] = item.decode("utf-8")
    return out


_TABLE_MAGIC = 0xDB4775248B80FB57


def _table_block_entries(block: bytes):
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


def _table_block(data: bytes, offset: int, size: int) -> bytes:
    if data[offset + size] != 0:
        raise ValueError("compressed checkpoint blocks are not supported")
    return data[offset:offset + size]


def table_entries(data: bytes):
    footer = data[-48:]
    if struct.unpack("<Q", footer[-8:])[0] != _TABLE_MAGIC:
        raise ValueError("not a TensorFlow V1 checkpoint (LevelDB table magic missing)")
    pos = 0
    _, pos = _varint(footer, pos)
    _, pos = _varint(footer, pos)  # metaindex handle (unused)
    index_offset, pos = _varint(footer, pos)
    index_size, pos = _varint(footer, pos)
    for _, handle in _table_block_entries(_table_block(data, index_offset, index_size)):
        offset, p = _varint(handle, 0)
        size, _ = _varint(handle, p)
        yield from _table_block_entries(_table_block(data, offset, size))


def _shape(proto: bytes) -> list[int]:
    dims = []
    for field, _, dim in proto_fields(proto):
        if field == 2:
            dims.append(next((v for f, _, v in proto_fields(dim) if f == 1), 0))
    return dims


def _extents(proto: bytes, rank: int, shape: list[int]) -> list[tuple[int, int]]:
    """TensorSliceProto -> (start, length) per dimension; an extent without a length is the full dimension."""
    extents = [dict((f, v) for f, _, v in proto_fields(e)) for f0, _, e in proto_fields(proto) if f0 == 1]
    if not extents:
        return [(0, n) for n in shape]
    return [(e.get(1, 0), e.get(2, shape[i] - e.get(1, 0))) for i, e in enumerate(extents)] + \
        [(0, n) for n in shape[len(extents):rank]]


def read_v1_checkpoint(data: bytes) -> dict[str, Any]:
    """Every float32 tensor of a V1 (tensor-slice) checkpoint, as numpy arrays; raises if a tensor is not fully covered."""
    import numpy as np

    meta: dict[str, list[int]] = {}
    arrays: dict[str, Any] = {}
    filled: dict[str, int] = {}
    for key, value in table_entries(data):
        for field, _, item in proto_fields(value):
            if field == 1:  # SavedTensorSliceMeta
                for sub, _, tensor in proto_fields(item):
                    if sub != 1:
                        continue
                    info = {f: v for f, _, v in proto_fields(tensor)}
                    name, dtype = info[1].decode(), info.get(3, 1)
                    if dtype != 1:
                        raise ValueError(f"{name}: dtype {dtype} is not float32")
                    meta[name] = _shape(info[2])
                    arrays[name] = np.zeros(meta[name], dtype=np.float32)
                    filled[name] = 0
            elif field == 2:  # SavedSlice
                info: dict[int, Any] = {}
                for sub, _, part in proto_fields(item):
                    info[sub] = part
                name = info[1].decode()
                shape = meta[name]
                extents = _extents(info.get(2, b""), len(shape), shape)
                values = []
                content = b""
                for f, wire, v in proto_fields(info[3]):
                    if f == 4:
                        content = v
                    elif f == 5:
                        values.append(np.frombuffer(v, dtype="<f4"))  # packed (wire 2) or one fixed32 (wire 5)
                flat = np.frombuffer(content, dtype="<f4") if content else (np.concatenate(values) if values else np.zeros(0, np.float32))
                target = tuple(slice(s, s + n) for s, n in extents)
                count = int(np.prod([n for _, n in extents])) if extents else 1
                if flat.size != count:
                    raise ValueError(f"{name}: slice holds {flat.size} values for {count} positions")
                arrays[name][target] = flat.reshape([n for _, n in extents])
                filled[name] += count
        del key
    for name, shape in meta.items():
        if filled[name] != int(np.prod(shape)):
            raise ValueError(f"{name}: {filled[name]} of {int(np.prod(shape))} values present")
    return arrays


# ---------------------------------------------------------------------------------------------------------------------
# the model


def build_model(spec: VariantSpec):
    from torch import nn

    class EventRnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spec = spec
            sizes = (spec.input_size,) + spec.layers
            self.lstms = nn.ModuleList(nn.LSTM(sizes[i], sizes[i + 1], batch_first=True) for i in range(len(spec.layers)))
            for lstm in self.lstms:
                lstm.bias_hh_l0.requires_grad_(False)  # BasicLSTMCell has one bias; PyTorch's second stays zero
            self.dropout = nn.Dropout(1.0 - spec.dropout_keep_prob)
            self.output = nn.Linear(spec.layers[-1], spec.num_classes)

        def forward(self, inputs, state=None):
            """inputs [B, T, input_size] float; returns logits [B, T, C] and the per-layer (h, c) state."""
            import torch

            # Disable MKLDNN for this model's Windows CPU forwards to avoid native-stack overflow.
            # `flags` restores the caller's backend setting on exit; CUDA and non-Windows execution are unchanged.
            disable_mkldnn = sys.platform == "win32" and inputs.device.type == "cpu"
            with torch.backends.mkldnn.flags(enabled=False) if disable_mkldnn else nullcontext():
                x = inputs
                new_state = []
                for index, lstm in enumerate(self.lstms):
                    x, layer_state = lstm(x, None if state is None else state[index])
                    new_state.append(layer_state)
                    if self.training and spec.dropout_keep_prob < 1.0:
                        x = self.dropout(x)  # DropoutWrapper(output_keep_prob) on every layer, the last included
                return self.output(x), new_state

    return EventRnn()


def one_hot_inputs(indices, spec: VariantSpec):
    import torch

    return torch.nn.functional.one_hot(indices.long().clamp(min=0), spec.input_size).float()


def masked_cross_entropy(logits, labels, lengths):
    """`tf.reduce_mean(sparse_softmax_cross_entropy)` over the positions `flatten_maybe_padded_sequences` keeps."""
    import torch

    steps = logits.shape[1]
    mask = torch.arange(steps, device=logits.device)[None, :] < lengths[:, None]
    losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1).long().clamp(min=0),
                                               reduction="none").reshape(labels.shape)
    return (losses * mask).sum() / mask.sum(), mask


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


def clip_by_global_norm(params, clip_norm: float) -> float:
    """`tf.clip_by_global_norm` as `tf_slim.learning.create_train_op(clip_gradient_norm=...)` applies it:
    every gradient scaled by clip_norm / max(global_norm, clip_norm)."""
    import torch

    grads = [p.grad for p in params if p.grad is not None]
    norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads)))
    if clip_norm > 0 and norm > clip_norm:
        with torch.no_grad():
            for g in grads:
                g.mul_(clip_norm / norm)
    return norm


# ---------------------------------------------------------------------------------------------------------------------
# TensorFlow names -> the state dict


def _variable_names(spec: VariantSpec, layer: int) -> tuple[str, str]:
    if spec.tf_names == "legacy":
        prefix = f"RNN/MultiRNNCell/Cell{layer}/BasicLSTMCell/Linear"
        return f"{prefix}/Matrix", f"{prefix}/Bias"
    prefix = f"rnn/multi_rnn_cell/cell_{layer}/basic_lstm_cell"
    return f"{prefix}/kernel", f"{prefix}/bias"


def basic_lstm_to_torch(kernel, bias, input_size: int):
    """BasicLSTMCell kernel [in + H, 4H] (gates i, j, f, o) + bias -> nn.LSTM weight_ih, weight_hh, bias_ih, bias_hh
    (gates i, f, g, o), the forget bias folded into bias_ih."""
    import numpy as np

    units = kernel.shape[1] // 4
    if kernel.shape[0] != input_size + units:
        raise ValueError(f"kernel {kernel.shape} does not fit input {input_size} and {units} units")
    w = kernel.T
    i, j, f, o = np.split(w, 4, axis=0)
    w = np.concatenate([i, f, j, o], axis=0)
    bi, bj, bf, bo = np.split(bias, 4)
    b = np.concatenate([bi, bf + FORGET_BIAS, bj, bo]).astype(np.float32)
    return (np.ascontiguousarray(w[:, :input_size]), np.ascontiguousarray(w[:, input_size:]), b, np.zeros_like(b))


def model_variable(name: str) -> bool:
    return not ("Adam" in name or name.endswith("_power") or name == "global_step")


def tf_to_torch(spec: VariantSpec, weights: dict[str, Any]) -> dict[str, Any]:
    """Every model variable of the checkpoint mapped onto `build_model(spec)`; raises on anything left over."""
    remaining = {k: v for k, v in weights.items() if model_variable(k)}
    state: dict[str, Any] = {}
    size = spec.input_size
    for layer, units in enumerate(spec.layers):
        kernel_name, bias_name = _variable_names(spec, layer)
        kernel, bias = remaining.pop(kernel_name), remaining.pop(bias_name)
        if kernel.shape != (size + units, 4 * units):
            raise ValueError(f"{kernel_name} is {kernel.shape}; the {spec.name} network needs {(size + units, 4 * units)}")
        w_ih, w_hh, b_ih, b_hh = basic_lstm_to_torch(kernel, bias, size)
        state[f"lstms.{layer}.weight_ih_l0"], state[f"lstms.{layer}.weight_hh_l0"] = w_ih, w_hh
        state[f"lstms.{layer}.bias_ih_l0"], state[f"lstms.{layer}.bias_hh_l0"] = b_ih, b_hh
        size = units
    weight, bias = remaining.pop("fully_connected/weights"), remaining.pop("fully_connected/biases")
    if weight.shape != (size, spec.num_classes):
        raise ValueError(f"fully_connected/weights is {weight.shape}; expected {(size, spec.num_classes)}")
    state["output.weight"], state["output.bias"] = weight.T.copy(), bias
    if remaining:
        raise KeyError(f"unmapped checkpoint variables: {sorted(remaining)[:6]}")
    return state


def load_state(model: Any, state: dict[str, Any]) -> None:
    import torch

    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise KeyError(f"Magenta RNN weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")


def tensorflow_parameter_count(weights: dict[str, Any]) -> int:
    return int(sum(v.size for k, v in weights.items() if model_variable(k)))
