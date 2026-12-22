"""Native adapters, frozen weight storage and training memory controls."""

from __future__ import annotations

import math
import json
import re
from itertools import islice
from contextlib import contextmanager, nullcontext
from copy import copy
from fnmatch import fnmatchcase
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from arrietty.block_swap_config import block_swap_requested
from arrietty.config_base import ConfigError
from arrietty.training import lora_utils
from arrietty.training.block_swap import active_adapter_gate as active_gate


def _factor(size, limit):
    return next(i for i in range(min(limit, math.isqrt(size)), 0, -1) if size % i == 0)


def _shapes(kind, out, width, rank, pissa=False, magnitude=False):
    if kind in ("lora", "dora_rows"):
        result = {"lora_A": (rank, width), "lora_B": (out, rank)}
        if pissa:
            result.update(initial_A=(rank, width), initial_B=(out, rank))
    elif kind == "lokr":
        a, b = _factor(out, rank), _factor(width, rank)
        result = {"kron_A": (a, b), "kron_B": (out // a, width // b)}
    elif kind == "loha":
        result = {f"hada_{key}{i}": shape for i in (1, 2)
                  for key, shape in (("A", (rank, width)), ("B", (out, rank)))}
    elif kind == "oft":
        block = min(width, max(2, rank))
        result = {"core": (math.ceil(width / block), block, block)}
    elif kind == "lora_xs":
        if rank > min(out, width):
            raise ConfigError("LoRA-XS rank exceeds weight dimensions")
        result = {"basis_U": (out, rank), "basis_V": (rank, width), "core": (rank, rank)}
    else:
        raise ConfigError(f"Unknown adapter type: {kind}")
    if kind == "dora_rows" or (kind == "lokr" and magnitude):
        result["magnitude"] = (out,)
    return result


def _cayley(weight, core, scale):
    block = core.size(-1)
    width = weight.size(1)
    q = (core - core.mT) * scale
    if width % block:
        valid = torch.arange(core.size(0) * block, device=core.device).view(-1, block) < width
        q = q * (valid[:, :, None] & valid[:, None, :])
    eye = torch.eye(block, device=q.device)
    rotation = torch.linalg.solve(eye - q, eye + q)
    blocks = F.pad(weight, (0, -width % block)).view(weight.size(0), -1, block)
    return torch.einsum("obi,bij->obj", blocks, rotation).flatten(1)[:, :width]


def _delta(weight, parts, scale):
    """Use the same FP32 math in the differentiable path and streaming merge."""
    p = {k: v.float() for k, v in parts.items()}
    if "lora_A" in p:
        update = p["lora_B"] @ p["lora_A"]
        if "initial_A" in p:
            update = update - p["initial_B"] @ p["initial_A"]
    elif "kron_A" in p:
        update = torch.kron(p["kron_A"].contiguous(), p["kron_B"].contiguous())
    elif "hada_A1" in p:
        update = (p["hada_B1"] @ p["hada_A1"]) * (p["hada_B2"] @ p["hada_A2"])
    elif "basis_U" in p:
        update = p["basis_U"] @ p["core"] @ p["basis_V"]
    else:
        return _cayley(weight, p["core"], scale) - weight
    delta = update * scale
    if "magnitude" in p:
        direction = weight + delta
        norm = direction.norm(dim=1).clamp_min(1e-12)
        magnitude = p["magnitude"]
        if "base_row_norm" in p:
            # Rebase quantized magnitudes on the actual matrix used for training or merge.
            magnitude = weight.norm(dim=1) * (magnitude / p["base_row_norm"])
        delta = direction * (magnitude / norm)[:, None] - weight
    return delta


def validate_shapes(shape, parts, metadata, target):
    rank = metadata["rank"]
    if len(shape) != 2:
        raise ConfigError(f"Invalid {target} projection dimensions")
    expected = _shapes(metadata.get("adapter_type", "lora"), *shape, rank,
                       metadata.get("init_mode") == "pissa", metadata.get("lokr_dora", False))
    if "base_row_norm" in parts and "magnitude" in expected:
        expected["base_row_norm"] = expected["magnitude"]
    actual = {k: tuple(v.shape) for k, v in parts.items() if k != "base_bias"}
    if actual != expected or not all(v.is_floating_point() for v in parts.values()):
        raise ConfigError(f"{target} adapter rank, shape or dtype mismatch")


def merged_weight(base, parts, metadata):
    rank = metadata["rank"]
    scale = metadata["alpha"] / (math.sqrt(rank) if metadata.get("use_rslora") else rank)
    weight = base.float()
    return weight + _delta(weight, parts, scale)


def loop_layer(layer, x, gate, **kwargs):
    token = active_gate.set(gate)
    try:
        return layer(x, **kwargs)
    finally:
        active_gate.reset(token)


class _BaseProjection:
    adapters_enabled = True

    def forward(self, x):
        output = self._adapt(x)
        gate = active_gate.get()
        if gate is None or not self.adapters_enabled:
            return output
        base = self._base_forward(x, frozen=True)
        return torch.lerp(base, output, gate.to(output))

    def _prepare_bias(self, bias_mode):
        bias = self.base.bias
        if bias is not None and bias_mode in ("all", "lora_only"):
            self.register_buffer("original_bias", bias.detach().clone(), persistent=False)
            if bias.dtype == torch.float16:
                self.base.bias = nn.Parameter(bias.detach().float())
            self.base.bias.requires_grad_(True)

    def _base_forward(self, x, *, frozen=False):
        if hasattr(self, "original_bias"):
            bias = self.bias if self.adapters_enabled and not frozen else self.original_bias
            return F.linear(x, self.weight.to(x.dtype), bias.to(x.dtype))
        return self.base(x)


class LoRALinear(_BaseProjection, lora_utils.LoRALinear):
    _adapt = lora_utils.LoRALinear.forward

    def __init__(self, base, *, rank, alpha, dropout=0.0, bias_mode="none", use_rslora=False, init_mode="default"):
        super().__init__(base, rank=rank, alpha=alpha, dropout=dropout, bias_mode=bias_mode,
                         use_rslora=use_rslora, init_mode=init_mode)
        self._prepare_bias(bias_mode)


class _WeightAdapter(_BaseProjection, nn.Module):
    def __init__(self, base, *, rank, alpha, dropout=0.0, bias_mode="none", use_rslora=False,
                 init_mode="default", lokr_dora=False):
        super().__init__()
        if rank < 1:
            raise ConfigError("Adapter rank must be positive")
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.scaling = alpha / (math.sqrt(rank) if use_rslora else rank)
        self.dropout = nn.Dropout(dropout)
        self._prepare_bias(bias_mode)
        weight = base.weight.detach()
        opts = dict(device=weight.device, dtype=torch.float32 if weight.dtype == torch.float16 else weight.dtype)
        if self.kind == "dora_rows" or (self.kind == "lokr" and lokr_dora):
            self.magnitude = nn.Parameter(weight.float().norm(dim=1))
            self.register_buffer("initial_magnitude", self.magnitude.detach().clone(), persistent=False)
        if self.kind == "dora_rows":
            factors = lora_utils.LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout, bias_mode=bias_mode,
                                            use_rslora=use_rslora, init_mode=init_mode)
            self.lora_A, self.lora_B = factors.lora_A, factors.lora_B
            for key, value in factors.named_buffers():
                self.register_buffer(key, value)
            return
        if init_mode != "default":
            raise ConfigError(f"Unsupported initialization for {self.kind}")
        shapes = _shapes(self.kind, *weight.shape, rank, magnitude=lokr_dora)
        if self.kind == "lora_xs":
            u, _, vh = torch.linalg.svd(weight.float(), full_matrices=False)
            self.register_buffer("basis_U", u[:, :rank].to(**opts).contiguous())
            self.register_buffer("basis_V", vh[:rank].to(**opts).contiguous())
        for name, shape in shapes.items():
            if name.startswith("basis_") or name == "magnitude":
                continue
            value = torch.zeros(shape, **opts)
            if name not in ("core", "kron_B", "hada_B2"):
                nn.init.kaiming_uniform_(value, a=math.sqrt(5))
            self.register_parameter(name, nn.Parameter(value))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def compute_delta_weight(self):
        return _delta(self.weight.float(), adapter_parts(self), self.scaling)

    def compute_merged_weight(self):
        return self.weight.float() + self.compute_delta_weight()

    def _adapt(self, x):
        base = self._base_forward(x)
        if not self.adapters_enabled:
            return base
        value = self.dropout(x)
        if self.kind == "lora_xs":
            update = value.to(self.core.dtype) @ self.basis_V.T @ self.core.T @ self.basis_U.T
            return base + (update * self.scaling).to(base.dtype)
        return base + F.linear(value, self.compute_delta_weight().to(value.dtype)).to(base.dtype)


class DoRARowsLinear(_WeightAdapter):
    kind = "dora_rows"


class LoKrLinear(_WeightAdapter):
    kind = "lokr"


class LoHALinear(_WeightAdapter):
    kind = "loha"


class OFTLinear(_WeightAdapter):
    kind = "oft"


class LoRAXSLinear(_WeightAdapter):
    kind = "lora_xs"


ADAPTERS = {"lora": LoRALinear, **{c.kind: c for c in (DoRARowsLinear, LoKrLinear, LoHALinear, OFTLinear, LoRAXSLinear)}}
ADAPTER_TYPES = (lora_utils.LoRALinear, _WeightAdapter)
ADAPTER_KEYS = {"lora_A", "lora_B", "initial_A", "initial_B", "base_bias", "magnitude", "base_row_norm", "kron_A", "kron_B",
                "hada_A1", "hada_B1", "hada_A2", "hada_B2", "core", "basis_U", "basis_V"}


def adapter_parts(module):
    parts = dict(module.named_parameters(recurse=False))
    parts.update((k, v) for k, v in module.named_buffers(recurse=False) if k in ADAPTER_KEYS)
    if module.bias is not None and module.bias.requires_grad:
        parts["base_bias"] = module.bias
    return parts


def adapter_state_dict(model):
    state = {f"{name}.{key}": value.detach().cpu().contiguous()
            for name, module in model.named_modules() if isinstance(module, ADAPTER_TYPES)
            for key, value in adapter_parts(module).items()}
    state.update({k: v.detach().cpu().contiguous() for k, v in model.named_parameters() if k.endswith(".visit_gates")})
    return state


@torch.no_grad()
def validate_effective_update(model):
    for layer in model.modules():
        if isinstance(layer, ADAPTER_TYPES):
            if hasattr(layer, "original_bias") and not torch.equal(layer.bias.float(), layer.original_bias.float()):
                return
            if hasattr(layer, "initial_magnitude") and not hasattr(layer, "base_row_norm"):
                # CPU initialization and CUDA validation can round the same norm differently.
                parts = adapter_parts(layer)
                if torch.equal(layer.magnitude, layer.initial_magnitude):
                    parts["magnitude"] = layer.weight.float().norm(dim=1)
                delta = _delta(layer.weight.float(), parts, layer.scaling)
            else:
                delta = layer.compute_delta_weight()
            if delta.any():
                return
    raise ConfigError("Final adapter has no effective update")


@contextmanager
def adapters_disabled(model):
    previous = [(m, m.adapters_enabled) for m in model.modules() if isinstance(m, ADAPTER_TYPES)]
    try:
        for module, _ in previous:
            module.adapters_enabled = False
        with torch.no_grad():
            yield
    finally:
        for module, enabled in previous:
            module.adapters_enabled = enabled


def matches_scope(name, scope):
    if scope == "both":
        return True
    path = name.lower().replace("_", "")
    cross = any(k in path for k in ("crossatt", "attn2", "encoderatt", "xatt", "cross."))
    if scope == "cross":
        return cross
    return not cross and any(k in path for k in ("attn", "attention", "self."))


@dataclass(frozen=True)
class AdapterPolicy:
    adapter_type: str = "lora"
    use_rslora: bool = False
    init_mode: str = "default"
    b_lora_preset: str = "full"
    attention_scope: str = "both"
    exclude_patterns: tuple[str, ...] = ()
    lokr_dora: bool = False
    peft_enabled: bool = True


MODEL_EQ_BANDS = ("sub_structure", "structure", "harmony", "melody", "timbre", "air")
MODEL_EQ_LAYER_TYPES = ("self_attn", "cross_attn", "mlp")
MEASURED_EQ_AXES = ("rhythm", "harmony", "timbre", "vocal", "high_air")
MODEL_EQ_PRESETS: dict[str, dict[str, float]] = {
    "flat": {k: 1.0 for k in MODEL_EQ_BANDS + MODEL_EQ_LAYER_TYPES},
    "tight_structure": {
        "sub_structure": 1.35, "structure": 1.25, "harmony": 1.0,
        "melody": 0.9, "timbre": 0.85, "air": 0.8,
        "self_attn": 1.15, "cross_attn": 1.0, "mlp": 0.9,
    },
    "rich_harmony": {
        "sub_structure": 0.9, "structure": 1.0, "harmony": 1.4,
        "melody": 1.3, "timbre": 1.05, "air": 0.95,
        "self_attn": 1.05, "cross_attn": 1.2, "mlp": 1.0,
    },
    "bright_air": {
        "sub_structure": 0.85, "structure": 0.9, "harmony": 1.0,
        "melody": 1.1, "timbre": 1.3, "air": 1.45,
        "self_attn": 0.95, "cross_attn": 1.0, "mlp": 1.2,
    },
}
LAYER_DEPTH_PATTERN = re.compile(r"(?:^|\.)(?:(?:\w+_)?(?:layers|blocks)|h)\.(\d+)\.")


def parse_block_eq_bands(raw) -> dict[str, float]:
    """Normalize Model EQ band weights from dict, tuple-of-pairs, JSON string, or None."""
    all_keys = tuple(dict.fromkeys(MODEL_EQ_BANDS + MODEL_EQ_LAYER_TYPES + MEASURED_EQ_AXES))
    if raw is None or raw == "" or raw == () or raw == {}:
        return {k: 1.0 for k in all_keys}
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ConfigError("block_eq_bands must be valid JSON") from exc
    elif isinstance(raw, (list, tuple)):
        try:
            data = dict(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError("block_eq_bands sequence must contain (key, weight) pairs") from exc
    if not isinstance(data, dict):
        raise ConfigError("block_eq_bands must be a mapping")
    allowed = set(all_keys)
    result = {k: 1.0 for k in all_keys}
    for key, value in data.items():
        if key not in allowed:
            raise ConfigError(f"Unknown Model EQ band: {key}")
        if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= float(value) <= 2.0:
            raise ConfigError(f"Model EQ weight for {key} must be finite in [0.0, 2.0]")
        result[key] = float(value)
    return result


@dataclass(frozen=True)
class MeasuredModelEqProfile:
    """Empirically probed per-layer musical sensitivity profile (Model EQ v2)."""

    model_id: str
    layer_sensitivities: dict[str, dict[str, float]]
    axes: tuple[str, ...] = MEASURED_EQ_AXES
    method: str = "ablation_fisher"
    version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ConfigError("MeasuredModelEqProfile model_id must be non-empty")
        if not self.axes or any(not isinstance(ax, str) or not ax.strip() for ax in self.axes):
            raise ConfigError("MeasuredModelEqProfile axes must be non-empty strings")
        if not isinstance(self.layer_sensitivities, dict):
            raise ConfigError("MeasuredModelEqProfile layer_sensitivities must be a mapping")
        for layer, scores in self.layer_sensitivities.items():
            if not isinstance(layer, str) or not isinstance(scores, dict):
                raise ConfigError("MeasuredModelEqProfile layer_sensitivities entries must map layer -> {axis: float}")
            for ax, val in scores.items():
                if type(val) not in (int, float) or not math.isfinite(val) or float(val) < 0.0:
                    raise ConfigError(f"Invalid sensitivity score for {layer}.{ax}: {val!r}")

    def dominant_axis(self, layer_name: str) -> str | None:
        scores = self.layer_sensitivities.get(layer_name)
        if not scores:
            return None
        return max(self.axes, key=lambda ax: float(scores.get(ax, 0.0)))

    def layer_gain(self, layer_name: str, axis_weights: dict[str, float]) -> float:
        scores = self.layer_sensitivities.get(layer_name)
        if not scores:
            return 1.0
        total = sum(max(0.0, float(scores.get(ax, 0.0))) for ax in self.axes)
        if total <= 1e-12:
            return 1.0
        weighted = sum(
            (max(0.0, float(scores.get(ax, 0.0))) / total) * float(axis_weights.get(ax, 1.0))
            for ax in self.axes
        )
        return float(max(0.0, min(2.0, weighted)))

    def to_dict(self) -> dict[str, object]:
        return {
            "version": int(self.version),
            "model_id": self.model_id,
            "method": self.method,
            "axes": list(self.axes),
            "layer_sensitivities": {
                layer: {ax: float(round(float(scores.get(ax, 0.0)), 6)) for ax in self.axes}
                for layer, scores in sorted(self.layer_sensitivities.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "MeasuredModelEqProfile":
        if not isinstance(data, dict):
            raise ConfigError("MeasuredModelEqProfile JSON must be an object")
        axes_raw = data.get("axes", list(MEASURED_EQ_AXES))
        if not isinstance(axes_raw, (list, tuple)) or not axes_raw:
            raise ConfigError("MeasuredModelEqProfile axes must be a non-empty list")
        sens_raw = data.get("layer_sensitivities")
        if not isinstance(sens_raw, dict):
            raise ConfigError("MeasuredModelEqProfile requires layer_sensitivities mapping")
        cleaned: dict[str, dict[str, float]] = {}
        for layer, row in sens_raw.items():
            if not isinstance(row, dict):
                raise ConfigError(f"Invalid sensitivity map for layer {layer!r}")
            cleaned[str(layer)] = {str(k): float(v) for k, v in row.items()}
        return cls(
            model_id=str(data.get("model_id", "")),
            layer_sensitivities=cleaned,
            axes=tuple(str(a) for a in axes_raw),
            method=str(data.get("method", "ablation_fisher")),
            version=int(data.get("version", 1)),
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "MeasuredModelEqProfile":
        target = Path(path)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Cannot load MeasuredModelEqProfile from {target}") from exc
        return cls.from_dict(payload)


def probe_layer_eq_profile(
    model: nn.Module,
    probe_pairs: dict[str, list[tuple[object, object]] | tuple[tuple[object, object], ...]],
    *,
    forward_fn=None,
    loss_fn=None,
    model_id: str = "custom",
    layer_names=None,
    ablation_scale: float = 0.0,
    include_fisher: bool = True,
) -> MeasuredModelEqProfile:
    """Measure per-layer musical axis sensitivity via forward-ablation + Fisher gradient norms."""
    if not isinstance(probe_pairs, dict) or not probe_pairs:
        raise ConfigError("probe_pairs must be a non-empty mapping of axis -> [(pos_input, neg_input), ...]")
    axes = tuple(str(ax) for ax in probe_pairs.keys())
    if any(not ax.strip() for ax in axes):
        raise ConfigError("probe_pairs axis names must be non-empty strings")

    named_linears: list[tuple[str, nn.Linear]] = []
    allowed_set = set(layer_names) if layer_names is not None else None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (allowed_set is None or name in allowed_set):
            named_linears.append((name, mod))
    if not named_linears:
        raise ConfigError("No nn.Linear layers found to probe in model")

    run_forward = forward_fn or (lambda m, inp: m(inp))
    compute_contrast = loss_fn or (lambda out_pos, out_neg: (out_pos.float() - out_neg.float()).pow(2).mean())

    raw_ablation: dict[str, dict[str, float]] = {name: {ax: 0.0 for ax in axes} for name, _ in named_linears}
    raw_fisher: dict[str, dict[str, float]] = {name: {ax: 0.0 for ax in axes} for name, _ in named_linears}

    prev_training = {mod: mod.training for mod in model.modules()}
    prev_req_grad = {name: mod.weight.requires_grad for name, mod in named_linears}
    model.eval()
    try:
        for ax, pairs in probe_pairs.items():
            pair_list = list(pairs)
            if not pair_list:
                raise ConfigError(f"probe_pairs[{ax!r}] must contain at least one (pos, neg) pair")
            # 1) Forward-ablation sensitivity: how strongly zeroing/scaling layer output shifts contrast.
            with torch.no_grad():
                base_diffs = []
                for pos_inp, neg_inp in pair_list:
                    out_pos = run_forward(model, pos_inp).float()
                    out_neg = run_forward(model, neg_inp).float()
                    base_diffs.append(out_pos - out_neg)
                for name, mod in named_linears:
                    shift_acc = 0.0

                    def _ablate(_m, _args, out):
                        return out * ablation_scale

                    handle = mod.register_forward_hook(_ablate)
                    try:
                        for pair_idx, (pos_inp, neg_inp) in enumerate(pair_list):
                            abl_pos = run_forward(model, pos_inp).float()
                            abl_neg = run_forward(model, neg_inp).float()
                            abl_diff = abl_pos - abl_neg
                            shift_acc += float((base_diffs[pair_idx] - abl_diff).pow(2).mean().sqrt().item())
                    finally:
                        handle.remove()
                    raw_ablation[name][ax] = shift_acc / float(len(pair_list))

            # 2) Fisher sensitivity: RMS weight gradient norm on the axis contrast objective.
            if include_fisher:
                if torch.is_inference_mode_enabled():
                    raise ConfigError(
                        "probe_layer_eq_profile(include_fisher=True) cannot run inside torch.inference_mode(); "
                        "exit inference_mode or set include_fisher=False"
                    )
                weight_params = [mod.weight for _, mod in named_linears]
                with torch.enable_grad():
                    for _, mod in named_linears:
                        mod.weight.requires_grad_(True)
                    for pos_inp, neg_inp in pair_list:
                        out_pos = run_forward(model, pos_inp)
                        out_neg = run_forward(model, neg_inp)
                        contrast_loss = compute_contrast(out_pos, out_neg)
                        if contrast_loss.requires_grad:
                            grads = torch.autograd.grad(
                                contrast_loss,
                                weight_params,
                                allow_unused=True,
                                retain_graph=False,
                            )
                            for (name, mod), grad in zip(named_linears, grads):
                                if grad is not None:
                                    # First-order Taylor-Fisher saliency |W * grad| attributes sensitivity to active weights.
                                    taylor_rms = float(
                                        (mod.weight.detach().float() * grad.detach().float())
                                        .pow(2)
                                        .mean()
                                        .sqrt()
                                        .item()
                                    )
                                    raw_fisher[name][ax] += taylor_rms / float(len(pair_list))
    finally:
        for name, mod in named_linears:
            mod.weight.requires_grad_(prev_req_grad[name])
        for mod, was_training in prev_training.items():
            mod.train(was_training)

    # Normalize each axis across probed layers so scores live cleanly in [0.0, 1.0].
    sensitivities: dict[str, dict[str, float]] = {name: {} for name, _ in named_linears}
    for ax in axes:
        max_abl = max((raw_ablation[name][ax] for name, _ in named_linears), default=0.0)
        max_fis = max((raw_fisher[name][ax] for name, _ in named_linears), default=0.0) if include_fisher else 0.0
        for name, _ in named_linears:
            a_norm = (raw_ablation[name][ax] / max_abl) if max_abl > 1e-12 else 0.0
            if include_fisher and max_fis > 1e-12:
                f_norm = raw_fisher[name][ax] / max_fis
                score = 0.5 * a_norm + 0.5 * f_norm
            else:
                score = a_norm
            sensitivities[name][ax] = float(max(0.0, min(1.0, score)))

    return MeasuredModelEqProfile(
        model_id=model_id,
        layer_sensitivities=sensitivities,
        axes=axes,
        method="ablation_fisher" if include_fisher else "ablation",
        version=1,
    )


def infer_layer_depth(names) -> int:
    """Infer total transformer block count using the shared layer-index regex."""
    return 1 + max((int(m[1]) for name in names if (m := LAYER_DEPTH_PATTERN.search(name))), default=-1)


def classify_layer_eq(
    name: str,
    depth: int,
    band_weights: dict[str, float],
    *,
    measured_profile: MeasuredModelEqProfile | None = None,
) -> float:
    """Compute effective EQ gain for a projection name from measured profile or depth band + layer type."""
    if matches_scope(name, "cross"):
        layer_type = "cross_attn"
    elif matches_scope(name, "self"):
        layer_type = "self_attn"
    else:
        layer_type = "mlp"
    type_gain = float(band_weights.get(layer_type, 1.0))

    if measured_profile is not None and name in measured_profile.layer_sensitivities:
        return float(measured_profile.layer_gain(name, band_weights)) * type_gain

    match = LAYER_DEPTH_PATTERN.search(name)
    if match and depth > 1:
        norm_depth = min(1.0, max(0.0, int(match[1]) / (depth - 1)))
    elif match:
        norm_depth = 0.0
    else:
        norm_depth = 0.5
    band_idx = min(len(MODEL_EQ_BANDS) - 1, int(norm_depth * len(MODEL_EQ_BANDS)))
    band = MODEL_EQ_BANDS[band_idx]
    return float(band_weights.get(band, 1.0)) * type_gain


def selected_layer_names(names, section, targets):
    """Apply the same targeting policy to live projection names and checkpoint inventories."""
    depth = infer_layer_depth(names)
    pattern = LAYER_DEPTH_PATTERN
    exclusions = section.exclude_patterns
    # Preserve explicit legacy targets unless a new targeting policy is active.
    if not section.peft_enabled:
        exclusions = ()
    for name in names:
        if not lora_utils._matches_target(name, targets):
            continue
        if not matches_scope(name, section.attention_scope):
            continue
        if any(p.lower() in name.lower() or fnmatchcase(name, p) for p in exclusions):
            continue
        if section.b_lora_preset != "full":
            match = pattern.search(name)
            early = match and int(match[1]) < max(1, round(depth * 2 / 3))
            if section.b_lora_preset == "style":
                if not early and not name.endswith(("prompt_proj", "lyric_proj")):
                    continue
            elif early or (not match and not any(k in name for k in ("mlp", "ffn", "flow_head", "audio_out", "out_proj"))):
                continue
        yield name


def selected_layers(model, section, targets):
    layers = dict(model.named_modules())
    for name in selected_layer_names(layers, section, targets):
        if isinstance(layers[name], nn.Linear):
            yield name, layers[name]


def apply_adapters(model, lora, section, targets, rank_map=None):
    layers = dict(selected_layers(model, section, targets))
    if rank_map is not None:
        if not isinstance(rank_map, dict) or set(rank_map) - layers.keys() or any(
            type(rank) is not int or rank < 1 for rank in rank_map.values()
        ):
            raise ConfigError("Invalid Fisher rank map for selected modules")
        model.fisher_rank_map = rank_map
    replaced = []
    for name, layer in layers.items():
        rank = (rank_map or {}).get(name, lora.rank)
        options = {"lokr_dora": section.lokr_dora} if section.adapter_type == "lokr" else {}
        new = ADAPTERS[section.adapter_type](layer, rank=rank, alpha=lora.alpha, dropout=lora.dropout,
                                             bias_mode=lora.bias, use_rslora=section.use_rslora,
                                             init_mode=section.init_mode, **options)
        parent, attr = lora_utils._resolve_parent(model, name)
        setattr(parent, attr, new)
        replaced.append(name)
    return replaced


apply_peft_adapters = apply_adapters


def optimizer_groups(model, learning_rate, ratio, gate_ratio=1):
    if ratio == gate_ratio == 1:
        return list(lora_utils.iter_trainable_parameters(model))
    slow, fast, gates = [], [], []
    for name, value in model.named_parameters():
        if value.requires_grad:
            key = name.rsplit(".", 1)[-1]
            if key == "visit_gates":
                gates.append(value)
                continue
            (fast if key in {"core", "magnitude", "lora_B", "hada_B1", "hada_B2", "kron_B"} else slow).append(value)
    return [{"params": params, "lr": lr} for params, lr in ((slow, learning_rate), (fast, learning_rate * ratio), (gates, learning_rate * gate_ratio))
            if params]


def is_nf4_quantizable_linear(name, module):
    """Check projection type and path. Only frozen weights are replaced by quantize_frozen."""
    if not isinstance(module, nn.Linear):
        return False
    path = name.lower().replace("_", "")
    return not any(k in path for k in ("embed", "lmhead", "norm", "loop", "orthoinj", "timestep",
                                       "tembed", "flowhead", "finalproj", "refiner", "injection"))


class FP8ScaledLinear(nn.Module):
    """Store one FP32 scale per output channel. Matmul uses the input dtype."""

    def __init__(self, base):
        super().__init__()
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            raise ConfigError("fp8_scaled requires torch.float8_e4m3fn")
        self.in_features, self.out_features = base.in_features, base.out_features
        self.bias = base.bias
        self.dtype = base.weight.dtype
        w = base.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / torch.finfo(dtype).max
        self.register_buffer("scale", scale)
        try:
            self.register_buffer("packed", (w / scale).clamp(-448, 448).to(dtype))
        except RuntimeError as exc:
            raise ConfigError("fp8_scaled is unavailable on this device") from exc

    @property
    def weight(self):
        return (self.packed.float() * self.scale).to(self.dtype)

    def _project(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight.to(x.dtype), bias)

    def forward(self, x):
        # Reconstruct the frozen matrix for backward instead of retaining a
        # dequantized copy per layer for the duration of a long sequence.
        if x.requires_grad and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self._project, x, use_reentrant=False)
        return self._project(x)


def bitsandbytes():
    try:
        import bitsandbytes as bnb
        return bnb
    except (ImportError, OSError, RuntimeError) as exc:
        raise ConfigError("This option requires a working bitsandbytes installation") from exc


class _NF4Linear(nn.Module):
    def __init__(self, base, device, bnb):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.dtype = base.weight.dtype
        self.bias = base.bias
        try:
            self.linear = bnb.nn.Linear4bit(self.in_features, self.out_features, bias=False,
                                            compute_dtype=self.dtype, quant_type="nf4")
            self.linear.load_state_dict({"weight": base.weight.detach().cpu()})
            self.linear.requires_grad_(False).to(device)
        except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
            raise ConfigError("bitsandbytes could not quantize the frozen weights to NF4") from exc

    @property
    def weight(self):
        weight = self.linear.weight
        return bitsandbytes().functional.dequantize_4bit(weight.data, weight.quant_state).to(self.dtype)

    def forward(self, x):
        output = self.linear(x)
        return output if self.bias is None else output + self.bias.to(output.dtype)


def quantize_frozen(model, mode, device, *, bnb_loader=None, nf4_layer=None):
    if mode == "none":
        return
    if mode == "nf4_dynamic":
        bnb = (bnb_loader or bitsandbytes)()
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ConfigError("nf4_dynamic requires bitsandbytes with CUDA support")
    elif mode != "fp8_scaled":
        raise ConfigError(f"Unknown frozen weight format: {mode}")
    # Resolve by name so replaced full-precision weights can be freed immediately.
    names = [name for name, layer in model.named_modules()
             if is_nf4_quantizable_linear(name, layer) and not layer.weight.requires_grad]
    for name in names:
        parent, attr = lora_utils._resolve_parent(model, name)
        layer = getattr(parent, attr)
        replacement = FP8ScaledLinear(layer) if mode == "fp8_scaled" else (nf4_layer or _NF4Linear)(layer, device, bnb)
        setattr(parent, attr, replacement)
        if isinstance(parent, _WeightAdapter) and hasattr(parent, "magnitude"):
            with torch.no_grad():
                norm = replacement.weight.float().norm(dim=1).clamp_min(1e-12)
                parent.register_buffer("base_row_norm", norm)
                parent.magnitude.copy_(norm)


def offload_encoders(*encoders):
    for encoder in encoders:
        obj = getattr(encoder, "_tokenizer", encoder)
        if hasattr(obj, "to"):
            obj.to("cpu")
        elif hasattr(obj, "model") and hasattr(obj.model, "to"):
            obj.model.to("cpu")


def activation_context(section, device):
    if section.cpu_activation_offload and device.type == "cuda":
        return torch.autograd.graph.save_on_cpu(pin_memory=True)
    return nullcontext()


def swap_requested(config):
    return block_swap_requested(config)


def place_model(model, tower, config, device, log_event, *, force_swap=False):
    from arrietty.training.block_swap import install_transformer_block_swap

    if force_swap or swap_requested(config):
        layers = getattr(tower, "layers", getattr(tower, "blocks", tower))
        if not block_swap_requested(config):
            config = copy(config)
            config.trainer = copy(config.trainer)
            config.trainer.block_swap_count = max(1, len(layers) // 2)
        try:
            controller = install_transformer_block_swap(model, layers, config, device=device, log_event=log_event)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if controller is not None:
            return controller
    model.to(device)
    return nullcontext()


def optimizer_step(optimizer, scheduler, scaler, parameters, max_norm, *, strict=False):
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=strict and not scaler.is_enabled())
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if scaler.get_scale() < old_scale:
        return False
    scheduler.step()
    return True


def compute_fisher_rank_map(model, batches_iter, *, base_rank, min_rank, max_rank, target_modules,
                            loss_fn=None, fisher_sensitivity_batches=None, section=None, output_path=None):
    """Estimate mean diagonal Fisher and trade equal parameter budgets between projections."""
    layers = dict(selected_layers(model, section or AdapterPolicy(), target_modules))
    if not layers or not 1 <= min_rank <= base_rank <= max_rank:
        raise ConfigError("Invalid Fisher targets or rank bounds")
    weights = [layer.weight for layer in layers.values()]
    flags = [w.requires_grad for w in weights]
    scores = dict.fromkeys(layers, 0.0)
    count = 0
    try:
        for w in weights:
            w.requires_grad_(True)
        for batch in islice(batches_iter, fisher_sensitivity_batches):
            loss = loss_fn(model, batch) if loss_fn else model(batch)
            loss = getattr(loss, "loss", loss)
            grads = torch.autograd.grad(loss, weights, allow_unused=True)
            for name, grad in zip(layers, grads):
                if grad is not None:
                    scores[name] += grad.detach().float().square().mean().item()
            count += 1
            del grads, loss
    finally:
        for w, flag in zip(weights, flags):
            w.requires_grad_(flag)
    if not count or not all(math.isfinite(v) for v in scores.values()):
        raise ConfigError("Empty or non-finite Fisher calibration")
    costs = {name: sum(layer.weight.shape) for name, layer in layers.items()}
    ranks = dict.fromkeys(layers, base_rank)
    # Integer exchanges preserve the exact A+B budget even for rectangular projections.
    order = sorted(scores, key=scores.get)
    mean = sum(scores.values()) / count / len(scores)
    for high in reversed(order):
        if scores[high] / count <= mean:
            break
        for low in order:
            if scores[low] / count >= mean or ranks[high] == max_rank:
                break
            unit = math.gcd(costs[low], costs[high])
            give, take = costs[high] // unit, costs[low] // unit
            limit = max_rank
            if section and section.init_mode == "pissa":
                limit = min(limit, *layers[high].weight.shape)
            n = max(0, min((ranks[low] - min_rank) // give, (limit - ranks[high]) // take))
            ranks[low] -= give * n
            ranks[high] += take * n
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(ranks, indent=2), encoding="utf-8")
    return ranks


class MuonOptimizer(torch.optim.Optimizer):
    """Orthogonalized Nesterov momentum with AdamW for vectors and scalars."""

    def __init__(self, params, lr=1e-3, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict otherwise casts the moments to the BF16 parameter dtype.
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            for param, index in zip(group["params"], saved["params"]):
                for key, value in state_dict["state"].get(index, {}).items():
                    if torch.is_tensor(value):
                        self.state[param][key] = value.detach().to(param.device, torch.float32).clone()

    def direction(self, grad, state):
        momentum = state.setdefault("momentum", torch.zeros_like(grad))
        if grad.ndim != 2:
            step = state["step"] = state.get("step", 0) + 1
            variance = state.setdefault("variance", torch.zeros_like(grad))
            variance.lerp_(grad.square(), 0.001)
            momentum.lerp_(grad, 0.1)
            return (momentum / (1 - 0.9**step)) / ((variance / (1 - 0.999**step)).sqrt() + 1e-8)
        momentum.lerp_(grad, 0.05)
        x = grad.lerp(momentum, 0.95)
        rows, cols = x.shape
        if rows > cols:
            x = x.T
        x = x / x.norm().clamp_min(1e-7)
        for _ in range(5):
            gram = x @ x.T
            x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
        return (x.T if rows > cols else x) * math.sqrt(max(1, rows / cols))

    @torch.no_grad()
    def step(self, closure=None):
        with torch.enable_grad():
            loss = closure() if closure else None
        for group in self.param_groups:
            lr = group["lr"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                update = self.direction(param.grad.float(), state)
                weight = param
                if param.dtype in (torch.float16, torch.bfloat16):
                    if "master" not in state:
                        state["master"] = param.detach().float()
                    weight = state["master"]
                weight.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr)
                if weight is not param:
                    param.copy_(weight)
        return loss


class CAMEOptimizer(MuonOptimizer):
    """Confidence-guided adaptive updates with factored gradient and residual moments."""

    @staticmethod
    def _factor(state, key, square, rate):
        row = state.setdefault(key + "_row", torch.zeros_like(square[:, 0]))
        col = state.setdefault(key + "_col", torch.zeros_like(square[0]))
        row.lerp_(square.mean(1), rate)
        col.lerp_(square.mean(0), rate)
        return (row / row.mean().clamp_min(1e-38)).rsqrt()[:, None] * col.rsqrt()

    def direction(self, grad, state):
        square = grad.square() + 1e-30
        if grad.ndim == 2:
            update = grad * self._factor(state, "variance", square, 0.001)
        else:
            variance = state.setdefault("variance", torch.zeros_like(grad))
            update = grad * variance.lerp_(square, 0.001).rsqrt()
        update = update / update.square().mean().sqrt().clamp_min(1)
        momentum = state.setdefault("momentum", torch.zeros_like(grad)).lerp_(update, 0.1)
        if grad.ndim != 2:
            return momentum
        residual = (update - momentum).square() + 1e-16
        return momentum * self._factor(state, "residual", residual, 0.0001)


class ProdigyOptimizer(torch.optim.Optimizer):
    """Built-in MIT Prodigy (Mishchenko & Defazio, ICML 2024) d-adaptation optimizer.

    Uses pure PyTorch without requiring external ``prodigyopt``. Estimates the
    distance ``d`` from initialization automatically so ``lr=1.0`` works across
    ranks and datasets while still respecting per-group LR multipliers such as
    ``loraplus_lr_ratio``.
    """

    def __init__(
        self,
        params,
        lr: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.999),
        beta3: float | None = None,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decouple: bool = True,
        use_bias_correction: bool = False,
        safeguard_warmup: bool = False,
        d0: float = 1e-6,
        d_coef: float = 1.0,
        growth_rate: float = float("inf"),
        fsdp_in_use: bool = False,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if d0 <= 0.0 or d_coef <= 0.0 or growth_rate < 1.0:
            raise ValueError("Prodigy requires d0 > 0, d_coef > 0, and growth_rate >= 1.0")
        defaults = dict(
            lr=lr,
            betas=betas,
            beta3=math.sqrt(betas[1]) if beta3 is None else beta3,
            eps=eps,
            weight_decay=weight_decay,
            decouple=decouple,
            use_bias_correction=use_bias_correction,
            safeguard_warmup=safeguard_warmup,
            d=d0,
            d0=d0,
            d_coef=d_coef,
            growth_rate=growth_rate,
            k=0,
            d_numerator=0.0,
            fsdp_in_use=fsdp_in_use,
        )
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            for param, index in zip(group["params"], saved["params"]):
                for key, value in state_dict["state"].get(index, {}).items():
                    if torch.is_tensor(value):
                        self.state[param][key] = value.detach().to(param.device, torch.float32).clone()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            beta3 = group["beta3"]
            eps = group["eps"]
            decay = group["weight_decay"]
            decouple = group["decouple"]
            use_bias_correction = group["use_bias_correction"]
            safeguard_warmup = group["safeguard_warmup"]
            d = group["d"]
            d0 = group["d0"]
            d_coef = group["d_coef"]
            growth_rate = group["growth_rate"]
            lr = group["lr"]
            k = group["k"]

            if use_bias_correction:
                bias_correction = math.sqrt(1.0 - beta2 ** (k + 1)) / (1.0 - beta1 ** (k + 1))
            else:
                bias_correction = 1.0
            dlr = d * lr * bias_correction

            d_denom_sq = 0.0
            d_num_inc = 0.0
            d_scale = d / d0 if safeguard_warmup else (d * d) / d0
            has_grad = False

            for p in group["params"]:
                if p.grad is None:
                    continue
                has_grad = True
                grad = p.grad.detach().float()
                if grad.is_sparse:
                    raise RuntimeError("ProdigyOptimizer does not support sparse gradients")

                state = self.state[p]
                if "exp_avg" not in state:
                    state["p0"] = p.detach().float().clone()
                    state["s"] = torch.zeros_like(state["p0"])
                    state["exp_avg"] = torch.zeros_like(state["p0"])
                    state["exp_avg_sq"] = torch.zeros_like(state["p0"])
                    if p.dtype in (torch.float16, torch.bfloat16):
                        state["master"] = p.detach().float().clone()

                x = state.get("master", p)
                x_fp32 = x if x.dtype == torch.float32 else x.float()

                if not decouple and decay != 0.0:
                    grad = grad.add(x_fp32, alpha=decay)

                p0 = state["p0"]
                s = state["s"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                d_num_inc += float((d_scale * torch.sum(grad * (p0 - x_fp32))).item())
                s.mul_(beta3).add_(grad, alpha=(1.0 - beta3) * d_scale)
                d_denom_sq += float(s.abs().sum().item())

            if not has_grad:
                continue

            d_numerator = beta3 * group["d_numerator"] + (1.0 - beta3) * d_num_inc
            if d_denom_sq > 0.0 and d_numerator > 0.0:
                d_hat = d_coef * d_numerator / d_denom_sq
                if math.isfinite(d_hat):
                    d = max(d, min(growth_rate * d, d_hat))
            group["d_numerator"] = d_numerator
            group["d"] = d
            group["k"] = k + 1

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().float()
                state = self.state[p]
                x = state.get("master", p)
                if not decouple and decay != 0.0:
                    grad = grad.add(x.float(), alpha=decay)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(grad, alpha=(1.0 - beta1) * d)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=(1.0 - beta2) * d * d)

                denom = exp_avg_sq.sqrt().add_(eps * d)
                if decouple and decay != 0.0:
                    x.mul_(1.0 - dlr * decay)
                x.addcdiv_(exp_avg, denom, value=-dlr)
                if x is not p:
                    p.copy_(x)

        return loss
