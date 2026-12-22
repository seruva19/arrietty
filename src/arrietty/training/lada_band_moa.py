"""First-class mixture-of-adapters layers for LaDA Band training.

The implementation is intentionally independent of the research repository.  It
only depends on PyTorch and can therefore be exercised against small stand-in
models before a large LaDA Band checkpoint is loaded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import torch
from torch import nn

OFFICIAL_TARGET_MODULES = ("q_proj", "v_proj", "o_proj")
OFFICIAL_LAYER_COUNT = 16
OFFICIAL_REPLACEMENT_COUNT = OFFICIAL_LAYER_COUNT * len(OFFICIAL_TARGET_MODULES)
_LAYER_COMPONENT = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


class MoALinear(nn.Module):
    """A frozen linear layer plus a token-routed mixture of LoRA experts."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int = 4,
        num_experts: int = 2,
        alpha: float = 8.0,
        router_temperature: float = 1.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"base_layer must be nn.Linear, got {type(base_layer).__name__}")
        if rank <= 0:
            raise ValueError("rank must be positive")
        if num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if router_temperature <= 0:
            raise ValueError("router_temperature must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.base_layer = base_layer.requires_grad_(False)
        self.rank = int(rank)
        self.num_experts = int(num_experts)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.router_temperature = float(router_temperature)
        self.dropout = nn.Dropout(float(dropout))

        factory = {"device": base_layer.weight.device, "dtype": base_layer.weight.dtype}
        self.router = nn.Linear(base_layer.in_features, self.num_experts, bias=False, **factory)
        self.lora_A = nn.Parameter(
            torch.empty(self.num_experts, base_layer.in_features, self.rank, **factory)
        )
        self.lora_B = nn.Parameter(
            torch.empty(self.num_experts, self.rank, base_layer.out_features, **factory)
        )
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.router.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        adapter_inputs = self.dropout(inputs)
        router_weights = torch.softmax(
            self.router(adapter_inputs) / self.router_temperature,
            dim=-1,
        )
        low_rank = torch.einsum("...i,eir->...er", adapter_inputs, self.lora_A)
        expert_outputs = torch.einsum("...er,ero->...eo", low_rank, self.lora_B)
        mixture = torch.sum(expert_outputs * router_weights.unsqueeze(-1), dim=-2)
        return self.base_layer(inputs) + self.scaling * mixture


def _layer_index(module_name: str) -> int | None:
    match = _LAYER_COMPONENT.search(module_name)
    return int(match.group(1)) if match else None


def inject_lada_band_moa(
    model: nn.Module,
    *,
    rank: int = 4,
    num_experts: int = 2,
    alpha: float = 8.0,
    router_temperature: float = 1.0,
    dropout: float = 0.05,
    target_modules: Sequence[str] = OFFICIAL_TARGET_MODULES,
    layers: Sequence[int] | None = None,
    last_n_layers: int = 0,
    expected_count: int | None = None,
) -> list[str]:
    """Freeze ``model`` and replace selected linear projections with MoA layers.

    Targets match the final component of a module name, rather than arbitrary
    substrings. ``layers`` and ``last_n_layers`` select indices found in a
    ``layers.<index>`` name component. Set ``expected_count=48`` for the official
    16-layer q/v/o configuration.
    """
    if layers is not None and last_n_layers:
        raise ValueError("layers and last_n_layers are mutually exclusive")
    if last_n_layers < 0:
        raise ValueError("last_n_layers cannot be negative")
    targets = {str(name).strip() for name in target_modules if str(name).strip()}
    if not targets:
        raise ValueError("target_modules cannot be empty")

    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    ]
    selected_layers = set(int(index) for index in layers) if layers is not None else None
    if last_n_layers:
        found_layers = sorted({index for name, _ in candidates if (index := _layer_index(name)) is not None})
        selected_layers = set(found_layers[-last_n_layers:])

    replacements = [
        (name, module)
        for name, module in candidates
        if selected_layers is None or _layer_index(name) in selected_layers
    ]
    names = [name for name, _ in replacements]
    if not names:
        raise RuntimeError("no linear layers matched the requested LaDA Band MoA targets")
    if expected_count is not None and len(names) != expected_count:
        raise RuntimeError(f"expected {expected_count} LaDA Band MoA targets, found {len(names)}: {names}")

    model.requires_grad_(False)
    for name, linear in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            MoALinear(
                linear,
                rank=rank,
                num_experts=num_experts,
                alpha=alpha,
                router_temperature=router_temperature,
                dropout=dropout,
            ),
        )
    return names


def moa_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached adapter-only state dictionary suitable for saving."""
    adapter_names = _moa_state_names(model)
    return {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if name in adapter_names
    }


def load_moa_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Strictly load adapter-only state after structural and numeric validation."""
    adapter_names = _moa_state_names(model)
    expected = {name: value for name, value in model.state_dict().items() if name in adapter_names}
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    invalid_types = sorted(name for name in expected.keys() & state.keys() if not isinstance(state[name], torch.Tensor))
    comparable = (expected.keys() & state.keys()) - set(invalid_types)
    wrong_shapes = sorted(
        name for name in comparable if expected[name].shape != state[name].shape
    )
    wrong_dtypes = sorted(
        name for name in comparable if expected[name].dtype != state[name].dtype
    )
    non_finite = sorted(
        name for name in comparable if state[name].is_floating_point() and not torch.isfinite(state[name]).all()
    )
    if missing or unexpected or invalid_types or wrong_shapes or wrong_dtypes or non_finite:
        raise RuntimeError(
            "invalid LaDA Band MoA state: "
            f"missing={missing}, unexpected={unexpected}, invalid_types={invalid_types}, "
            f"wrong_shapes={wrong_shapes}, wrong_dtypes={wrong_dtypes}, non_finite={non_finite}"
        )
    current = model.state_dict()
    current.update(state)
    model.load_state_dict(current, strict=True)


def _moa_state_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for prefix, module in model.named_modules():
        if isinstance(module, MoALinear):
            stem = f"{prefix}." if prefix else ""
            names.update((f"{stem}router.weight", f"{stem}lora_A", f"{stem}lora_B"))
    return names


__all__ = [
    "MoALinear",
    "OFFICIAL_LAYER_COUNT",
    "OFFICIAL_REPLACEMENT_COUNT",
    "OFFICIAL_TARGET_MODULES",
    "inject_lada_band_moa",
    "load_moa_state_dict",
    "moa_state_dict",
]
