from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from arrietty.training.lada_band_moa import (
    MoALinear,
    inject_lada_band_moa,
    load_moa_state_dict,
    moa_state_dict,
)


class Attention(nn.Module):
    def __init__(self, width: int = 3) -> None:
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = Attention()


class TinyModel(nn.Module):
    def __init__(self, layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(layers))
        self.head = nn.Linear(3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        for layer in self.layers:
            hidden = layer.self_attn.o_proj(
                layer.self_attn.q_proj(hidden) + layer.self_attn.v_proj(hidden)
            )
        return self.head(hidden)


def test_zero_initialized_adapter_preserves_base_output() -> None:
    base = nn.Linear(3, 2)
    expected_layer = copy.deepcopy(base)
    wrapped = MoALinear(base, dropout=0.0)
    inputs = torch.randn(2, 4, 3)
    torch.testing.assert_close(wrapped(inputs), expected_layer(inputs))


def test_router_mixes_experts_per_token_with_known_values() -> None:
    base = nn.Linear(2, 1, bias=False)
    nn.init.zeros_(base.weight)
    wrapped = MoALinear(base, rank=1, num_experts=2, alpha=1, dropout=0.0)
    with torch.no_grad():
        wrapped.router.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
        wrapped.lora_A.copy_(torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]]]))
        wrapped.lora_B.copy_(torch.tensor([[[2.0]], [[4.0]]]))
    inputs = torch.tensor([[[1.0, 3.0], [-1.0, 2.0]]])
    probabilities = torch.softmax(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), dim=-1)
    expected = torch.stack((probabilities[0, 0] * 2 + probabilities[0, 1] * 12,
                            probabilities[1, 0] * -2 + probabilities[1, 1] * 8)).reshape(1, 2, 1)
    torch.testing.assert_close(wrapped(inputs), expected)


def test_injection_freezes_backbone_and_only_adapter_receives_gradients() -> None:
    model = TinyModel(1)
    names = inject_lada_band_moa(model, dropout=0.0, expected_count=3)
    assert names == [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
    ]
    model(torch.randn(2, 3)).sum().backward()
    for name, parameter in model.named_parameters():
        is_adapter = name.endswith(("router.weight", "lora_A", "lora_B"))
        assert parameter.requires_grad is is_adapter
        if is_adapter:
            assert parameter.grad is not None
        else:
            assert parameter.grad is None


def test_official_target_coverage_is_exact_for_16_layers() -> None:
    model = TinyModel(16)
    names = inject_lada_band_moa(model, expected_count=48)
    assert len(names) == 48
    assert all(name.rsplit(".", 1)[-1] in {"q_proj", "v_proj", "o_proj"} for name in names)
    assert all(isinstance(model.get_submodule(name), MoALinear) for name in names)
    assert all(isinstance(layer.self_attn.k_proj, nn.Linear) for layer in model.layers)


def test_layer_selection_and_count_mismatch_are_strict() -> None:
    model = TinyModel(3)
    names = inject_lada_band_moa(model, last_n_layers=1, expected_count=3)
    assert all(name.startswith("layers.2.") for name in names)
    with pytest.raises(RuntimeError, match="expected 48"):
        inject_lada_band_moa(TinyModel(1), expected_count=48)


def test_adapter_state_roundtrip_is_strict() -> None:
    source = TinyModel(1)
    target = TinyModel(1)
    inject_lada_band_moa(source, dropout=0.0)
    inject_lada_band_moa(target, dropout=0.0)
    with torch.no_grad():
        for parameter in source.parameters():
            if parameter.requires_grad:
                parameter.uniform_(-0.5, 0.5)
    state = moa_state_dict(source)
    load_moa_state_dict(target, state)
    for name, value in moa_state_dict(target).items():
        torch.testing.assert_close(value, state[name])

    missing = dict(state)
    missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match="missing"):
        load_moa_state_dict(target, missing)
    with pytest.raises(RuntimeError, match="unexpected"):
        load_moa_state_dict(target, {**state, "extra.lora_A": torch.zeros(1)})


def test_adapter_state_rejects_dtype_mismatch_and_non_finite_values() -> None:
    model = TinyModel(1)
    inject_lada_band_moa(model, dropout=0.0)
    state = moa_state_dict(model)
    key = next(iter(state))

    wrong_dtype = dict(state)
    wrong_dtype[key] = wrong_dtype[key].to(torch.float64)
    with pytest.raises(RuntimeError, match=rf"wrong_dtypes=.*{key}"):
        load_moa_state_dict(model, wrong_dtype)

    non_finite = dict(state)
    non_finite[key] = non_finite[key].clone()
    non_finite[key].view(-1)[0] = torch.nan
    with pytest.raises(RuntimeError, match=rf"non_finite=.*{key}"):
        load_moa_state_dict(model, non_finite)
