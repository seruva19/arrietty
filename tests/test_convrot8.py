from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import arrietty.training.convrot8 as convrot8
from arrietty.config import ConfigError
from arrietty.training.convrot8 import (
    ConvRot8Linear,
    _cuda_int8_mm_supported,
    _int8_mm,
    quantize_int8_rows,
    regular_hadamard,
    replace_frozen_linears,
    rotate_last_dimension,
)
from arrietty.training.frozen_quantization import quantize_frozen_linears_with_policy


def _frozen_linear(in_features: int = 64, out_features: int = 32) -> nn.Linear:
    torch.manual_seed(17)
    linear = nn.Linear(in_features, out_features)
    linear.requires_grad_(False)
    return linear


def test_regular_hadamard_is_deterministic_orthogonal_and_self_inverse() -> None:
    first = regular_hadamard(16, device="cpu", dtype=torch.float32)
    second = regular_hadamard(16, device="cpu", dtype=torch.float32)

    assert first.data_ptr() == second.data_ptr()
    assert torch.equal(first, first.T)
    assert torch.allclose(first @ first, torch.eye(16), atol=0, rtol=0)
    assert torch.equal(first.sum(dim=1), torch.ones(16))


def test_convrot8_stores_int8_and_matches_reference_cpu_forward() -> None:
    quantized = ConvRot8Linear.from_linear(_frozen_linear())
    inputs = torch.randn(2, 3, 64)

    rotated = rotate_last_dimension(inputs, int(quantized.convrot8_rotation_size))
    expected = F.linear(rotated, quantized.dequantized_rotated_weight(inputs.dtype), quantized.bias)

    assert quantized.convrot8_weight.dtype == torch.int8
    assert quantized.convrot8_scales.dtype == torch.uint8
    assert quantized.weight_scales.dtype == torch.float32
    assert not tuple(quantized.parameters())
    assert torch.equal(quantized(inputs), expected)


def test_cpu_straight_through_value_and_input_gradient_match_reference() -> None:
    quantized = ConvRot8Linear.from_linear(_frozen_linear())
    inputs = torch.randn(5, 64, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_(True)

    actual = quantized(inputs)
    rotated = rotate_last_dimension(reference_inputs, int(quantized.convrot8_rotation_size))
    codes, scales = quantize_int8_rows(rotated.detach())
    quantized_activations = (codes.float() * scales.unsqueeze(1)).to(rotated.dtype)
    straight_through = rotated + (quantized_activations - rotated).detach()
    expected = F.linear(
        straight_through,
        quantized.dequantized_rotated_weight(rotated.dtype),
        quantized.bias,
    )
    actual.square().sum().backward()
    expected.square().sum().backward()

    assert torch.equal(actual, expected)
    assert torch.allclose(inputs.grad, reference_inputs.grad, atol=1e-6, rtol=1e-6)


def test_replacement_is_frozen_only_and_preserves_adapter_gradients() -> None:
    class AdapterModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = _frozen_linear()
            self.down = nn.Linear(64, 4, bias=False)
            self.up = nn.Linear(4, 32, bias=False)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return self.base(value) + self.up(self.down(value))

    model = AdapterModel()
    converted, skipped = replace_frozen_linears(model)
    inputs = torch.randn(3, 64, requires_grad=True)
    model(inputs).square().mean().backward()

    assert converted == ["base"]
    assert skipped == []
    assert isinstance(model.base, ConvRot8Linear)
    assert isinstance(model.down, nn.Linear) and isinstance(model.up, nn.Linear)
    assert model.down.weight.grad is not None
    assert model.up.weight.grad is not None
    assert inputs.grad is not None


def test_replacement_skips_incompatible_shapes_and_reuses_shared_modules() -> None:
    supported = _frozen_linear()
    model = nn.ModuleDict({"first": supported, "shared": supported, "small": _frozen_linear(15, 8)})

    converted, skipped = replace_frozen_linears(model)

    assert converted == ["first"]
    assert skipped == ["small"]
    assert model["first"] is model["shared"]


def test_convrot8_state_dict_round_trip_preserves_runtime_output() -> None:
    quantized = ConvRot8Linear.from_linear(_frozen_linear())
    restored = copy.deepcopy(quantized)
    with torch.no_grad():
        restored.convrot8_weight.zero_()
    restored.load_state_dict(quantized.state_dict())
    inputs = torch.randn(4, 64)

    assert set(quantized.state_dict()) == {
        "convrot8_weight",
        "convrot8_scales",
        "convrot8_rotation_size",
        "bias",
    }
    assert torch.equal(restored(inputs), quantized(inputs))


def test_policy_rejects_non_frozen_mode_and_logs_conversion() -> None:
    model = nn.Sequential(_frozen_linear())
    events = []
    with pytest.raises(ConfigError, match="Frozen Weights Only"):
        quantize_frozen_linears_with_policy(
            model,
            mode="convrot8",
            frozen_only=False,
            fail_if_unsupported=True,
            device=torch.device("cpu"),
            log_event=lambda *args: events.append(args),
        )

    converted = quantize_frozen_linears_with_policy(
        model,
        mode="convrot8",
        frozen_only=True,
        fail_if_unsupported=True,
        device=torch.device("cpu"),
        log_event=lambda *args: events.append(args),
    )

    assert converted == 1
    assert isinstance(model[0], ConvRot8Linear)
    assert events[-1][3]["mode"] == "convrot8"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_int8_matmul_and_input_gradient_match_explicit_reference() -> None:
    device = torch.device("cuda")
    if not _cuda_int8_mm_supported(device):
        pytest.skip("torch._int_mm is unavailable on this CUDA device")
    quantized = ConvRot8Linear.from_linear(_frozen_linear()).to(device)
    inputs = torch.randn(35, 64, device=device, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_(True)

    actual = quantized(inputs)
    rotated_reference = rotate_last_dimension(reference_inputs, int(quantized.convrot8_rotation_size))
    expected = _int8_mm(
        rotated_reference,
        quantized.convrot8_weight,
        quantized.weight_scales,
        quantized.bias,
    )
    actual.sum().backward()
    dequantized = quantized.dequantized_rotated_weight(inputs.dtype)
    gradient_reference = rotate_last_dimension(
        torch.ones_like(actual) @ dequantized,
        int(quantized.convrot8_rotation_size),
    )

    assert torch.equal(actual, expected)
    assert torch.allclose(inputs.grad, gradient_reference, atol=2e-3, rtol=2e-3)


def test_int8_backward_dequantizes_bounded_weight_chunks(monkeypatch) -> None:
    codes = torch.randint(-100, 100, (8200, 32), dtype=torch.int8)
    scales = torch.rand(8200) / 100
    upstream = torch.randn(3, 8200)
    expected = upstream @ convrot8._dequantize_rows(codes, scales, upstream.dtype)
    original = convrot8._dequantize_rows
    chunk_sizes = []

    def bounded_dequantize(rows, row_scales, dtype):
        chunk_sizes.append(rows.shape[0])
        assert rows.shape[0] <= 4096
        return original(rows, row_scales, dtype)

    monkeypatch.setattr(convrot8, "_dequantize_rows", bounded_dequantize)
    context = type("Context", (), {"saved_tensors": (codes, scales)})()
    actual, *_ = convrot8._Int8LinearStraightThrough.backward(context, upstream)
    assert chunk_sizes == [4096, 4096, 8]
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_int8_forward_limits_product_width_and_matches_full_reference(monkeypatch) -> None:
    inputs = torch.randn(33, 64)
    codes = torch.randint(-100, 100, (8200, 64), dtype=torch.int8)
    scales = torch.rand(8200) / 100
    bias = torch.randn(8200)
    activation_codes, activation_scales = convrot8.quantize_int8_rows(inputs)
    full = activation_codes.to(torch.int32) @ codes.to(torch.int32).T
    expected = (full.float() * activation_scales[:, None] * scales[None, :] + bias).to(inputs.dtype)
    widths = []

    def bounded_mm(left, right):
        widths.append(right.shape[1])
        assert right.shape[1] <= 4096
        return left.to(torch.int32) @ right.to(torch.int32)

    monkeypatch.setattr(torch, "_int_mm", bounded_mm)
    actual = convrot8._int8_mm(inputs, codes, scales, bias)
    assert widths == [4096, 4096, 8]
    assert torch.equal(actual, expected)


def test_cpu_fallback_keeps_large_frozen_weight_chunked_during_backward(monkeypatch) -> None:
    linear = nn.Linear(64, 8208).requires_grad_(False)
    quantized = ConvRot8Linear.from_linear(linear)
    inputs = torch.randn(3, 64, requires_grad=True)
    reference = inputs.detach().clone().requires_grad_(True)
    rotated = rotate_last_dimension(reference, int(quantized.convrot8_rotation_size))
    codes, scales = quantize_int8_rows(rotated.detach())
    fake_quantized = (codes.float() * scales[:, None]).to(rotated.dtype)
    expected = F.linear(rotated + (fake_quantized - rotated).detach(),
                        quantized.dequantized_rotated_weight(inputs.dtype), quantized.bias)
    original = convrot8._dequantize_rows
    sizes = []

    def bounded_dequantize(rows, row_scales, dtype):
        sizes.append(rows.shape[0])
        assert rows.shape[0] <= 4096
        return original(rows, row_scales, dtype)

    monkeypatch.setattr(convrot8, "_dequantize_rows", bounded_dequantize)
    actual = quantized(inputs)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert sizes.count(4096) == 4  # Two chunks each in forward and backward.
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.allclose(inputs.grad, reference.grad, atol=1e-4, rtol=1e-4)
