"""Deterministic rotated-int8 storage and execution for frozen Linear layers."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_INT8_MM_SUPPORT: dict[str, bool] = {}


def regular_hadamard(size: int, *, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """Return the symmetric regular-Hadamard matrix for a power-of-four size."""
    key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4:
        raise ValueError("regular Hadamard size must be at least 4")
    base = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        dtype=torch.float32,
    )
    matrix = base
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, base)
    if matrix.shape[0] != size:
        raise ValueError(f"regular Hadamard size {size} is not a power of four")
    result = (matrix / math.sqrt(size)).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = result
    return result


def largest_power_of_four_divisor(value: int) -> int:
    result = 1
    while value % (result * 4) == 0:
        result *= 4
    return result


def rotate_last_dimension(value: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply a self-inverse block regular-Hadamard rotation."""
    if block_size == 1:
        return value
    shape = value.shape
    blocks = value.reshape(-1, shape[-1] // block_size, block_size)
    rotation = regular_hadamard(block_size, device=value.device, dtype=value.dtype)
    return torch.matmul(blocks, rotation).reshape(shape)


def quantize_int8_rows(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrically quantize each row, returning int8 codes and fp32 scales."""
    value_fp32 = value.float()
    scales = value_fp32.abs().amax(dim=1) / 127.0
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = torch.round(value_fp32 / scales.unsqueeze(1)).clamp_(-127, 127).to(torch.int8)
    return codes, scales


def _dequantize_rows(codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (codes.float() * scales.unsqueeze(1)).to(dtype)


def _cuda_int8_mm_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    key = str(device)
    if key not in _INT8_MM_SUPPORT:
        try:
            left = torch.zeros((32, 64), dtype=torch.int8, device=device)
            right = torch.zeros((64, 32), dtype=torch.int8, device=device)
            torch._int_mm(left, right)
            _INT8_MM_SUPPORT[key] = True
        except (AttributeError, RuntimeError, NotImplementedError):
            _INT8_MM_SUPPORT[key] = False
    return _INT8_MM_SUPPORT[key]


def _int8_mm(
    inputs: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    rows = inputs.shape[0]
    activation_codes, activation_scales = quantize_int8_rows(inputs)
    padded_rows = math.ceil(rows / 32) * 32
    if padded_rows != rows:
        activation_codes = F.pad(activation_codes, (0, 0, 0, padded_rows - rows))
    output = torch.empty((rows, weight_codes.shape[0]), device=inputs.device, dtype=inputs.dtype)
    for start in range(0, weight_codes.shape[0], 4096):
        stop = min(start + 4096, weight_codes.shape[0])
        products = torch._int_mm(activation_codes, weight_codes[start:stop].t())[:rows]
        chunk = products.float() * activation_scales.unsqueeze(1) * weight_scales[start:stop].unsqueeze(0)
        if bias is not None:
            chunk = chunk + bias[start:stop].float()
        output[:, start:stop] = chunk.to(inputs.dtype)
    return output


class _Int8LinearStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        weight_codes: torch.Tensor,
        weight_scales: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight_codes, weight_scales)
        return _int8_mm(inputs, weight_codes, weight_scales, bias)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        weight_codes, weight_scales = ctx.saved_tensors
        return _chunked_input_gradient(grad_output, weight_codes, weight_scales), None, None, None


def _chunked_input_gradient(grad_output: torch.Tensor, codes: torch.Tensor,
                            scales: torch.Tensor) -> torch.Tensor:
    # The LM head can have hundreds of thousands of output rows. Never expand
    # its whole frozen matrix for one backward GEMM.
    grad_input = torch.zeros((grad_output.shape[0], codes.shape[1]),
                             device=grad_output.device, dtype=grad_output.dtype)
    for start in range(0, codes.shape[0], 4096):
        stop = min(start + 4096, codes.shape[0])
        weight = _dequantize_rows(codes[start:stop], scales[start:stop], grad_output.dtype)
        grad_input.addmm_(grad_output[:, start:stop], weight)
    return grad_input


def _chunked_dequantized_mm(inputs: torch.Tensor, codes: torch.Tensor,
                            scales: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    output = torch.empty((inputs.shape[0], codes.shape[0]), device=inputs.device, dtype=inputs.dtype)
    for start in range(0, codes.shape[0], 4096):
        stop = min(start + 4096, codes.shape[0])
        weight = _dequantize_rows(codes[start:stop], scales[start:stop], inputs.dtype)
        output[:, start:stop] = F.linear(inputs, weight, None if bias is None else bias[start:stop])
    return output


class _DequantizedLinearStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, codes: torch.Tensor,
                scales: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(codes, scales)
        return _chunked_dequantized_mm(inputs, codes, scales, bias)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        codes, scales = ctx.saved_tensors
        return _chunked_input_gradient(grad_output, codes, scales), None, None, None


class ConvRot8Linear(nn.Module):
    """Frozen Linear with regular-Hadamard-rotated, per-row int8 weights."""

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        rotation_size: int,
        weight_codes: torch.Tensor,
        weight_scales: torch.Tensor,
        bias: torch.Tensor | None,
        original_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("convrot8_weight", weight_codes.contiguous())
        # Byte storage prevents Module.to(dtype=...) from reducing scale precision.
        self.register_buffer("convrot8_scales", weight_scales.contiguous().view(torch.uint8))
        self.register_buffer("convrot8_rotation_size", torch.tensor(rotation_size, dtype=torch.int64))
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.register_buffer("_convrot8_dtype_anchor", torch.empty(0, dtype=original_dtype), persistent=False)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, maximum_rotation_size: int = 256) -> "ConvRot8Linear":
        if any(parameter.requires_grad for parameter in linear.parameters(recurse=False)):
            raise ValueError("ConvRot8 can replace only fully frozen Linear modules")
        if linear.weight.device.type == "meta":
            raise ValueError("ConvRot8 cannot quantize an unmaterialized meta Linear")
        rotation_size = min(maximum_rotation_size, largest_power_of_four_divisor(linear.in_features))
        if not cls.supports_shape(linear.in_features, linear.out_features, rotation_size):
            raise ValueError("Linear shape is not supported by ConvRot8")
        rotated_weight = rotate_last_dimension(linear.weight.detach().float(), rotation_size)
        weight_codes, weight_scales = quantize_int8_rows(rotated_weight)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rotation_size=rotation_size,
            weight_codes=weight_codes,
            weight_scales=weight_scales,
            bias=linear.bias,
            original_dtype=linear.weight.dtype,
        )

    @staticmethod
    def supports_shape(in_features: int, out_features: int, rotation_size: int | None = None) -> bool:
        rotation_size = rotation_size or min(256, largest_power_of_four_divisor(in_features))
        if in_features % 16 or out_features % 8 or rotation_size < 16:
            return False
        return in_features >= 128 or out_features % 16 == 0

    @property
    def weight_scales(self) -> torch.Tensor:
        return self.convrot8_scales.view(torch.float32)

    def dequantized_rotated_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = dtype or self._convrot8_dtype_anchor.dtype
        return _dequantize_rows(self.convrot8_weight, self.weight_scales, target_dtype)

    def dequantized_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = dtype or self._convrot8_dtype_anchor.dtype
        return rotate_last_dimension(self.dequantized_rotated_weight(target_dtype), int(self.convrot8_rotation_size))

    @property
    def weight(self) -> torch.Tensor:
        """Materialize an ordinary-basis compatibility view on demand."""
        return self.dequantized_weight()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output_shape = (*inputs.shape[:-1], self.out_features)
        rotated = rotate_last_dimension(inputs, int(self.convrot8_rotation_size)).reshape(-1, self.in_features)
        scales = self.weight_scales
        if rotated.numel() and _cuda_int8_mm_supported(rotated.device):
            try:
                if rotated.requires_grad:
                    output = _Int8LinearStraightThrough.apply(rotated, self.convrot8_weight, scales, self.bias)
                else:
                    output = _int8_mm(rotated, self.convrot8_weight, scales, self.bias)
                return output.reshape(output_shape)
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError):
                # Some CUDA builds expose _int_mm but reject individual legal-looking
                # shapes. Preserve correctness through the differentiable torch path.
                pass

        if rotated.requires_grad:
            with torch.no_grad():
                codes, activation_scales = quantize_int8_rows(rotated.detach())
                quantized = _dequantize_rows(codes, activation_scales, rotated.dtype)
            rotated = rotated + (quantized - rotated).detach()
            output = _DequantizedLinearStraightThrough.apply(rotated, self.convrot8_weight, scales, self.bias)
        else:
            output = _chunked_dequantized_mm(rotated, self.convrot8_weight, scales, self.bias)
        return output.reshape(output_shape)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, rotation_size={int(self.convrot8_rotation_size)}"
        )


def replace_frozen_linears(
    model: nn.Module, *, protected: set[nn.Module] | None = None,
) -> tuple[list[str], list[str]]:
    """Replace eligible frozen children and return converted and shape-skipped names."""
    converted: list[str] = []
    skipped: list[str] = []
    replacements: dict[int, ConvRot8Linear] = {}
    protected = protected or set()

    def visit(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent._modules.items()):
            if child is None or child in protected:
                continue
            path = f"{prefix}.{name}" if prefix else name
            existing = replacements.get(id(child))
            if existing is not None:
                parent._modules[name] = existing
                continue
            if isinstance(child, ConvRot8Linear):
                continue
            frozen = isinstance(child, nn.Linear) and not parametrize.is_parametrized(child) and not any(
                parameter.requires_grad for parameter in child.parameters(recurse=False)
            )
            if frozen:
                rotation_size = min(256, largest_power_of_four_divisor(child.in_features))
                if not ConvRot8Linear.supports_shape(child.in_features, child.out_features, rotation_size):
                    skipped.append(path)
                    continue
                replacement = ConvRot8Linear.from_linear(child)
                replacements[id(child)] = replacement
                parent._modules[name] = replacement
                converted.append(path)
                continue
            visit(child, path)

    visit(model, "")
    return converted, skipped
