from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn
from torch.nn.utils import parametrize

from arrietty.config import ConfigError, RunConfig


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]


def _is_frozen_linear(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and not parametrize.is_parametrized(module)
        and not any(parameter.requires_grad for parameter in module.parameters(recurse=False))
    )


def _adapter_modules(model: nn.Module) -> set[nn.Module]:
    # PEFT reads the adapter projection's dtype before its forward. It also
    # freezes adapters on reload, so requires_grad alone cannot identify them.
    adapter_paths = {"lora_A", "lora_B", "lora_magnitude_vector", "modules_to_save"}
    return {
        module for name, module in model.named_modules(remove_duplicate=False)
        if adapter_paths.intersection(name.split("."))
    }


def _quantize_nf4(model: nn.Module, device: torch.device) -> int:
    from bitsandbytes.nn import Linear4bit, Params4bit

    protected = _adapter_modules(model)
    for module in model.modules():
        fp32_modules = (
            *(getattr(module, "_keep_in_fp32_modules", None) or ()),
            *(getattr(module, "_keep_in_fp32_modules_strict", None) or ()),
        )
        if fp32_modules:
            protected.update(
                child for name, child in module.named_modules()
                if any(f".{prefix}." in f".{name}." for prefix in fp32_modules)
            )
    replacements: dict[nn.Module, nn.Module] = {}
    biases: dict[nn.Parameter, nn.Parameter] = {}
    bindings: list[tuple[nn.Module, str, nn.Module]] = []
    for parent in model.modules():
        # PyTorch's fused encoder path reads its Linear weights directly.
        if isinstance(parent, (nn.MultiheadAttention, nn.TransformerEncoderLayer)):
            continue
        for name, child in parent._modules.items():
            if type(child) is not nn.Linear or child in protected or not _is_frozen_linear(child):
                continue
            if child not in replacements:
                replacement = Linear4bit(
                    child.in_features, child.out_features, bias=False,
                    compress_statistics=True, quant_type="nf4",
                )
                replacement.weight = Params4bit(
                    child.weight.detach(), requires_grad=False, quant_type="nf4",
                    compress_statistics=True, module=replacement,
                )
                replacements[child] = replacement.to(device).train(child.training)
                if child.bias is not None:
                    bias_data = child.bias.detach().to(device)
                    if child.bias not in biases:
                        biases[child.bias] = (
                            child.bias if bias_data.device == child.bias.device
                            else nn.Parameter(bias_data, requires_grad=False)
                        )
                    replacement.bias = biases[child.bias]
            bindings.append((parent, name, replacements[child]))
    for parent, name, replacement in bindings:
        setattr(parent, name, replacement)
    return len(replacements)


def _quantize_fp8_scaled(model: nn.Module, device: torch.device) -> int:
    from arrietty.training.peft_native import FP8ScaledLinear

    protected = _adapter_modules(model)
    replacements: dict[nn.Module, nn.Module] = {}
    bindings: list[tuple[nn.Module, str, nn.Module]] = []
    for parent in model.modules():
        if isinstance(parent, (nn.MultiheadAttention, nn.TransformerEncoderLayer)):
            continue
        for name, child in parent._modules.items():
            if type(child) is not nn.Linear or child in protected or not _is_frozen_linear(child):
                continue
            if child not in replacements:
                replacements[child] = FP8ScaledLinear(child).to(device).train(child.training)
            bindings.append((parent, name, replacements[child]))
    for parent, name, replacement in bindings:
        setattr(parent, name, replacement)
    return len(replacements)


def quantize_frozen_linears(
    model: nn.Module,
    config: RunConfig,
    *,
    device: torch.device,
    log_event: LogFn,
) -> int:
    return quantize_frozen_linears_with_policy(
        model,
        mode=config.trainer.quantization_mode,
        frozen_only=config.trainer.quantize_frozen_only,
        fail_if_unsupported=config.trainer.quantization_fail_if_unsupported,
        device=device,
        log_event=log_event,
    )


def quantize_frozen_linears_with_policy(
    model: nn.Module,
    *,
    mode: str,
    frozen_only: bool,
    fail_if_unsupported: bool,
    device: torch.device,
    log_event: LogFn,
) -> int:
    if mode == "none":
        return 0
    if mode not in {"int8", "nf4", "convrot8", "fp8_scaled"}:
        raise ConfigError(f"Unsupported frozen-weight quantization mode: {mode}")
    if not frozen_only:
        raise ConfigError(f"{mode} LoRA training requires Frozen Weights Only to remain enabled")
    if mode == "fp8_scaled":
        count = _quantize_fp8_scaled(model, torch.device(device))
        log_event(
            "info",
            "quantization",
            f"Quantized {count} frozen Linear modules with FP8ScaledLinear weights.",
            {"mode": mode, "modules": count, "frozen_only": True, "runtime_device": str(device)},
        )
        return count
    if mode == "nf4":
        try:
            if torch.device(device).type != "cuda":
                raise ConfigError("NF4 frozen-weight quantization requires a CUDA device")
            count = _quantize_nf4(model, torch.device(device))
        except (ImportError, OSError, RuntimeError, ConfigError) as exc:
            if fail_if_unsupported:
                raise ConfigError(f"NF4 frozen-weight quantization requires working bitsandbytes CUDA support: {exc}") from exc
            log_event("warning", "quantization", f"Skipping NF4 frozen-weight quantization: {exc}", None)
            return 0
        log_event("info", "quantization", f"Quantized {count} frozen Linear modules with NF4 weights.",
                  {"mode": mode, "modules": count, "frozen_only": True})
        return count
    if mode == "convrot8":
        from arrietty.training.convrot8 import replace_frozen_linears

        converted, skipped = replace_frozen_linears(model, protected=_adapter_modules(model))
        log_event(
            "info",
            "quantization",
            f"Quantized {len(converted)} frozen Linear modules with ConvRot8 weights.",
            {
                "mode": mode,
                "modules": len(converted),
                "frozen_only": True,
                "shape_skipped": len(skipped),
                "runtime_device": str(device),
            },
        )
        if skipped:
            log_event(
                "warning",
                "quantization",
                f"Skipped {len(skipped)} frozen Linear modules whose shapes are not ConvRot8-compatible.",
                {"mode": mode, "modules": len(skipped)},
            )
        return len(converted)
    try:
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
    except ImportError as exc:
        if fail_if_unsupported:
            raise ConfigError("int8 frozen-weight quantization requires torchao") from exc
        log_event("warning", "quantization", "torchao is unavailable; continuing without int8 quantization.", None)
        return 0

    selected: list[str] = []
    protected = _adapter_modules(model)

    def frozen_linear(module: nn.Module, fqn: str) -> bool:
        matches = module not in protected and _is_frozen_linear(module)
        if matches:
            selected.append(fqn)
        return matches

    quantize_(
        model,
        Int8WeightOnlyConfig(),
        filter_fn=frozen_linear,
        device=device,
    )
    log_event(
        "info",
        "quantization",
        f"Quantized {len(selected)} frozen Linear modules with int8 weight-only tensors.",
        {"mode": mode, "modules": len(selected), "frozen_only": True},
    )
    return len(selected)
