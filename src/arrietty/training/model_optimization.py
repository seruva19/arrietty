"""Execution helpers for the backend-neutral model optimization contract."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Any, Callable


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
_LOGGER = logging.getLogger(__name__)


@contextmanager
def replay_generator(generator: Any, state: Any):
    """Replay a block's explicit generator without advancing its live stream."""
    if generator is None:
        yield
        return
    current = generator.get_state()
    generator.set_state(state)
    try:
        yield
    finally:
        generator.set_state(current)


def _log(level: str, stage: str, message: str, details: dict[str, Any] | None) -> None:
    getattr(_LOGGER, level)("%s: %s", stage, message, extra={"optimization_details": details})


@dataclass
class ModelOptimizationSession:
    """Own the temporary block-swap patches for one loaded model."""

    model: Any
    quantized_modules: int = 0
    block_swap: Any = None

    def close(self) -> None:
        if self.block_swap is not None and getattr(self.model, "_arrietty_block_swap", None) is self.block_swap:
            from arrietty.training.block_swap import remove_transformer_block_swap

            remove_transformer_block_swap(self.model)
        self.block_swap = None

    def __enter__(self) -> ModelOptimizationSession:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def optimize_loaded_model(
    model: Any, config: Any, *, device: Any, log_event: LogFn | None = None,
    blocks: Any = None, mode: str = "train",
) -> ModelOptimizationSession:
    """Apply weight, activation and residency transforms to a loaded model.

    Keep the session open until the last forward and backward have completed.
    Weight quantization and checkpointing belong to the loaded model's lifetime.
    """
    from arrietty.block_swap_config import block_swap_requested

    trainer = config.trainer
    log_event = log_event or _log

    def resolved_blocks() -> tuple[Any, ...] | None:
        if callable(blocks) and not hasattr(blocks, "_modules"):
            return tuple(blocks())
        return tuple(blocks) if blocks is not None else None

    session = ModelOptimizationSession(model)
    session.quantized_modules = apply_model_optimization(model, config, device=device, log_event=log_event)

    def unsupported(message: str, strict: bool) -> None:
        if strict:
            from arrietty.config import ConfigError

            raise ConfigError(message)
        log_event("warning", "model", message, None)

    if mode == "train" and getattr(trainer, "gradient_checkpointing", False):
        from arrietty.runtime_capabilities import enable_gradient_checkpointing

        if not enable_gradient_checkpointing(model, blocks=resolved_blocks()):
            unsupported("Gradient checkpointing found no supported blocks in the loaded model.",
                        getattr(trainer, "gradient_checkpointing_fail_if_unsupported", True))
    if block_swap_requested(config):
        from arrietty.training.block_swap import find_sequential_blocks, install_transformer_block_swap

        explicit_blocks = resolved_blocks()
        sequence = explicit_blocks if explicit_blocks is not None else find_sequential_blocks(model)
        strict = getattr(trainer, "block_swap_fail_if_unsupported", True)
        if not sequence:
            unsupported("Transformer block swapping found no supported blocks in the loaded model.", strict)
        else:
            try:
                session.block_swap = install_transformer_block_swap(
                    model, sequence, config, device=device, log_event=log_event,
                )
            except ValueError as exc:
                unsupported(str(exc), strict)
    return session


def freeze_loaded_model(model: Any) -> Any:
    """Freeze an inference model when it is a torch module, returning it for chaining.

    Trainer contract tests often use narrow stand-ins at model-loading boundaries.
    Those stand-ins do not implement ``nn.Module``'s fluent ``requires_grad_`` API;
    treating it as optional keeps preflight mocks compatible while real modules are
    still frozen before frozen-weight quantization.
    """
    freeze = getattr(model, "requires_grad_", None)
    if callable(freeze):
        freeze(False)
    return model


def apply_model_optimization(model: Any, config: Any, *, device: Any, log_event: LogFn) -> int:
    """Apply supported weight transforms while preserving a cheap default no-op."""
    if getattr(config.trainer, "quantization_mode", "none") == "none":
        return 0
    from arrietty.training.frozen_quantization import quantize_frozen_linears

    return quantize_frozen_linears(model, config, device=device, log_event=log_event)


def tensor_bytes_for_audit(tensor: Any) -> bytes:
    """Canonical bytes for frozen-state audits, including quantized tensor classes.

    torchao and bitsandbytes storage tensors do not support the ordinary strided
    ``view(torch.uint8)`` path. Their public ``dequantize`` methods reconstruct the
    semantic frozen weight, which is the value those audits are meant to pin.
    """
    import torch

    dequantize = getattr(tensor, "dequantize", None)
    if callable(dequantize):
        tensor = dequantize()
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def phase_cpu_offload_enabled(config: Any) -> bool:
    """Return the compiled CPU/H2D phase-transfer decision for a backend runtime."""
    return getattr(config.trainer, "phase_offload_mode", "none") == "cpu"


def _same_device(actual: Any, target: Any) -> bool:
    if actual == target:
        return True
    if actual.type != target.type:
        return False
    if target.index is None:
        if target.type == "cuda":
            import torch
            return actual.index in (None, torch.cuda.current_device())
        return actual.index in (None, 0)
    if actual.index is None:
        if actual.type == "cuda":
            import torch
            return target.index == torch.cuda.current_device()
        return target.index == 0
    return actual.index == target.index


def move_unswapped_to_device(
    model: Any,
    device: Any,
    session: ModelOptimizationSession | None = None,
) -> Any:
    """Move unswapped parameters/buffers onto ``device`` without breaking quantized tensors.

    Calling ``nn.Module.to()`` on a module already holding torchao
    ``AffineQuantizedTensor`` weights raises ``NotImplementedError`` on
    ``aten._has_compatible_shallow_copy_type`` even when the tensor is already
    on ``device``. Moving only parameters/buffers whose device differs preserves
    quantized weights, tied tensors, and CPU-offloaded swapped blocks.
    """
    import torch

    target = torch.device(device)
    if not hasattr(model, "_modules"):
        return model.to(target)
    swapped_descendants: set[Any] = set()
    if session is not None and session.block_swap is not None:
        swapped = {session.block_swap.blocks[i] for i in session.block_swap.plan.swapped_indices}
        swapped_descendants = {child for block in swapped for child in block.modules()}

    moved_params: dict[int, Any] = {}
    moved_buffers: dict[int, Any] = {}
    with torch.inference_mode(False):
        for mod in model.modules():
            if mod in swapped_descendants:
                continue
            for name, param in list(mod._parameters.items()):
                if param is None or _same_device(param.device, target):
                    continue
                pid = id(param)
                if pid in moved_params:
                    mod._parameters[name] = moved_params[pid]
                    continue
                if type(param.data) is not torch.Tensor:
                    replacement = torch.nn.Parameter(
                        param.detach().to(target), requires_grad=param.requires_grad,
                    )
                    if param.grad is not None:
                        replacement.grad = (
                            param.grad.to(target)
                            if not _same_device(param.grad.device, target)
                            else param.grad
                        )
                    mod._parameters[name] = replacement
                    moved_params[pid] = replacement
                else:
                    param.data = param.data.to(target)
                    if param.grad is not None and not _same_device(param.grad.device, target):
                        param.grad = param.grad.to(target)
                    moved_params[pid] = param
            for name, buf in list(mod._buffers.items()):
                if buf is None or _same_device(buf.device, target):
                    continue
                bid = id(buf)
                if bid in moved_buffers:
                    mod._buffers[name] = moved_buffers[bid]
                    continue
                moved = buf.to(target)
                mod._buffers[name] = moved
                moved_buffers[bid] = moved
    return model
