from __future__ import annotations

from typing import Any


_NUM_WORKER_BACKENDS = {
    "acestep", "funmusic", "muse", "songbloom", "songgeneration", "stable_audio3",
}
_GRADIENT_CHECKPOINTING_BACKENDS = {
    "acemusic_flash", "acestep", "audioldm", "audioldm2", "tango", "tango2", "jasco", "magnet", "musicgen_style", "audiogen", "diffrhythm", "musecontrollite", "musicldm", "fluxmusic", "heartlib", "minimax_music3", "muse", "musicgen", "openmusic", "mustango", "songgen", "shao",
    "songbloom", "songgeneration", "yue",
}
_ENCODER_OFFLOAD_BACKENDS = {"acestep", "diffrhythm", "fluxmusic"}
_BACKEND_UNSUPPORTED_RUNTIME_FIELDS = {
    "funmusic": {"device", "batch_size", "offload_encoder"},
    "muse": {"device", "offload_encoder"},
    "stable_audio3": {
        "device", "precision", "gradient_accumulation", "epochs", "max_grad_norm",
        "gradient_checkpointing", "offload_encoder",
    },
}


def runtime_fields_for_backend(backend: str, fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A backend module may declare RUNTIME_FLAGS = {"num_workers": bool,
    # "gradient_checkpointing": bool, "offload_encoder": bool, "unsupported": {...}}
    # rather than being added to the sets above.
    from arrietty.backend_facts import backend_attribute
    from arrietty.training.optimization_capabilities import optimization_capabilities

    declared = backend_attribute(backend, "RUNTIME_FLAGS") or {}
    optimizations = optimization_capabilities(backend)
    supported = {
        "num_workers": declared.get("num_workers", backend in _NUM_WORKER_BACKENDS),
        "gradient_checkpointing": declared.get(
            "gradient_checkpointing", optimizations.gradient_checkpointing or backend in _GRADIENT_CHECKPOINTING_BACKENDS,
        ),
        "offload_encoder": declared.get("offload_encoder", optimizations.offload_encoder or backend in _ENCODER_OFFLOAD_BACKENDS),
    }
    unsupported = set(declared.get("unsupported", _BACKEND_UNSUPPORTED_RUNTIME_FIELDS.get(backend, set())))
    return [
        field for field in fields
        if supported.get(str(field.get("key")), True) and str(field.get("key")) not in unsupported
    ]


def logging_hidden_fields(backend: str) -> list[str]:
    return [] if backend == "acestep" else ["log_heavy_every"]


def enable_gradient_checkpointing(module: Any, *, blocks: Any = None) -> bool:
    if getattr(module, "_arrietty_gc_installed", False):
        return True
    enable = getattr(module, "gradient_checkpointing_enable", None)
    if not callable(enable):
        enable = getattr(module, "enable_gradient_checkpointing", None)
        if not callable(enable) or getattr(module, "_supports_gradient_checkpointing", True) is False:
            return _enable_sequential_checkpointing(module, blocks)
        try:
            enable()
        except NotImplementedError:
            return _enable_sequential_checkpointing(module, blocks)
        module._arrietty_gc_installed = True
        return True
    if getattr(module, "supports_gradient_checkpointing", True) is False:
        return _enable_sequential_checkpointing(module, blocks)
    config = getattr(module, "config", None)
    had_use_cache = config is not None and hasattr(config, "use_cache")
    prev_use_cache = config.use_cache if had_use_cache else None
    if had_use_cache:
        config.use_cache = False
    try:
        try:
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enable()
    except (ValueError, NotImplementedError):
        if _enable_sequential_checkpointing(module, blocks):
            enable_inputs = getattr(module, "enable_input_require_grads", None)
            if callable(enable_inputs):
                enable_inputs()
            _require_checkpoint_input_grads(module)
            return True
        if had_use_cache:
            config.use_cache = prev_use_cache
        return False
    enable_inputs = getattr(module, "enable_input_require_grads", None)
    if callable(enable_inputs):
        enable_inputs()
    _require_checkpoint_input_grads(module)
    module._arrietty_gc_installed = True
    return True


def _enable_sequential_checkpointing(module: Any, blocks: Any) -> bool:
    from contextlib import nullcontext
    from types import MethodType

    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    from arrietty.training.block_swap import find_sequential_blocks
    from arrietty.training.model_optimization import replay_generator

    if not isinstance(module, nn.Module):
        return False
    blocks = tuple(blocks) if blocks is not None else find_sequential_blocks(module)
    if not blocks:
        return False

    def wrap(original):
        def forward(block, *args, **kwargs):
            if block.training and torch.is_grad_enabled():
                # Bind kwargs inside the callable to avoid collisions with
                # checkpoint's control arguments.
                generator = kwargs.get("generator")
                if not isinstance(generator, torch.Generator):
                    return checkpoint(lambda *inputs: original(*inputs, **kwargs), *args, use_reentrant=False)
                state = generator.get_state()
                first_call = True

                def run(*inputs):
                    nonlocal first_call
                    context = nullcontext() if first_call else replay_generator(generator, state)
                    first_call = False
                    with context:
                        return original(*inputs, **kwargs)

                return checkpoint(run, *args, use_reentrant=False)
            return original(*args, **kwargs)

        return forward

    for block in blocks:
        if not getattr(block, "_arrietty_gc_installed", False):
            block.forward = MethodType(wrap(block.forward), block)
            block._arrietty_gc_installed = True
    module._arrietty_gc_installed = True
    return True


def _require_checkpoint_input_grads(module: Any) -> None:
    """Keep reentrant checkpointing connected when callers supply frozen embeddings.

    Old Transformers implementations ignore ``use_reentrant=False``. Their checkpoint
    wrapper needs at least one floating-point input with ``requires_grad=True``; an
    embedding-output hook is insufficient when a caller passes ``inputs_embeds``.
    """
    if not callable(getattr(module, "register_forward_pre_hook", None)):
        return
    if getattr(module, "_arrietty_checkpoint_input_hook", None) is not None:
        return

    def require_grads(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        # Torch belongs to the trainer extra. Keeping this import inside the
        # execution-only hook lets the graph catalog and web API run from a
        # core installation that intentionally has no ML runtime installed.
        import torch

        inputs_embeds = kwargs.get("inputs_embeds")
        if (
            torch.is_grad_enabled()
            and isinstance(inputs_embeds, torch.Tensor)
            and inputs_embeds.is_floating_point()
            and not inputs_embeds.requires_grad
        ):
            inputs_embeds.requires_grad_(True)
        return args, kwargs

    handle = module.register_forward_pre_hook(require_grads, with_kwargs=True)
    module._arrietty_checkpoint_input_hook = handle
