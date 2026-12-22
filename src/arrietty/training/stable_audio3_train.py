from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stable Audio 3 with composable optimizations.")
    parser.add_argument("--vendor-repo", type=Path, required=True)
    parser.add_argument("--quantization-mode", choices=["none", "int8", "nf4", "convrot8", "fp8_scaled"], default="none")
    parser.add_argument("--quantize-frozen-only", action="store_true")
    parser.add_argument("--quantization-fail-if-unsupported", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--offload-encoder", action="store_true")
    parser.add_argument("--block-swap-count", type=int, default=0)
    parser.add_argument("--block-swap-resident-blocks", type=int, default=-1)
    parser.add_argument("--block-swap-resident-fraction", type=float, default=1.0)
    parser.add_argument("--no-block-swap-pin-memory", action="store_true")
    parser.add_argument("--block-swap-warn-if-unsupported", action="store_true")
    return parser


def _is_frozen_module(sub: Any) -> bool:
    if sub is None or not hasattr(sub, "to"):
        return False
    params = list(sub.parameters()) if hasattr(sub, "parameters") else []
    return not (params and any(p.requires_grad for p in params))


def _offload_stable_audio3_encoders(diffusion_module: Any) -> int:
    """Move frozen pretransform/encoder submodules to CPU to free VRAM during DiT training."""
    offloaded = 0
    for attr in ("pretransform", "conditioner"):
        sub = getattr(diffusion_module, attr, None)
        if not _is_frozen_module(sub):
            continue
        sub.to("cpu")
        offloaded += 1
    if offloaded and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return offloaded


def _install_encoder_staging_hooks(wrapper_self: Any) -> list[Any]:
    """Keep frozen pretransform/conditioner resident on CPU across every training step.

    The upstream Stable Audio 3 `training_step` unconditionally calls
    `self.diffusion.pretransform.to(self.device)` (even when `pre_encoded=True`) and
    `self.diffusion.conditioner(metadata, self.device)`. Wrapping those calls stages
    only active live-encoding work to the training device and immediately restores CPU
    residency in `finally` before the DiT forward/backward pass runs.
    """
    restorers: list[Any] = []
    diffusion_mod = wrapper_self.diffusion

    pretransform = getattr(diffusion_mod, "pretransform", None)
    if _is_frozen_module(pretransform):
        orig_to = pretransform.to
        orig_encode = getattr(pretransform, "encode", None)

        def _guarded_to(*args: Any, **kwargs: Any):
            # When inputs are already pre-encoded, prevent vendor training_step from pulling
            # the unused frozen VAE back onto the training device every batch.
            if getattr(wrapper_self, "pre_encoded", False) and not getattr(wrapper_self, "_sa3_staging_pretransform", False):
                return pretransform
            return orig_to(*args, **kwargs)

        pretransform.to = _guarded_to  # type: ignore[method-assign]
        restorers.append(lambda p=pretransform, f=orig_to: setattr(p, "to", f))

        if callable(orig_encode):
            def _staged_encode(*args: Any, **kwargs: Any):
                target_dev = getattr(wrapper_self, "device", "cpu")
                wrapper_self._sa3_staging_pretransform = True
                try:
                    orig_to(target_dev)
                    return orig_encode(*args, **kwargs)
                finally:
                    orig_to("cpu")
                    wrapper_self._sa3_staging_pretransform = False
                    if torch.cuda.is_available() and str(target_dev).startswith("cuda"):
                        torch.cuda.empty_cache()

            pretransform.encode = _staged_encode  # type: ignore[method-assign]
            restorers.append(lambda p=pretransform, f=orig_encode: setattr(p, "encode", f))

    conditioner = getattr(diffusion_mod, "conditioner", None)
    if _is_frozen_module(conditioner):
        orig_forward = conditioner.forward

        def _staged_conditioner_forward(*args: Any, **kwargs: Any):
            target_dev = args[1] if len(args) >= 2 else kwargs.get("device", getattr(wrapper_self, "device", "cpu"))
            try:
                conditioner.to(target_dev)
                return orig_forward(*args, **kwargs)
            finally:
                conditioner.to("cpu")
                if torch.cuda.is_available() and str(target_dev).startswith("cuda"):
                    torch.cuda.empty_cache()

        conditioner.forward = _staged_conditioner_forward  # type: ignore[method-assign]
        restorers.append(lambda c=conditioner, f=orig_forward: setattr(c, "forward", f))

    return restorers


def install_wrapper_quantization(mode: str, frozen_only: bool, fail_if_unsupported: bool, options: Any = None):
    from stable_audio_3.training import diffusion

    original = diffusion.DiffusionCondTrainingWrapper
    sessions = []
    hook_restorers: list[Any] = []

    class OptimizedTrainingWrapper(original):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if mode != "none":
                from arrietty.training.model_optimization import optimize_loaded_model

                device = next(self.diffusion.parameters()).device
                config = SimpleNamespace(trainer=SimpleNamespace(
                    quantization_mode=mode, quantize_frozen_only=frozen_only,
                    quantization_fail_if_unsupported=fail_if_unsupported, gradient_checkpointing=False,
                ))
                sessions.append(optimize_loaded_model(self.diffusion, config, device=torch.device(device), mode="train",
                    log_event=lambda _level, kind, message, _payload: print(f"[{kind}] {message}", flush=True)))

        def on_fit_start(self) -> None:
            parent = getattr(super(), "on_fit_start", None)
            if parent is not None:
                parent()
            from arrietty.block_swap_config import block_swap_requested
            from arrietty.training.model_optimization import optimize_loaded_model

            if getattr(options, "offload_encoder", False):
                offloaded = _offload_stable_audio3_encoders(self.diffusion)
                hook_restorers.extend(_install_encoder_staging_hooks(self))
                if offloaded:
                    print(f"[optimization] Offloaded {offloaded} frozen Stable Audio 3 encoder module(s) to CPU with per-step staging", flush=True)

            config = SimpleNamespace(trainer=SimpleNamespace(
                quantization_mode="none",
                gradient_checkpointing=bool(getattr(options, "gradient_checkpointing", False)),
                block_swap_count=getattr(options, "block_swap_count", 0),
                block_swap_resident_blocks=getattr(options, "block_swap_resident_blocks", -1),
                block_swap_resident_fraction=getattr(options, "block_swap_resident_fraction", 1.0),
                block_swap_pin_memory=not getattr(options, "no_block_swap_pin_memory", False),
                block_swap_fail_if_unsupported=not getattr(options, "block_swap_warn_if_unsupported", False),
            ))
            if block_swap_requested(config) and getattr(self.trainer, "world_size", 1) != 1:
                message = "Stable Audio 3 block swapping requires single-process training"
                if config.trainer.block_swap_fail_if_unsupported:
                    raise RuntimeError(message)
                print(f"[warning] {message}", flush=True)
                config.trainer.block_swap_count = 0
                config.trainer.block_swap_resident_blocks = -1
                config.trainer.block_swap_resident_fraction = 1.0
            model = self.diffusion
            for name in ("model", "model", "transformer"):
                model = getattr(model, name, None)
            blocks = getattr(model, "layers", ())
            sessions.append(optimize_loaded_model(
                self.diffusion, config, device=next(self.diffusion.parameters()).device, mode="train", blocks=blocks,
            ))

        def training_step(self, batch, batch_idx):
            try:
                return super().training_step(batch, batch_idx)
            finally:
                if getattr(options, "offload_encoder", False):
                    _offload_stable_audio3_encoders(self.diffusion)

    diffusion.DiffusionCondTrainingWrapper = OptimizedTrainingWrapper
    def _close() -> None:
        for restore in reversed(hook_restorers):
            restore()
        hook_restorers.clear()
        for session in reversed(sessions):
            session.close()
    return _close


def main() -> int:
    wrapper, upstream_args = _parser().parse_known_args()
    vendor = wrapper.vendor_repo.resolve()
    script = vendor / "scripts" / "train_lora.py"
    if not script.is_file():
        raise FileNotFoundError(f"Stable Audio 3 train_lora.py not found: {script}")
    sys.path.insert(0, str(vendor))
    cleanup = install_wrapper_quantization(
        wrapper.quantization_mode,
        wrapper.quantize_frozen_only,
        wrapper.quantization_fail_if_unsupported,
        wrapper,
    )
    sys.argv = [str(script), *upstream_args]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
