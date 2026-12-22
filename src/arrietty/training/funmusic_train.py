from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.funmusic_compat import (
    install_attention_compat,
    install_dataset_preflight,
    install_deepspeed_ddp_compat,
    install_single_rank_dataset_compat,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FunMusic with composable training optimizations.")
    parser.add_argument("--vendor-repo", type=Path, required=True)
    parser.add_argument("--quantization-mode", choices=["none", "int8", "nf4", "convrot8"], default="none")
    parser.add_argument("--quantize-frozen-only", action="store_true")
    parser.add_argument("--quantization-fail-if-unsupported", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser


def install_peft_quantization(
    mode: str,
    frozen_only: bool,
    fail_if_unsupported: bool,
    *,
    defer_until_ddp: bool = False,
    gradient_checkpointing: bool = False,
) -> list[Any]:
    sessions: list[Any] = []
    if mode == "none" and not gradient_checkpointing:
        return sessions
    import peft

    original: Callable[..., Any] = peft.get_peft_model

    def quantize(model: Any) -> None:
        config = SimpleNamespace(trainer=SimpleNamespace(
            quantization_mode=mode, quantize_frozen_only=frozen_only,
            quantization_fail_if_unsupported=fail_if_unsupported,
            gradient_checkpointing=gradient_checkpointing,
        ))
        device = next(model.parameters()).device
        sessions.append(optimize_loaded_model(model, config, device=device, mode="train",
            log_event=lambda _level, kind, message, _payload: print(f"[{kind}] {message}", flush=True)))

    def optimized_get_peft_model(*args: Any, **kwargs: Any) -> Any:
        model = original(*args, **kwargs)
        if defer_until_ddp:
            setattr(model, "_funmusic_quantize_after_ddp", quantize)
        else:
            quantize(model)
        return model

    peft.get_peft_model = optimized_get_peft_model
    if defer_until_ddp:
        _install_post_ddp_quantization()
    return sessions


def _install_post_ddp_quantization() -> None:
    ddp = torch.nn.parallel.DistributedDataParallel
    original = ddp.__init__

    def init(self: Any, module: Any, *args: Any, **kwargs: Any) -> None:
        original(self, module, *args, **kwargs)
        for child in list(module.modules()):
            quantize = getattr(child, "_funmusic_quantize_after_ddp", None)
            if quantize is not None:
                quantize(child)
                delattr(child, "_funmusic_quantize_after_ddp")

    ddp.__init__ = init


def main() -> int:
    wrapper, upstream_args = _parser().parse_known_args()
    vendor = wrapper.vendor_repo.resolve()
    train_script = vendor / "inspiremusic" / "bin" / "train.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"FunMusic train.py not found: {train_script}")
    sys.path.insert(0, str(vendor))
    install_attention_compat()
    install_single_rank_dataset_compat()
    engine = ""
    if "--train_engine" in upstream_args:
        engine = upstream_args[upstream_args.index("--train_engine") + 1]
    sessions = install_peft_quantization(
        wrapper.quantization_mode,
        wrapper.quantize_frozen_only,
        wrapper.quantization_fail_if_unsupported,
        defer_until_ddp=engine == "torch_ddp",
        gradient_checkpointing=wrapper.gradient_checkpointing,
    )
    if engine == "torch_ddp":
        install_deepspeed_ddp_compat()
    install_dataset_preflight()
    sys.argv = [str(train_script), *upstream_args]
    try:
        runpy.run_path(str(train_script), run_name="__main__")
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        for session in reversed(sessions):
            session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
