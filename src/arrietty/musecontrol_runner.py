from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

from arrietty.training.musecontrol_compat_entry import (
    install_legacy_runtime_compat,
    install_llama_rotary_compat,
    install_stable_audio_source_compat,
)
from arrietty.training.musecontrol_diffusers_compat import install_musecontrol_transformer_compat


def _configure_cuda(config: dict) -> None:
    index = int(config.get("cuda_device_index", 0))
    if index < 0:
        raise RuntimeError("MuseControlLite CUDA device index cannot be negative")
    visibility_is_set = "CUDA_VISIBLE_DEVICES" in os.environ
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visibility_is_set:
        if not inherited.strip() or inherited.strip() == "-1":
            raise RuntimeError("MuseControlLite cannot run because CUDA_VISIBLE_DEVICES disables all GPUs")
        visible = [part.strip() for part in inherited.split(",") if part.strip()]
        if any(part == "-1" for part in visible):
            raise RuntimeError("MuseControlLite cannot run with -1 in CUDA_VISIBLE_DEVICES")
        if index >= len(visible):
            raise RuntimeError(f"MuseControlLite cuda:{index} is outside CUDA_VISIBLE_DEVICES={inherited}")
        # Keep the parent's physical allowlist intact. CUDA uses the requested
        # logical index within that list, and upstream reassigns the same value.
        config["GPU_id"] = inherited
        logical_index = index
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
        config["GPU_id"] = str(index)
        logical_index = 0
    import torch

    torch.cuda.set_device(logical_index)


def _execute_vendor_script(path: Path, config: dict) -> None:
    source = path.read_text(encoding="utf-8")
    if path.name in {
        "MuseControlLite_train_all.py", "MuseControlLite_train_melody_mono.py",
        "MuseControlLite_train_melody_stereo.py", "MuseControlLite_train_audio_only.py",
    }:
        source = _with_training_controls(source)
        source = _with_final_checkpoint(source)
        source = _with_optimization_session(source)
    source = source.replace(
        "torch.Generator().manual_seed(42)",
        f"torch.Generator().manual_seed({int(config.get('seed', 42))})",
    )
    sessions = []

    def start_optimization(model, device):
        from arrietty.training.model_optimization import optimize_loaded_model

        # The vendor checkpointing and quantization hooks run before accelerator.prepare.
        trainer = types.SimpleNamespace(
            quantization_mode="none", gradient_checkpointing=False,
            block_swap_count=config.get("block_swap_count", 0),
            block_swap_resident_blocks=config.get("block_swap_resident_blocks", -1),
            block_swap_resident_fraction=config.get("block_swap_resident_fraction", 1.0),
            block_swap_pin_memory=config.get("block_swap_pin_memory", True),
            block_swap_fail_if_unsupported=config.get("block_swap_fail_if_unsupported", True),
        )
        sessions.append(optimize_loaded_model(
            model, types.SimpleNamespace(trainer=trainer), device=device, mode="train",
            blocks=getattr(model, "transformer_blocks", ()),
        ))

    globals_dict = {"__name__": "__main__", "__file__": str(path), "__package__": None, "config": config,
                    "arrietty_start_optimization": start_optimization}
    try:
        exec(compile(source, str(path), "exec"), globals_dict)
    finally:
        for session in reversed(sessions):
            session.close()


def _with_optimization_session(source: str) -> str:
    anchor = '    )\n\n    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / config["gradient_accumulation_steps"])'
    if source.count(anchor) != 1:
        raise RuntimeError("MuseControlLite training source has an unexpected accelerator setup location")
    return source.replace(anchor, '    )\n\n    arrietty_start_optimization(pipeline.transformer, accelerator.device)\n\n'
                          + anchor[len('    )\n\n'):], 1)


def _with_training_controls(source: str) -> str:
    """Bind the three exposed controls without modifying the vendored files."""
    warmup_anchors = ("num_warmup_steps = 100,", "num_warmup_steps = 500,")
    matches = [anchor for anchor in warmup_anchors if source.count(anchor) == 1]
    if len(matches) != 1 or sum(source.count(anchor) for anchor in warmup_anchors) != 1:
        raise RuntimeError("MuseControlLite training source has an unexpected warmup location")
    source = source.replace(matches[0], "num_warmup_steps = config['lr_warmup_steps'],", 1)
    prefetch = "prefetch_factor=1,"
    if source.count(prefetch) != 1:
        raise RuntimeError("MuseControlLite training source has an unexpected DataLoader prefetch location")
    source = source.replace(prefetch, 'prefetch_factor=1 if config["dataloader_num_workers"] > 0 else None,', 1)
    attention = "    transformer.set_attn_processor(attn_procs)\n"
    if source.count(attention) != 1:
        raise RuntimeError("MuseControlLite training source has an unexpected transformer setup location")
    setup = (
        attention
        + '    if config["gradient_checkpointing"]:\n'
        + '        transformer.enable_gradient_checkpointing()\n'
        + '    else:\n'
        + '        transformer.disable_gradient_checkpointing()\n'
        + '    if bool(transformer.gradient_checkpointing) != bool(config["gradient_checkpointing"]):\n'
        + "        raise RuntimeError('MuseControlLite transformer checkpointing was not configured')\n"
    )
    return source.replace(attention, setup, 1)


def _with_final_checkpoint(source: str) -> str:
    anchor = "    accelerator.wait_for_everyone()\n    accelerator.end_training()"
    if source.count(anchor) != 1:
        raise RuntimeError("MuseControlLite training source has an unexpected final checkpoint location")
    replacement = (
        "    accelerator.wait_for_everyone()\n"
        "    if global_step != config['max_train_steps']:\n"
        "        raise RuntimeError('MuseControlLite did not complete the requested optimizer steps')\n"
        "    if accelerator.is_main_process and global_step % config['checkpointing_steps'] != 0:\n"
        "        final_path = os.path.join(config['output_dir'], f'checkpoint-{global_step}')\n"
        "        if os.path.lexists(final_path):\n"
        "            raise RuntimeError('MuseControlLite final checkpoint already exists')\n"
        "        accelerator.save_state(final_path)\n"
        "    accelerator.end_training()"
    )
    return source.replace(anchor, replacement, 1)


def _install_frozen_quantization(config: dict, *, mode: str = "train"):
    if config.get("quantization_mode", "none") == "none":
        return lambda: None
    import torch
    from diffusers import StableAudioDiTModel
    from arrietty.training.model_optimization import optimize_loaded_model

    original = StableAudioDiTModel.set_attn_processor
    sessions = []

    def compatible(model, processor, *args, **kwargs):
        result = original(model, processor, *args, **kwargs)
        if not getattr(model, "_musecontrol_quantized", False) and any(
            not parameter.requires_grad for parameter in model.parameters()
        ):
            options = types.SimpleNamespace(trainer=types.SimpleNamespace(
                quantization_mode=config["quantization_mode"],
                quantize_frozen_only=bool(config.get("quantize_frozen_only", True)),
                quantization_fail_if_unsupported=bool(config.get("quantization_fail_if_unsupported", True)),
                gradient_checkpointing=False,
            ))
            session = optimize_loaded_model(model, options, mode=mode, device=torch.device("cuda"),
                log_event=lambda level, kind, message, payload: print(
                    json.dumps({"level": level, "kind": kind, "message": message, "payload": payload})
                ))
            sessions.append(session)
            model._musecontrol_quantized = session.quantized_modules > 0
        return result

    StableAudioDiTModel.set_attn_processor = compatible
    return lambda: [session.close() for session in reversed(sessions)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["train-all", "train-mono", "train-stereo", "train-audio", "inference"], required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _configure_cuda(config)
    vendor = args.vendor.resolve(); sys.path.insert(0, str(vendor))
    os.environ.setdefault("WANDB_MODE", "offline")
    install_legacy_runtime_compat()
    install_stable_audio_source_compat()
    install_llama_rotary_compat()
    install_musecontrol_transformer_compat()
    cleanup_quantization = _install_frozen_quantization(config, mode="infer" if args.mode == "inference" else "train")
    module_name = "config_inference" if args.mode == "inference" else "config_training"
    shim = types.ModuleType(module_name); shim.get_config = lambda: config
    sys.modules[module_name] = shim
    scripts = {
        "train-all": "MuseControlLite_train_all.py", "train-mono": "MuseControlLite_train_melody_mono.py",
        "train-stereo": "MuseControlLite_train_melody_stereo.py",
        "train-audio": "MuseControlLite_train_audio_only.py", "inference": "MuseControlLite_inference.py",
    }
    try:
        _execute_vendor_script(vendor / scripts[args.mode], config)
    finally:
        cleanup_quantization()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
