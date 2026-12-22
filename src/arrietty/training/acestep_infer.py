#!/usr/bin/env python3
"""ACE-Step LoRA inference wrapper for the Arrietty eval scaffold.

Optionally loads a trained LoRA adapter into the ACE-Step DiT, generates audio from
text/lyrics prompts, and saves the result. Invoked as a subprocess by the
Arrietty eval runtime as ``python -m arrietty.training.acestep_infer`` with the
vendor repo passed via ``--vendor-repo`` (the vendor tree is added to sys.path
here so the script stays inside the first-party package and travels with it).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

_VALID_TASK_TYPES = ("text2music", "repaint", "lego", "extract", "complete", "cover")
_TURBO_TASK_TYPES = ("text2music", "repaint", "cover")
_VALID_REPAINT_MODES = ("conservative", "balanced", "aggressive")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ACE-Step LoRA inference (Arrietty eval runner)")
    p.add_argument("--vendor-repo", required=True, help="Path to the vendor/ACE-Step-1.5 directory")
    p.add_argument("--checkpoint-dir", required=True, help="Checkpoints directory (contains model subdirs)")
    p.add_argument("--config-path", required=True, help="DiT model name, e.g. acestep-v15-xl-base")
    p.add_argument("--device", default="auto", help="Compute device: cuda / cpu / mps / auto")
    p.add_argument("--lora-path", default=None, help="Trained LoRA adapter directory or .safetensors file")
    p.add_argument("--lyrics", default="", help="Lyrics text (use '[Instrumental]' for no vocals)")
    p.add_argument("--caption", default="", help="Style/genre description (text-to-music prompt)")
    p.add_argument("--duration", type=float, default=30.0, help="Target audio duration in seconds")
    p.add_argument("--seed", type=int, default=-1, help="Random seed (-1 for random)")
    p.add_argument("--steps", type=int, default=16, help="Number of DiT denoising steps")
    p.add_argument("--shift", type=float, default=1.0, help="DiT timestep shift factor")
    p.add_argument("--cfg-strength", type=float, default=2.0, help="Classifier-free guidance scale")
    p.add_argument("--output-dir", required=True, help="Directory in which to save output audio")
    p.add_argument("--audio-format", default="wav", choices=["wav", "mp3", "flac"], help="Output audio format")
    p.add_argument(
        "--steering-slots-json",
        default="",
        help="Optional JSON array of MusicRFM SteeringSlot descriptors for forward-only activation steering",
    )
    p.add_argument(
        "--task-type",
        default="text2music",
        choices=list(_VALID_TASK_TYPES),
        help="ACE-Step generation/edit task type",
    )
    p.add_argument("--src-audio", default=None, help="Source audio path for edit/cover/lego/extract/complete tasks")
    p.add_argument("--repainting-start", type=float, default=0.0, help="Edit window start in seconds")
    p.add_argument("--repainting-end", type=float, default=-1.0, help="Edit window end in seconds (-1 for end of audio)")
    p.add_argument("--instruction", default="", help="Optional edit/lego/extract instruction string")
    p.add_argument(
        "--repaint-mode",
        default="balanced",
        choices=list(_VALID_REPAINT_MODES),
        help="ACE-Step repaint mode",
    )
    p.add_argument("--repaint-strength", type=float, default=0.5, help="ACE-Step repaint strength in [0.0, 1.0]")
    return p


def _validate_infer_args(args: argparse.Namespace) -> None:
    if args.task_type not in _VALID_TASK_TYPES:
        raise ValueError(f"Unsupported --task-type: {args.task_type!r}")
    if args.task_type != "text2music":
        if not args.src_audio:
            raise ValueError(f"--src-audio is required when --task-type={args.task_type!r}")
        src_path = Path(args.src_audio)
        if not src_path.is_file():
            raise ValueError(f"--src-audio does not exist or is not a regular file: {src_path}")
    cfg_lower = str(getattr(args, "config_path", "")).lower()
    if ("turbo" in cfg_lower or "sft" in cfg_lower) and args.task_type not in _TURBO_TASK_TYPES:
        raise ValueError(
            f"ACE-Step variant {args.config_path!r} does not support task_type={args.task_type!r}; "
            f"allowed: {_TURBO_TASK_TYPES}"
        )
    if not math.isfinite(args.repainting_start) or args.repainting_start < 0.0:
        raise ValueError(f"--repainting-start must be finite and >= 0.0, got {args.repainting_start!r}")
    if not math.isfinite(args.repainting_end) or (args.repainting_end != -1.0 and args.repainting_end <= args.repainting_start):
        raise ValueError(f"--repainting-end must be -1.0 or > --repainting-start, got {args.repainting_end!r}")
    if not math.isfinite(args.repaint_strength) or not (0.0 <= args.repaint_strength <= 1.0):
        raise ValueError(f"--repaint-strength must be in [0.0, 1.0], got {args.repaint_strength!r}")


def run_acestep_with_steering(model, fn, slots=None, *, orthogonalize: bool = True):
    """Run an ACE-Step generation callable with optional MusicRFM SteeringHookSession."""
    from arrietty.training.activation_steering import steering_session_or_noop

    with steering_session_or_noop(model, slots, backend_id="acestep", orthogonalize=orthogonalize):
        return fn()


def main() -> int:
    args = _build_parser().parse_args()
    try:
        _validate_infer_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    vendor_root = str(Path(args.vendor_repo).resolve())
    if vendor_root not in sys.path:
        sys.path.insert(0, vendor_root)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from arrietty.training.acestep_train import _install_transformers_meta_compat

    _install_transformers_meta_compat()

    device = _resolve_device(args.device)
    if device.startswith("cuda") and "ACESTEP_DTYPE" not in os.environ:
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
                os.environ["ACESTEP_DTYPE"] = "float32"
        except Exception:
            pass

    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    handler = AceStepHandler()
    llm_handler = LLMHandler()

    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(checkpoint_dir)
    project_root = str(checkpoint_dir.parent)

    offload_low_vram = False
    if str(device).startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                free_gb = total_gb
                if hasattr(torch.cuda, "mem_get_info"):
                    free_bytes, _ = torch.cuda.mem_get_info(device)
                    free_gb = free_bytes / (1024 ** 3)
                offload_low_vram = total_gb < 20.0 or free_gb < 14.0
        except Exception:
            pass
    print(f"[acestep_infer] Initialising DiT: config_path={args.config_path!r} device={device} project_root={project_root} offload={offload_low_vram}")
    handler.initialize_service(
        project_root=project_root,
        config_path=args.config_path,
        device=device,
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=offload_low_vram,
        offload_dit_to_cpu=offload_low_vram,
    )

    if args.lora_path:
        print(f"[acestep_infer] Loading LoRA from {args.lora_path!r}")
        if hasattr(handler, "add_lora"):
            lora_result = handler.add_lora(args.lora_path, adapter_name="default")
        else:
            lora_result = handler.load_lora(args.lora_path)
        print(f"[acestep_infer] LoRA load result: {lora_result}")
        if str(lora_result).startswith("❌"):
            print(f"ERROR: LoRA load failed: {lora_result}", file=sys.stderr)
            return 1

    param_kwargs: dict[str, object] = {
        "task_type": args.task_type,
        "caption": args.caption,
        "lyrics": args.lyrics,
        "duration": args.duration,
        "seed": args.seed,
        "inference_steps": args.steps,
        "shift": args.shift,
        "guidance_scale": args.cfg_strength,
        "thinking": False,
        "use_cot_metas": False,
        "use_cot_caption": False,
        "use_cot_language": False,
        "use_cot_lyrics": False,
    }
    if args.src_audio:
        param_kwargs["src_audio"] = str(Path(args.src_audio).resolve())
    if args.task_type != "text2music":
        param_kwargs["repainting_start"] = args.repainting_start
        param_kwargs["repainting_end"] = args.repainting_end
        param_kwargs["repaint_mode"] = args.repaint_mode
        param_kwargs["repaint_strength"] = args.repaint_strength
    if args.instruction:
        param_kwargs["instruction"] = args.instruction
    params = GenerationParams(**param_kwargs)

    use_random_seed = args.seed < 0
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=use_random_seed,
        seeds=None if use_random_seed else [args.seed],
        audio_format=args.audio_format,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from arrietty.training.activation_steering import parse_steering_slots_json

    steering_slots = parse_steering_slots_json(getattr(args, "steering_slots_json", ""))
    dit_model = getattr(handler, "model", None) or getattr(handler, "dit", None) or handler

    print(f"[acestep_infer] Generating audio -> {output_dir} (steering_slots={len(steering_slots)})")
    result = run_acestep_with_steering(
        dit_model,
        lambda: generate_music(handler, llm_handler, params, config, save_dir=str(output_dir)),
        steering_slots,
    )

    if not result.success:
        print(f"ERROR: Generation failed: {result.error}", file=sys.stderr)
        return 1

    for audio in result.audios:
        path = Path(audio['path'])
        if path.suffix.lower() == '.wav':
            import soundfile as sf
            data, sr = sf.read(str(path), always_2d=True)
            sf.write(str(path), data, sr, subtype='PCM_16')
        print(f"[acestep_infer] Saved: {audio['path']} seed={audio['params']['seed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
