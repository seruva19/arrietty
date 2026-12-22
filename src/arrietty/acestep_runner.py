from __future__ import annotations

import os
import sys
from pathlib import Path

from arrietty.config import RunConfig
from arrietty.config_base import ConfigError
from arrietty.training.acestep_cache_protocol import CacheRequest, SEED, CHUNK, OVERLAP
from arrietty.runtime_entry import runtime_entry_path
from arrietty.runtime_python import python_executable


# Arrietty model variant -> ACE-Step checkpoint subdirectory name.
ACESTEP_VARIANT_DIR = {
    "turbo_shift1": "acestep-v15-turbo-shift1",
    "turbo_shift3": "acestep-v15-turbo-shift3",
    "turbo_continuous": "acestep-v15-turbo-continuous",
    "turbo": "acestep-v15-turbo",
    "base": "acestep-v15-base",
    "sft": "acestep-v15-sft",
    "xl_turbo": "acestep-v15-xl-turbo",
    "xl_base": "acestep-v15-xl-base",
    "xl_sft": "acestep-v15-xl-sft",
}


ACESTEP_TASK_TYPES_BASE = ("text2music", "repaint", "cover", "extract", "lego", "complete")
ACESTEP_TASK_TYPES_TURBO = ("text2music", "repaint", "cover")


def acestep_allowed_task_types(variant: str) -> tuple[str, ...]:
    """Return the task types supported by a given ACE-Step model variant."""
    resolved = resolve_acestep_variant(variant).lower()
    if "turbo" in resolved or "sft" in resolved:
        return ACESTEP_TASK_TYPES_TURBO
    return ACESTEP_TASK_TYPES_BASE


def resolve_acestep_variant(variant: str) -> str:
    """Return the on-disk checkpoint subdir name for an arrietty model variant.

    The vendored ACE-Step train/validation path ships an incomplete alias map
    (missing the xl_* variants) but always accepts a literal folder name, so we
    resolve to the directory name here and pass that. Unknown variants pass
    through unchanged to support custom fine-tune folder names.
    """
    return ACESTEP_VARIANT_DIR.get(variant, variant)


def default_dataset_json_path(run_dir: Path) -> Path:
    return run_dir / "dataset.json"


def default_tensor_dir(run_dir: Path) -> Path:
    return run_dir / "tensors"


def build_preprocess_command(config: RunConfig, *, run_dir: Path, dataset_json: Path, tensor_dir: Path, handoff: CacheRequest | None = None) -> list[str]:
    requested = config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings
    if handoff is not None:
        p = handoff.preprocess
        if (not requested or run_dir != handoff.paths.run_root or str(dataset_json) != p.dataset_json
                or tensor_dir != handoff.paths.cache_root):
            raise ValueError('preprocessing paths differ from the current cache request')
        checkpoint, variant, device, precision = p.checkpoint_dir, p.variant, p.device, p.precision
        audio_dir = p.audio_dir
        seed, chunk, overlap = p.seed, p.chunk, p.overlap
    else:
        checkpoint = str(config.trainer.checkpoints_dir)
        variant = resolve_acestep_variant(config.trainer.model_variant)
        device, precision = config.trainer.device, config.trainer.precision
        audio_dir = str(config.dataset.audio_dir) if config.dataset.audio_dir is not None else None
        seed, chunk, overlap = SEED, CHUNK, OVERLAP
    command = [
        python_executable(), str(runtime_entry_path()), 'ace-train',
        '--vendor-repo', str(config.trainer.vendor_repo), '--quantization-mode', 'none',
        '--plain', '--yes', 'fixed', '--checkpoint-dir', checkpoint,
        '--model-variant', variant, '--dataset-dir', str(tensor_dir),
        '--output-dir', str(run_dir), '--device', device, '--precision', precision,
        '--preprocess', '--dataset-json', str(dataset_json), '--tensor-output', str(tensor_dir),
        '--max-duration', str(handoff.preprocess.max_duration if handoff else config.dataset.max_duration),
    ]
    if requested:
        command[7:7] = [
            '--arrietty-preprocess-seed', str(seed),
            '--arrietty-vae-chunk-samples', str(chunk),
            '--arrietty-vae-overlap-samples', str(overlap),
        ]
    if handoff is not None:
        command[7:7] = handoff.paths.argv()
    if audio_dir is not None:
        command.extend(['--audio-dir', audio_dir])
    return command


def build_train_command(config: RunConfig, *, run_dir: Path, tensor_dir: Path, handoff: CacheRequest | None = None) -> list[str]:
    if handoff is not None:
        if (not (config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings)
                or run_dir != handoff.paths.run_root or tensor_dir.parent != handoff.paths.cache_root):
            raise ValueError('training paths differ from the current cache request')
        p = handoff.preprocess
        checkpoint, variant, device, precision = p.checkpoint_dir, p.variant, p.device, p.precision
    else:
        checkpoint = str(config.trainer.checkpoints_dir)
        variant = resolve_acestep_variant(config.trainer.model_variant)
        device, precision = config.trainer.device, config.trainer.precision
    command = [
        python_executable(),
        str(runtime_entry_path()),
        "ace-train",
        "--vendor-repo",
        str(config.trainer.vendor_repo),
        "--quantization-mode",
        config.trainer.quantization_mode,
        "--plain",
        "--yes",
        "fixed",
        '--checkpoint-dir', checkpoint,
        '--model-variant', variant,
        '--dataset-dir', str(tensor_dir),
        '--output-dir', str(run_dir),
        '--device', device,
        '--precision', precision,
        "--batch-size",
        str(config.trainer.batch_size),
        "--gradient-accumulation",
        str(config.trainer.gradient_accumulation),
        "--epochs",
        str(config.trainer.epochs),
        "--lr",
        str(config.trainer.learning_rate),
        "--warmup-steps",
        str(config.trainer.warmup_steps),
        "--weight-decay",
        str(config.trainer.weight_decay),
        "--max-grad-norm",
        str(config.trainer.max_grad_norm),
        "--shift",
        str(config.acestep.shift),
        "--num-inference-steps",
        str(config.acestep.num_inference_steps),
        "--prefetch-factor",
        str(config.acestep.prefetch_factor),
        "--num-workers",
        str(config.trainer.num_workers),
        "--optimizer-type",
        config.trainer.optimizer_type,
        "--scheduler-type",
        config.trainer.scheduler_type,
        "--cfg-ratio",
        str(config.trainer.cfg_ratio),
        "--save-every",
        str(config.trainer.save_every),
        "--log-every",
        str(config.trainer.log_every),
        "--log-heavy-every",
        str(config.trainer.log_heavy_every),
        "--sample-every-n-epochs",
        str(config.trainer.sample_every_n_epochs),
        "--adapter-type",
        "lora",
        "--rank",
        str(config.lora.rank),
        "--alpha",
        str(config.lora.alpha),
        "--dropout",
        str(config.lora.dropout),
        "--attention-type",
        config.lora.attention_type,
        "--bias",
        config.lora.bias,
    ]
    if config.trainer.quantize_frozen_only:
        command.insert(8, "--quantize-frozen-only")
    if config.trainer.quantization_fail_if_unsupported:
        command.insert(8, "--quantization-fail-if-unsupported")
    command.extend([
        "--block-swap-count", str(getattr(config.trainer, "block_swap_count", 0)),
        "--block-swap-resident-blocks", str(getattr(config.trainer, "block_swap_resident_blocks", -1)),
        "--block-swap-resident-fraction", str(getattr(config.trainer, "block_swap_resident_fraction", 1.0)),
    ])
    if not getattr(config.trainer, "block_swap_pin_memory", True):
        command.append("--no-block-swap-pin-memory")
    if not getattr(config.trainer, "block_swap_async_prefetch", True):
        command.append("--no-block-swap-async-prefetch")
    ring_size = int(getattr(config.trainer, "block_swap_ring_size", 2))
    if ring_size != 2:
        command.extend(["--block-swap-ring-size", str(ring_size)])
    if getattr(config.trainer, "block_swap_stream_encoder", False):
        command.append("--block-swap-stream-encoder")
    if not getattr(config.trainer, "block_swap_fail_if_unsupported", True):
        command.append("--block-swap-warn-if-unsupported")
    # --base-model is a restricted argparse choice (variant aliases), not a dir name.
    if config.trainer.base_model:
        command.extend(["--base-model", config.trainer.base_model])
    if config.trainer.gradient_checkpointing:
        command.append("--gradient-checkpointing")
    else:
        command.append("--no-gradient-checkpointing")
    command.append("--pin-memory" if config.acestep.pin_memory else "--no-pin-memory")
    command.append("--persistent-workers" if config.acestep.persistent_workers else "--no-persistent-workers")
    if config.trainer.offload_encoder:
        command.append("--offload-encoder")
    else:
        command.append("--no-offload-encoder")
    if config.trainer.resume_from:
        command.extend(["--resume-from", str(config.trainer.resume_from)])
    if config.lora.target_modules:
        command.extend(['--target-modules', *config.lora.target_modules])
    if handoff is not None:
        command[7:7] = handoff.paths.argv()
    return command


def build_acestep_generate_commands(config: RunConfig, *, run_dir: Path) -> list[list[str]]:
    """Return a single-element list containing the argv for LoRA inference.

    The returned command invokes the first-party ``arrietty.training.acestep_infer``
    module via the project venv Python; it receives ``--vendor-repo`` and inserts the
    vendor tree onto sys.path so the wrapper travels with the package rather than the
    (git-ignored) vendor checkout.

    Inputs read from config:
      config.eval.adapter_path    – optional trained LoRA directory or .safetensors file
      config.eval.lyrics          – lyrics text
      config.eval.style_prompt    – DiT caption / style prompt
      config.eval.duration_seconds – target audio length
      config.eval.seed            – reproducibility seed (-1 ⟹ random)
      config.eval.steps           – DiT denoising steps
      config.eval.cfg_strength    – classifier-free guidance scale
      config.eval.audio_output    – output subdirectory name (default: "eval")
      config.trainer.checkpoints_dir – root checkpoints directory
      config.trainer.model_variant   – DiT variant, e.g. "xl_base"
      config.trainer.device          – compute device
    """
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError(
            "trainer.vendor_repo is required for ACE-Step generate mode; "
            "it must point to the vendor/ACE-Step-1.5 directory."
        )

    # The ACE-Step config_path is the checkpoint subdirectory name.
    config_path = resolve_acestep_variant(config.trainer.model_variant)

    task_type = config.acestep.task_type
    allowed_tasks = acestep_allowed_task_types(config.trainer.model_variant)
    if task_type not in allowed_tasks:
        raise ConfigError(
            f"ACE-Step variant {config.trainer.model_variant!r} ({config_path}) does not support "
            f"task_type={task_type!r}; allowed: {allowed_tasks}"
        )
    if task_type != "text2music" and config.acestep.src_audio is None:
        raise ConfigError(f"acestep.src_audio is required when acestep.task_type={task_type!r}.")

    audio_output_name = str(config.eval.audio_output) if config.eval.audio_output else "eval"
    output_dir = run_dir / audio_output_name

    command: list[str] = [
        python_executable(),
        str(runtime_entry_path()),
        "ace-infer",
        "--vendor-repo",
        str(vendor_repo),
        "--checkpoint-dir",
        str(config.trainer.checkpoints_dir),
        "--config-path",
        config_path,
        "--device",
        config.trainer.device,
        *(["--lora-path", str(config.eval.adapter_path)] if config.eval.adapter_path else []),
        "--lyrics",
        config.eval.lyrics,
        "--caption",
        config.eval.style_prompt,
        "--duration",
        str(config.eval.duration_seconds),
        "--seed",
        str(config.eval.seed),
        "--steps",
        str(config.eval.steps),
        "--cfg-strength",
        str(config.eval.cfg_strength),
        "--output-dir",
        str(output_dir),
    ]
    if config.trainer.model_variant in {"turbo_shift1", "turbo_shift3", "turbo_continuous"}:
        command.extend(["--shift", str(config.acestep.shift)])
    if task_type != "text2music":
        command.extend(["--task-type", task_type])
    if config.acestep.src_audio is not None:
        command.extend(["--src-audio", str(config.acestep.src_audio)])
    if config.acestep.repainting_start != 0.0:
        command.extend(["--repainting-start", str(config.acestep.repainting_start)])
    if config.acestep.repainting_end != -1.0:
        command.extend(["--repainting-end", str(config.acestep.repainting_end)])
    if config.acestep.instruction:
        command.extend(["--instruction", config.acestep.instruction])
    if config.acestep.repaint_mode != "balanced":
        command.extend(["--repaint-mode", config.acestep.repaint_mode])
    if config.acestep.repaint_strength != 0.5:
        command.extend(["--repaint-strength", str(config.acestep.repaint_strength)])
    if config.acestep.steering_slots_json:
        command.extend(["--steering-slots-json", config.acestep.steering_slots_json])
    return [command]


def build_subprocess_env(vendor_repo: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OLLAMA_VULKAN"] = "0"
    if sys.platform != "win32":
        env["LC_ALL"] = "C.UTF-8"
    pythonpath = env.get("PYTHONPATH", "")
    active_src = Path(__file__).resolve().parents[1]
    project_root = next(
        (
            candidate
            for candidate in (vendor_repo, *vendor_repo.parents)
            if (candidate / "src" / "arrietty").is_dir()
        ),
        vendor_repo.parent.parent,
    )
    entries = [str(active_src), str(project_root / "src"), str(vendor_repo)]
    matcha_source = vendor_repo / "third_party" / "Matcha-TTS"
    if matcha_source.is_dir():
        entries.append(str(matcha_source))
        # FunMusic's official tokenizer checkpoints include objects that PyTorch
        # 2.6+ rejects under its new weights-only default. Only enable legacy
        # loading for this explicitly configured, trusted vendor workspace.
        env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if pythonpath:
        entries.append(pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    hf_home = project_root / ".cache" / "huggingface"
    hub_cache = hf_home / "hub"
    modules_cache = hf_home / "modules"
    transformers_cache = hf_home / "transformers"
    for path in (hf_home, hub_cache, modules_cache, transformers_cache):
        path.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(hf_home)
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    env["HF_MODULES_CACHE"] = str(modules_cache)
    env["TRANSFORMERS_CACHE"] = str(transformers_cache)
    # Overriding HF_HOME hides the default token file (~/.cache/huggingface/token), which
    # gated repos (e.g. Stable Audio 3) need. Propagate it as HF_TOKEN if not already set.
    if not env.get("HF_TOKEN") and not env.get("HUGGING_FACE_HUB_TOKEN"):
        default_token = Path.home() / ".cache" / "huggingface" / "token"
        try:
            token = default_token.read_text(encoding="utf-8").strip()
        except OSError:
            token = ""
        if token:
            env["HF_TOKEN"] = token
    return env
