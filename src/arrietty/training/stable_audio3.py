from __future__ import annotations

import csv
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.runtime_python import python_executable
from arrietty.training.runtime_io import emit_run_event, run_subprocess
from arrietty.training.runtime_state import ManagedRun
from arrietty.training.stable_audio3_cache import reusable_stable_audio3_cache, stable_audio3_cache_dir

# CLI entry point inside vendor/stable-audio-3: invoked as a Python module so that
# the vendor repo's stable_audio_3 package is on sys.path when cwd=vendor_repo.
# Flags:  --model MODEL_VARIANT
#         --lora-ckpt-path PATH   (repeatable; loads and stacks LoRA adapters)
#         -p/--prompt TEXT        (text-to-audio prompt; SA3 is not lyrics-based)
#         --duration SECONDS
#         --steps N
#         --cfg-scale FLOAT       (classifier-free guidance scale)
#         --seed INT              (-1 = random)
#         -o/--output PATH


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aif", ".aiff"}


def _local_assets_command(config: RunConfig, entry: str, directory: Path) -> list[str]:
    if config.trainer.vendor_repo is None or config.trainer.checkpoints_dir is None:
        raise ConfigError("Stable Audio 3 requires vendor_repo and an explicit verified checkpoints_dir")
    command = [python_executable(), "-m", "arrietty.assets.stable_audio3", "--entry", entry,
               "--vendor-repo", str(config.trainer.vendor_repo), "--checkpoints-dir", str(config.trainer.checkpoints_dir),
               "--model-variant", config.trainer.model_variant, "--resolved-config-dir", str(directory)]
    if config.trainer.asset_offline_mode:
        command.append("--asset-offline-mode")
    return [*command, "--"]


def prepare_stable_audio3_dataset(config: RunConfig, *, run_dir: Path, log_event: LogFn) -> Path:
    from arrietty.training.music_host import prepare_dataset, training_directory

    config = prepare_dataset(config, run_dir)
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for Stable Audio 3.")
    manifest_path = config.dataset.manifest_csv.resolve()
    data_dir = training_directory(run_dir, "stable_audio3")
    rows = _read_manifest_rows(manifest_path)
    materialized = 0
    copied = 0

    for row in rows:
        if (row.get("split") or "").strip() not in ("", "train"):
            continue
        example_id = str(row.get("id") or "").strip()
        audio_value = str(row.get("audio_path") or "").strip()
        if not example_id or not audio_value:
            continue
        source = _resolve_audio_path(audio_value, manifest_path.parent, config.dataset.audio_dir)
        if not source.is_file():
            raise ConfigError(f"Stable Audio 3 audio file does not exist: {source}")
        if source.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        prompt = _prompt_for_row(config, row)
        if not prompt:
            continue
        target = _unique_target(data_dir, example_id, source.suffix)
        copied += _materialize_audio(source, target, config.stable_audio3.materialize_mode)
        target.with_suffix(".txt").write_text(prompt, encoding="utf-8")
        materialized += 1

    if materialized == 0:
        raise ConfigError("Stable Audio 3 manifest has no train rows with audio and prompts.")
    log_event(
        "info",
        "dataset",
        "Materialized Stable Audio 3 dataset.",
        {"path": str(data_dir), "examples": materialized, "copied": copied},
    )
    return data_dir


def build_stable_audio3_preencode_command(config: RunConfig, *, data_dir: Path, encoded_dir: Path) -> list[str]:
    autoencoder = "same-l" if config.trainer.model_variant == "medium-base" else "same-s"
    command = [
        *_local_assets_command(config, "preencode", encoded_dir / "local-assets"), "--model", autoencoder,
        "--data_dir", str(data_dir), "--output_path", str(encoded_dir),
        "--batch_size", str(config.trainer.batch_size),
        "--sample_size", str(int(config.dataset.max_duration * 44100)),
    ]
    if config.trainer.precision in {"bf16", "fp16"}:
        command.append("--model_half")
    if config.trainer.batch_size > 1:
        command.append("--pad")
    return command


def build_stable_audio3_train_command(config: RunConfig, *, run_dir: Path, data_dir: Path, encoded: bool = False) -> list[str]:
    save_dir = run_dir / "stable_audio3" / "lora"
    command = [
        *_local_assets_command(config, "train", run_dir / "stable_audio3" / "local-assets"),
        "--vendor-repo", str(config.trainer.vendor_repo),
        "--quantization-mode", config.trainer.quantization_mode,
        *(["--gradient-checkpointing"] if getattr(config.trainer, "gradient_checkpointing", False) else []),
        *(["--offload-encoder"] if getattr(config.trainer, "offload_encoder", False) else []),
        "--block-swap-count", str(getattr(config.trainer, "block_swap_count", 0)),
        "--block-swap-resident-blocks", str(getattr(config.trainer, "block_swap_resident_blocks", -1)),
        "--block-swap-resident-fraction", str(getattr(config.trainer, "block_swap_resident_fraction", 1.0)),
        "--model",
        config.trainer.model_variant,
        "--encoded_dir" if encoded else "--data_dir",
        str(data_dir),
        "--save_dir",
        str(save_dir),
        "--rank",
        str(config.lora.rank),
        "--lora_alpha",
        str(config.lora.alpha),
        "--adapter_type",
        config.stable_audio3.adapter_type,
        "--dropout",
        str(config.lora.dropout),
        "--base_precision",
        config.stable_audio3.base_precision,
        "--lr",
        str(config.trainer.learning_rate),
        "--steps",
        str(config.stable_audio3.steps),
        "--batch_size",
        str(config.trainer.batch_size),
        "--duration",
        str(config.dataset.max_duration),
        "--seed",
        str(config.stable_audio3.seed),
        "--logger",
        config.stable_audio3.logger,
        "--name",
        config.project_name,
        "--checkpoint_every",
        str(config.trainer.save_every),
        "--log_every",
        str(config.trainer.log_every),
        "--demo_every",
        str(config.stable_audio3.demo_every if config.trainer.sample_every_n_epochs > 0 else 0),
        "--num_workers",
        str(config.trainer.num_workers),
    ]
    if config.lora.target_modules:
        command.extend(["--include", *config.lora.target_modules])
    if config.stable_audio3.exclude_modules:
        command.extend(["--exclude", *config.stable_audio3.exclude_modules])
    if config.stable_audio3.svd_bases_path is not None:
        command.extend(["--svd_bases_path", str(config.stable_audio3.svd_bases_path)])
    if config.trainer.resume_from is not None:
        command.extend(["--lora_checkpoint", str(config.trainer.resume_from)])
    if config.trainer.quantize_frozen_only:
        command.append("--quantize-frozen-only")
    if config.trainer.quantization_fail_if_unsupported:
        command.append("--quantization-fail-if-unsupported")
    if not getattr(config.trainer, "block_swap_pin_memory", True):
        command.append("--no-block-swap-pin-memory")
    if not getattr(config.trainer, "block_swap_fail_if_unsupported", True):
        command.append("--block-swap-warn-if-unsupported")
    return command


def execute_stable_audio3_training(managed: ManagedRun, config: RunConfig) -> None:
    record = managed.record
    record.stage = "dataset"
    data_dir = prepare_stable_audio3_dataset(
        config,
        run_dir=record.output_dir,
        log_event=lambda level, kind, message, payload=None: emit_run_event(
            managed, level=level, kind=kind, message=message, payload=payload,
        ),
    )
    encoded = config.trainer.precompute_vae_latents
    training_data = stable_audio3_cache_dir(config, data_dir) if encoded else data_dir
    if encoded and reusable_stable_audio3_cache(training_data, config):
        emit_run_event(managed, level="info", kind="cache", message="Reusing Stable Audio 3 encoded latents.", payload={"path": str(training_data)})
    elif encoded:
        record.stage = "precompute"
        training_data.mkdir(parents=True, exist_ok=True)
        command = build_stable_audio3_preencode_command(config, data_dir=data_dir, encoded_dir=training_data)
        emit_run_event(managed, level="info", kind="launch", message="Pre-encoding Stable Audio 3 latents.", payload={"command": command})
        run_subprocess(managed, command, cwd=_vendor_repo(config))
    record.stage = "train"
    command = build_stable_audio3_train_command(
        config, run_dir=record.output_dir, data_dir=training_data, encoded=encoded,
    )
    emit_run_event(managed, level="info", kind="launch", message="Launching Stable Audio 3 training.", payload={"command": command})
    run_subprocess(managed, command, cwd=_vendor_repo(config))


def _vendor_repo(config: RunConfig) -> Path:
    if config.trainer.vendor_repo is None:
        raise ConfigError("stable_audio3 vendor_repo is required")
    return config.trainer.vendor_repo


def apply_stable_audio3_steering_session(model: Any, slots: Any = None, *, orthogonalize: bool = True) -> Any:
    """Return a MusicRFM SteeringHookSession for a Stable Audio 3 transformer model."""
    from arrietty.training.activation_steering import steering_session_or_noop

    return steering_session_or_noop(model, slots, backend_id="stable_audio3", orthogonalize=orthogonalize)


def build_stable_audio3_generate_commands(config: RunConfig, *, run_dir: Path) -> list[list[str]]:
    """Return a single-element list containing the argv for LoRA inference.

    The command invokes ``stable_audio_3.cli`` (the CLI module shipped inside
    vendor/stable-audio-3) via the project venv Python with cwd=vendor_repo,
    so the vendor package is importable without an editable install.

    Inputs read from config:
      config.eval.adapter_path     – optional trained LoRA .safetensors path or directory
      config.eval.style_prompt     – text-to-audio prompt (SA3 is not lyrics-based)
      config.eval.duration_seconds – audio duration in seconds
      config.eval.seed             – reproducibility seed (-1 = random)
      config.eval.steps            – diffusion denoising steps
      config.eval.cfg_strength     – CFG scale (--cfg-scale)
      config.eval.audio_output     – output subdirectory name (default: "eval")
      config.trainer.model_variant – SA3 model variant, e.g. "medium-base"
      config.trainer.vendor_repo   – path to vendor/stable-audio-3

    Set config.eval.adapter_path to the specific saved adapter file to load.
    The path is passed directly to the vendor inference command.
    """
    if config.trainer.vendor_repo is None:
        raise ConfigError(
            "trainer.vendor_repo is required for Stable Audio 3 generate mode; "
            "it must point to the vendor/stable-audio-3 directory."
        )

    prompt = config.eval.style_prompt.strip()
    if not prompt:
        prompt = "generated audio"

    output_path = _stable_audio_output_path(config.eval.audio_output, run_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command: list[str] = [
        *_local_assets_command(config, "generate", run_dir / "stable_audio3" / "local-assets"),
        "--model",
        config.trainer.model_variant,
        *([
            "--lora-ckpt-path", str(config.eval.adapter_path),
            "--lora-strength", str(config.stable_audio3.lora_strength),
        ] if config.eval.adapter_path is not None else []),
        "--prompt",
        prompt,
        "--duration",
        str(config.eval.duration_seconds),
        "--steps",
        str(config.eval.steps),
        "--cfg-scale",
        str(config.eval.cfg_strength),
        "--seed",
        str(config.eval.seed),
        "--output",
        str(output_path),
    ]
    steering_slots = getattr(config.stable_audio3, "steering_slots", None)
    if steering_slots:
        from arrietty.training.activation_steering import serialize_steering_slots

        command.extend(["--steering-slots-json", serialize_steering_slots(steering_slots)])
    return [command]


def _stable_audio_output_path(audio_output: Path | None, run_dir: Path) -> Path:
    if audio_output is None:
        return run_dir / "eval" / "generated.wav"
    if audio_output.suffix:
        return audio_output
    return audio_output / "generated.wav"


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _resolve_audio_path(value: str, manifest_dir: Path, audio_dir: Path | None) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw.resolve()
    base = audio_dir if audio_dir is not None else manifest_dir
    return (base / value).resolve()


def _prompt_for_row(config: RunConfig, row: dict[str, str]) -> str:
    prompt = str(
        row.get(config.stable_audio3.prompt_column)
        or row.get(config.stable_audio3.fallback_prompt_column)
        or row.get(config.dataset.caption_column)
        or row.get("caption")
        or row.get("title")
        or ""
    ).strip()
    tags = str(row.get("tags") or "").strip()
    if tags and tags.lower() not in prompt.lower():
        prompt = f"{tags}, {prompt}" if prompt else tags
    if config.dataset.custom_tag and config.dataset.tag_position == "prepend":
        prompt = f"{config.dataset.custom_tag}, {prompt}" if prompt else config.dataset.custom_tag
    elif config.dataset.custom_tag and config.dataset.tag_position == "append":
        prompt = f"{prompt}, {config.dataset.custom_tag}" if prompt else config.dataset.custom_tag
    elif config.dataset.custom_tag and config.dataset.tag_position == "replace":
        prompt = config.dataset.custom_tag
    if config.stable_audio3.normalize_case:
        prompt = prompt.lower()
    return prompt


def _unique_target(data_dir: Path, example_id: str, suffix: str) -> Path:
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "-", example_id).strip(".-") or "sample"
    candidate = data_dir / f"{stem}{suffix.lower()}"
    index = 1
    while candidate.exists() or candidate.with_suffix(".txt").exists():
        index += 1
        candidate = data_dir / f"{stem}-{index}{suffix.lower()}"
    return candidate


def _materialize_audio(source: Path, target: Path, mode: str) -> int:
    if mode == "copy":
        shutil.copy2(source, target)
        return 1
    try:
        os.symlink(source, target)
        return 0
    except OSError:
        shutil.copy2(source, target)
        return 1
