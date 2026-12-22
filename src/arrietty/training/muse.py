from __future__ import annotations

import shutil
from pathlib import Path

from arrietty.config import ConfigError, RunConfig
from arrietty.runtime_entry import runtime_entry_path
from arrietty.runtime_python import python_executable
from arrietty.training.runtime_io import emit_run_event, run_subprocess
from arrietty.training.runtime_state import ManagedRun


def muse_base_dir(config: RunConfig) -> Path:
    return config.trainer.checkpoints_dir / config.trainer.model_variant


def muse_train_jsonl(config: RunConfig) -> Path:
    source = config.muse.train_jsonl or config.dataset.dataset_json
    if source is None or not source.is_file():
        raise ConfigError(f"Muse messages JSONL not found: {source}")
    return source


def build_muse_train_command(config: RunConfig, run_dir: Path) -> list[str]:
    if config.muse.validation_jsonl is not None and not config.muse.validation_jsonl.is_file():
        raise ConfigError(f"Muse validation messages JSONL not found: {config.muse.validation_jsonl}")
    command = [
        python_executable(), str(runtime_entry_path()), "muse-train", "--model", str(muse_base_dir(config)),
        "--train-jsonl", str(muse_train_jsonl(config)), "--output-dir", str(run_dir / "muse"),
        "--epochs", str(config.trainer.epochs), "--learning-rate", str(config.trainer.learning_rate),
        "--weight-decay", str(config.trainer.weight_decay), "--max-grad-norm", str(config.trainer.max_grad_norm),
        "--batch-size", str(config.trainer.batch_size), "--gradient-accumulation", str(config.trainer.gradient_accumulation),
        "--rank", str(config.lora.rank), "--alpha", str(config.lora.alpha), "--dropout", str(config.lora.dropout),
        "--target-modules", *config.lora.target_modules, "--logging-steps", str(config.trainer.log_every),
        "--save-every", str(config.trainer.save_every),
        "--max-length", str(config.muse.max_length), "--warmup-steps", str(config.trainer.warmup_steps),
        "--scheduler-type", config.trainer.scheduler_type,
        "--workers", str(config.trainer.num_workers), "--precision", config.trainer.precision,
        "--quantization-mode", config.trainer.quantization_mode,
        "--block-swap-count", str(getattr(config.trainer, "block_swap_count", 0)),
        "--block-swap-resident-blocks", str(getattr(config.trainer, "block_swap_resident_blocks", -1)),
        "--block-swap-resident-fraction", str(getattr(config.trainer, "block_swap_resident_fraction", 1.0)),
        "--precompute-cache-dir", str(config.trainer.precompute_cache_dir / "muse" / config.trainer.model_variant),
    ]
    if config.trainer.quantize_frozen_only:
        command.append("--quantize-frozen-only")
    if config.trainer.quantization_fail_if_unsupported:
        command.append("--quantization-fail-if-unsupported")
    if not getattr(config.trainer, "block_swap_pin_memory", True):
        command.append("--no-block-swap-pin-memory")
    if not getattr(config.trainer, "block_swap_fail_if_unsupported", True):
        command.append("--block-swap-warn-if-unsupported")
    if config.trainer.precompute_conditioning_embeddings:
        command.append("--precompute-inputs")
    if config.trainer.precompute_reuse:
        command.append("--precompute-reuse")
    if config.trainer.precompute_rebuild:
        command.append("--precompute-rebuild")
    if config.muse.validation_jsonl is not None:
        command.extend(["--validation-jsonl", str(config.muse.validation_jsonl)])
    if config.muse.deepspeed != "none":
        raise ConfigError("Muse DeepSpeed mode is not supported by the unified environment; use muse.deepspeed: none.")
    if config.trainer.gradient_checkpointing:
        command.append("--gradient-checkpointing")
    if config.trainer.resume_from is not None:
        command.extend(["--resume-from-checkpoint", str(config.trainer.resume_from)])
    return command


def find_muse_adapter(run_dir: Path) -> Path:
    roots = [path.parent for path in (run_dir / "muse").rglob("adapter_config.json")]
    if not roots:
        raise ConfigError(f"Muse training produced no PEFT adapter under {run_dir / 'muse'}")
    return max(roots, key=lambda path: path.stat().st_mtime)


def execute_muse_training(managed: ManagedRun, config: RunConfig) -> None:
    command = build_muse_train_command(config, managed.record.output_dir)
    emit_run_event(managed, level="info", kind="launch", message="Launching Muse Transformers/PEFT LoRA training.", payload={"command": command})
    assert config.trainer.vendor_repo is not None
    run_subprocess(
        managed, command, cwd=config.trainer.vendor_repo, env_root=config.trainer.vendor_repo,
        extra_env={"NPROC_PER_NODE": str(config.muse.num_processes)},
    )
    adapter = find_muse_adapter(managed.record.output_dir)
    final_adapter = managed.record.output_dir / "final_adapter"
    shutil.copytree(adapter, final_adapter, dirs_exist_ok=True)
    emit_run_event(managed, level="info", kind="checkpoint", message="Muse PEFT adapter finalized.", payload={"path": str(final_adapter)})
    if config.trainer.sample_every_n_epochs > 0:
        for command in build_muse_sample_commands(config, adapter_path=final_adapter, output_dir=managed.record.sample_dir):
            emit_run_event(managed, level="info", kind="launch", message="Generating Muse adapter audio sample.", payload={"command": command})
            run_subprocess(managed, command, cwd=config.trainer.vendor_repo, env_root=config.trainer.vendor_repo)


def build_muse_generate_commands(config: RunConfig, *, run_dir: Path) -> list[list[str]]:
    return build_muse_sample_commands(config, adapter_path=config.eval.adapter_path, output_dir=config.eval.audio_output or run_dir / "eval")


def build_muse_sample_commands(config: RunConfig, *, adapter_path: Path | None, output_dir: Path) -> list[list[str]]:
    prompt = config.muse.validation_jsonl or muse_train_jsonl(config)
    token_path, wav_path = output_dir / "muse_tokens.pt", output_dir / "generated.wav"
    infer = [
        python_executable(), str(runtime_entry_path()), "muse-infer", "--model", str(muse_base_dir(config)),
        *(["--adapter", str(adapter_path)] if adapter_path else []),
        "--input", str(prompt), "--output", str(token_path),
        "--max-new-tokens", str(config.muse.max_new_tokens), "--temperature", str(config.muse.temperature),
        "--repetition-penalty", str(config.muse.repetition_penalty), "--seed", str(config.eval.seed),
    ]
    if config.muse.mucodec_repo is None:
        raise ConfigError("muse.mucodec_repo is required for listenable samples")
    decoder_python = str(config.muse.decoder_python or python_executable())
    decode = [
        decoder_python, str(runtime_entry_path()), "muse-decode", "--mucodec-repo", str(config.muse.mucodec_repo),
        "--tokens", str(token_path), "--output", str(wav_path), "--steps", str(config.muse.decoder_steps),
        "--duration-seconds", str(config.eval.duration_seconds), "--seed", str(config.eval.seed),
    ]
    return [infer, decode]
