from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from arrietty.config import ConfigError, RunConfig
from arrietty.runtime_entry import runtime_entry_path
from arrietty.runtime_python import python_executable
from arrietty.training.runtime_io import emit_run_event, run_subprocess
from arrietty.training.runtime_state import ManagedRun


_VARIANT_CONFIGS = {
    "InspireMusic-Base": "inspiremusic_base.yaml",
    "InspireMusic-Base-24kHz": "inspiremusic_base_24khz.yaml",
    "InspireMusic-1.5B": "inspiremusic_1.5b.yaml",
    "InspireMusic-1.5B-24kHz": "inspiremusic_1.5b_24khz.yaml",
    "InspireMusic-1.5B-Long": "inspiremusic_1.5b_long.yaml",
}
_VARIANT_INFERENCE = {
    "InspireMusic-Base-24kHz": (24000, True),
    "InspireMusic-1.5B-24kHz": (24000, True),
}


def prepare_funmusic_data_lists(config: RunConfig, run_dir: Path) -> tuple[Path, Path]:
    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError("FunMusic requires dataset.manifest_csv.")
    train_paths: list[str] = []
    cv_paths: list[str] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            value = str(row.get(config.funmusic.parquet_column, "")).strip()
            if not value:
                continue
            path = _resolve_funmusic_parquet_path(config, manifest, value)
            split = str(row.get(config.funmusic.split_column, "train")).strip().lower()
            target = cv_paths if split == config.funmusic.validation_split.lower() else train_paths
            target.append(str(path))
    if not train_paths or not cv_paths:
        raise ConfigError("FunMusic manifest must contain both training and validation parquet paths.")
    data_dir = run_dir / "funmusic" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_list, cv_list = data_dir / "train.data.list", data_dir / "cv.data.list"
    train_list.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    cv_list.write_text("\n".join(cv_paths) + "\n", encoding="utf-8")
    return train_list, cv_list


def _resolve_funmusic_parquet_path(config: RunConfig, manifest: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    primary = (manifest.parent / path).resolve()
    vendor = config.trainer.vendor_repo
    if primary.exists() or vendor is None:
        return primary
    parts = path.parts
    marker = vendor.name.casefold()
    for index, part in enumerate(parts):
        if part.casefold() == marker:
            candidate = vendor.joinpath(*parts[index + 1 :]).resolve()
            if candidate.exists():
                return candidate
    return primary


def prepare_funmusic_config(config: RunConfig, run_dir: Path) -> Path:
    vendor = config.trainer.vendor_repo
    assert vendor is not None
    source = config.funmusic.config_path or _variant_config_path(config, vendor)
    if not source.is_file():
        raise ConfigError(f"FunMusic config not found: {source}")
    text = source.read_text(encoding="utf-8")
    if config.trainer.model_variant in _VARIANT_INFERENCE:
        expected_size = "896" if config.trainer.model_variant == "InspireMusic-Base-24kHz" else "1536"
        required = ("sample_rate: 24000", f"llm_input_size: {expected_size}", f"llm_output_size: {expected_size}")
        if not all(marker in text for marker in required):
            raise ConfigError(
                f"FunMusic config is incompatible with {config.trainer.model_variant}; expected its published "
                "24-kHz tokenizer/model dimensions. Do not reuse a 48-kHz config or tokenized dataset."
            )
    model_root = _checkpoint_path(config).parent.resolve()
    text, base_count = re.subn(
        r"(?m)^(basemodel_path:)\s*[^#\n]+",
        rf"\1 '{model_root.as_posix()}'",
        text,
        count=1,
    )
    text, generator_count = re.subn(
        r"(?m)^(generator_path:)\s*[^#\n]+",
        rf"\1 '{(model_root / 'music_tokenizer').as_posix()}'",
        text,
        count=1,
    )
    if base_count != 1 or generator_count != 1:
        raise ConfigError(f"FunMusic config does not define model asset paths: {source}")
    replacements = {
        "lr": config.trainer.learning_rate,
        "warmup_steps": config.trainer.warmup_steps,
        "max_epoch": config.trainer.epochs,
        "grad_clip": config.trainer.max_grad_norm,
        "accum_grad": config.trainer.gradient_accumulation,
        "log_interval": config.trainer.log_every,
        "save_per_step": config.trainer.save_every,
    }
    for key, value in replacements.items():
        text, count = re.subn(rf"(?m)^(\s+{key}:)\s*[^#\n]+", rf"\1 {value} ", text, count=1)
        if count != 1:
            raise ConfigError(f"FunMusic config does not define train_conf.{key}: {source}")
    target = run_dir / "funmusic" / "train.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def build_funmusic_train_command(config: RunConfig, run_dir: Path, train_list: Path, cv_list: Path, config_path: Path) -> list[str]:
    vendor = config.trainer.vendor_repo
    assert vendor is not None
    checkpoint = _checkpoint_path(config)
    command = [
        python_executable(), "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={config.funmusic.num_processes}",
        str(runtime_entry_path()), "funmusic-train", "--vendor-repo", str(vendor),
        "--quantization-mode", config.trainer.quantization_mode,
        "--train_engine", config.funmusic.train_engine,
        "--config", str(config_path), "--train_data", str(train_list), "--cv_data", str(cv_list), "--model", "llm",
        "--model_dir", str(run_dir / "funmusic" / "lora"), "--tensorboard_dir", str(run_dir / "funmusic" / "tensorboard"),
        "--num_workers", str(config.trainer.num_workers), "--prefetch", str(config.funmusic.prefetch), "--checkpoint", str(checkpoint),
        "--lora", "--lora_rank", str(config.lora.rank), "--lora_alpha", str(config.lora.alpha),
        "--lora_dropout", str(config.lora.dropout), "--lora_target_modules", *config.lora.target_modules,
    ]
    if config.trainer.precision == "fp16":
        command.append("--fp16")
    if config.trainer.quantize_frozen_only:
        command.append("--quantize-frozen-only")
    if config.trainer.quantization_fail_if_unsupported:
        command.append("--quantization-fail-if-unsupported")
    if getattr(config.trainer, "gradient_checkpointing", False):
        command.append("--gradient-checkpointing")
    return command


def execute_funmusic_training(managed: ManagedRun, config: RunConfig) -> None:
    if config.funmusic.train_engine == "deepspeed":
        try:
            import deepspeed  # noqa: F401
        except ImportError as exc:
            raise ConfigError(
                "FunMusic DeepSpeed mode is optional; install a DeepSpeed build compatible "
                "with the active PyTorch/CUDA runtime or use train_engine: torch_ddp."
            ) from exc
    visible = [item for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    if len(visible) != config.funmusic.num_processes:
        raise ConfigError(
            "FunMusic requires CUDA_VISIBLE_DEVICES to expose exactly one GPU per process; "
            f"expected {config.funmusic.num_processes}, found {len(visible)}."
        )
    train_list, cv_list = prepare_funmusic_data_lists(config, managed.record.output_dir)
    config_path = prepare_funmusic_config(config, managed.record.output_dir)
    command = build_funmusic_train_command(config, managed.record.output_dir, train_list, cv_list, config_path)
    managed.record.stage = "train"
    emit_run_event(managed, level="info", kind="launch", message="Launching official FunMusic LLM LoRA training.", payload={"command": command})
    assert config.trainer.vendor_repo is not None
    run_subprocess(managed, command, cwd=config.trainer.vendor_repo, env_root=config.trainer.vendor_repo)
    checkpoint_adapters = extract_funmusic_checkpoint_adapters(config, managed.record.output_dir)
    adapter_dir = extract_funmusic_adapter(config, managed.record.output_dir)
    emit_run_event(
        managed,
        level="info",
        kind="checkpoint",
        message="Extracted compact FunMusic PEFT adapter.",
        payload={"path": str(adapter_dir), "checkpoint_adapters": len(checkpoint_adapters)},
    )
    if config.trainer.sample_every_n_epochs > 0:
        managed.record.stage = "sample"
        sample_command = build_funmusic_generate_command(
            config,
            config_path=config_path,
            prompt_list=cv_list,
            adapter_dir=adapter_dir,
            result_dir=managed.record.sample_dir,
        )
        emit_run_event(managed, level="info", kind="launch", message="Generating FunMusic adapter sample.", payload={"command": sample_command})
        run_subprocess(managed, sample_command, cwd=config.trainer.vendor_repo, env_root=config.trainer.vendor_repo)


def _prepare_funmusic_prompt_list(config: RunConfig, run_dir: Path) -> Path:
    if config.dataset.manifest_csv is not None:
        _, cv_list = prepare_funmusic_data_lists(config, run_dir)
        return cv_list
    adapter_path = config.eval.adapter_path
    if adapter_path is not None:
        for base in (adapter_path, adapter_path.parent, adapter_path.parent.parent):
            candidate = base / "data" / "cv.data.list"
            if candidate.is_file():
                return candidate
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = run_dir / "funmusic" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    prompt_pq = data_dir / "prompt.parquet"
    prompt_text = (config.eval.style_prompt or "Warm melodic instrumental music.").strip()
    duration = float(getattr(config.eval, "duration_seconds", 4.0) or 4.0)
    table = pa.table({
        "utt": ["prompt-001"],
        "text": [prompt_text],
        "chorus": ["verse"],
        "time_start": [0.0],
        "time_end": [duration],
        "semantic_token": [[[1, 2, 3, 4, 5, 6, 7, 8] * 8]],
        "acoustic_token": [[[1, 2, 3, 4, 5, 6, 7, 8] * 8]],
        "sample_rate": [24000],
    })
    pq.write_table(table, str(prompt_pq))
    cv_list = data_dir / "cv.data.list"
    cv_list.write_text(str(prompt_pq.resolve()) + "\n", encoding="utf-8")
    return cv_list


def build_funmusic_generate_commands(config: RunConfig, *, run_dir: Path) -> list[list[str]]:
    cv_list = _prepare_funmusic_prompt_list(config, run_dir)
    config_path = prepare_funmusic_config(config, run_dir)
    result_dir = config.eval.audio_output or run_dir / "eval"
    return [build_funmusic_generate_command(config, config_path, cv_list, config.eval.adapter_path, result_dir)]


def build_funmusic_generate_command(
    config: RunConfig,
    config_path: Path,
    prompt_list: Path,
    adapter_dir: Path | None,
    result_dir: Path,
) -> list[str]:
    vendor = config.trainer.vendor_repo
    assert vendor is not None
    model_root = _checkpoint_path(config).parent
    output_sample_rate, fast = _VARIANT_INFERENCE.get(config.trainer.model_variant, (48000, False))
    command = [
        python_executable(), str(runtime_entry_path()), "funmusic-infer",
        "--vendor-repo", str(vendor), "--config", str(config_path), "--prompt-data", str(prompt_list),
        "--llm-model", str(model_root / "llm.pt"), "--flow-model", str(model_root / "flow.pt"),
        "--music-tokenizer", str(model_root / "music_tokenizer"), "--wavtokenizer", str(model_root / "wavtokenizer"),
        *(["--adapter-path", str(adapter_dir)] if adapter_dir else []),
        "--result-dir", str(result_dir),
        "--duration-seconds", str(config.eval.duration_seconds),
        "--seed", str(config.eval.seed),
        "--output-sample-rate", str(output_sample_rate),
    ]
    if fast:
        command.append("--fast")
    return command


def extract_funmusic_adapter(config: RunConfig, run_dir: Path) -> Path:
    candidates = _funmusic_checkpoint_candidates(run_dir)
    if not candidates:
        raise ConfigError(f"FunMusic produced no checkpoint in {run_dir / 'funmusic' / 'lora'}")
    return _write_funmusic_adapter(config, candidates[-1], run_dir / "final_adapter")


def extract_funmusic_checkpoint_adapters(config: RunConfig, run_dir: Path) -> list[Path]:
    adapters: list[Path] = []
    for index, checkpoint in enumerate(_funmusic_checkpoint_candidates(run_dir), start=1):
        match = re.search(r"(epoch|step)[-_ =]?(\d+)", checkpoint.name, re.IGNORECASE)
        kind = match.group(1).lower() if match else "checkpoint"
        number = int(match.group(2)) if match else index
        target = run_dir / "checkpoints" / f"{kind}-{number:04d}"
        adapters.append(_write_funmusic_adapter(config, checkpoint, target))
    return adapters


def _funmusic_checkpoint_candidates(run_dir: Path) -> list[Path]:
    checkpoint_dir = run_dir / "funmusic" / "lora"
    candidates = list(checkpoint_dir.glob("*whole.pt")) or list(checkpoint_dir.glob("*.pt"))
    numbered = {path: re.search(r"(epoch|step)[-_ =]?(\d+)", path.name, re.IGNORECASE) for path in candidates}
    if candidates and all(numbered.values()) and len({match.group(1).lower() for match in numbered.values()}) == 1:
        return sorted(candidates, key=lambda path: (int(numbered[path].group(2)), path.name))
    return sorted(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _write_funmusic_adapter(config: RunConfig, checkpoint: Path, adapter_dir: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    raw_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapter_state = {
        _normalize_adapter_key(key): tensor.detach().cpu().contiguous()
        for key, tensor in raw_state.items()
        if "lora_" in key.lower()
    }
    trained_b = [tensor for key, tensor in adapter_state.items() if ".lora_B." in key]
    if not adapter_state or not trained_b or not any(torch.count_nonzero(tensor).item() for tensor in trained_b):
        raise ConfigError("FunMusic checkpoint contains no trained LoRA adapter tensors")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(adapter_state, adapter_dir / "adapter_model.safetensors")
    adapter_config = {
        "base_model_name_or_path": str(_checkpoint_path(config).parent.resolve()),
        "bias": "none",
        "inference_mode": True,
        "lora_alpha": config.lora.alpha,
        "lora_dropout": config.lora.dropout,
        "peft_type": "LORA",
        "r": config.lora.rank,
        "target_modules": config.lora.target_modules,
        "task_type": "CAUSAL_LM",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8")
    return adapter_dir


def _normalize_adapter_key(key: str) -> str:
    if key.startswith("llm.model."):
        key = key[len("llm.model.") :]
    return key.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")


def _variant_config(variant: str) -> str:
    try:
        return _VARIANT_CONFIGS[variant]
    except KeyError as exc:
        raise ConfigError(f"Unsupported FunMusic variant: {variant}") from exc


def _variant_config_path(config: RunConfig, vendor: Path) -> Path:
    if config.trainer.model_variant == "InspireMusic-1.5B-24kHz":
        # This architecture config is published in the model snapshot, not the
        # source checkout. Keeping that distinction prevents a 48-kHz recipe
        # from being silently reused for 24-kHz tokenization/training.
        return _checkpoint_path(config).parent / "inspiremusic.yaml"
    return vendor / "examples" / "music_generation" / "conf" / _variant_config(config.trainer.model_variant)


def _checkpoint_path(config: RunConfig) -> Path:
    return config.funmusic.checkpoint_path or config.trainer.checkpoints_dir / config.trainer.model_variant / "llm.pt"
