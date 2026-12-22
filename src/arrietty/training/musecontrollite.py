from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.runtime_entry import runtime_entry_path
from arrietty.runtime_python import python_executable
from arrietty.training.musecontrol_cache import MuseControlCache

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_musecontrollite(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    _require_single_process_environment()
    vendor = _vendor(config); workspace, work, metadata = _prepare_dataset(config, run_dir)
    steps_per_epoch = _training_updates_per_epoch(
        len(json.loads(metadata.read_text(encoding="utf-8"))), config.trainer.batch_size, config.trainer.gradient_accumulation
    )
    payload = _training_payload(config, workspace, steps_per_epoch)
    env = _environment(vendor, config)
    types = set(config.musecontrol.condition_types)
    log_event("info", "adapter_contract", "MuseControlLite trains full control projections and condition extractors; LoRA rank, alpha, and dropout are metadata only.", {
        "architecture": "musecontrollite-control-projections", "peft_lora": False,
        "rank": config.lora.rank, "alpha": config.lora.alpha, "dropout": config.lora.dropout,
    })
    log_event("info", "training_randomness", "The official trainer uses Torch seed 42 and its own condition masks; eval.seed and trainer.cfg_ratio do not set training randomness or mask probabilities.", {
        "configured_eval_seed": config.eval.seed, "trainer_torch_seed": 42,
        "configured_cfg_ratio": config.trainer.cfg_ratio, "cfg_ratio_applied": False,
    })
    cache = MuseControlCache(config, workspace, metadata)
    conditions_hit, latents_hit = cache.restore()
    if types != {"audio"} and not conditions_hit:
        extractor = "extract_musical_attribute_conditions_melody_stereo.py" if config.musecontrol.stereo_melody else "extract_musical_attribute_conditions.py"
        _run(_compat_script(vendor / extractor, "--audio_folder", str(workspace / "audio"), "--meta_path", str(metadata), "--new_json", str(workspace / "conditions.json")), work, env, log_event, "features")
        _validate_feature_report(workspace / "conditions.json", metadata, work, condition_types=types, stereo=config.musecontrol.stereo_melody)
        _install_condition_curves(workspace, work, stereo=config.musecontrol.stereo_melody)
    if not latents_hit:
        _run(_compat_script(vendor / "stable_audio_VAE_encode.py", "--audio_folder", str(workspace / "audio"), "--meta_path", str(metadata), "--latent_dir", str(workspace / "latents"), "--batch_size", str(config.trainer.batch_size)), work, env, log_event, "vae")
    _validate_precomputed_inputs(workspace, metadata, condition_types=types, stereo=config.musecontrol.stereo_melody)
    cache.store(conditions=types != {"audio"}, latents=True)
    log_event("info", "cache", "MuseControlLite precompute cache ready.", {"conditions_hit": conditions_hit, "latents_hit": latents_hit, "path": str(cache.root)})
    config_path = work / "training.json"; config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mode = "train-stereo" if config.musecontrol.stereo_melody else (
        "train-audio" if types == {"audio"} else ("train-mono" if types == {"melody"} else "train-all")
    )
    _run([python_executable(), str(runtime_entry_path()), "musecontrol", "--vendor", str(vendor), "--config", str(config_path), "--mode", mode], work, env, log_event, "training")
    checkpoints = sorted((path for path in (run_dir / "checkpoints").glob("checkpoint-*") if path.is_dir()), key=_checkpoint_step)
    if not checkpoints: raise ConfigError("MuseControlLite training produced no adapter checkpoint")
    if _checkpoint_step(checkpoints[-1]) != payload["max_train_steps"]:
        raise ConfigError("MuseControlLite did not save its final optimizer step")
    final = run_dir / "final_adapter"
    _finalize_checkpoints(checkpoints, final, config)
    update_metrics(payload["max_train_steps"], payload["max_train_steps"], {"epoch": float(config.trainer.epochs)})
    log_event("info", "complete", "MuseControlLite control adapters trained.", {"adapter": str(final)})


def generate_musecontrollite(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    if config.eval.adapter_path is None: raise ConfigError("eval.adapter_path is required for MuseControlLite")
    for name in _required_model_files(config):
        path = config.eval.adapter_path / name
        if not path.is_file(): raise ConfigError(f"MuseControlLite adapter is missing a required model file: {path}")
    vendor = _vendor(config)
    workspace_root = run_dir / "musecontrol_inference"
    workspace_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="call-", dir=workspace_root))
    reference = _first_reference(config)
    payload = _inference_payload(config, config.eval.adapter_path, reference, workspace)
    path = workspace / "inference.json"; path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _run([python_executable(), str(runtime_entry_path()), "musecontrol", "--vendor", str(vendor), "--config", str(path), "--mode", "inference"], workspace, _environment(vendor, config), log_event, "inference")
    generated = workspace / "generated" / "test_0.wav"
    if not generated.is_file(): raise ConfigError("MuseControlLite inference did not produce test_0.wav")
    output = config.eval.audio_output or (run_dir / "generated.wav"); output = output if output.suffix else output / "musecontrollite.wav"
    output.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(generated, output)
    update_metrics(1, 1, {"output": str(output)}); log_event("info", "sample", "MuseControlLite audio generated.", {"path": str(output)})


def _require_single_process_environment() -> None:
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        raw = os.environ.get(key, "").strip()
        if raw:
            try: value = int(raw)
            except ValueError as exc: raise ConfigError(f"Invalid {key} for MuseControlLite") from exc
            if value != 1: raise ConfigError("MuseControlLite training requires a single process")
    for key in ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        raw = os.environ.get(key, "").strip()
        if raw:
            try: value = int(raw)
            except ValueError as exc: raise ConfigError(f"Invalid {key} for MuseControlLite") from exc
            if value not in (-1, 0): raise ConfigError("MuseControlLite training requires a single process")


def _training_updates_per_epoch(rows: int, batch_size: int, accumulation: int) -> int:
    # Upstream holds out one validation row and synchronizes the last partial accumulation.
    if rows < 2 or batch_size < 1 or accumulation < 1:
        raise ConfigError("MuseControlLite requires at least two prepared rows and positive batch/accumulation")
    batches = (rows - 1 + batch_size - 1) // batch_size
    return (batches + accumulation - 1) // accumulation


def _training_payload(config: RunConfig, workspace: Path, steps_per_epoch: int) -> dict[str, Any]:
    types = list(config.musecontrol.condition_types)
    if (config.trainer.epochs < 1 or config.trainer.save_every < 0 or steps_per_epoch < 1
            or config.trainer.num_workers < 0 or config.trainer.warmup_steps < 0):
        raise ConfigError("MuseControlLite requires positive epochs and steps and non-negative save cadence, workers, and warmup")
    scheduler = config.trainer.scheduler_type
    if scheduler not in {"constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial"}:
        raise ConfigError(f"Unsupported MuseControlLite scheduler: {scheduler}")
    # Diffusers' bare constant schedule ignores warmup; the configured generic
    # warmup means constant-with-warmup when a positive warmup is requested.
    effective_scheduler = "constant_with_warmup" if scheduler == "constant" and config.trainer.warmup_steps else scheduler
    total_steps = config.trainer.epochs * steps_per_epoch
    checkpoint_steps = config.trainer.save_every * steps_per_epoch if config.trainer.save_every else total_steps + 1
    return {
        "condition_type": ["melody"] if config.musecontrol.stereo_melody else types,
        "meta_data_path": str(workspace / "metadata.json"), "audio_data_dir": str(workspace / "audio"),
        "audio_codec_root": str(workspace / "latents"), "output_dir": str(workspace.parent / "checkpoints"),
        "transformer_ckpt": None, "extractor_ckpt": {}, "wand_run_name": "arrietty_run",
        "GPU_id": "0", "cuda_device_index": _cuda_device_index(config.trainer.device),
        "seed": config.eval.seed, "train_batch_size": config.trainer.batch_size, "learning_rate": config.trainer.learning_rate,
        "attn_processor_type": "rotary", "gradient_accumulation_steps": config.trainer.gradient_accumulation,
        "max_train_steps": total_steps, "num_train_epochs": config.trainer.epochs,
        "dataloader_num_workers": config.trainer.num_workers, "mixed_precision": config.trainer.precision if config.trainer.precision != "fp32" else "no",
        "quantization_mode": config.trainer.quantization_mode,
        "quantize_frozen_only": config.trainer.quantize_frozen_only,
        "quantization_fail_if_unsupported": config.trainer.quantization_fail_if_unsupported,
        "block_swap_count": getattr(config.trainer, "block_swap_count", 0),
        "block_swap_resident_blocks": getattr(config.trainer, "block_swap_resident_blocks", -1),
        "block_swap_resident_fraction": getattr(config.trainer, "block_swap_resident_fraction", 1.0),
        "block_swap_pin_memory": getattr(config.trainer, "block_swap_pin_memory", True),
        "block_swap_fail_if_unsupported": getattr(config.trainer, "block_swap_fail_if_unsupported", True),
        "apadapter": True, "lr_scheduler": effective_scheduler, "lr_warmup_steps": config.trainer.warmup_steps,
        "gradient_checkpointing": config.trainer.gradient_checkpointing, "weight_decay": config.trainer.weight_decay,
        "validation_num": 1, "test_num": 1, "ap_scale": 1.0, "guidance_scale_text": 7.0, "guidance_scale_con": 1.5,
        "checkpointing_steps": checkpoint_steps, "validation_steps": 10**9,
        "denoise_step": 50, "log_first": False, "sigma_min": 0.3, "sigma_max": 500,
    }


def _inference_payload(config: RunConfig, adapter: Path, reference: Path, workspace: Path) -> dict[str, Any]:
    types = list(config.musecontrol.condition_types)
    mono = not config.musecontrol.stereo_melody and set(types) == {"melody"}
    musical = not config.musecontrol.stereo_melody and not mono and set(types) != {"audio"}
    payload: dict[str, Any] = {
        "condition_type": ["melody_stereo"] if config.musecontrol.stereo_melody else types,
        "output_dir": str(workspace / "generated"), "GPU_id": "0",
        "cuda_device_index": _cuda_device_index(config.trainer.device), "seed": config.eval.seed,
        "apadapter": True, "ap_scale": 1.0,
        "guidance_scale_text": config.musecontrol.guidance_text, "guidance_scale_con": config.musecontrol.guidance_control,
        "guidance_scale_audio": config.musecontrol.guidance_audio, "denoise_step": config.musecontrol.denoise_steps,
        "sigma_min": 0.3, "sigma_max": 500, "weight_dtype": "fp16", "negative_text_prompt": "",
        "audio_mask_start_seconds": config.musecontrol.audio_mask_start_seconds, "audio_mask_end_seconds": config.musecontrol.audio_mask_end_seconds,
        "musical_attribute_mask_start_seconds": config.musecontrol.attribute_mask_start_seconds,
        "musical_attribute_mask_end_seconds": config.musecontrol.attribute_mask_end_seconds, "no_text": False,
        "show_result_and_plt": False, "audio_files": [str(reference)], "text": [config.eval.style_prompt or "instrumental music"],
    }
    if config.musecontrol.stereo_melody:
        payload.update(transformer_ckpt_melody_stero=str(adapter / "model_1.safetensors"), extractor_ckpt_melody_stero={"melody": str(adapter / "model.safetensors")})
    elif mono:
        payload["condition_type"] = ["melody_mono"]
        payload.update(transformer_ckpt_melody_mono=str(adapter / "model_1.safetensors"), extractor_ckpt_melody_mono={"melody": str(adapter / "model.safetensors")})
    elif set(types) == {"audio"}:
        payload["audio_transformer_ckpt"] = str(adapter / "model.safetensors")
    elif musical:
        payload.update(transformer_ckpt_musical=str(adapter / "model_3.safetensors"), extractor_ckpt_musical={"melody": str(adapter / "model.safetensors"), "dynamics": str(adapter / "model_1.safetensors"), "rhythm": str(adapter / "model_2.safetensors")})
    return payload


def _prepare_dataset(config: RunConfig, run_dir: Path) -> tuple[Path, Path, Path]:
    manifest = config.dataset.manifest_csv; assert manifest is not None
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    if len(manifest_rows) < 2:
        raise ConfigError("MuseControlLite requires at least two prepared manifest rows for training and validation")
    import soundfile as sf
    workspace = run_dir / "musecontrol"; work = workspace / "work"; audio_dir = workspace / "audio"
    work.mkdir(parents=True, exist_ok=True); audio_dir.mkdir(parents=True, exist_ok=True); rows = []
    for index, row in enumerate(manifest_rows, 1):
        raw = str(row.get("audio_path") or ""); source = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
        caption = str(row.get(config.musecontrol.caption_column) or "").strip()
        if not source.is_file() or not caption: raise ConfigError(f"MuseControlLite row {index} needs audio and caption")
        data, rate = sf.read(source, always_2d=True); target = 2097152
        import numpy as np
        if rate != 44100:
            import librosa
            data = librosa.resample(data.T, orig_sr=rate, target_sr=44100).T
        data = data[:target]; data = np.pad(data, ((0, max(0, target - len(data))), (0, 0)))
        name = f"{index:08d}.mp3"; sf.write(audio_dir / name, data, 44100, format="WAV")
        rows.append({"path": name, "Qwen_caption": caption})
    metadata = workspace / "metadata.json"; metadata.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return workspace, work, metadata


def _install_condition_curves(workspace: Path, work: Path, *, stereo: bool) -> None:
    root = workspace / "mtg_full_47s_conditions"; root.mkdir(exist_ok=True)
    mappings = [("SDD_melody_condition_dir_v2", "filtered_no_singer_melody_test_new_v4")] if stereo else [
        ("melody_condition_dir", "filtered_no_singer_melody_test_new_v2"), ("rhythm_condition_dir", "filtered_no_singer_rhythm_test"), ("dynamics_condition_dir", "filtered_no_singer_dynamics_test")]
    for source_name, target_name in mappings:
        target = root / target_name
        source = work / source_name
        if target.exists() or target.is_symlink():
            raise ConfigError(f"MuseControlLite condition target already exists: {target}")
        if source.is_symlink() or not source.is_dir():
            raise ConfigError(f"MuseControlLite feature output is missing: {source}")
        shutil.copytree(source, target)


def _validate_feature_report(report: Path, metadata: Path, work: Path, *, condition_types: set[str], stereo: bool) -> None:
    """Do not accept stale files when the official extractor caught an item failure."""
    try:
        source = json.loads(metadata.read_text(encoding="utf-8"))
        extracted = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError("MuseControlLite feature extraction did not produce a readable report") from exc
    if not isinstance(source, list) or not isinstance(extracted, list) or len(source) != len(extracted):
        raise ConfigError("MuseControlLite feature extraction report has an unexpected row count")
    folders = {"melody": "SDD_melody_condition_dir_v2" if stereo else "melody_condition_dir",
               "rhythm": "rhythm_condition_dir", "dynamics": "dynamics_condition_dir"}
    for original, result in zip(source, extracted):
        if (not isinstance(original, dict) or not isinstance(result, dict)
                or not isinstance(original.get("path"), str) or result.get("path") != original["path"]
                or result.get("Qwen_caption") != original.get("Qwen_caption")):
            raise ConfigError("MuseControlLite feature report does not match its prepared metadata")
        name = original["path"]
        if Path(name).name != name or not name.endswith(".mp3"):
            raise ConfigError("MuseControlLite feature report has an unexpected audio path")
        for condition in sorted(condition_types & set(folders)):
            raw = result.get(condition + "_path")
            expected = work / folders[condition] / name.replace(".mp3", ".npy")
            if (not isinstance(raw, str) or (work / raw).resolve() != expected.resolve()
                    or expected.is_symlink() or not expected.is_file()):
                raise ConfigError(f"MuseControlLite feature extraction failed for {condition}: {name}")


def _validate_precomputed_inputs(workspace: Path, metadata: Path, *, condition_types: set[str], stereo: bool) -> None:
    """Check the exact files the selected official dataset will consume, including restored cache hits."""
    import numpy as np
    import torch

    try:
        rows = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"MuseControlLite metadata is unreadable: {metadata}") from exc
    if not isinstance(rows, list) or not rows:
        raise ConfigError("MuseControlLite precompute metadata has no rows")
    # Geometry and paths come from the official extractors and their trainer's
    # dataset loaders. The VAE uses the Stable Audio Open 1.0 transformer input:
    # 64 channels and the vendor's 1024 latent time positions for 2,097,152 samples.
    curve_specs = {
        "melody": ("filtered_no_singer_melody_test_new_v4" if stereo else "filtered_no_singer_melody_test_new_v2",
                   (8, 4097) if stereo else (128, 4097)),
        "rhythm": ("filtered_no_singer_rhythm_test", (4756, 2)),
        "dynamics": ("filtered_no_singer_dynamics_test", (13108,)),
    }
    curve_root = workspace / "mtg_full_47s_conditions"
    for row in rows:
        name = row.get("path") if isinstance(row, dict) else None
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".mp3"):
            raise ConfigError("MuseControlLite precompute metadata has an unexpected audio path")
        latent_path = workspace / "latents" / name.replace("mp3", "pth")
        if latent_path.is_symlink() or not latent_path.is_file():
            raise ConfigError(f"MuseControlLite is missing a required VAE latent: {latent_path}")
        try:
            latent = torch.load(latent_path, map_location="cpu", weights_only=True)
            valid = (isinstance(latent, torch.Tensor) and latent.shape == (64, 1024)
                     and latent.is_floating_point() and bool(torch.isfinite(latent).all()))
        except Exception as exc:
            raise ConfigError(f"MuseControlLite VAE latent is unreadable: {latent_path}") from exc
        if not valid:
            raise ConfigError(f"MuseControlLite VAE latent must be a finite floating tensor of shape (64, 1024): {latent_path}")
        for condition in sorted(condition_types & set(curve_specs)):
            folder, shape = curve_specs[condition]
            curve_path = curve_root / folder / name.replace(".mp3", ".npy")
            if curve_path.is_symlink() or not curve_path.is_file():
                raise ConfigError(f"MuseControlLite is missing a required {condition} curve: {curve_path}")
            try:
                curve = np.load(curve_path, allow_pickle=False)
                valid = (isinstance(curve, np.ndarray) and curve.shape == shape
                         and curve.dtype.kind in "biuf" and bool(np.isfinite(curve).all()))
            except Exception as exc:
                raise ConfigError(f"MuseControlLite {condition} curve is unreadable: {curve_path}") from exc
            if not valid:
                raise ConfigError(f"MuseControlLite {condition} curve must be finite and have shape {shape}: {curve_path}")


def _first_reference(config: RunConfig) -> Path:
    manifest = config.dataset.manifest_csv
    if manifest is None: raise ConfigError("MuseControlLite inference requires a control-audio manifest")
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle), {})
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ConfigError(f"MuseControlLite cannot read control-audio manifest: {manifest}") from exc
    raw = str(row.get(config.musecontrol.reference_audio_column) or row.get("audio_path") or "")
    if not raw:
        raise ConfigError("MuseControlLite inference requires a control audio file in the first manifest row")
    path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
    if not path.is_file():
        raise ConfigError(f"MuseControlLite inference requires a control audio file: {path}")
    return path


def _run(command: list[str], cwd: Path, env: dict[str, str], log_event: LogFn, stage: str) -> None:
    log_event("info", "launch", f"MuseControlLite {stage} stage.", {"command": command})
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _compat_script(script: Path, *arguments: str) -> list[str]:
    return [python_executable(), str(runtime_entry_path()), "compat-script", str(script), *arguments]


def _environment(vendor: Path, config: RunConfig) -> dict[str, str]:
    env = dict(os.environ); env["PYTHONPATH"] = os.pathsep.join([str(vendor), env.get("PYTHONPATH", "")])
    env["ARRIETTY_CUDA_DEVICE_INDEX"] = str(_cuda_device_index(config.trainer.device))
    env["ARRIETTY_MUSECONTROL_NUM_WORKERS"] = str(config.trainer.num_workers)
    env.setdefault("WANDB_MODE", "offline"); env["OLLAMA_VULKAN"] = "0"
    return env


def _vendor(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "MuseControlLite_setup.py").is_file(): raise ConfigError("MuseControlLite official source is missing")
    return vendor


def _checkpoint_step(path: Path) -> int:
    try: return int(path.name.rsplit("-", 1)[-1])
    except ValueError: return -1


def _cuda_device_index(device: str) -> int:
    value = str(device).strip().lower()
    if value == "cuda":
        return 0
    if value.startswith("cuda:"):
        index = int(value.split(":", 1)[1])
        if index >= 0:
            return index
    raise ConfigError("MuseControlLite requires trainer.device cuda or cuda:<visible-index>")


def _required_model_files(config: RunConfig) -> tuple[str, ...]:
    types = set(config.musecontrol.condition_types)
    count = 1 if types == {"audio"} else 2 if config.musecontrol.stereo_melody or types == {"melody"} else 4
    return tuple("model.safetensors" if index == 0 else f"model_{index}.safetensors" for index in range(count))


def _finalize_checkpoints(checkpoints: list[Path], final: Path, config: RunConfig) -> None:
    required = _required_model_files(config)
    if final.exists(): raise ConfigError("MuseControlLite final adapter already exists")
    for checkpoint in checkpoints:
        for name in required:
            path = checkpoint / name
            if path.is_symlink() or not path.is_file():
                raise ConfigError(f"MuseControlLite checkpoint is missing a required model file: {path}")
        if (checkpoint / "adapter_model.safetensors").exists() or (checkpoint / "adapter_config.json").exists():
            raise ConfigError(f"MuseControlLite checkpoint already has an adapter collection: {checkpoint}")
    for checkpoint in checkpoints:
        _write_adapter_collection(checkpoint, required_files=required, lora=config.lora)
    final.mkdir()
    for path in sorted(checkpoints[-1].glob("model*.safetensors")):
        shutil.copy2(path, final / path.name)
    _write_adapter_collection(final, required_files=required, lora=config.lora)


def _write_adapter_collection(adapter: Path, *, required_files: tuple[str, ...] = (), lora: Any = None) -> None:
    from safetensors.torch import load_file, save_file

    tensors = {}
    paths = sorted(adapter.glob("model*.safetensors"))
    names = {path.name for path in paths}
    if not set(required_files) <= names:
        raise ConfigError("MuseControlLite checkpoint is missing required model tensors")
    if (adapter / "adapter_model.safetensors").exists() or (adapter / "adapter_config.json").exists():
        raise ConfigError("MuseControlLite adapter collection already exists")
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ConfigError(f"MuseControlLite checkpoint has an unsafe model file: {path}")
        tensors.update({f"{path.stem}.{name}": value for name, value in load_file(path).items()})
    if not tensors:
        raise ConfigError("MuseControlLite checkpoint contains no official adapter tensors")
    save_file(tensors, adapter / "adapter_model.safetensors", metadata={"format": "musecontrollite-collection-v1"})
    metadata = {"format": "musecontrollite-collection-v1", "architecture": "musecontrollite-control-projections",
                "peft_lora": False, "model_files": [path.name for path in paths]}
    if lora is not None:
        metadata["lora_fields_metadata_only"] = {"rank": lora.rank, "alpha": lora.alpha, "dropout": lora.dropout}
    with (adapter / "adapter_config.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
