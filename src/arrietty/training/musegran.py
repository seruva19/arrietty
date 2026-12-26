"""Native, tensor-only MuseGran LoRA training and generation runtime."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterator
import wave

from arrietty.config_base import ConfigError
from arrietty.assets.musegran import verify_musegran_converted
from arrietty.training import encoder_cache
from arrietty.training.block_swap import find_sequential_blocks
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.musegran_components import verify_musegran_components


def _section(config: Any) -> Any:
    section = getattr(config, "musegran", None)
    if section is None:
        raise ConfigError("MuseGran runtime requires config.musegran")
    return section


def _variant(config: Any) -> str:
    configured = str(config.trainer.model_variant)
    normalized = configured.strip().lower()
    aliases = {"qo": "musegran-qo", "co": "musegran-co",
               "musegran-qo": "musegran-qo", "musegran-co": "musegran-co"}
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ConfigError(f"Unsupported MuseGran model variant: {configured}") from exc


def _vendor_root(config: Any) -> Path:
    root = getattr(config.trainer, "vendor_repo", None)
    if root is None:
        raise ConfigError("MuseGran requires trainer.vendor_repo")
    root = Path(root).resolve()
    if not (root / "musegran" / "models" / "builder.py").is_file():
        raise ConfigError(f"MuseGran vendor checkout is incomplete: {root}")
    return root


def _verified_paths(config: Any) -> tuple[dict[str, Path], dict[str, Path]]:
    variant = _variant(config)
    root = Path(config.trainer.checkpoints_dir)
    try:
        assets = verify_musegran_converted(root / "converted" / variant, variant)
        components = verify_musegran_components(root / "components", variant)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise ConfigError(f"MuseGran verified assets are unavailable: {exc}") from exc
    return assets, components


@contextmanager
def _upstream(config: Any, components: dict[str, Path]) -> Iterator[None]:
    root = _vendor_root(config)
    keys = {
        "ARRIETTY_MUSEGRAN_T5_DIR": str(components["t5-base"]),
        "ARRIETTY_MUSEGRAN_QWEN_DIR": str(components.get("qwen-embedding", "")),
        "ARRIETTY_MUSEGRAN_GLAP_DIR": str(components.get("glap", "")),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    previous = {key: os.environ.get(key) for key in keys}
    old_path = list(sys.path)
    try:
        os.environ.update(keys)
        sys.path.insert(0, str(root))
        yield
    finally:
        sys.path[:] = old_path
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _model_config(config: Any) -> dict[str, Any]:
    import yaml

    short = _variant(config).removeprefix("musegran-")
    path = _vendor_root(config) / "configs" / "model" / f"musegran_{short}.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["sample_size"] = round(float(_section(config).duration_seconds) * int(payload["sample_rate"]))
    return payload


def _load_model(config: Any, *, adapter: Path | None = None) -> tuple[Any, dict[str, Any]]:
    assets, components = _verified_paths(config)
    with _upstream(config, components):
        from safetensors.torch import load_file

        builder = importlib.import_module("musegran.models.builder")
        model_config = _model_config(config)
        model = builder.create_model_from_config(model_config)
        result = model.load_state_dict(load_file(str(assets["model"])), strict=False)
        # The released model checkpoint intentionally does not duplicate the VAE.
        if getattr(result, "unexpected_keys", None):
            unexpected = [key for key in result.unexpected_keys if not (key.endswith(".beta") or "inv_freq" in key)]
            if unexpected:
                raise ConfigError(f"MuseGran checkpoint has unexpected tensors: {unexpected[:4]}")
        independent = ("glap_model", "segalign_projector", "qwen_", "muq_model",
                       "pretransform", "struct-combined-text.model")
        missing = [key for key in getattr(result, "missing_keys", ())
                   if not any(prefix in key for prefix in independent)]
        if missing:
            raise ConfigError(f"MuseGran checkpoint is missing model tensors: {missing[:4]}")
        model.pretransform.model.load_state_dict(load_file(str(assets["vae"])), strict=True)
        if adapter is not None:
            _apply_lora(config, model)
            if not adapter.is_dir():
                raise ConfigError(f"MuseGran adapter directory does not exist: {adapter}")
            model.model.model.load_adapter(str(adapter), adapter_name="arrietty", is_trainable=False)
            model.model.model.set_adapter("arrietty")
    return model, model_config


def _apply_lora(config: Any, model: Any) -> Any:
    targets = list(getattr(config.lora, "target_modules", []) or [])
    model.model._lora_cfg = {
        "enable": True,
        "rank": int(config.lora.rank),
        "alpha": int(config.lora.alpha),
        "dropout": float(config.lora.dropout),
        "target_modules": "all-linear" if not targets or targets == ["all-linear"] else targets,
        "init_lora_weights": "gaussian",
    }
    model.model.apply_lora()
    return model.model.model


def _read_json(value: str, *, field: str) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"MuseGran {field} is not valid JSON") from exc


def _meter_numerator(value: Any) -> int:
    """Return the beats-per-bar integer consumed by upstream beat utilities."""
    text = str(value).strip()
    numerator = text.split("/", 1)[0]
    try:
        meter = int(numerator)
    except ValueError as exc:
        raise ConfigError(f"MuseGran meter must be an integer or time signature: {value!r}") from exc
    if meter <= 0:
        raise ConfigError("MuseGran meter numerator must be positive")
    return meter


def _metadata(section: Any, row: dict[str, str] | None = None,
              *, manifest_dir: Path | None = None, audio: Any = None,
              source_samples: int | None = None, sample_rate: int | None = None) -> dict[str, Any]:
    row = row or {}
    duration = float(section.duration_seconds)
    prompt = row.get(section.caption_column) or section.prompt
    bpm = float(row.get(section.bpm_column) or section.bpm)
    key = row.get(section.key_column) or section.music_key
    beat = {"bpm": bpm, "meter": _meter_numerator(section.meter),
            "seconds_start": 0, "seconds_total": duration}
    beat_path = row.get(section.beat_path_column) if getattr(section, "beat_path_column", "") else None
    if beat_path:
        import numpy as np

        path = Path(beat_path)
        if not path.is_absolute() and manifest_dir is not None:
            path = manifest_dir / path
        path = path.resolve()
        if path.suffix.lower() != ".npy":
            raise ConfigError("MuseGran beat_path must name a non-pickle .npy array")
        beats = np.load(path, allow_pickle=False)
        if beats.ndim != 2 or beats.shape[1] < 2 or not np.isfinite(beats).all():
            raise ConfigError(f"MuseGran beat array must contain finite [time, downbeat] rows: {path}")
        beat = {"beat_path": str(path), "meter": _meter_numerator(section.meter),
                "seconds_start": 0, "seconds_end": duration}
    raw_structure = row.get(section.structure_column) if getattr(section, "structure_column", "") else None
    structure = _read_json(raw_structure or getattr(section, "structure_segments_json", ""), field="structure")
    if structure is not None and isinstance(structure, list):
        structure = {"structure_infos": structure, "seconds_start": 0, "seconds_end": duration}
    # Match TimedPadCrop/load_dataset: total duration describes the source, while
    # style conditioning ends where real (rather than right-padded) audio ends.
    seconds_total = max(1, math.ceil(source_samples / sample_rate)) \
        if source_samples is not None and sample_rate else max(1, round(duration))
    result = {"prompt": prompt, "seconds_start": 0, "seconds_total": seconds_total,
              "music_key": key, "beat": beat, "structure": structure}
    if audio is not None:
        crop_end = min(duration, source_samples / sample_rate) \
            if source_samples is not None and sample_rate else duration
        result["style"] = {"audio": audio, "seconds_start": 0, "seconds_end": crop_end}
    return result


def _load_examples(config: Any, model: Any) -> list[tuple[Any, dict[str, Any]]]:
    import numpy as np
    import torch
    import torchaudio

    section = _section(config)
    manifest = Path(config.dataset.manifest_csv)
    examples = []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            column = section.audio_column if section.data_mode == "audio" else section.latent_column
            path = (manifest.parent / row[column]).resolve()
            if section.data_mode == "latent":
                if path.suffix.lower() != ".npy":
                    raise ConfigError("MuseGran latent inputs must be non-pickle .npy files")
                value = torch.from_numpy(np.load(path, allow_pickle=False)).float()
                if value.ndim != 2 or value.shape[0] != int(model.io_channels):
                    raise ConfigError(f"MuseGran latent must have shape [{model.io_channels}, T]: {path}")
                frames = round(float(section.duration_seconds) * model.sample_rate) // model.pretransform.downsampling_ratio
                value = torch.nn.functional.pad(value[:, :frames], (0, max(0, frames - value.shape[-1])))
                metadata = _metadata(section, row, manifest_dir=manifest.parent)
            else:
                value, sample_rate = torchaudio.load(path)
                if sample_rate != model.sample_rate:
                    value = torchaudio.functional.resample(value, sample_rate, model.sample_rate)
                if value.ndim != 2 or value.shape[0] == 0:
                    raise ConfigError(f"MuseGran audio must have shape [channels, samples]: {path}")
                source_samples = value.shape[-1]
                value = value.repeat(2, 1) if value.shape[0] == 1 else value[:2]
                samples = round(float(section.duration_seconds) * model.sample_rate)
                value = torch.nn.functional.pad(value.clamp(-1, 1)[:, :samples],
                                                  (0, max(0, samples - value.shape[-1])))
                metadata = _metadata(section, row, manifest_dir=manifest.parent, audio=value,
                                     source_samples=source_samples, sample_rate=model.sample_rate)
            if not torch.isfinite(value).all():
                raise ConfigError(f"MuseGran dataset tensor contains non-finite values: {path}")
            examples.append((value, metadata))
    if not examples:
        raise ConfigError("MuseGran manifest contains no examples")
    return examples


def _save_adapter(peft_model: Any, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(destination), safe_serialization=True)
    return destination


def train_musegran(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch

    random.seed(int(_section(config).seed))
    torch.manual_seed(int(_section(config).seed))
    model, _ = _load_model(config)
    peft = _apply_lora(config, model)
    model.conditioner.eval().requires_grad_(False)
    model.pretransform.eval().requires_grad_(False)
    device = torch.device(config.trainer.device)
    blocks = lambda: find_sequential_blocks(getattr(model, "model", model))  # noqa: E731
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="train", blocks=blocks) as opt_session:
        from arrietty.training.model_optimization import move_unswapped_to_device

        move_unswapped_to_device(model, device, opt_session)
        model.train()
        model.conditioner.eval()
        model.pretransform.eval()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ConfigError("MuseGran LoRA matched no trainable parameters")
        examples = _load_examples(config, model)
        if str(config.trainer.optimizer_type).lower() != "adamw":
            raise ConfigError("MuseGran currently supports only the AdamW optimizer")
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config, lr=float(config.trainer.learning_rate), weight_decay=float(config.trainer.weight_decay))
        batch_size = int(config.trainer.batch_size)
        accumulation = int(config.trainer.gradient_accumulation)
        batches = math.ceil(len(examples) / batch_size)
        total_steps = math.ceil(batches / accumulation) * int(config.trainer.epochs)
        warmup = max(0, int(config.trainer.warmup_steps))

        def learning_rate_factor(current: int) -> float:
            if warmup and current < warmup:
                return (current + 1) / warmup
            progress = (current - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        if str(config.trainer.scheduler_type).lower() != "cosine":
            raise ConfigError("MuseGran currently supports only the cosine scheduler")
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config.trainer.precision)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
        step = 0
        optimizer.zero_grad(set_to_none=True)

        def _encode_musegran_batch(batch: list[tuple[Any, dict[str, Any]]]) -> tuple[Any, dict[str, Any]]:
            values = torch.stack([item[0] for item in batch]).to(device)
            with torch.no_grad():
                if _section(config).data_mode == "latent":
                    batch_latents = values
                else:
                    batch_latents = model.pretransform.encode(values)
                    expected_frames = values.shape[-1] // model.pretransform.downsampling_ratio
                    if (batch_latents.ndim != 3 or batch_latents.shape[1] != int(model.io_channels)
                            or batch_latents.shape[-1] != expected_frames):
                        raise ConfigError(
                            "MuseGran VAE returned an incompatible latent shape: "
                            f"expected [batch, {model.io_channels}, {expected_frames}], got {tuple(batch_latents.shape)}"
                        )
                conditioning, _ = model.conditioner([item[1] for item in batch], device)
                batch_inputs = model.get_conditioning_inputs(conditioning)
            return batch_latents, batch_inputs

        cache = None
        if encoder_cache.enabled(config):
            groups = [examples[i * batch_size:(i + 1) * batch_size] for i in range(batches)]

            def _musegran_encode(group: list[tuple[Any, dict[str, Any]]]) -> tuple[Any, dict[str, Any]]:
                return encoder_cache.move(_encode_musegran_batch(group), "cpu")

            def _musegran_release() -> None:
                if config.trainer.offload_after_precompute:
                    model.pretransform.cpu()
                    model.conditioner.cpu()

            cache = encoder_cache.EncoderCache(
                config, groups, _musegran_encode, _musegran_release, log_event,
                device=device, section=(_section(config).data_mode, float(_section(config).duration_seconds)),
                rate=int(getattr(model, "sample_rate", 44100)), duration=float(_section(config).duration_seconds),
            )

        log_event("info", "launch", "MuseGran LoRA training started.",
                  {"variant": _variant(config), "examples": len(examples), "optimizer_steps": total_steps})
        for epoch in range(1, int(config.trainer.epochs) + 1):
            losses = []
            for batch_index in range(batches):
                batch = examples[batch_index * batch_size:(batch_index + 1) * batch_size]
                if cache is not None:
                    latents, inputs = cache.get(batch_index, epoch - 1, batch_index)
                else:
                    latents, inputs = _encode_musegran_batch(batch)
                noise = torch.randn_like(latents)
                timestep = torch.rand(len(batch), device=device)
                alpha = torch.cos(timestep * math.pi / 2).view(-1, 1, 1)
                sigma = torch.sin(timestep * math.pi / 2).view(-1, 1, 1)
                noisy = latents * alpha + noise * sigma
                target = noise * alpha - latents * sigma
                with torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                    prediction = model.model(noisy, timestep, **inputs)
                    loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
                if not torch.isfinite(loss):
                    raise ConfigError(f"MuseGran loss is not finite at epoch {epoch}, batch {batch_index + 1}")
                losses.append(float(loss.detach()))
                group = min(accumulation, batches - (batch_index // accumulation) * accumulation)
                scaler.scale(loss / group).backward()
                if (batch_index + 1) % accumulation == 0 or batch_index + 1 == batches:
                    scaler.unscale_(optimizer)
                    gradients = [p.grad for name, p in model.named_parameters() if "lora_" in name and p.grad is not None]
                    grad_sum = sum(float(gradient.abs().sum()) for gradient in gradients)
                    if not gradients or not math.isfinite(grad_sum) or grad_sum == 0:
                        raise ConfigError("MuseGran LoRA gradients are missing, zero, or non-finite")
                    norm = torch.nn.utils.clip_grad_norm_(parameters, float(config.trainer.max_grad_norm), error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "grad_norm": float(norm)})
            if epoch % int(config.trainer.save_every) == 0:
                _save_adapter(peft, Path(run_dir) / f"checkpoint-epoch-{epoch:04d}")
            log_event("info", "epoch", f"MuseGran epoch {epoch}/{config.trainer.epochs} completed.",
                      {"mean_loss": sum(losses) / len(losses), "optimizer_steps": step})
        if cache is not None:
            cache.finish()
        destination = _save_adapter(peft, Path(run_dir) / "final_adapter")
        log_event("info", "complete", "MuseGran LoRA training completed.", {"adapter": str(destination), "optimizer_steps": step})


def _write_wav(path: Path, audio: Any, sample_rate: int) -> None:
    import torch

    value = audio.detach().float().cpu().squeeze(0)
    if value.ndim != 2 or value.shape[0] != 2 or not torch.isfinite(value).all():
        raise ConfigError("MuseGran generated invalid stereo audio")
    peak = value.abs().max().clamp(min=1.0)
    pcm = (value / peak).clamp(-1, 1).mul(32767).to(torch.int16).transpose(0, 1).contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.numpy().tobytes())


def generate_musegran(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch

    section = _section(config)
    adapter_value = getattr(config.eval, "adapter_path", None)
    if config.trainer.quantization_mode != "none" and adapter_value is not None:
        raise ConfigError(
            "MuseGran cannot combine quantization_mode with eval.adapter_path: "
            "quantizing an injected LoRA adapter is unsupported."
        )
    model, model_config = _load_model(config, adapter=Path(adapter_value) if adapter_value else None)
    device = torch.device(config.trainer.device)
    model.eval()
    freeze_loaded_model(model)
    blocks = lambda: find_sequential_blocks(getattr(model, "model", model))  # noqa: E731
    metadata = _metadata(section)
    negative = None
    if getattr(section, "negative_prompt", ""):
        negative = [{**metadata, "prompt": section.negative_prompt}]
    with _upstream(config, _verified_paths(config)[1]):
        generate = importlib.import_module("musegran.inference.generation").generate_diffusion_cond
        with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="generate", blocks=blocks) as opt_session, torch.inference_mode():
            from arrietty.training.model_optimization import move_unswapped_to_device

            move_unswapped_to_device(model, device, opt_session)
            audio, seed = generate(
                model, steps=int(section.steps), cfg_scale=float(section.cfg_scale), conditioning=[metadata],
                negative_conditioning=negative, sample_size=model_config["sample_size"], seed=int(section.seed),
                device=str(device), sigma_min=float(section.sigma_min), sigma_max=float(section.sigma_max),
                sampler_type=str(section.sampler_type),
            )
    output = Path(config.eval.audio_output or (Path(run_dir) / "musegran.wav"))
    if not output.suffix:
        output /= "musegran.wav"
    _write_wav(output, audio, int(model_config["sample_rate"]))
    log_event("info", "sample", "MuseGran wrote audio.", {"path": str(output), "seed": int(seed)})
    update_metrics(1, 1, {"output": str(output)})
