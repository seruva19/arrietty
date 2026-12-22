from __future__ import annotations

import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.training import music_ar
from arrietty.config import ConfigError, RunConfig
from arrietty.training.audiocraft_data import read_audiocraft_rows
from arrietty.training.audiocraft_cache import build_audiocraft_cache, tree_to
from arrietty.training.audiocraft_runtime import (
    audiocraft_import_context, inject_lora, load_audiocraft,
    move_condition_provider, save_adapter,
)
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.grad_accum import accumulation_sample_weight
from arrietty.training.lr_schedule import build_lr_scheduler

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_audiocraft_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    reviews = music_ar.records(config)
    rows = music_ar.candidates(reviews, lambda path, rec, _: {
        "audio_path": str(path), "caption": rec.prompt, "reference_audio_path": str(music_ar.paths(rec)[0]),
    }) if reviews else read_audiocraft_rows(config)
    model = load_audiocraft(config)
    if config.trainer.backend == "musicgen_style":
        model.set_style_conditioner_params(
            eval_q=config.audiocraft.style_quantizers,
            excerpt_length=config.audiocraft.style_excerpt_seconds,
        )
    peft = inject_lora(config, model.lm)
    device = torch.device(config.trainer.device)
    _move_audiocraft_model(config, model, device, training=True)
    move_condition_provider(model.lm, device)
    with optimize_loaded_model(model.lm, config, device=device, log_event=log_event, mode="train",
                               blocks=_audiocraft_blocks(model.lm)):
        _train_loaded_audiocraft(config, model, peft, device, rows, run_dir, log_event, update_metrics, reviews)


def _train_loaded_audiocraft(config, model, peft, device, rows, run_dir, log_event, update_metrics, reviews=()):
    import torch

    provider = model.lm.condition_provider
    provider_was_training = provider.training
    if config.trainer.precompute_conditioning_embeddings:
        provider.eval()
    cached = build_audiocraft_cache(
        config, rows, lambda row: _precompute_row(config, model, row, device),
    )
    if provider_was_training and not config.trainer.precompute_conditioning_embeddings:
        provider.train()
    training_rows: list[Any] = cached if cached is not None else rows
    if cached is not None and config.trainer.offload_after_precompute:
        if config.trainer.precompute_vae_latents:
            model.compression_model.to("cpu")
        if config.trainer.precompute_conditioning_embeddings:
            move_condition_provider(model.lm, __import__("torch").device("cpu"))
        torch = __import__("torch")
        if str(config.trainer.device).startswith("cuda"):
            torch.cuda.empty_cache()
    parameters = [parameter for parameter in model.lm.parameters() if parameter.requires_grad]
    if not parameters:
        raise ConfigError(f"{config.trainer.backend} LoRA selected no trainable modules")
    optimizer = music_ar.adamw(model.lm, config, parameters)
    preferences = music_ar.Preferences(config, model.lm)
    average = music_ar.Average(model.lm, config, optimizer, preferences=preferences)
    training_rows = music_ar.grouped(reviews, training_rows)
    batches = math.ceil(len(training_rows) / config.trainer.batch_size)
    total_steps = max(1, config.trainer.epochs * math.ceil(batches / config.trainer.gradient_accumulation))
    scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
                                   scheduler_type=config.trainer.scheduler_type)
    step = 0
    for epoch in range(1, config.trainer.epochs + 1):
        random.shuffle(training_rows); losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for index, start in enumerate(range(0, len(training_rows), config.trainer.batch_size), 1):
            chunk = training_rows[start:start + config.trainer.batch_size]
            with _precision(config, device):
                loss = torch.stack([preferences.example(
                    row, lambda candidate: _sample_loss(config, model, candidate, device, tokens=True)
                ) if reviews else _sample_loss(config, model, row, device) for row in chunk]).mean()
                scaled = loss * accumulation_sample_weight(
                    index, len(training_rows), config.trainer.batch_size,
                    config.trainer.gradient_accumulation, len(chunk),
                )
            scaled.backward(); losses.append(float(loss.detach()))
            if index % config.trainer.gradient_accumulation == 0 or start + len(chunk) == len(training_rows):
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); step += 1
                update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
        mean = sum(losses) / max(1, len(losses))
        log_event("info", "epoch", f"{config.trainer.backend} epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
        if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
            checkpoint = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
            average.checkpoint(checkpoint)
            save_adapter(config, model.lm, peft, checkpoint)
    average.checkpoint(run_dir / "final_adapter", final=True)
    save_adapter(config, model.lm, peft, run_dir / "final_adapter")


def generate_audiocraft(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    model = load_audiocraft(config, config.eval.adapter_path)
    device = torch.device(config.trainer.device)
    _move_audiocraft_model(config, model, device, training=False)
    move_condition_provider(model.lm, device)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.lm.requires_grad_(False)
    with optimize_loaded_model(model.lm, config, device=device, log_event=log_event, mode="infer",
                               blocks=_audiocraft_blocks(model.lm)), music_ar.stack(model.lm, config):
        _generate_loaded_audiocraft(config, model, device, run_dir, log_event, update_metrics)


def _audiocraft_blocks(lm):
    return getattr(getattr(lm, "transformer", None), "layers", None)


def _generate_loaded_audiocraft(config, model, device, run_dir, log_event, update_metrics):
    import torch
    import torchaudio

    prompt = config.eval.style_prompt or "instrumental music"
    if config.trainer.backend == "magnet":
        model.set_generation_params(top_k=config.audiocraft.top_k, top_p=config.audiocraft.top_p,
                                    temperature=config.audiocraft.temperature,
                                    max_cfg_coef=config.audiocraft.guidance_scale,
                                    decoding_steps=[int(value) for value in config.audiocraft.decoding_steps.split(",")])
    elif config.trainer.backend == "audiogen":
        # The fallthrough below is JASCO's `cfg_coef_all`, which AudioGen does not accept.
        model.set_generation_params(duration=config.audiocraft.duration_seconds, top_k=config.audiocraft.top_k,
                                    top_p=config.audiocraft.top_p, temperature=config.audiocraft.temperature,
                                    cfg_coef=config.audiocraft.guidance_scale)
    elif config.trainer.backend == "musicgen_style":
        model.set_generation_params(duration=config.audiocraft.duration_seconds, top_k=config.audiocraft.top_k,
                                    top_p=config.audiocraft.top_p, temperature=config.audiocraft.temperature,
                                    cfg_coef=config.audiocraft.guidance_scale)
        model.set_style_conditioner_params(eval_q=config.audiocraft.style_quantizers,
                                           excerpt_length=config.audiocraft.style_excerpt_seconds)
    else:
        model.set_generation_params(cfg_coef_all=config.audiocraft.guidance_scale)
    with torch.no_grad():
        if config.trainer.backend == "musicgen_style" and (config.eval.reference_audio or config.audiocraft.reference_audio):
            reference_path = config.eval.reference_audio or config.audiocraft.reference_audio
            assert reference_path is not None
            reference, rate = torchaudio.load(reference_path)
            audio = model.generate_with_chroma([prompt], reference.unsqueeze(0), rate, progress=False)
        elif config.trainer.backend == "jasco":
            drums = None
            if config.audiocraft.drums_audio:
                drums, rate = torchaudio.load(config.audiocraft.drums_audio)
                if rate != model.sample_rate:
                    drums = torchaudio.functional.resample(drums, rate, model.sample_rate)
                drums = drums.unsqueeze(0).to(device)
            audio = model.generate_music([prompt], chords=json.loads(config.audiocraft.chords),
                                         drums_wav=drums, progress=False)
        else:
            audio = model.generate([prompt], progress=False)
    requested_samples = max(1, round(config.audiocraft.duration_seconds * model.sample_rate))
    audio = audio[..., :requested_samples]
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / f"{config.trainer.backend}.wav"
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(output, audio[0], int(model.sample_rate))
    log_event("info", "sample", f"{config.trainer.backend} audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"backend": config.trainer.backend, "output": str(output)})


def _sample_loss(config: RunConfig, model: Any, row: dict[str, str], device: Any, *, tokens=False) -> Any:
    cached = "conditions" in row or "codes" in row or "target_latents" in row
    audio = None if cached and config.trainer.precompute_vae_latents else _load_audio(
        Path(row["audio_path"]), model.sample_rate, model.audio_channels,
        config.audiocraft.duration_seconds, device,
    )
    conditions = tree_to(row["conditions"], device) if "conditions" in row else _conditions(config, model, row, device)
    if config.trainer.backend == "jasco":
        target = row.get("target_latents")
        return _jasco_loss(model, audio, conditions, tree_to(target, device) if target is not None else None)
    codes = tree_to(row["codes"], device) if "codes" in row else _encode_codes(model, audio)
    if config.trainer.backend == "magnet":
        return _magnet_loss(model.lm, codes, conditions, tokens=tokens)
    output = model.lm.compute_predictions(codes, [], conditions)
    mask = output.mask
    if tokens:
        return music_ar.token_logps(output.logits, codes, mask)
    return _cross_entropy(output.logits, codes, mask)


def _move_audiocraft_model(config: RunConfig, model: Any, device: Any, *, training: bool) -> None:
    model.lm.to(device)
    if training:
        model.lm.train()
    else:
        model.lm.eval()
    model.compression_model.to(device).eval()
    precision = config.trainer.precision if config.trainer.backend in {"jasco", "audiogen"} else "fp16"
    _sync_model_device(model, device, precision=precision)


def _sync_model_device(model: Any, device: Any, *, precision: str = "fp16") -> None:
    """Refresh BaseGenModel state after moving its modules from the CPU loader."""
    import torch

    model.device = next(model.lm.parameters()).device
    expected = torch.device(device)
    if expected.type == "cuda" and expected.index is None:
        expected = torch.device("cuda", torch.cuda.current_device())
    actual = torch.device(model.device)
    if actual.type == "cuda" and actual.index is None:
        actual = torch.device("cuda", torch.cuda.current_device())
    if actual != expected:
        raise ConfigError(f"AudioCraft model remained on {model.device}, expected {device}")
    autocast_type = type(model.autocast)
    model.autocast = (autocast_type(enabled=False) if device.type == "cpu" or precision == "fp32" else
                      autocast_type(enabled=True, device_type=device.type,
                                    dtype=torch.bfloat16 if precision == "bf16" else torch.float16))


def _precompute_row(config: RunConfig, model: Any, row: dict[str, str], device: Any) -> dict[str, Any]:
    import torch
    payload: dict[str, Any] = dict(row)
    audio = _load_audio(Path(row["audio_path"]), model.sample_rate, model.audio_channels,
                        config.audiocraft.duration_seconds, device)
    if config.trainer.precompute_conditioning_embeddings:
        with torch.no_grad():
            payload["conditions"] = tree_to(_conditions(config, model, row, device), "cpu")
    if config.trainer.precompute_vae_latents:
        with torch.no_grad():
            if config.trainer.backend == "jasco":
                payload["target_latents"] = model.compression_model.model.encoder(audio).permute(0, 2, 1).cpu()
            else:
                payload["codes"] = _encode_codes(model, audio).cpu()
    return payload


def _conditions(config: RunConfig, model: Any, row: dict[str, str], device: Any) -> dict[str, Any]:
    attributes, _tokens = model._prepare_tokens_and_attributes([row["caption"]], None)
    if config.trainer.backend == "jasco":
        attributes = _jasco_attributes(config, model, row, attributes, device)
    elif config.trainer.backend == "musicgen_style":
        attributes = _style_attributes(config, model, row, attributes, device)
    provider = model.lm.condition_provider
    return provider(provider.tokenize(attributes))


def _encode_codes(model: Any, audio: Any) -> Any:
    with __import__("torch").no_grad():
        codes, scale = model.compression_model.encode(audio)
    if scale is not None:
        raise ConfigError("AudioCraft training expects unscaled compression tokens")
    return codes


def _jasco_loss(model: Any, audio: Any, conditions: dict[str, Any], target: Any = None) -> Any:
    import torch
    if target is None:
        with torch.no_grad():
            target = model.compression_model.model.encoder(audio).permute(0, 2, 1)
    mean, std = model.cfg.compression_model_latent_mean, model.cfg.compression_model_latent_std
    target = (target - mean) / std
    prior = torch.randn_like(target); time = torch.rand((1, 1, 1), device=target.device)
    mixed = (1 - (1 - 1e-5) * time) * prior + time * target
    velocity = target - (1 - 1e-5) * prior
    prediction = model.lm(latents=mixed, t=time, conditions=[], condition_tensors=conditions)
    return ((1 + time) * (prediction - velocity).square()).mean()


def _magnet_loss(lm: Any, codes: Any, conditions: dict[str, Any], *, tokens=False) -> Any:
    import torch
    batch, codebooks, frames = codes.shape; stage = random.randrange(codebooks)
    probability = torch.cos(torch.rand((batch,), device=codes.device) * math.pi * 0.5)
    mask = _magnet_mask(probability, frames)
    full_mask = torch.zeros_like(codes, dtype=torch.bool); full_mask[:, stage] = mask
    if stage + 1 < codebooks:
        full_mask[:, stage + 1:] = True
    inputs = torch.where(full_mask, lm.special_token_id, codes)
    logits = lm.compute_predictions(inputs, [], conditions, stage=stage).logits[:, stage]
    targets = codes[:, stage].masked_fill(~mask, -100)
    if tokens:
        return music_ar.token_logps(logits, targets)
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)


def _magnet_mask(probability: Any, frames: int) -> Any:
    """Sample the official exact MAGNeT mask count, including its one-token floor."""
    import torch

    counts = (frames * probability).round().long().clamp(min=1, max=frames)
    ranking = torch.rand((probability.shape[0], frames), device=probability.device).argsort(dim=-1)
    return ranking < counts[:, None]


def _cross_entropy(logits: Any, targets: Any, mask: Any) -> Any:
    import torch
    values = [torch.nn.functional.cross_entropy(logits[:, index].reshape(-1, logits.shape[-1]),
              targets[:, index].masked_fill(~mask[:, index], -100).reshape(-1), ignore_index=-100)
              for index in range(targets.shape[1])]
    return torch.stack(values).mean()


def _jasco_attributes(config: RunConfig, model: Any, row: dict[str, str], attributes: list[Any], device: Any) -> list[Any]:
    chords = json.loads(row.get(config.audiocraft.chords_column) or "[]")
    drums = None
    if row.get("drums_audio_path"):
        drums = _load_audio(Path(row["drums_audio_path"]), model.sample_rate, model.audio_channels,
                            config.audiocraft.duration_seconds, device)
    return model._prepare_temporal_conditions(attributes, int(config.audiocraft.duration_seconds * model.frame_rate),
                                              chords, drums, None)


def _style_attributes(config: RunConfig, model: Any, row: dict[str, str], attributes: list[Any], device: Any) -> list[Any]:
    import torch
    reference = Path(row.get("reference_audio_path") or row["audio_path"])
    wav = _load_audio(reference, model.sample_rate, model.audio_channels,
                      config.audiocraft.style_excerpt_seconds, device)
    with audiocraft_import_context(config.trainer.vendor_repo):
        from audiocraft.modules.conditioners import WavCondition
    attributes[0].wav["self_wav"] = WavCondition(wav, torch.tensor([wav.shape[-1]], device=device),
                                                  [model.sample_rate], [str(reference)], [0.0])
    return attributes


def _load_audio(path: Path, sample_rate: int, channels: int, seconds: float, device: Any) -> Any:
    import torch
    import torchaudio
    waveform, rate = torchaudio.load(path)
    if rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, rate, sample_rate)
    waveform = waveform.mean(0, keepdim=True) if channels == 1 else waveform[:channels]
    if channels > 1 and waveform.shape[0] == 1:
        waveform = waveform.repeat(channels, 1)
    length = int(seconds * sample_rate); waveform = waveform[..., :length]
    if waveform.shape[-1] < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[-1]))
    return waveform.unsqueeze(0).to(device)


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)
