from __future__ import annotations

import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.block_swap import find_spatial_transformer_blocks
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.mustango_data import MustangoDataset, collate_mustango, normalize_mustango_chords
from arrietty.training.mustango_runtime import load_control_predictor, load_mustango_bundle, mustango_import_context
from arrietty.training.mustango_cache import build_mustango_cache, offload_mustango_encoders
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lora_utils import json_ready

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_mustango_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from torch.utils.data import DataLoader

    dataset = MustangoDataset(config)
    model, vae, stft, _scheduler = load_mustango_bundle(config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    peft_config = LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        bias=config.lora.bias, target_modules=config.lora.target_modules,
    )
    inject_adapter_in_model(peft_config, model.unet)
    device = torch.device(config.trainer.device)
    model.to(device).train()
    vae.to(device).eval()
    stft.to(device).eval()
    with optimize_loaded_model(model.unet, config, device=device, log_event=log_event,
                               blocks=find_spatial_transformer_blocks(model.unet)):
        cached = build_mustango_cache(
            config, dataset.rows,
            lambda row: _audio_latents(config, [row["audio"]], vae, stft, device),
            lambda row: _condition_embeddings(model, row),
        )
        offload_mustango_encoders(config, model, vae, stft)
        training_data: Any = cached if cached is not None else dataset
        loader = DataLoader(training_data, batch_size=config.trainer.batch_size, shuffle=True, collate_fn=collate_mustango)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ConfigError("Mustango LoRA injection selected no trainable modules")
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        updates = math.ceil(len(loader) / config.trainer.gradient_accumulation)
        total_steps = max(1, config.trainer.epochs * updates)
        scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps, scheduler_type=config.trainer.scheduler_type)
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(loader, 1):
                latents = _batch_tensor(batch["latents"], device) if "latents" in batch else _audio_latents(config, batch["audio"], vae, stft, device)
                with _precision(config, device):
                    loss = _cached_loss(model, latents, batch, device) if "text" in batch else model(
                        latents, batch["caption"], batch["beats"], batch["chords"], batch["chord_times"])
                    scaled = loss / config.trainer.gradient_accumulation
                scaled.backward()
                losses.append(float(loss.detach()))
                if index % config.trainer.gradient_accumulation == 0 or index == len(loader):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
            mean_loss = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"Mustango epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                _save_adapter(model.unet, peft_config, run_dir / "checkpoints" / f"epoch-{epoch:04d}")
        _save_adapter(model.unet, peft_config, run_dir / "final_adapter")


def generate_mustango(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    _seed_generation(config.eval.seed)
    model, vae, _stft, scheduler = load_mustango_bundle(config, adapter=config.eval.adapter_path)
    device = torch.device(config.trainer.device)
    model.to(device).eval(); vae.to(device).eval()
    prompt = config.eval.style_prompt or "instrumental music"
    if config.mustango.predict_controls:
        beats, chords, chord_times = load_control_predictor(config).generate(prompt)
        chords = normalize_mustango_chords(chords, context="Mustango generated controls")
    else:
        beats, chords, chord_times = [[[], []]], [], []
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.unet.requires_grad_(False)
    with optimize_loaded_model(model.unet, config, device=device, log_event=log_event, mode="infer",
                               blocks=find_spatial_transformer_blocks(model.unet)), torch.no_grad():
        latents = model.inference(
            [prompt], beats, [chords], [chord_times], scheduler,
            config.mustango.inference_steps, config.mustango.guidance_scale, config.mustango.candidates,
        )
        waveform = vae.decode_to_waveform(vae.decode_first_stage(latents))[0]
        waveform = waveform[..., :max(1, round(config.mustango.duration_seconds * 16_000))]
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "mustango.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    audio = waveform.detach().float().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    if audio.ndim == 2 and audio.shape[0] <= 2:
        audio = audio.T
    sf.write(output, audio, 16000)
    log_event("info", "sample", "Mustango audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"backend": "mustango", "output": str(output)})


def _seed_generation(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _audio_latents(config: RunConfig, paths: list[str], vae: Any, stft: Any, device: Any) -> Any:
    import torch

    assert config.trainer.vendor_repo is not None
    with mustango_import_context(config.trainer.vendor_repo):
        from tools.torch_tools import wav_to_fbank
    with torch.no_grad():
        mel, _spectrum, _waveform = wav_to_fbank(paths, int(config.mustango.duration_seconds * 102.4), stft)
        mel = mel.unsqueeze(1).to(device)
        return vae.get_first_stage_encoding(vae.encode_first_stage(mel))


def _condition_embeddings(model: Any, row: dict[str, Any]) -> dict[str, Any]:
    import torch
    with torch.no_grad():
        text, text_mask = model.encode_text([row["caption"]])
        beats, beat_mask = model.encode_beats([row["beats"]])
        chords, chord_mask = model.encode_chords([row["chords"]], [row["chord_times"]])
    return {"text": text, "text_mask": text_mask, "beat_features": beats, "beat_mask": beat_mask,
            "chord_features": chords, "chord_mask": chord_mask}


def _cached_loss(model: Any, latents: Any, batch: dict[str, Any], device: Any) -> Any:
    import torch
    import torch.nn.functional as functional
    batch_size = latents.shape[0]
    timesteps = torch.randint(0, model.noise_scheduler.num_train_timesteps, (batch_size,), device=device).long()
    noise = torch.randn_like(latents)
    noisy = model.noise_scheduler.add_noise(latents, noise, timesteps)
    prediction = model.unet(
        noisy, timesteps, _batch_tensor(batch["text"], device), _batch_tensor(batch["beat_features"], device),
        _batch_tensor(batch["chord_features"], device), encoder_attention_mask=_batch_tensor(batch["text_mask"], device),
        beat_attention_mask=_batch_tensor(batch["beat_mask"], device), chord_attention_mask=_batch_tensor(batch["chord_mask"], device),
    ).sample
    target = noise if model.noise_scheduler.config.prediction_type == "epsilon" else model.noise_scheduler.get_velocity(latents, noise, timesteps)
    if model.snr_gamma is None:
        return functional.mse_loss(prediction.float(), target.float(), reduction="mean")
    snr = model.compute_snr(timesteps)
    weights = torch.minimum(snr, model.snr_gamma * torch.ones_like(snr)) / snr
    loss = functional.mse_loss(prediction.float(), target.float(), reduction="none")
    return (loss.mean(dim=tuple(range(1, loss.ndim))) * weights).mean()


def _batch_tensor(values: Any, device: Any) -> Any:
    import torch
    if isinstance(values, list):
        values = torch.cat(values, dim=0)
    return values.to(device)


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _save_adapter(unet: Any, peft_config: Any, path: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(unet).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-mustango-lora-v1", "base_model": "declare-lab/mustango", "peft": json_ready(peft_config.to_dict())}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
