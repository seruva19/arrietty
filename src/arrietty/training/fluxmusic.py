from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.fluxmusic_data import FluxMusicDataset
from arrietty.training.fluxmusic_runtime import encode_fluxmusic_prompts, fluxmusic_base_identity, load_fluxmusic_bundle
from arrietty.training.fluxmusic_cache import build_fluxmusic_cache, offload_fluxmusic_encoders
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lora_utils import json_ready
from arrietty.training.lr_schedule import build_lr_scheduler

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_fluxmusic_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from torch.utils.data import DataLoader

    dataset = FluxMusicDataset(config)
    model, vae, _vocoder, t5, clap = load_fluxmusic_bundle(config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    peft_config = LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        bias=config.lora.bias, target_modules=config.lora.target_modules,
    )
    inject_adapter_in_model(peft_config, model)
    device = torch.device(config.trainer.device)
    encoder_device = torch.device("cpu") if config.trainer.offload_encoder else device
    model.to(device).train(); vae.to(device).eval(); t5[1].to(encoder_device).eval(); clap[1].to(encoder_device).eval()
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        cached = build_fluxmusic_cache(
            config, dataset,
            lambda fbank: _encode_latents(vae, fbank.unsqueeze(0).to(device)),
            lambda caption: encode_fluxmusic_prompts([caption], t5, clap, encoder_device),
        )
        offload_fluxmusic_encoders(config, vae, t5, clap)
        loader = DataLoader(cached if cached is not None else dataset, batch_size=config.trainer.batch_size, shuffle=True)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ConfigError("FluxMusic LoRA injection selected no trainable modules")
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
                image = batch["latents"].to(device) if "latents" in batch else _encode_latents(vae, batch["fbank"].to(device))
                if "text" in batch:
                    text, pooled = batch["text"].to(device), batch["pooled"].to(device)
                else:
                    text, pooled = encode_fluxmusic_prompts(list(batch["caption"]), t5, clap, encoder_device)
                sequence, kwargs = _prepare(image, text, pooled)
                with _precision(config, device):
                    loss = _flow_loss(model, sequence, kwargs) / config.trainer.gradient_accumulation
                loss.backward(); losses.append(float(loss.detach()) * config.trainer.gradient_accumulation)
                if index % config.trainer.gradient_accumulation == 0 or index == len(loader):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
            mean_loss = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"FluxMusic epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                _save_adapter(model, peft_config, run_dir / "checkpoints" / f"epoch-{epoch:04d}", config)
        _save_adapter(model, peft_config, run_dir / "final_adapter", config)


def generate_fluxmusic(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch

    model, vae, vocoder, t5, clap = load_fluxmusic_bundle(config, adapter=config.eval.adapter_path)
    device = torch.device(config.trainer.device)
    encoder_device = torch.device("cpu") if config.trainer.offload_encoder else device
    for module in (model, vae, vocoder):
        module.to(device).eval()
    t5[1].to(encoder_device).eval(); clap[1].to(encoder_device).eval()
    prompt = config.eval.style_prompt or "instrumental music"
    count = config.fluxmusic.candidates
    text, pooled = encode_fluxmusic_prompts([prompt] * count, t5, clap, encoder_device)
    negative_text, negative_pooled = encode_fluxmusic_prompts([config.fluxmusic.negative_prompt] * count, t5, clap, encoder_device)
    # Move the encoders to CPU after conditioning to reduce sampling memory.
    t5[1].to("cpu"); clap[1].to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    noise = _initial_noise(torch, (count, 8, 256, 16), device, config.eval.seed)
    sequence, cond = _prepare(noise, text, pooled)
    _unused, uncond = _prepare(noise, negative_text, negative_pooled)
    if config.trainer.quantization_mode != "none":
        model.requires_grad_(False)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"):
        sampled = _flow_sample(model, sequence, cond, uncond, config.fluxmusic.sample_steps, config.fluxmusic.guidance_scale)
    vae_dtype = next(vae.parameters()).dtype
    latents = (_unpack(sampled) / vae.config.scaling_factor).to(dtype=vae_dtype)
    with torch.no_grad():
        mel = vae.decode(latents).sample
        vocoder_dtype = next(vocoder.parameters()).dtype
        vocoder_input = mel[0].squeeze(0).to(dtype=vocoder_dtype)
        if vocoder_input.ndim == 2:
            vocoder_input = vocoder_input.unsqueeze(0)
        waveform = vocoder(vocoder_input)[0]
        waveform = waveform[..., :max(1, round(config.fluxmusic.duration_seconds * 16_000))]
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "fluxmusic.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, waveform.detach().cpu().float().numpy(), 16000)
    log_event("info", "sample", "FluxMusic audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"backend": "fluxmusic", "output": str(output)})


def _encode_latents(vae: Any, fbank: Any) -> Any:
    with __import__("torch").no_grad():
        dtype = next(vae.parameters()).dtype
        return vae.encode(fbank.unsqueeze(1).to(dtype=dtype)).latent_dist.sample().mul_(vae.config.scaling_factor)


def _prepare(image: Any, text: Any, pooled: Any) -> tuple[Any, dict[str, Any]]:
    import torch
    from einops import rearrange, repeat
    batch, _channels, height, width = image.shape
    sequence = rearrange(image, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    image_ids = torch.zeros(height // 2, width // 2, 3, device=image.device)
    image_ids[..., 1] += torch.arange(height // 2, device=image.device)[:, None]
    image_ids[..., 2] += torch.arange(width // 2, device=image.device)[None, :]
    image_ids = repeat(image_ids, "h w c -> b (h w) c", b=batch)
    text_ids = torch.zeros(batch, text.shape[1], 3, device=image.device)
    # Conditioning may live on a different device when encoders were offloaded
    # (offload_encoder); normalize onto the model device here so both the
    # cached-batch train path and fresh-encode generate path are correct.
    txt = text.to(device=image.device).float()
    y = pooled.to(device=image.device).float()
    return sequence.float(), {"img_ids": image_ids, "txt": txt, "txt_ids": text_ids, "y": y}


def _unpack(sequence: Any) -> Any:
    from einops import rearrange
    return rearrange(sequence, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=128, w=8, ph=2, pw=2)


def _flow_loss(model: Any, clean: Any, kwargs: dict[str, Any]) -> Any:
    import torch
    batch = clean.shape[0]
    time = torch.sigmoid(torch.randn(batch, device=clean.device)).to(clean.dtype)
    expanded = time.view(batch, *([1] * (clean.ndim - 1)))
    noise = torch.randn_like(clean)
    mixed = (1 - expanded) * clean + expanded * noise
    prediction = model(x=mixed, t=time, **kwargs)
    return ((noise - clean - prediction) ** 2).mean()


def _flow_sample(model: Any, value: Any, cond: dict[str, Any], uncond: dict[str, Any], steps: int, guidance: float) -> Any:
    import torch
    with torch.no_grad():
        for index in range(steps, 0, -1):
            time = torch.full((value.shape[0],), index / steps, device=value.device)
            guided = model(x=value, t=time, **cond)
            baseline = model(x=value, t=time, **uncond)
            velocity = baseline + guidance * (guided - baseline)
            candidate = value - index * velocity / steps
            value = value - velocity / steps
    return candidate


def _initial_noise(torch: Any, shape: tuple[int, ...], device: Any, seed: int) -> Any:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, device=device, generator=generator)


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)


def _save_adapter(model: Any, peft_config: Any, path: Path, config: RunConfig) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(model).items()}
    save_file(state, path / "adapter_model.safetensors")
    from arrietty.assets.fluxmusic import WEIGHTS

    assert config.trainer.checkpoints_dir is not None
    payload = {
        "format": "arrietty-fluxmusic-lora-v1", "base_model": "feizhengcong/FluxMusic",
        "model_variant": config.trainer.model_variant,
        "base_checkpoint": fluxmusic_base_identity(
            config.trainer.checkpoints_dir / WEIGHTS[config.trainer.model_variant]
        ),
        "peft": json_ready(peft_config.to_dict()),
    }
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
