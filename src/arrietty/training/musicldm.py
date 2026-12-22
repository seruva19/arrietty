from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.musicldm_data import MusicLDMDataset, collate_musicldm
from arrietty.training.musicldm_runtime import adapter_dir, load_pipeline
from arrietty.training.frozen_quantization import quantize_frozen_linears
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.block_swap import find_spatial_transformer_blocks
from arrietty.training.precompute_store import PrecomputeStore, source_signature
from arrietty.assets.musicldm import model_dir

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _dtype(config: RunConfig):
    import torch
    return torch.float32 if config.trainer.precision == "fp32" else (torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)


def _encode_prompts(pipeline: Any, captions: list[str], device: Any):
    return pipeline._encode_prompt(captions, device, 1, False)


def _mix_latents(latents: Any, config: RunConfig) -> Any:
    import torch

    if latents.shape[0] < 2 or config.musicldm.latent_mixup_probability <= 0: return latents
    selected = torch.rand(latents.shape[0], device=latents.device) < config.musicldm.latent_mixup_probability
    if not selected.any(): return latents
    weights = torch.distributions.Beta(config.musicldm.mixup_beta, config.musicldm.mixup_beta).sample((latents.shape[0],)).to(latents.device, latents.dtype)
    mixed = weights[:, None, None, None] * latents + (1 - weights[:, None, None, None]) * latents.roll(1, 0)
    return torch.where(selected[:, None, None, None], mixed, latents)


def _save_adapter(model: Any, target: Path, config: RunConfig) -> None:
    target.mkdir(parents=True, exist_ok=True); model.save_pretrained(str(target))
    (target / "arrietty_adapter.json").write_text(json.dumps({
        "backend": "musicldm", "base_model": config.trainer.model_variant,
        "objective": "DDPM epsilon prediction", "latent_mixup": config.musicldm.latent_mixup_probability,
    }, indent=2), encoding="utf-8")


def _cached_batches(config: RunConfig, pipeline: Any, dataset: Any, device: Any, dtype: Any) -> list[dict[str, Any]] | None:
    import torch

    if not (config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings): return None
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=False, num_workers=0, collate_fn=collate_musicldm)
    store, output = PrecomputeStore(config, "musicldm_encoded"), []
    model_identity = _model_identity(config)
    for index, batch in enumerate(loader):
        identity = {
            "format": 2, "batch": index, "captions": batch["caption"],
            "sources": batch["source_sha256"], "duration": config.musicldm.duration_seconds,
            "model": model_identity, "dtype": str(dtype),
            "vae": config.trainer.precompute_vae_latents,
            "conditioning": config.trainer.precompute_conditioning_embeddings,
        }
        def build(batch=batch):
            mel = batch["mel"].to(device=device, dtype=dtype)
            with torch.no_grad():
                payload: dict[str, Any] = {"caption": batch["caption"]}
                if config.trainer.precompute_vae_latents:
                    posterior = pipeline.vae.encode(mel).latent_dist
                    payload.update(posterior_mean=posterior.mean.cpu(), posterior_logvar=posterior.logvar.cpu())
                else:
                    payload["mel"] = batch["mel"].cpu()
                if config.trainer.precompute_conditioning_embeddings:
                    payload["embeds"] = _encode_prompts(pipeline, batch["caption"], device).cpu()
            return payload
        payload, _ = store.get(identity, build); output.append(payload)
    return output


def _model_identity(config: RunConfig) -> list[dict[str, Any]]:
    root = model_dir(config.trainer.checkpoints_dir)
    return [source_signature(path) for path in sorted(root.rglob("*")) if path.is_file()]


def _sample_cached_posterior(mean: Any, logvar: Any, *, device: Any, dtype: Any, scaling_factor: float):
    import torch

    mean = mean.to(device=device, dtype=dtype)
    logvar = logvar.to(device=device, dtype=dtype)
    return (mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)) * scaling_factor


def train_musicldm_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device, dtype = torch.device(config.trainer.device), _dtype(config)
    pipeline = load_pipeline(config, dtype=dtype)
    for component in (pipeline.vae, pipeline.text_encoder, pipeline.vocoder):
        component.requires_grad_(False); component.to(device)
    pipeline.scheduler.set_timesteps(pipeline.scheduler.config.num_train_timesteps, device=device)
    lora = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout, target_modules=list(config.lora.target_modules), bias="none")
    unet = get_peft_model(pipeline.unet, lora).to(device); unet.train()
    for component in (pipeline.vae, pipeline.text_encoder, pipeline.vocoder):
        quantize_frozen_linears(component, config, device=device, log_event=log_event)
    with optimize_loaded_model(unet, config, device=device, log_event=log_event, mode="train",
                               blocks=find_spatial_transformer_blocks(unet)):
        trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
        if not trainable: raise ConfigError("MusicLDM LoRA did not match UNet attention projections")
        dataset = MusicLDMDataset(config)
        loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True, num_workers=config.trainer.num_workers, collate_fn=collate_musicldm)
        cached = _cached_batches(config, pipeline, dataset, device, dtype)
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(unet, config)
        total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size)); step = 0; optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, config.trainer.epochs + 1):
            losses = []
            batches = cached if cached is not None else loader
            for batch in batches:
                if cached is None:
                    mel = batch["mel"].to(device=device, dtype=dtype)
                    with torch.no_grad():
                        latents = pipeline.vae.encode(mel).latent_dist.sample() * pipeline.vae.config.scaling_factor
                        embeds = _encode_prompts(pipeline, batch["caption"], device)
                else:
                    if "posterior_mean" in batch:
                        latents = _sample_cached_posterior(
                            batch["posterior_mean"], batch["posterior_logvar"], device=device, dtype=dtype,
                            scaling_factor=float(pipeline.vae.config.scaling_factor),
                        )
                    else:
                        mel = batch["mel"].to(device=device, dtype=dtype)
                        with torch.no_grad():
                            latents = pipeline.vae.encode(mel).latent_dist.sample() * pipeline.vae.config.scaling_factor
                    if "embeds" in batch:
                        embeds = batch["embeds"].to(device=device, dtype=dtype)
                    else:
                        with torch.no_grad():
                            embeds = _encode_prompts(pipeline, batch["caption"], device)
                latents = _mix_latents(latents, config)
                noise = torch.randn_like(latents); timesteps = torch.randint(0, pipeline.scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
                noisy = pipeline.scheduler.add_noise(latents, noise, timesteps)
                prediction = unet(noisy, timesteps, encoder_hidden_states=None, class_labels=embeds, return_dict=False)[0]
                loss = torch.nn.functional.mse_loss(prediction.float(), noise.float()) / config.trainer.gradient_accumulation
                loss.backward(); step += 1
                if step % config.trainer.gradient_accumulation == 0 or step == total:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm); optimizer.step(); optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()) * config.trainer.gradient_accumulation)
            average = sum(losses) / max(1, len(losses))
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0: _save_adapter(unet, run_dir / "checkpoints" / f"epoch-{epoch:04d}", config)
            update_metrics(min(step, total), total, {"loss": average, "epoch": float(epoch)})
        final = run_dir / "final_adapter"; _save_adapter(unet, final, config)
        log_event("info", "complete", "MusicLDM LoRA training completed.", {"adapter": str(final)})


def generate_musicldm(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from peft import PeftModel

    device, dtype = torch.device(config.trainer.device), _dtype(config); pipeline = load_pipeline(config, dtype=dtype)
    if config.eval.adapter_path is not None:
        pipeline.unet = PeftModel.from_pretrained(pipeline.unet, str(adapter_dir(config.eval.adapter_path)))
    pipeline.to(device); generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    prompt = config.eval.style_prompt or "instrumental music"
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        # Keep the loaded low-rank updates in their original precision.
        for name, parameter in pipeline.unet.named_parameters():
            parameter.requires_grad_("lora_" in name)
    with optimize_loaded_model(pipeline.unet, config, device=device, log_event=log_event, mode="infer",
                               blocks=find_spatial_transformer_blocks(pipeline.unet)):
        result = pipeline(prompt, negative_prompt=config.musicldm.negative_prompt, audio_length_in_s=config.musicldm.duration_seconds, num_inference_steps=config.musicldm.inference_steps, guidance_scale=config.musicldm.guidance_scale, generator=generator, output_type="np").audios[0]
    output = config.eval.audio_output or (run_dir / "musicldm.wav"); output = output if output.suffix else output / "musicldm.wav"
    output.parent.mkdir(parents=True, exist_ok=True); sf.write(str(output), result, pipeline.vocoder.config.sampling_rate, subtype="PCM_16")
    log_event("info", "sample", "MusicLDM audio generated.", {"path": str(output)}); update_metrics(1, 1, {"output": str(output)})
