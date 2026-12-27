"""Trainer and generation for Riffusion.

The objective is plain latent diffusion: encode the spectrogram image with the VAE,
add noise at a random timestep, and regress the noise the UNet predicts against the
noise that was added. Only the UNet's attention projections carry LoRA; the VAE and
the CLIP text encoder stay frozen, which is what makes the adapter small and what
keeps the image space the released one.

The images are spectrograms, so STFT geometry must match the checkpoint.
`config_riffusion.py` validates the geometry and `riffusion_spectrogram.py` defines
the conversion. The released weights ship as `.bin` pickles
rather than safetensors, so the pipeline is loaded with the safety checker disabled -
an image-content classifier does not apply to mel spectrograms.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.riffusion import variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.riffusion_data import RiffusionManifestDataset, collate_riffusion
from arrietty.training.riffusion_spectrogram import SpectrogramCodec

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _unet_blocks(unet: Any) -> Any:
    from arrietty.training.block_swap import find_spatial_transformer_blocks

    return find_spatial_transformer_blocks(unet)


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "model_index.json").is_file():
        raise ConfigError(f"Riffusion checkpoint is missing: {path}")
    return path


def _load_pipeline(config: RunConfig, *, device: Any, dtype: Any):
    from diffusers import StableDiffusionPipeline

    base = _base_dir(config)
    # `feature_extractor` has to be dropped explicitly alongside the safety checker.
    # It is the CLIP image processor that feeds it, and it exists for no other reason,
    # but `safety_checker=None` alone leaves diffusers still trying to load it - which
    # fails with an error about a missing preprocessor_config.json that says nothing
    # about safety checking.
    pipeline = StableDiffusionPipeline.from_pretrained(
        str(base),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    )
    return pipeline.to(device), base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Riffusion PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    section = config.riffusion
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "riffusion",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "audio, represented as a mel spectrogram image",
                "objective": "latent diffusion epsilon-prediction MSE over spectrogram images",
                "spectrogram": {
                    "sample_rate": section.sample_rate,
                    "step_size_ms": section.step_size_ms,
                    "window_duration_ms": section.window_duration_ms,
                    "padded_duration_ms": section.padded_duration_ms,
                    "num_frequencies": section.num_frequencies,
                    "frequency_range_hz": [section.min_frequency, section.max_frequency],
                    "power_for_image": section.power_for_image,
                    "image_width": section.image_width,
                    "clip_seconds": round(section.clip_seconds, 4),
                },
                "note": (
                    "An adapter is only valid for spectrograms computed with these "
                    "settings; the pixels mean nothing without them."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_riffusion_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    # The VAE and text encoder run in fp32 regardless: the SD 1.x VAE is known to
    # produce NaNs in fp16, and neither is being trained, so there is nothing to save.
    pipeline, base = _load_pipeline(config, device=device, dtype=torch.float32)
    from arrietty.training.encoder_cache import EncoderCache, enabled, identity

    unet = pipeline.unet
    scaling = pipeline.vae.config.scaling_factor
    scheduler = pipeline.scheduler

    pipeline.vae.requires_grad_(False).eval()
    pipeline.text_encoder.requires_grad_(False).eval()

    unet = get_peft_model(
        unet,
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
        ),
    ).to(device)
    trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError(
            "Riffusion LoRA matched nothing. The UNet's attention projections are "
            "named to_q / to_k / to_v / to_out.0; check lora.target_modules."
        )
    dataset = RiffusionManifestDataset(config, pipeline.tokenizer)
    cache = None
    if enabled(config):
        cache_vae = config.trainer.precompute_vae_latents
        cache_text = config.trainer.precompute_conditioning_embeddings

        def encode(index):
            item = dataset[index]
            features = {}
            if cache_vae:
                posterior = pipeline.vae.encode(item["pixel_values"][None].to(device)).latent_dist
                features.update(mean=posterior.mean[0], std=posterior.std[0])
            else:
                features["pixel_values"] = item["pixel_values"]
            if cache_text:
                features["hidden"] = pipeline.text_encoder(item["input_ids"][None].to(device))[0][0]
            else:
                features["input_ids"] = item["input_ids"]
            return features

        def teardown():
            if cache_vae:
                pipeline.vae = None
            if cache_text:
                pipeline.text_encoder = None

        cache = EncoderCache(
            config, range(len(dataset)), encode, teardown, log_event, device=device,
            section=(config.riffusion, scaling, cache_vae, cache_text), rate=config.riffusion.sample_rate,
            duration=config.riffusion.clip_seconds, stochastic=False,
            key=lambda i: identity((dataset.audio_path(i), dataset.caption(i))),
        )
    loader = torch.utils.data.DataLoader(
        cache.cpu_rows() if cache else dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=collate_riffusion,
    )
    with optimize_loaded_model(unet, config, device=device, log_event=log_event,
                                   blocks=_unet_blocks(unet)):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(unet, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info",
            "launch",
            "Launching arrietty-native Riffusion.",
            {
                "examples": len(dataset),
                "clip_seconds": round(config.riffusion.clip_seconds, 3),
                "image": f"{config.riffusion.num_frequencies}x{config.riffusion.image_width}",
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        unet.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                with torch.no_grad():
                    if "mean" in batch:
                        mean = batch["mean"].to(device)
                        latents = (mean + batch["std"].to(device) * torch.randn_like(mean)) * scaling
                    else:
                        pixels = batch["pixel_values"].to(device, dtype=torch.float32)
                        latents = pipeline.vae.encode(pixels).latent_dist.sample() * scaling
                    if "hidden" in batch:
                        encoder_hidden_states = batch["hidden"].to(device)
                    else:
                        encoder_hidden_states = pipeline.text_encoder(batch["input_ids"].to(device))[0]

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
                ).long()
                noisy = scheduler.add_noise(latents, noise, timesteps)
                predicted = unet(noisy, timesteps, encoder_hidden_states=encoder_hidden_states).sample
                # SD 1.x predicts the noise itself; a v-prediction checkpoint needs
                # `get_velocity` instead, so the scheduler is asked rather than assumed.
                target = (
                    scheduler.get_velocity(latents, noise, timesteps)
                    if getattr(scheduler.config, "prediction_type", "epsilon") == "v_prediction"
                    else noise
                )
                loss = torch.nn.functional.mse_loss(predicted.float(), target.float())
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": float(loss.detach()), "epoch": epoch + 1.0})

        if cache:
            cache.finish()
        adapter = run_dir / "final_adapter"
        unet.save_pretrained(str(adapter))
        _adapter_metadata(adapter, base, config)
        log_event(
            "info",
            "complete",
            "Riffusion LoRA training completed.",
            {"adapter": str(adapter), "base": str(base)},
        )


def generate_riffusion(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Sample a spectrogram image and convert it back to audio.

    The image the pipeline produced is written next to the wav on purpose: when a run
    sounds wrong, the spectrogram is what says whether the model or the reconstruction
    is at fault.
    """
    import numpy as np
    import torch
    from peft import PeftModel

    section = config.riffusion
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    pipeline, _ = _load_pipeline(config, device=device, dtype=torch.float32)
    # The adapter was saved by PEFT over the whole UNet, so it is reloaded the same
    # way. `load_attn_procs` reads the older diffusers-native LoRA layout and would
    # silently match nothing here.
    if config.eval.adapter_path is not None:
        pipeline.unet = PeftModel.from_pretrained(
            pipeline.unet, str(_adapter_dir(config.eval.adapter_path))
        ).to(device)
    pipeline.set_progress_bar_config(disable=True)

    prompt = section.prompt or config.eval.prompt or ""
    if not prompt:
        raise ConfigError("Riffusion needs a prompt; set riffusion.prompt or eval.prompt")
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        pipeline.unet.requires_grad_(False)
    with optimize_loaded_model(pipeline.unet, config, device=device, log_event=log_event, mode="infer",
                               blocks=_unet_blocks(pipeline.unet)):
        result = pipeline(
            prompt=prompt,
            negative_prompt=section.negative_prompt or None,
            width=section.image_width,
            height=section.num_frequencies,
            num_inference_steps=section.num_inference_steps,
            guidance_scale=section.guidance_scale,
            generator=generator,
            output_type="np",
        )
    image = (np.clip(result.images[0], 0.0, 1.0) * 255.0).astype(np.uint8)

    codec = SpectrogramCodec(section, device=device)
    waveform = codec.audio_from_image(image).detach().cpu().numpy()

    configured = config.eval.audio_output or (run_dir / "riffusion.wav")
    wav = configured if configured.suffix else configured / "riffusion.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)

    import soundfile as sf
    from PIL import Image

    sf.write(str(wav), waveform.T, section.sample_rate, subtype="PCM_16")
    spectrogram_path = wav.with_suffix(".png")
    Image.fromarray(image).save(str(spectrogram_path))

    seconds = waveform.shape[-1] / section.sample_rate
    log_event(
        "info",
        "sample",
        "Riffusion generated a spectrogram and reconstructed it.",
        {
            "path": str(wav),
            "spectrogram": str(spectrogram_path),
            "prompt": prompt,
            "seconds": round(seconds, 3),
            "image": f"{image.shape[1]}x{image.shape[0]}",
            "griffin_lim_iters": section.num_griffin_lim_iters,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "seconds": float(seconds)})
