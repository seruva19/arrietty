"""Trainer and generation for Dance Diffusion.

Unconditional audio diffusion on raw waveforms. Training uses v-prediction under the
cosine schedule implemented in `dance_diffusion_schedule.py`.

Loading needs one piece of surgery. The released checkpoints predate a change in
diffusers: they carry a Gaussian Fourier projection of embedding size 8, which their
own config records as `extra_in_channels: 16`, while current Diffusers derives it from
`block_out_channels[0]` = 128. Reconstructing that projection from the released config
restores the checkpoint architecture; loading rejects missing or unexpected tensors.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.dance_diffusion import variant_dir, verify_dance_diffusion_assets
from arrietty.training.dance_diffusion_data import (
    DanceDiffusionManifestDataset,
    collate_dance_diffusion,
    load_clip,
)
from arrietty.training.dance_diffusion_schedule import add_noise, velocity

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "unet" / "config.json").is_file():
        raise ConfigError(f"Dance Diffusion checkpoint is missing: {path}")
    return path


def load_unet(base: Path):
    """Build the UNet with the released Fourier projection and load it exactly."""
    import torch
    from diffusers import UNet1DModel
    from diffusers.models.embeddings import GaussianFourierProjection

    variant = base.name
    verify_dance_diffusion_assets(base, variant)
    settings = json.loads((base / "unet" / "config.json").read_text(encoding="utf-8"))
    model = UNet1DModel.from_config(settings)
    # `extra_in_channels` is 2x the embedding size, which is how the released config
    # records what current diffusers no longer infers.
    model.time_proj = GaussianFourierProjection(
        embedding_size=settings["extra_in_channels"] // 2,
        set_W_to_weight=False, log=False,
        flip_sin_to_cos=settings.get("flip_sin_to_cos", True),
    )

    weights = base / "unet" / "diffusion_pytorch_model.safetensors"
    if weights.is_file():
        from safetensors.torch import load_file

        state = load_file(str(weights))
    else:
        state = torch.load(
            str(base / "unet" / "diffusion_pytorch_model.bin"),
            map_location="cpu", weights_only=True,
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(
            f"Dance Diffusion checkpoint does not fit this diffusers build: "
            f"{len(missing)} missing, {len(unexpected)} unexpected keys"
        )
    return model, settings


def _clip_length(config: RunConfig, settings: dict[str, Any]) -> int:
    return int(config.dance_diffusion.sample_size or settings["sample_size"])


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Dance Diffusion PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig, settings: dict[str, Any]) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "dance_diffusion",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "audio, unconditional",
                "objective": "v-prediction MSE under the cosine schedule",
                "audio": {
                    "sample_rate": int(settings["sample_rate"]),
                    "channels": int(settings["in_channels"]),
                    "clip_samples": _clip_length(config, settings),
                    "clip_seconds": round(
                        _clip_length(config, settings) / settings["sample_rate"], 4
                    ),
                },
                "note": (
                    "No text conditioning exists in this model. The adapter carries the "
                    "character of its training audio and nothing else."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    blocks: list[Any] = []
    for name in ("down_blocks", "up_blocks"):
        stack = getattr(base, name, None)
        if stack is not None:
            blocks.extend(tuple(stack))
    for name in ("mid_block", "out_block"):
        block = getattr(base, name, None)
        if block is not None:
            blocks.append(block)
    if not blocks:
        raise ConfigError("Dance Diffusion UNet block layout changed")
    return tuple(blocks)


def train_dance_diffusion_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    model, settings = load_unet(base)

    wrapped = get_peft_model(
        model,
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
        ),
    ).to(device)
    trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError(
            "Dance Diffusion LoRA matched nothing. This UNet predates the current "
            "diffusers attention naming: its projections are query / key / value / "
            "proj_attn, not to_q and friends."
        )
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        length = _clip_length(config, settings)
        dataset = DanceDiffusionManifestDataset(
            config, sample_rate=int(settings["sample_rate"]),
            channels=int(settings["in_channels"]), length=length, seed=config.eval.seed,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_dance_diffusion,
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Dance Diffusion.",
            {
                "clips": len(dataset),
                "sample_rate": int(settings["sample_rate"]),
                "clip_seconds": round(length / settings["sample_rate"], 3),
                "objective": "v-prediction",
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, clips in enumerate(loader):
                clips = clips.to(device, dtype=torch.float32)
                noise = torch.randn_like(clips)
                # Continuous t in [0, 1]; the sampler walks the same interval.
                timesteps = torch.rand(clips.shape[0], device=device)
                noisy = add_noise(clips, noise, timesteps)
                predicted = wrapped(noisy, timesteps).sample
                loss = torch.nn.functional.mse_loss(
                    predicted.float(), velocity(clips, noise, timesteps).float()
                )
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": float(loss.detach()), "epoch": epoch + 1.0})

    adapter = run_dir / "final_adapter"
    wrapped.save_pretrained(str(adapter))
    _adapter_metadata(adapter, base, config, settings)
    log_event(
        "info", "complete", "Dance Diffusion LoRA training completed.",
        {"adapter": str(adapter), "base": str(base)},
    )


def generate_dance_diffusion(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Sample audio, either from noise or as a variation on a source recording."""
    import soundfile as sf
    import torch
    from diffusers import DanceDiffusionPipeline, IPNDMScheduler
    from peft import PeftModel

    section = config.dance_diffusion
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    base = _base_dir(config)
    model, settings = load_unet(base)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
    unet = freeze_loaded_model(model.to(device).eval())

    sample_rate = int(settings["sample_rate"])
    length = _clip_length(config, settings)
    scheduler = IPNDMScheduler()
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)

    with optimize_loaded_model(unet, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(unet), mode="generate"):
        if section.generation_mode == "variation":
            source = load_clip(
                section.variation_source, sample_rate=sample_rate,
                channels=int(settings["in_channels"]), length=length, offset=0,
            ).unsqueeze(0).to(device)
            audio = _denoise(
                unet, scheduler, source, section, generator, device=device,
                steps=section.num_inference_steps, strength=section.variation_strength,
            )
        else:
            # `DanceDiffusionPipeline` is deprecated upstream from diffusers 0.33.1 but
            # remains the sampler implementation in the pinned version.
            pipeline = DanceDiffusionPipeline(unet=unet, scheduler=scheduler).to(device)
            pipeline.set_progress_bar_config(disable=True)
            result = pipeline(
                batch_size=1,
                num_inference_steps=section.num_inference_steps,
                generator=generator,
                audio_length_in_s=length / sample_rate,
            )
            audio = torch.tensor(result.audios[0])

    configured = config.eval.audio_output or (run_dir / "dance_diffusion.wav")
    wav = configured if configured.suffix else configured / "dance_diffusion.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    samples = audio.detach().cpu().numpy()
    sf.write(str(wav), samples.T, sample_rate, subtype="PCM_16")

    seconds = samples.shape[-1] / sample_rate
    log_event(
        "info", "sample", "Dance Diffusion generated audio.",
        {
            "path": str(wav), "mode": section.generation_mode,
            "seconds": round(seconds, 3), "sample_rate": sample_rate,
            "steps": section.num_inference_steps,
            "source": str(section.variation_source) if section.generation_mode == "variation" else None,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "seconds": float(seconds)})


def _denoise(unet, scheduler, source, section, generator, *, device, steps, strength):
    """Re-noise a source clip partway and denoise it back - the variation path.

    There is no prompt to steer with, so this is the model's only handle: how much of
    the source to destroy before restoring it. At strength 1.0 nothing survives and the
    result is an unconditional sample.
    """
    import torch

    scheduler.set_timesteps(steps, device=device)
    timesteps = scheduler.timesteps.to(torch.float32)
    # Start partway down the schedule rather than at pure noise.
    start = int(len(timesteps) * (1.0 - strength))
    timesteps = timesteps[start:]

    noise = torch.randn(source.shape, generator=generator, device=device)
    audio = add_noise(source, noise, timesteps[:1].expand(source.shape[0]))
    for timestep in timesteps:
        with torch.no_grad():
            output = unet(audio, timestep).sample
        audio = scheduler.step(output, timestep, audio).prev_sample
    return audio.clamp(-1, 1)[0]
