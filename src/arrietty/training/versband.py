from __future__ import annotations

import json
import math
from copy import copy
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.versband_data import VersBandDataset, build_versband_inference_batch, collate_versband
from arrietty.training.versband_runtime import checkpoint_state, instantiate_ae, instantiate_cfm, resolve_adapter, source_context
from arrietty.assets.versband import resolve_versband_asset_paths

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _device_batch(value: Any, device: Any) -> Any:
    if hasattr(value, "to"): return value.to(device)
    if isinstance(value, dict): return {key: _device_batch(item, device) for key, item in value.items()}
    return value


def _loader(config: RunConfig, *, shuffle: bool):
    import torch

    dataset = VersBandDataset(config)
    return dataset, torch.utils.data.DataLoader(
        dataset, batch_size=config.trainer.batch_size, shuffle=shuffle,
        num_workers=config.trainer.num_workers, collate_fn=collate_versband, drop_last=False,
    )


def _save_model(model: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_state(model), str(path))


def _train_ae_batch(
    model: Any,
    image: Any,
    generator_optimizer: Any,
    discriminator_optimizer: Any,
    *,
    max_grad_norm: float,
    batch_step: int,
) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
    import torch

    generator_parameters = [parameter for group in generator_optimizer.param_groups for parameter in group["params"]]
    discriminator_parameters = [parameter for group in discriminator_optimizer.param_groups for parameter in group["params"]]
    reconstruction, posterior = model(image)
    generator_loss, generator_log = model.loss(
        image, reconstruction, posterior, 0, batch_step,
        last_layer=model.get_last_layer(), split="train",
    )
    generator_optimizer.zero_grad(set_to_none=True); generator_loss.backward()
    torch.nn.utils.clip_grad_norm_(generator_parameters, max_grad_norm)
    generator_optimizer.step()

    # The generator loss evaluates the discriminator even before GAN activation.
    # Clear those gradients before the separately owned discriminator update.
    discriminator_optimizer.zero_grad(set_to_none=True)
    reconstruction, posterior = model(image)
    discriminator_loss, discriminator_log = model.loss(
        image, reconstruction, posterior, 1, batch_step,
        last_layer=model.get_last_layer(), split="train",
    )
    discriminator_loss.backward()
    torch.nn.utils.clip_grad_norm_(discriminator_parameters, max_grad_norm)
    discriminator_optimizer.step()
    return (
        float(generator_loss.detach()),
        float(discriminator_loss.detach()),
        generator_log,
        discriminator_log,
    )


def _train_ae(config: RunConfig, loader: Any, run_dir: Path, device: Any, log_event: LogFn) -> Path:
    model = instantiate_ae(config).to(device)
    target = run_dir / "base" / "ae.ckpt"
    if config.versband.ae_checkpoint_path is not None:
        _save_model(model, target); return target
    model.learning_rate = config.trainer.learning_rate
    optimizers, _ = model.configure_optimizers()
    generator_optimizer, discriminator_optimizer = optimizers
    model.train()
    batch_step = 0
    for epoch in range(config.versband.ae_warmup_epochs):
        generator_losses = []
        discriminator_losses = []
        for batch in loader:
            generator_loss, discriminator_loss, _, _ = _train_ae_batch(
                model,
                batch["image"].to(device),
                generator_optimizer,
                discriminator_optimizer,
                max_grad_norm=config.trainer.max_grad_norm,
                batch_step=batch_step,
            )
            generator_losses.append(generator_loss)
            discriminator_losses.append(discriminator_loss)
            batch_step += 1
        log_event("info", "initialization", "VersBand VAE epoch completed.", {
            "epoch": epoch + 1,
            "generator_loss": sum(generator_losses) / max(1, len(generator_losses)),
            "discriminator_loss": sum(discriminator_losses) / max(1, len(discriminator_losses)),
        })
    _save_model(model, target)
    return target


def _train_base(config: RunConfig, loader: Any, run_dir: Path, device: Any, ae_path: Path, log_event: LogFn) -> tuple[Any, Path]:
    import torch

    model = instantiate_cfm(config, ae_path).to(device)
    target = run_dir / "base" / "accompband.ckpt"
    if config.versband.base_checkpoint_path is not None:
        _save_model(model, target); return model, target
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.trainer.learning_rate)
    model.train()
    for epoch in range(config.versband.base_warmup_epochs):
        losses = []
        for batch in loader:
            loss, _ = model.shared_step(_device_batch(batch, device))
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
            optimizer.step(); losses.append(float(loss.detach()))
        log_event("info", "initialization", "VersBand base CFM epoch completed.", {"epoch": epoch + 1, "loss": sum(losses) / max(1, len(losses))})
    _save_model(model, target)
    return model, target


def _adapter_metadata(path: Path, ae_path: Path, base_path: Path) -> None:
    (path / "arrietty_adapter.json").write_text(json.dumps({
        "backend": "versband", "architecture": "AccompBand CFM",
        "ae_checkpoint": str(ae_path.resolve()), "base_checkpoint": str(base_path.resolve()),
        "objective": "official CFM flow matching loss", "adapter": "PEFT LoRA",
    }, indent=2), encoding="utf-8")


def _diffusion_blocks(model: Any) -> Any:
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    return getattr(base, "blocks", None)


def _training_optimization_config(config: RunConfig, log_event: LogFn) -> RunConfig:
    from arrietty.block_swap_config import block_swap_requested

    swap_requested = block_swap_requested(config)
    if swap_requested:
        message = "VersBand training cannot swap blocks because its MoE changes state during forward"
        if getattr(config.trainer, "block_swap_fail_if_unsupported", True):
            raise ConfigError(message)
        log_event("warning", "model", message + "; skipping it", None)
    # Legacy VersBand configs carried an ignored checkpointing flag. Keep it
    # inactive: recomputation would advance the MoE's temperature twice.
    if not swap_requested and not getattr(config.trainer, "gradient_checkpointing", False):
        return config
    result = copy(config)
    result.trainer = copy(config.trainer)
    result.trainer.gradient_checkpointing = False
    if swap_requested:
        result.trainer.block_swap_count = 0
        result.trainer.block_swap_resident_blocks = -1
        result.trainer.block_swap_resident_fraction = 1.0
    return result


def train_versband_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    optimization_config = _training_optimization_config(config, log_event)
    from peft import LoraConfig, get_peft_model

    resolve_versband_asset_paths(config)
    assert config.trainer.vendor_repo is not None
    device = torch.device(config.trainer.device)
    dataset, loader = _loader(config, shuffle=True)
    with source_context(config.trainer.vendor_repo):
        ae_path = _train_ae(config, loader, run_dir, device, log_event)
        model, base_path = _train_base(config, loader, run_dir, device, ae_path, log_event)
        for parameter in model.parameters(): parameter.requires_grad = False
        adapter_config = LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            target_modules=[str(item).strip() for item in config.lora.target_modules if str(item).strip()], bias="none",
        )
        model.model.diffusion_model = get_peft_model(model.model.diffusion_model, adapter_config)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable: raise ConfigError("VersBand LoRA did not match any AccompBand attention projections")
        with optimize_loaded_model(model.model.diffusion_model, optimization_config, device=device, log_event=log_event,
                                   blocks=_diffusion_blocks(model.model.diffusion_model)):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(model, config)
            total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size)); step = 0
            model.train()
            for epoch in range(1, config.trainer.epochs + 1):
                epoch_losses = []
                for batch in loader:
                    loss, _ = model.shared_step(_device_batch(batch, device)); loss /= config.trainer.gradient_accumulation
                    loss.backward(); step += 1
                    if step % config.trainer.gradient_accumulation == 0 or step == total:
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm); optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    epoch_losses.append(float(loss.detach()) * config.trainer.gradient_accumulation)
                average = sum(epoch_losses) / max(1, len(epoch_losses))
                if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                    target = run_dir / "checkpoints" / f"epoch-{epoch:04d}"; model.model.diffusion_model.save_pretrained(str(target)); _adapter_metadata(target, ae_path, base_path)
                update_metrics(min(step, total), total, {"loss": average, "epoch": float(epoch)})
            final = run_dir / "final_adapter"; model.model.diffusion_model.save_pretrained(str(final)); _adapter_metadata(final, ae_path, base_path)
    log_event("info", "complete", "VersBand staged base and LoRA training completed.", {"adapter": str(final), "base": str(base_path), "vae": str(ae_path)})


def _checkpoint_paths(config: RunConfig, adapter: Path | None) -> tuple[Path, Path]:
    metadata_path = adapter / "arrietty_adapter.json" if adapter else None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path and metadata_path.is_file() else {}
    ae = config.versband.ae_checkpoint_path or (Path(str(metadata.get("ae_checkpoint"))) if metadata.get("ae_checkpoint") else None)
    base = config.versband.base_checkpoint_path or (Path(str(metadata.get("base_checkpoint"))) if metadata.get("base_checkpoint") else None)
    if ae is None or base is None: raise ConfigError("VersBand generation needs VAE/base checkpoints in the initialization node or adapter metadata")
    return ae, base


def generate_versband(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from peft import PeftModel

    resolve_versband_asset_paths(config)
    if config.versband.vocoder_path is None: raise ConfigError("VersBand generation requires a HiFi-GAN vocoder_path")
    adapter = resolve_adapter(config.eval.adapter_path) if config.eval.adapter_path else None
    ae_path, base_path = _checkpoint_paths(config, adapter)
    assert config.trainer.vendor_repo is not None
    device = torch.device(config.trainer.device)
    batch = _device_batch(build_versband_inference_batch(config), device)
    with source_context(config.trainer.vendor_repo):
        model = instantiate_cfm(config, ae_path); model.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True)["state_dict"], strict=False)
        if adapter is not None:
            model.model.diffusion_model = PeftModel.from_pretrained(model.model.diffusion_model, str(adapter))
        model.to(device).eval()
        condition = model.get_learned_conditioning(batch["caption"])
        empty = dict(batch["caption"]); empty["caption"] = [""] * len(empty["caption"]); unconditional = model.get_learned_conditioning(empty)
        frames = batch["caption"]["acoustic"]["acoustic"].shape[-1]
        shape = (model.first_stage_model.embed_dim, math.ceil(frames / 2))
        from ldm.models.diffusion.cfm1_audio_sampler import CFMSampler
        sampler = CFMSampler(model, num_timesteps=1000)
        torch.manual_seed(config.eval.seed)
        diffusion = model.model.diffusion_model
        if getattr(config.trainer, "quantization_mode", "none") != "none":
            diffusion.requires_grad_(False)
        with torch.no_grad(), optimize_loaded_model(diffusion, config, device=device, log_event=log_event, mode="infer",
                                                    blocks=_diffusion_blocks(diffusion)):
            latent, _ = sampler.sample_cfg(
                condition, config.versband.guidance_scale, unconditional,
                batch_size=len(empty["caption"]), timesteps=config.versband.inference_steps, shape=shape,
            )
        mel = model.decode_first_stage(latent)[0].transpose(0, 1).detach().cpu()
        from vocoder.hifigan import HifiGAN
        waveform = np.asarray(HifiGAN(vocoder_ckpt=str(config.versband.vocoder_path), device=device)(mel), dtype=np.float32)
    output = config.eval.audio_output or (run_dir / "versband.wav"); output = output if output.suffix else output / "versband.wav"
    output.parent.mkdir(parents=True, exist_ok=True); sf.write(str(output), waveform, 24_000, subtype="PCM_16")
    log_event("info", "sample", "VersBand accompaniment generated.", {"path": str(output)}); update_metrics(1, 1, {"output": str(output)})
