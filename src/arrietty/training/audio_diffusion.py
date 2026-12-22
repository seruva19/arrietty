from __future__ import annotations

from arrietty.training import music_flow

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.audio_diffusion_data import AudioDiffusionDataset
from arrietty.training.audio_diffusion_cache import build_diffusers_batches, offload_precomputed_components, resolve_diffusers_batch
from arrietty.training.audio_diffusion_runtime import inject_lora, load_bundle, patch_audioldm2_gradient_checkpointing, save_adapter, tango_import_context
from arrietty.training.audio_diffusion_tango import build_tango_batches, offload_tango_components, tango_dpo_loss, tango_loss
from arrietty.training.model_optimization import apply_model_optimization, optimize_loaded_model
from arrietty.training.lr_schedule import build_lr_scheduler

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_audio_diffusion_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    _validate_dpo_adapter(config)
    import torch
    from torch.utils.data import DataLoader

    dataset = AudioDiffusionDataset(config)
    loader = DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True)
    bundle, family = load_bundle(config)
    _log_tango_patches(bundle, family, log_event)
    unet = bundle.unet if family == "diffusers" else bundle.model.unet
    peft_config = inject_lora(config, unet)
    device = torch.device(config.trainer.device)
    _move_bundle(bundle, family, device)
    _freeze_fixed_components(bundle, family)
    for component in _fixed_components(bundle, family):
        apply_model_optimization(component, config, device=device, log_event=log_event)
    unet.train()
    with optimize_loaded_model(unet, config, device=device, log_event=log_event, mode="train",
                               blocks=_diffusion_blocks(unet)):
        if config.trainer.gradient_checkpointing and config.trainer.backend == "audioldm2":
            patch_audioldm2_gradient_checkpointing(unet)
        _train_loaded_diffusion(config, bundle, family, unet, peft_config, device, dataset, loader,
                                run_dir, log_event, update_metrics)


def _train_loaded_diffusion(config, bundle, family, unet, peft_config, device, dataset, loader,
                            run_dir, log_event, update_metrics):
    import torch

    flow = music_flow.FlowTraining(config, unet, config.audio_diffusion)
    cached = None
    if not flow.policy:
        cached = (build_diffusers_batches(config, bundle, dataset, device) if family == "diffusers"
                  else build_tango_batches(config, bundle, dataset, device, _tango_latents))
    if cached is not None:
        if family == "diffusers": offload_precomputed_components(config, bundle)
        else: offload_tango_components(config, bundle)
    parameters = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if not parameters:
        raise ConfigError(f"{config.trainer.backend} LoRA injection selected no trainable modules")
    optimizer = music_flow.optimizer(unet, config)
    updates = math.ceil(len(loader) / config.trainer.gradient_accumulation)
    total_steps = max(1, config.trainer.epochs * updates)
    scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
                                   scheduler_type=config.trainer.scheduler_type)
    step = 0
    for epoch in range(1, config.trainer.epochs + 1):
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        batches = cached if cached is not None else loader
        for index, batch in enumerate(batches, 1):
            with _precision(config, device):
                loss = _batch_loss(config, bundle, family, batch, device, flow=flow if flow.custom_loss else None)
                scaled = loss / config.trainer.gradient_accumulation
            scaled.backward()
            losses.append(float(loss.detach()))
            if index % config.trainer.gradient_accumulation == 0 or index == len(batches):
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
                update_metrics(step, total_steps, {**flow.step(), "loss": losses[-1], "epoch": float(epoch),
                                                   "learning_rate": scheduler.get_last_lr()[0]})
        mean_loss = sum(losses) / max(1, len(losses))
        log_event("info", "epoch", f"{config.trainer.backend} epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
        if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
            save_adapter(config, unet, peft_config, run_dir / "checkpoints" / f"epoch-{epoch:04d}")
    flow.finalize()
    save_adapter(config, unet, peft_config, run_dir / "final_adapter")



def _log_tango_patches(bundle: Any, family: str, log_event: LogFn) -> None:
    """Record which TANGO runtime patches a run applied.

    TANGO's vendored source is never edited on disk (its CC BY-NC-ND license does
    not allow sharing a modified copy), so behaviour differences come from the
    import-time patch registry instead. Naming them in the run log makes a run
    auditable without reading the code.
    """
    record = getattr(bundle, "tango_patches", None)
    if family != "tango" or not isinstance(record, dict):
        return
    applied = ", ".join(record.get("applied", [])) or "none"
    log_event("info", "runtime", f"TANGO runtime patches applied: {applied}", record)


def generate_audio_diffusion(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    bundle, family = load_bundle(config, config.eval.adapter_path)
    _log_tango_patches(bundle, family, log_event)
    device = torch.device(config.trainer.device)
    _move_bundle(bundle, family, device)
    unet = bundle.unet if family == "diffusers" else bundle.model.unet
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        unet.requires_grad_(False)
        _freeze_fixed_components(bundle, family)
    for component in _fixed_components(bundle, family):
        apply_model_optimization(component, config, device=device, log_event=log_event)
    with optimize_loaded_model(unet, config, device=device, log_event=log_event, mode="infer",
                               blocks=_diffusion_blocks(unet)), music_flow.stack(unet, config):
        _generate_loaded_diffusion(config, bundle, family, run_dir, log_event, update_metrics)


def _diffusion_blocks(unet):
    from arrietty.training.block_swap import find_spatial_transformer_blocks

    return find_spatial_transformer_blocks(unet)


def _generate_loaded_diffusion(config, bundle, family, run_dir, log_event, update_metrics):
    import soundfile as sf
    import torch

    prompt = config.eval.style_prompt or "instrumental electronic music"
    torch.manual_seed(config.eval.seed)
    if family == "diffusers":
        result = bundle(prompt, audio_length_in_s=config.audio_diffusion.duration_seconds,
                        num_inference_steps=config.audio_diffusion.inference_steps,
                        guidance_scale=config.audio_diffusion.guidance_scale,
                        num_waveforms_per_prompt=config.audio_diffusion.candidates)
        waveform = result.audios[0]
    else:
        with torch.no_grad():
            latents = bundle.model.inference(
                [prompt], bundle.scheduler, config.audio_diffusion.inference_steps,
                config.audio_diffusion.guidance_scale, config.audio_diffusion.candidates,
                disable_progress=True,
            )
            waveform = bundle.vae.decode_to_waveform(bundle.vae.decode_first_stage(latents))[0]
    waveform = _float_waveform(waveform)
    waveform = waveform[: max(1, round(config.audio_diffusion.duration_seconds * 16_000))]
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / f"{config.trainer.backend}.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, waveform, 16000)
    log_event("info", "sample", f"{config.trainer.backend} audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"backend": config.trainer.backend, "output": str(output)})


def _validate_dpo_adapter(config: RunConfig) -> None:
    if config.audio_diffusion.objective == "dpo" and config.lora.bias != "none":
        raise ConfigError(
            "TANGO2 DPO requires lora.bias=none so the adapter-disabled reference remains the frozen base model"
        )


def _float_waveform(waveform: Any) -> Any:
    import numpy as np

    values = np.asarray(waveform).reshape(-1)
    if np.issubdtype(values.dtype, np.integer):
        info = np.iinfo(values.dtype)
        return values.astype(np.float32) / float(max(abs(info.min), info.max))
    return values.astype(np.float32, copy=False)


def _batch_loss(config: RunConfig, bundle: Any, family: str, batch: dict[str, Any], device: Any, *, flow=None) -> Any:
    import torch

    if family == "tango":
        chosen = batch.get("chosen_latents")
        rejected = batch.get("rejected_latents")
        latents = batch.get("latents")
        if config.audio_diffusion.objective == "dpo":
            chosen = chosen.to(device) if chosen is not None else _tango_latents(config, bundle, list(batch["chosen_audio_path"]), device)
            rejected = rejected.to(device) if rejected is not None else _tango_latents(config, bundle, list(batch["rejected_audio_path"]), device)
            if "embeds" in batch:
                embeds, mask = batch["embeds"].to(device), batch["mask"].to(device)
            else:
                embeds, mask = bundle.model.encode_text(list(batch["caption"]))
            return tango_dpo_loss(
                bundle.model, chosen, rejected, embeds, mask, config.audio_diffusion.dpo_beta,
                **({"metrics": flow.metrics} if flow and flow.metrics else {}),
            )
        if flow and flow.policy:
            paths = [*batch["chosen_audio_path"], *batch["rejected_audio_path"]]
            batch = {**batch, "audio_path": paths, "caption": list(batch["caption"]) * 2}
        latents = latents.to(device) if latents is not None else _tango_latents(config, bundle, list(batch["audio_path"]), device)
        if flow:
            embeds, mask = ((batch["embeds"].to(device), batch["mask"].to(device))
                            if "embeds" in batch else bundle.model.encode_text(list(batch["caption"])))
            return tango_loss(bundle.model, latents, embeds, mask, flow=flow, weights=batch.get("weight"))
        return _tango_conditioned_loss(bundle.model, latents, batch, device)
    if flow and flow.policy:
        batch = {**batch, "fbank": torch.cat((batch["chosen_fbank"], batch["rejected_fbank"])),
                 "caption": list(batch["caption"]) * 2}
    latents, prompt, mask, generated = resolve_diffusers_batch(config, bundle, batch, device)
    return _diffusers_loss(config, bundle, latents, prompt, mask, generated, device, flow=flow, weights=batch.get("weight"))


def _tango_conditioned_loss(model: Any, latents: Any, batch: dict[str, Any], device: Any) -> Any:
    if "embeds" not in batch:
        return model(latents, list(batch["caption"]))
    return tango_loss(model, latents, batch["embeds"].to(device), batch["mask"].to(device))


def _diffusers_loss(config: RunConfig, pipe: Any, latents: Any, prompt: Any, mask: Any, generated: Any, device: Any, *, flow=None, weights=None) -> Any:
    import torch

    scheduler = pipe.scheduler
    bins = scheduler.config.num_train_timesteps
    if flow:
        timesteps, noise = flow.draw(latents, bins=bins)
    else:
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, bins, (latents.shape[0],), device=device).long()
    noisy = scheduler.add_noise(latents, noise, timesteps)
    if scheduler.config.prediction_type == "v_prediction":
        target = scheduler.get_velocity(latents, noise, timesteps)
    else:
        target = noise

    def predict():
        if config.trainer.backend == "audioldm2":
            return pipe.unet(noisy, timesteps, encoder_hidden_states=generated,
                             encoder_hidden_states_1=prompt, encoder_attention_mask_1=mask).sample
        return pipe.unet(noisy, timesteps, encoder_hidden_states=None, class_labels=prompt).sample

    if flow:
        return flow.loss(predict, target, timesteps / bins, weights=weights)
    return torch.nn.functional.mse_loss(predict().float(), target.float())


def _freeze_fixed_components(bundle: Any, family: str) -> None:
    for component in _fixed_components(bundle, family):
        component.requires_grad_(False)


def _fixed_components(bundle: Any, family: str) -> tuple[Any, ...]:
    if family != "diffusers":
        return bundle.vae, bundle.stft, bundle.model.text_encoder
    return tuple(component for component in (
        bundle.vae, bundle.text_encoder, getattr(bundle, "text_encoder_2", None),
        getattr(bundle, "language_model", None),
    ) if component is not None)


def _tango_latents(config: RunConfig, bundle: Any, paths: list[str], device: Any) -> Any:
    import torch
    assert config.trainer.vendor_repo is not None
    with tango_import_context(config.trainer.vendor_repo):
        from tools.torch_tools import wav_to_fbank
    with torch.no_grad():
        mel, _spectrum, _waveform = wav_to_fbank(paths, int(config.audio_diffusion.duration_seconds * 102.4), bundle.stft)
        mel = mel.unsqueeze(1).to(device)
        return bundle.vae.get_first_stage_encoding(bundle.vae.encode_first_stage(mel))


def _move_bundle(bundle: Any, family: str, device: Any) -> None:
    if family == "diffusers":
        bundle.to(device)
        for module in (bundle.vae, bundle.text_encoder, getattr(bundle, "text_encoder_2", None),
                       getattr(bundle, "language_model", None)):
            if module is not None:
                module.eval()
    else:
        for module in (bundle.model, bundle.vae, bundle.stft):
            module.to(device)
        bundle.vae.eval(); bundle.stft.eval(); bundle.model.text_encoder.eval()


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)
