from __future__ import annotations

import json
import math
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.openmusic_data import OPENMUSIC_MODEL_DURATION, OpenMusicDataset, openmusic_prompt_batch
from arrietty.training.openmusic_runtime import load_openmusic_model
from arrietty.training.openmusic_cache import build_openmusic_cache, offload_openmusic_encoders, resolve_openmusic_batch
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lora_utils import json_ready

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _precision(config: RunConfig, device: Any):
    import torch

    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _inject_lora(config: RunConfig, model: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    for parameter in model.parameters():
        parameter.requires_grad = False
    diffusion = model.model.diffusion_model
    peft_config = LoraConfig(
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
        target_modules=config.lora.target_modules,
    )
    inject_adapter_in_model(peft_config, diffusion)
    return peft_config


def _configure_gradient_checkpointing(diffusion: Any, enabled: bool) -> None:
    """Enable the checkpoint path implemented by OpenMusic's PixArt blocks.

    The vendored helper forwards block-specific keyword arguments. Current
    PyTorch supports that call shape through nonreentrant checkpointing.
    """
    if not enabled:
        return

    def set_checkpoint_flags(module: Any) -> None:
        module.grad_checkpointing = True
        module.fp32_attention = False
        module.grad_checkpointing_step = 1

    diffusion.apply(set_checkpoint_flags)
    auto_checkpoint = getattr(diffusion.forward, "__globals__", {}).get("auto_grad_checkpoint")
    namespace = getattr(auto_checkpoint, "__globals__", None)
    if not isinstance(namespace, dict) or "checkpoint" not in namespace:
        raise ConfigError("OpenMusic gradient checkpointing helper is unavailable in the loaded model")
    original = namespace["checkpoint"]
    if getattr(original, "_arrietty_nonreentrant", False):
        return

    def nonreentrant_checkpoint(function: Any, *args: Any, **kwargs: Any):
        kwargs.setdefault("use_reentrant", False)
        return original(function, *args, **kwargs)

    nonreentrant_checkpoint._arrietty_nonreentrant = True
    namespace["checkpoint"] = nonreentrant_checkpoint


def _save_adapter(model: Any, peft_config: Any, path: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(model.model.diffusion_model).items()}
    save_file(state, path / "adapter_model.safetensors")
    payload = {
        "format": "arrietty-openmusic-lora-v1",
        "base_model": "lichang0928/QA-MDT",
        "peft": json_ready(peft_config.to_dict()),
    }
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_openmusic_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from torch.utils.data import DataLoader

    dataset = OpenMusicDataset(config)
    model = load_openmusic_model(config)
    peft_config = _inject_lora(config, model)
    diffusion = model.model.diffusion_model
    if config.trainer.gradient_checkpointing:
        _configure_gradient_checkpointing(diffusion, True)
        diffusion._arrietty_gc_installed = True
    device = torch.device(config.trainer.device)
    model.to(device).train()
    with optimize_loaded_model(diffusion, config, device=device, log_event=log_event):
        cached = build_openmusic_cache(config, dataset, model, device)
        offload_openmusic_encoders(config, model)
        loader = DataLoader(cached if cached is not None else dataset, batch_size=config.trainer.batch_size, shuffle=True, num_workers=0)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ConfigError("OpenMusic LoRA injection selected no trainable modules")
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        steps_per_epoch = math.ceil(len(loader) / config.trainer.gradient_accumulation)
        total_steps = max(1, config.trainer.epochs * steps_per_epoch)
        scheduler = build_lr_scheduler(
            optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
            scheduler_type=config.trainer.scheduler_type,
        )
        step = 0
        log_event("info", "model", f"Loaded QA-MDT with {sum(p.numel() for p in parameters):,} trainable LoRA parameters.", None)
        for epoch in range(1, config.trainer.epochs + 1):
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(loader, 1):
                with _precision(config, device):
                    if cached is None:
                        batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
                        loss, _details = model.shared_step(batch)
                    else:
                        latent, conditioning = resolve_openmusic_batch(config, model, batch, device)
                        loss, _details = model(latent, model.filter_useful_cond_dict(conditioning))
                    scaled_loss = loss / config.trainer.gradient_accumulation
                scaled_loss.backward()
                losses.append(float(loss.detach()))
                if index % config.trainer.gradient_accumulation == 0 or index == len(loader):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
            mean_loss = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"OpenMusic epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                _save_adapter(model, peft_config, run_dir / "checkpoints" / f"epoch-{epoch:04d}")
        _save_adapter(model, peft_config, run_dir / "final_adapter")
        log_event("info", "complete", "OpenMusic LoRA training complete.", {"final_adapter": str(run_dir / "final_adapter")})


def generate_openmusic(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    adapter = config.eval.adapter_path
    model = load_openmusic_model(config, adapter=adapter)
    device = torch.device(config.trainer.device)
    model.to(device).eval()
    torch.manual_seed(config.eval.seed)
    model.set_log_dir(str(run_dir), "openmusic", "inference")
    prompt = config.eval.style_prompt or "high quality instrumental music"
    batch = openmusic_prompt_batch(prompt, mos=config.openmusic.default_mos, duration=OPENMUSIC_MODEL_DURATION)
    diffusion = model.model.diffusion_model
    with optimize_loaded_model(diffusion, config, device=device, log_event=log_event, mode="generate"):
        generated_dir = Path(model.generate_sample(
            [batch], ddim_steps=config.openmusic.ddim_steps, n_gen=config.openmusic.candidates,
            unconditional_guidance_scale=config.openmusic.guidance_scale,
            use_plms=config.openmusic.use_plms, name="samples",
        ))
    candidates = sorted(generated_dir.glob("*.wav"))
    if not candidates:
        raise RuntimeError(f"OpenMusic produced no WAV files in {generated_dir}")
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "openmusic.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidates[0], output)
    _crop_openmusic_output(output, config.openmusic.duration_seconds)
    log_event("info", "sample", "OpenMusic audio generated.", {"path": str(output)})
    update_metrics(1, 1, {"backend": "openmusic", "output": str(output)})


def _crop_openmusic_output(path: Path, duration: float) -> None:
    import soundfile as sf
    audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    audio = audio[:max(1, round(duration * sample_rate))]
    sf.write(path, audio, sample_rate)
