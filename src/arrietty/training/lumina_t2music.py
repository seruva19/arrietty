"""Bounded Lumina-T2Music LoRA training and inference runtime.

The model, VAE, text encoder, and vocoder remain frozen.  Only attention
projections in the 16 official FlagDiTv2 blocks receive LoRA adapters.

Audio preprocessing in this module is an Arrietty contract.  The authors did
not publish their music training preprocessing, so it must not be described as
upstream-data parity.
"""

from __future__ import annotations

from arrietty.training import encoder_cache, music_flow
from arrietty.training.music_guidance import Guidance

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError

UPSTREAM_COMMIT = "1c606962f95899da711633ee3a333d21c753e2d9"
ADAPTER_FORMAT = "arrietty-lumina-t2music-lora-v1"
LORA_TARGETS = ("wq", "wk", "wv", "wk_y", "wv_y", "wo")
BLOCK_COUNT = 16
ARCHITECTURE = "FlagDiTv2-depth16-hidden768-heads32-context1024"
SAMPLE_RATE = 16_000
N_MELS = 80
HOP_LENGTH = 256
FRAMES_PER_SECOND = 62.4  # official demo: 624 mel / 312 latent frames for 10 s
SIGMA_MIN = 1e-4


def cosine_warmup_factor(current: int, total_steps: int, warmup_steps: int) -> float:
    """LR multiplier for the *next* optimizer update at scheduler index current."""
    if warmup_steps and current < warmup_steps:
        return (current + 1) / warmup_steps
    progress = max(0, current - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def cfm_training_loss(
    predict: Any, x1: Any, timesteps: Any, *, noise: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Exact upstream integer-t CFM objective, exposed for numerical tests.

    ``predict`` is called as ``predict(x_t, timesteps)``.  Integer timesteps
    are converted with tau=t/1000; x0 is standard Gaussian when omitted.
    """
    import torch

    if noise is None:
        noise = torch.randn_like(x1)
    if timesteps.ndim != 1 or timesteps.shape[0] != x1.shape[0]:
        raise ValueError("timesteps must have shape [batch]")
    x_t, target = _cfm_inputs(x1, timesteps, noise)
    output = predict(x_t, timesteps)
    return torch.nn.functional.mse_loss(output, target), x_t, target


def _cfm_inputs(x1, timesteps, noise):
    tau = timesteps.to(dtype=x1.dtype) / 1000.0
    tau = tau.reshape((x1.shape[0],) + (1,) * (x1.ndim - 1))
    target = x1 - (1.0 - SIGMA_MIN) * noise
    x_t = tau * x1 + (1.0 - (1.0 - SIGMA_MIN) * tau) * noise
    return x_t, target


def _section(config: Any) -> Any:
    section = getattr(config, "lumina_t2music", None)
    if section is None:
        raise ConfigError("Lumina-T2Music requires config.lumina_t2music")
    return section


def _vendor_root(config: Any) -> Path:
    from arrietty.training.lumina_t2music_loader import verify_lumina_t2music_source

    root = Path(config.trainer.vendor_repo or "")
    try:
        verified, _pins = verify_lumina_t2music_source(root)
    except ConfigError:
        raise
    except (OSError, ValueError) as exc:
        raise ConfigError("Pinned Lumina-T2Music source is unavailable") from exc
    return verified


def _verified_assets(config: Any) -> dict[str, Path]:
    """Fail closed before any pickle-bearing asset reaches torch.load."""
    from arrietty.assets.lumina_t2music import verify_lumina_t2music_assets

    assets = verify_lumina_t2music_assets(Path(config.trainer.checkpoints_dir))
    return {key: Path(value).resolve() for key, value in assets.items()}


def _asset(assets: dict[str, Path], *names: str) -> Path:
    for name in names:
        if name in assets:
            return assets[name]
    raise ConfigError(f"Lumina asset verifier did not return any of: {', '.join(names)}")


def load_lumina_t2music_model(config: Any, *, adapter: Path | None = None) -> Any:
    """Build the pinned official model and strictly load preverified weights."""
    from omegaconf import OmegaConf
    from arrietty.training.lumina_t2music_loader import (
        VAE_CHECKPOINT_SHA256,
        load_verified_lumina_vae,
        lumina_source_context,
    )

    root = _vendor_root(config)
    assets = _verified_assets(config)
    checkpoint = _asset(assets, "model_checkpoint", "model")
    with lumina_source_context(root) as upstream:
        cfg = OmegaConf.create(upstream.config_text)
        cfg.model.params.first_stage_config.params.ckpt_path = None
        cfg.model.params.cond_stage_config.params = {
            "version": str(_asset(assets, "text_encoder", "flan_t5")),
            "device": str(config.trainer.device),
            "max_length": 77,
            "freeze": True,
        }
        # The checkpoint owns scale_factor. Marking this as a restart prevents
        # upstream's first-batch hook from replacing it with a dataset statistic.
        model = upstream.instantiate_from_config(cfg.model)
        vae_checkpoint = upstream.load_legacy_checkpoint(
            _asset(assets, "vae_checkpoint", "vae")
        )
        load_verified_lumina_vae(
            model.first_stage_model,
            vae_checkpoint,
            asset_sha256=VAE_CHECKPOINT_SHA256,
        )
        # The complete model checkpoint remains the final authority for every
        # registered component after the dedicated VAE asset is validated.
        state = upstream.load_legacy_checkpoint(checkpoint)
    payload = state.get("state_dict") if isinstance(state, dict) else None
    if not isinstance(payload, dict):
        raise ConfigError("Lumina model checkpoint has no state_dict mapping")
    incompatible = model.load_state_dict(payload, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ConfigError(
            "Lumina checkpoint/model identity mismatch: "
            f"missing={list(incompatible.missing_keys)[:6]}, "
            f"unexpected={list(incompatible.unexpected_keys)[:6]}"
        )
    model.restarted_from_ckpt = True
    freeze_backbone(model)
    validate_flagdit(model.model.diffusion_model)
    if adapter is not None and not music_flow.load_native(
            model.model.diffusion_model, adapter, "lumina_t2music", config.trainer.model_variant):
        load_adapter(model.model.diffusion_model, adapter)
    return model


def validate_flagdit(diffusion: Any) -> None:
    blocks = getattr(diffusion, "layers", None) or getattr(diffusion, "blocks", None)
    if blocks is None or len(blocks) != BLOCK_COUNT:
        raise ConfigError(f"Expected FlagDiTv2 with {BLOCK_COUNT} blocks")
    for index, block in enumerate(blocks):
        attention = getattr(block, "attention", None) or getattr(block, "attn", None)
        missing = [name for name in LORA_TARGETS if not hasattr(attention, name)]
        if missing:
            raise ConfigError(f"FlagDiTv2 block {index} lacks attention projections: {missing}")


def freeze_backbone(model: Any) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name in ("first_stage_model", "cond_stage_model"):
        component = getattr(model, name, None)
        if component is not None:
            component.eval()
            component.requires_grad_(False)


def inject_lora(config: Any, diffusion: Any) -> Any:
    requested = tuple(config.lora.target_modules)
    if set(requested) != set(LORA_TARGETS) or len(requested) != len(LORA_TARGETS):
        raise ConfigError(f"Lumina LoRA targets must be exactly {LORA_TARGETS}")
    validate_flagdit(diffusion)
    if music_flow.native_requested(config):
        return music_flow.inject_native(config, diffusion, LORA_TARGETS)
    from peft import LoraConfig, inject_adapter_in_model

    peft = LoraConfig(
        r=int(config.lora.rank), lora_alpha=float(config.lora.alpha),
        lora_dropout=float(config.lora.dropout), bias="none", target_modules=list(LORA_TARGETS),
    )
    _inject_adapter_compat(inject_adapter_in_model, peft, diffusion)
    return peft


def _inject_adapter_compat(inject: Any, peft: Any, model: Any) -> None:
    """Keep PEFT's AWQ dispatcher out of Lumina's plain Linear path."""
    from peft.tuners.lora import model as lora_model

    dispatch = lora_model.dispatch_awq
    lora_model.dispatch_awq = lambda *_args, **_kwargs: None
    try:
        inject(peft, model)
    finally:
        lora_model.dispatch_awq = dispatch


def save_adapter(diffusion: Any, peft_config: Any, directory: Path) -> Path:
    if isinstance(peft_config, music_flow.NativeAdapter):
        return peft_config.save(diffusion, directory)
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    from arrietty.assets.lumina_t2music import FILE_PINS
    from arrietty.training.lora_utils import json_ready

    directory.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(diffusion).items()}
    save_file(state, str(directory / "adapter_model.safetensors"), metadata={"format": ADAPTER_FORMAT})
    payload = {
        "format": ADAPTER_FORMAT, "upstream_commit": UPSTREAM_COMMIT,
        "architecture": ARCHITECTURE,
        "base_checkpoint_sha256": FILE_PINS["music_generation/119.ckpt"][1],
        "targets": list(LORA_TARGETS), "peft": json_ready(peft_config.to_dict()),
    }
    (directory / "adapter_config.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return directory


def load_adapter(diffusion: Any, directory: Path) -> None:
    import torch
    from arrietty.assets.lumina_t2music import FILE_PINS
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors import safe_open

    payload = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    expected = (ADAPTER_FORMAT, UPSTREAM_COMMIT, ARCHITECTURE,
                FILE_PINS["music_generation/119.ckpt"][1], list(LORA_TARGETS))
    actual = (payload.get("format"), payload.get("upstream_commit"), payload.get("architecture"),
              payload.get("base_checkpoint_sha256"), payload.get("targets"))
    if actual != expected:
        raise ConfigError("Lumina adapter identity/target contract does not match this runtime")
    validate_flagdit(diffusion)
    allowed = LoraConfig.__dataclass_fields__
    peft = {key: value for key, value in payload["peft"].items() if key in allowed}
    _inject_adapter_compat(inject_adapter_in_model, LoraConfig(**peft), diffusion)
    with safe_open(str(directory / "adapter_model.safetensors"), framework="pt", device="cpu") as handle:
        if (handle.metadata() or {}).get("format") != ADAPTER_FORMAT:
            raise ConfigError("Lumina adapter tensor file has the wrong format metadata")
        state = {key: handle.get_tensor(key) for key in handle.keys()}
    expected_state = get_peft_model_state_dict(diffusion)
    if set(state) != set(expected_state) or any(state[key].shape != expected_state[key].shape for key in state):
        raise ConfigError("Lumina adapter tensor keys or shapes do not match FlagDiTv2 LoRA")
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ConfigError("Lumina adapter contains non-finite tensors")
    result = set_peft_model_state_dict(diffusion, state)
    missing_adapters = [key for key in getattr(result, "missing_keys", ()) if "lora_" in key]
    if missing_adapters or getattr(result, "unexpected_keys", ()):
        raise ConfigError("Lumina adapter tensors do not match the declared FlagDiTv2 adapter")


def arrietty_log_mel(audio: Any, sample_rate: int) -> Any:
    """Arrietty-defined 16 kHz, 80-bin preprocessing (not author parity)."""
    import torchaudio

    if audio.ndim == 2:
        audio = audio.mean(dim=0)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sample_rate, SAMPLE_RATE)
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, win_length=1024, hop_length=HOP_LENGTH,
        n_mels=N_MELS, f_min=0.0, f_max=8000.0, power=2.0,
    )
    return transform(audio.float()).clamp_min(1e-5).log()


def _fit_frames(tensor: Any, channels: int, frames: int, *, pad_value: float = 0.0) -> Any:
    import torch

    if tensor.ndim != 2 or tensor.shape[0] != channels or not torch.isfinite(tensor).all():
        raise ConfigError(f"Expected finite [{channels}, T] feature array")
    tensor = tensor[:, :frames]
    return torch.nn.functional.pad(tensor, (0, frames - tensor.shape[1]), value=pad_value)


def _load_array(path: Path) -> Any:
    import numpy as np
    import torch

    if path.suffix.lower() != ".npy":
        raise ConfigError("Precomputed Lumina features must be non-pickle .npy files")
    return torch.from_numpy(np.load(path, allow_pickle=False)).float()


def _audio_feature(source, section):
    import torch
    import torchaudio

    audio, sr = torchaudio.load(source)
    sample_count = round(float(section.duration_seconds) * SAMPLE_RATE)
    audio = audio.mean(0)
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
    audio = audio[:sample_count]
    audio = torch.nn.functional.pad(audio, (0, sample_count - audio.shape[-1]))
    feature = _fit_frames(arrietty_log_mel(audio, SAMPLE_RATE), N_MELS, round(float(section.duration_seconds) * FRAMES_PER_SECOND), pad_value=math.log(1e-5))
    return feature


def load_manifest_examples(config: Any) -> list[tuple[Any, str]]:
    section = _section(config)
    manifest = Path(config.dataset.manifest_csv)
    mode = section.data_mode
    feature_column = {"audio": section.audio_column, "mel": section.mel_column, "latent": section.latent_column}[mode]
    examples: list[tuple[Any, str]] = []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            source = (manifest.parent / row[feature_column]).resolve()
            caption = row[section.caption_column]
            if mode == "audio":
                feature = _audio_feature(source, section)
            elif mode == "mel":
                frames = round(float(section.duration_seconds) * FRAMES_PER_SECOND)
                feature = _fit_frames(_load_array(source), N_MELS, frames, pad_value=math.log(1e-5))
            else:
                frames = round(float(section.duration_seconds) * FRAMES_PER_SECOND / 2)
                feature = _fit_frames(_load_array(source), 20, frames)
            examples.append((feature, caption))
    if not examples:
        raise ConfigError("Lumina manifest contains no examples")
    return examples


def _seed(seed: int) -> Any:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _activate_lumina_phase(model: Any, phase: str, device: Any) -> None:
    """Keep exactly one heavyweight Lumina phase on the execution device."""
    import torch

    phases = {
        "text": model.cond_stage_model,
        "dit": model.model,
        "vae": model.first_stage_model,
    }
    if phase not in phases:
        raise ValueError(f"Unknown Lumina execution phase: {phase}")
    # Move nonselected phases to CPU before placing the selected phase on the
    # execution device.
    for name, component in phases.items():
        if name != phase:
            component.to("cpu")
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    if phase == "dit" and getattr(model.model, "_arrietty_block_swap", None) is not None:
        controller = model.model._arrietty_block_swap
        _move_lumina_dit_without_swapped_blocks(
            model.model, controller.blocks, controller.plan.swapped_indices, device,
        )
    else:
        phases[phase].to(device)


def _move_lumina_dit_without_swapped_blocks(
    dit: Any, blocks: Any, swapped_indices: tuple[int, ...], device: Any,
) -> None:
    """Place the DiT without ever staging CPU-resident swap blocks on CUDA."""
    import torch

    sequence = getattr(dit, "layers", None)
    if sequence is None:
        sequence = getattr(dit, "blocks", None)
    # FlagDiTv2 blocks live below the diffusion module while other DiT
    # components live on its parent.  Locate the actual registered container.
    if sequence is None or any(sequence[index] is not blocks[index] for index in range(len(blocks))):
        diffusion = getattr(dit, "diffusion_model", None)
        sequence = getattr(diffusion, "layers", None)
        if sequence is None:
            sequence = getattr(diffusion, "blocks", None)
    if sequence is None:
        raise ConfigError("Cannot locate FlagDiTv2 block container for initial swap placement")
    detached: list[tuple[int, Any]] = []
    try:
        for index in swapped_indices:
            block = sequence[index]
            sequence[index] = torch.nn.Identity()
            detached.append((index, block))
        dit.to(device)
    finally:
        for index, block in detached:
            sequence[index] = block


def _sample_euler_offloaded(
    model: Any, condition: Any, negative: Any | None, latent: Any, *, steps: int, cfg_scale: float,
) -> Any:
    """Evaluate the upstream Euler vector field on a uniform [0, 1] time grid.

    Unused frozen VAE and T5 components remain off GPU.
    """
    import torch

    field = (model.ode_wrapper(condition) if cfg_scale == 1.0 else
             model.ode_wrapper_cfg(condition, cfg_scale, negative))
    grid = torch.linspace(0, 1, _euler_grid_points(steps), device=latent.device)
    state = latent
    for index in range(len(grid) - 1):
        state = state + (grid[index + 1] - grid[index]) * field(grid[index], state, None)
    return state


def _euler_grid_points(configured_steps: int) -> int:
    """Preserve the author's grid-point count while guaranteeing one full Euler update."""
    return max(2, int(configured_steps))


def _sample_lumina(
    model: Any, condition: Any, negative: Any | None, latent: Any, *, steps: int, cfg_scale: float,
    phase_offload: bool,
) -> Any:
    if phase_offload:
        return _sample_euler_offloaded(
            model, condition, negative, latent, steps=steps, cfg_scale=cfg_scale,
        )
    grid_points = _euler_grid_points(steps)
    if cfg_scale == 1.0:
        sample, _ = model.sample(condition, 1, timesteps=grid_points, x_latent=latent, solver="euler")
    else:
        sample, _ = model.sample_cfg(
            condition, cfg_scale, negative, 1, timesteps=grid_points, x_latent=latent, solver="euler",
        )
    return sample


def train_lumina_t2music(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    from arrietty.training.block_swap import (
        block_swap_requested, remove_transformer_block_swap, resolve_block_swap_plan,
    )

    model = load_lumina_t2music_model(config)
    device = torch.device(config.trainer.device)
    phase_offload = getattr(config.trainer, "phase_offload_mode", "none") == "cpu"
    swap_requested = block_swap_requested(config) and device.type == "cuda"
    diffusion = model.model.diffusion_model
    blocks = getattr(diffusion, "layers", None)
    if blocks is None:
        blocks = getattr(diffusion, "blocks", None)
    # Frozen components must stay in evaluation mode even when their parent trains.
    model.train()
    model.first_stage_model.eval()
    model.cond_stage_model.eval()
    peft = inject_lora(config, diffusion)
    if swap_requested:
        plan = resolve_block_swap_plan(config, len(blocks))
        _move_lumina_dit_without_swapped_blocks(model.model, blocks, plan.swapped_indices, device)
        if phase_offload:
            model.first_stage_model.to("cpu")
            model.cond_stage_model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    elif phase_offload:
        _activate_lumina_phase(model, "dit", device)
    else:
        model.to(device)
    try:
        with optimize_loaded_model(model.model, config, device=device, log_event=log_event, blocks=blocks):
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not parameters:
                raise ConfigError("Lumina LoRA matched no trainable parameters")
            optimizer = music_flow.optimizer(model, config)
            flow = music_flow.FlowTraining(config, diffusion, _section(config))
            pairs = music_flow.pairs_for(config)
            examples = pairs or load_manifest_examples(config)
            mode = _section(config).data_mode
            accumulation = int(config.trainer.gradient_accumulation)
            batch_size = int(config.trainer.batch_size)
            batches = math.ceil(len(examples) / batch_size)
            total_steps = math.ceil(batches / accumulation) * int(config.trainer.epochs)
            warmup = max(0, int(config.trainer.warmup_steps))
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda current: cosine_warmup_factor(current, total_steps, warmup),
            )
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config.trainer.precision)
            autocast = torch.autocast(device_type=device.type, dtype=dtype or torch.float32,
                                      enabled=dtype is not None)
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
            step = 0
            log_event("info", "launch", "Lumina-T2Music LoRA training started.", {
                "examples": len(examples), "optimizer_steps": total_steps,
                "trainable_parameters": sum(p.numel() for p in parameters),
                "preprocessing": "arrietty-16k-logmel-v1" if mode == "audio" else mode,
            })

            def expand(batch):
                if mode != "audio":
                    raise ConfigError("Lumina preference pairs require data_mode=audio")
                return music_flow.pair_items(batch, lambda path, p: (_audio_feature(path, _section(config)), p.prompt))

            def encode(batch, *, crop_index=0, seed=None):
                feature = torch.stack([item[0] for item in batch])
                captions = [item[1] for item in batch]
                with torch.no_grad():
                    if seed is not None:
                        torch.manual_seed(seed)
                    if mode == "latent":
                        latent = feature.to(device)
                    elif phase_offload:
                        _activate_lumina_phase(model, "vae", device)
                        latent = model.get_first_stage_encoding(model.encode_first_stage(feature.to(device))).cpu()
                    else:
                        latent = model.get_first_stage_encoding(model.encode_first_stage(feature.to(device)))
                    if phase_offload:
                        _activate_lumina_phase(model, "text", device)
                        condition = model.get_learned_conditioning(captions).cpu()
                        _activate_lumina_phase(model, "dit", device)
                        latent = latent.to(device)
                        condition = condition.to(device)
                    else:
                        condition = model.get_learned_conditioning(captions)
                return latent, condition

            cache = None
            if encoder_cache.enabled(config):
                def release():
                    if phase_offload or config.trainer.offload_after_precompute:
                        model.first_stage_model.cpu()
                        model.cond_stage_model.cpu()

                groups = [examples[i:i + batch_size] for i in range(0, len(examples), batch_size)]
                with torch.random.fork_rng(devices=encoder_cache.rng_devices(device)):
                    cache = encoder_cache.EncoderCache(
                        config, [expand(b) for b in groups] if pairs else groups, encode, release, log_event,
                        device=device, section=_section(config), rate=SAMPLE_RATE,
                        duration=float(_section(config).duration_seconds), stochastic=mode != "latent",
                    )
            optimizer.zero_grad(set_to_none=True)
            for epoch in range(1, int(config.trainer.epochs) + 1):
              losses: list[float] = []
              for batch_index in range(batches):
                  batch = examples[batch_index * batch_size : (batch_index + 1) * batch_size]
                  weights = None
                  if pairs:
                      if mode != "audio":
                          raise ConfigError("Lumina preference pairs require data_mode=audio")
                      weights = [p.weight for p in batch]
                      if not cache:
                          batch = expand(batch)
                  if cache:
                      latent, condition = cache.get(batch_index, epoch - 1, batch_index)
                  else:
                      latent, condition = encode(batch)
                  with autocast:
                      if flow.custom_loss:
                          timestep, noise = flow.draw(latent, bins=1000)
                          state, target = _cfm_inputs(latent, timestep, noise)
                          loss = flow.loss(lambda: model.apply_model(state, timestep, condition),
                                           target, timestep / 1000, weights=weights)
                      else:
                          timestep = torch.randint(0, 1000, (len(batch),), device=device)
                          loss, _, _ = cfm_training_loss(
                              lambda x_t, t: model.apply_model(x_t, t, condition), latent, timestep,
                          )
                  if not torch.isfinite(loss):
                      raise ConfigError(f"Lumina loss is not finite at epoch {epoch}, batch {batch_index + 1}")
                  losses.append(float(loss.detach()))
                  group_size = min(accumulation, batches - (batch_index // accumulation) * accumulation)
                  scaler.scale(loss / group_size).backward()
                  if (batch_index + 1) % accumulation == 0 or batch_index + 1 == batches:
                      scaler.unscale_(optimizer)
                      adapter_b_grads = [parameter.grad for name, parameter in model.named_parameters()
                                         if "lora_B" in name and parameter.grad is not None]
                      adapter_b_grad_sum = sum(float(gradient.abs().sum()) for gradient in adapter_b_grads)
                      if adapter_b_grads and (not math.isfinite(adapter_b_grad_sum) or adapter_b_grad_sum == 0):
                          raise ConfigError("Lumina attention LoRA has no usable B-projection gradient")
                      gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, float(config.trainer.max_grad_norm),
                                                                      error_if_nonfinite=True)
                      scaler.step(optimizer)
                      scaler.update()
                      scheduler.step()
                      optimizer.zero_grad(set_to_none=True)
                      step += 1
                      update_metrics(step, total_steps, {**flow.step(), "loss": losses[-1], "epoch": float(epoch),
                                                         "grad_norm": float(gradient_norm),
                                                         "adapter_b_grad_sum": adapter_b_grad_sum})
              log_event("info", "epoch", f"Lumina epoch {epoch}/{config.trainer.epochs} completed.",
                        {"mean_loss": sum(losses) / len(losses), "optimizer_steps": step})
              if epoch % int(config.trainer.save_every) == 0:
                  save_adapter(model.model.diffusion_model, peft, run_dir / f"checkpoint-epoch-{epoch:04d}")
            flow.finalize()
            if cache:
                cache.finish()
            destination = save_adapter(model.model.diffusion_model, peft, run_dir / "final_adapter")
            log_event("info", "complete", "Lumina LoRA training completed.", {"adapter": str(destination), "optimizer_steps": step})
    finally:
        if swap_requested:
            remove_transformer_block_swap(model.model)


def generate_lumina_t2music(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from arrietty.training.lumina_t2music_loader import lumina_source_context

    section = _section(config)
    if section.solver != "euler":
        raise ConfigError("Lumina-T2Music currently exposes only the official Euler ODE solver")
    seed = int(section.seed)
    _seed(seed)
    adapter = getattr(config.eval, "adapter_path", None)
    model = load_lumina_t2music_model(config, adapter=Path(adapter) if adapter else None)
    device = torch.device(config.trainer.device)
    phase_offload = getattr(config.trainer, "phase_offload_mode", "none") == "cpu"
    if phase_offload:
        model.eval()
        _activate_lumina_phase(model, "text", device)
    else:
        model.to(device).eval()
    condition = model.get_learned_conditioning([section.prompt])
    negative = None
    if float(section.cfg_scale) != 1.0:
        negative = model.get_learned_conditioning([section.negative_prompt])
    if phase_offload:
        condition = condition.cpu()
        negative = negative.cpu() if negative is not None else None
        _activate_lumina_phase(model, "dit", device)
        condition = condition.to(device)
        negative = negative.to(device) if negative is not None else None
    frames = round(float(section.duration_seconds) * FRAMES_PER_SECOND / 2)
    latent = torch.randn((1, 20, frames), device=device)
    with (optimize_loaded_model(model.model, config, device=device, log_event=log_event, mode="infer"),
          music_flow.stack(getattr(model.model, "diffusion_model", model.model), config), torch.no_grad()):
        guidance = Guidance(section)
        if guidance.enabled and negative is not None:
            positive_field = model.ode_wrapper(condition)
            negative_field = model.ode_wrapper(negative)
            grid = torch.linspace(0, 1, _euler_grid_points(section.num_inference_steps), device=device)
            sample = latent
            for t, end in zip(grid, grid[1:]):
                sample = sample + (end - t) * guidance.mix(
                    positive_field(t, sample, None), negative_field(t, sample, None), section.cfg_scale)
        else:
            sample = _sample_lumina(
                model, condition, negative, latent, steps=int(section.num_inference_steps),
                cfg_scale=float(section.cfg_scale), phase_offload=phase_offload,
            )
    if sample.shape != latent.shape or not torch.isfinite(sample).all():
        raise ConfigError(f"Lumina sampler returned invalid latent shape or values: {tuple(sample.shape)}")
    if phase_offload:
        sample = sample.cpu()
        _activate_lumina_phase(model, "vae", device)
        sample = sample.to(device)
    decoded = model.decode_first_stage(sample)
    if decoded.ndim != 3 or decoded.shape[0] != 1 or decoded.shape[1] != N_MELS or decoded.shape[2] != frames * 2:
        raise ConfigError(f"Lumina VAE returned unexpected mel shape: {tuple(decoded.shape)}")
    if not torch.isfinite(decoded).all():
        raise ConfigError("Lumina VAE returned non-finite mel values")
    mel = decoded.squeeze(0).detach().cpu().numpy()
    if phase_offload:
        model.first_stage_model.to("cpu")
        del decoded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    assets = _verified_assets(config)
    with lumina_source_context(_vendor_root(config)) as upstream:
        vocoder = upstream.VocoderBigVGAN(
            str(_asset(assets, "vocoder_checkpoint", "vocoder").parent), device,
        )
    wav = np.asarray(vocoder.vocode(mel), dtype=np.float32).reshape(-1)
    expected_samples = round(float(section.duration_seconds) * SAMPLE_RATE)
    if len(wav) < expected_samples - HOP_LENGTH * 2:
        raise ConfigError(f"Lumina vocoder output is too short: {len(wav)} of {expected_samples} samples")
    wav = np.pad(wav[:expected_samples], (0, max(0, expected_samples - len(wav))))
    if len(wav) == 0 or not np.isfinite(wav).all():
        raise ConfigError("Lumina vocoder returned empty or non-finite audio")
    output = Path(config.eval.audio_output or (run_dir / "lumina_t2music.wav"))
    if not output.suffix:
        output /= "lumina_t2music.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, wav, SAMPLE_RATE)
    log_event("info", "sample", "Lumina-T2Music wrote audio.", {"path": str(output), "sample_rate": SAMPLE_RATE, "seed": seed})
    update_metrics(1, 1, {"output": str(output)})
