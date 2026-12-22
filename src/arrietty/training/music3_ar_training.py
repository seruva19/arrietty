from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from arrietty.config import ConfigError, RunConfig
from arrietty.training.music3_core.adapters import adapter_parameters, inject_lora, load_adapter, save_adapter
from arrietty.training.music3_core.conditioning_model import (
    AUDIO_END,
    AUDIO_OFFSET,
    SEMANTIC_VOCAB,
    build_prompt,
    load_conditioner,
)
from arrietty.training.frozen_quantization import quantize_frozen_linears


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
DEFAULT_AR_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _lr_scale(step: int, *, total: int, warmup: int, schedule: str) -> float:
    if warmup and step < warmup:
        return float(step + 1) / warmup
    progress = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return 1.0 - progress
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _activate_native_adapter(model, path: Path | None) -> dict[str, Any] | None:
    parameters = adapter_parameters(model)
    if not parameters:
        return None
    if path is None:
        raise ConfigError("Loaded native Music 3 AR adapter has no source path")
    config_path = path / "adapter_config.json" if path.is_dir() else path.parent / "adapter_config.json"
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    if metadata.get("backend") != "minimax_music3":
        raise ConfigError(f"Native Music 3 adapter metadata is invalid: {config_path}")
    for parameter in parameters:
        parameter.requires_grad_(True)
    dropout = float(metadata.get("dropout", 0.0))
    for module in model.modules():
        if hasattr(module, "lora_a") and hasattr(module, "lora_b") and isinstance(getattr(module, "dropout", None), torch.nn.Dropout):
            module.dropout.p = dropout
    return {
        "rank": int(metadata["rank"]), "alpha": int(metadata["alpha"]),
        "dropout": dropout,
        "target_modules": [str(item) for item in metadata.get("target_modules", [])],
    }


def load_rvq_tokens(value: str, *, manifest_dir: Path) -> torch.Tensor:
    """Load exact Music 3 targets and normalize them to [frames, 8]."""
    raw = value.strip()
    if not raw:
        raise ConfigError("MiniMax Music 3 AR training requires an RVQ token value for every row")
    if raw.startswith("["):
        tensor = torch.as_tensor(json.loads(raw))
    else:
        path = Path(raw)
        if not path.is_absolute():
            path = (manifest_dir / path).resolve()
        if not path.is_file():
            raise ConfigError(f"MiniMax Music 3 RVQ tokens do not exist: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            import numpy as np

            tensor = torch.from_numpy(np.load(path, allow_pickle=False))
        elif suffix in {".pt", ".pth"}:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                loaded = next((loaded[key] for key in ("rvq_codes", "audio_tokens", "tokens") if key in loaded), None)
                if loaded is None:
                    raise ConfigError(f"RVQ checkpoint has no rvq_codes, audio_tokens, or tokens tensor: {path}")
            tensor = torch.as_tensor(loaded)
        elif suffix == ".safetensors":
            state = load_file(path)
            tensor = next((state[key] for key in ("rvq_codes", "audio_tokens", "tokens") if key in state), None)
            if tensor is None:
                if len(state) != 1:
                    raise ConfigError(f"RVQ safetensors has no rvq_codes, audio_tokens, or tokens tensor: {path}")
                tensor = next(iter(state.values()))
        elif suffix == ".json":
            tensor = torch.as_tensor(json.loads(path.read_text(encoding="utf-8")))
        else:
            raise ConfigError(f"Unsupported RVQ token format {suffix!r}; use .npy, .pt, .safetensors, or .json")
    if tensor.ndim != 2:
        raise ConfigError(f"Music 3 RVQ tokens must be rank 2, got shape {tuple(tensor.shape)}")
    if tensor.shape[1] != 8 and tensor.shape[0] == 8:
        tensor = tensor.transpose(0, 1)
    if tensor.shape[1] != 8 or tensor.shape[0] == 0:
        raise ConfigError(f"Music 3 RVQ tokens must have shape [frames, 8], got {tuple(tensor.shape)}")
    if tensor.is_floating_point() and not torch.equal(tensor, tensor.round()):
        raise ConfigError("Music 3 RVQ tokens must contain integer codebook indices")
    tensor = tensor.long().contiguous()
    if tensor[:, 0].amin() < 0 or tensor[:, 0].amax() >= SEMANTIC_VOCAB:
        raise ConfigError(f"Music 3 semantic RVQ codes must be in [0, {SEMANTIC_VOCAB - 1}]")
    if tensor[:, 1:].amin() < 0 or tensor[:, 1:].amax() >= 1024:
        raise ConfigError("Music 3 residual RVQ codes must be in [0, 1023]")
    return tensor


def _feedback_embeddings(language_model, decoder, codes: torch.Tensor) -> torch.Tensor:
    semantic = language_model.model.embed_tokens(codes[:, :1] + AUDIO_OFFSET)
    offsets = torch.arange(7, device=codes.device) * 1024
    residual = decoder.audio_embeddings(codes[:, 1:] + offsets).sum(dim=1, keepdim=True)
    return ((semantic + residual) * (8 ** -0.5)).transpose(0, 1)


def teacher_forced_losses(
    language_model, decoder, tokenizer, caption: str, lyrics: str, codes: torch.Tensor,
    *, compute_local: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact global-semantic and local-residual autoregressive losses."""
    device = next(language_model.parameters()).device
    codes = codes.to(device)
    ids = tokenizer(build_prompt(caption, lyrics), return_tensors="pt").input_ids.to(device)
    prompt = language_model.model.embed_tokens(ids)
    feedback = _feedback_embeddings(language_model, decoder, codes)
    inputs = torch.cat((prompt, feedback), dim=1).to(language_model.dtype)
    output = language_model.model(inputs_embeds=inputs, attention_mask=torch.ones(inputs.shape[:2], device=device, dtype=torch.long))
    start = prompt.shape[1] - 1
    global_hidden = output.last_hidden_state[:, start:start + codes.shape[0]]
    end_hidden = output.last_hidden_state[:, start + codes.shape[0]:start + codes.shape[0] + 1]
    semantic_targets = codes[:, 0] + AUDIO_OFFSET
    prediction_hidden = torch.cat((global_hidden[0], end_hidden[0]), dim=0).float()
    output_weight = language_model.lm_head.weight
    audio_weight = torch.cat((output_weight[AUDIO_END:AUDIO_END + 1], output_weight[AUDIO_OFFSET:AUDIO_OFFSET + SEMANTIC_VOCAB])).float()
    global_logits = F.linear(prediction_hidden, audio_weight)
    global_targets = torch.cat((codes[:, 0] + 1, torch.zeros(1, device=device, dtype=torch.long)))
    global_loss = F.cross_entropy(global_logits, global_targets)

    if not compute_local:
        return global_loss, global_loss.detach().new_zeros(())

    projected_global = decoder.projection(global_hidden[0])
    semantic_embeddings = decoder.projection(language_model.model.embed_tokens(semantic_targets))
    offsets = torch.arange(6, device=device) * 1024
    residual_inputs = decoder.projection(decoder.audio_embeddings(codes[:, 1:7] + offsets))
    depth_inputs = torch.cat((projected_global.unsqueeze(1), semantic_embeddings.unsqueeze(1), residual_inputs), dim=1)
    depth_hidden = decoder(depth_inputs)[:, 1:]
    local_losses = [
        F.cross_entropy(decoder.audio_heads[index](depth_hidden[:, index]).float(), codes[:, index + 1])
        for index in range(7)
    ]
    return global_loss, torch.stack(local_losses).mean()


def train_music3_autoregressive(
    config: RunConfig,
    *,
    rows: list[dict[str, str]],
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> Path:
    music3 = config.minimax_music3
    device = torch.device(config.trainer.device)
    dtype = torch.bfloat16 if device.type == "cuda" and config.trainer.precision == "bf16" else torch.float16 if device.type == "cuda" and config.trainer.precision != "fp32" else torch.float32
    resume_root = config.trainer.resume_from
    resume_ar = resume_root / "ar" if resume_root is not None and (resume_root / "ar").is_dir() else resume_root
    initial_adapter = None if resume_ar is not None else music3.ar_adapter_path
    language_model, decoder, tokenizer = load_conditioner(
        music3.ar_model, device=device, dtype=dtype, ar_adapter=initial_adapter,
    )
    language_model.requires_grad_(False)
    decoder.requires_grad_(False)
    ar_targets = music3.ar_target_modules or DEFAULT_AR_TARGETS
    if resume_ar is not None:
        load_adapter(language_model, resume_ar)
    native_spec = _activate_native_adapter(language_model, resume_ar or initial_adapter)
    if native_spec is None:
        inject_lora(
            language_model, rank=config.lora.rank, alpha=config.lora.alpha,
            dropout=config.lora.dropout, target_modules=ar_targets,
        )
        native_spec = {
            "rank": config.lora.rank, "alpha": config.lora.alpha, "dropout": config.lora.dropout,
            "target_modules": ar_targets,
        }
    else:
        ar_targets = native_spec["target_modules"]
    if config.trainer.gradient_checkpointing:
        language_model.config.use_cache = False
        language_model.enable_input_require_grads()
        try:
            language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            language_model.gradient_checkpointing_enable()
    depth_parameters: list[torch.nn.Parameter] = []
    depth_spec: dict[str, Any] | None = None
    if music3.train_depth_decoder:
        resume_depth = resume_root / "depth" if resume_root is not None else None
        if resume_depth is not None and resume_depth.is_dir():
            load_adapter(decoder, resume_depth)
            depth_spec = _activate_native_adapter(decoder, resume_depth)
        else:
            inject_lora(decoder, rank=config.lora.rank, alpha=config.lora.alpha, dropout=config.lora.dropout)
            depth_spec = {
                "rank": config.lora.rank, "alpha": config.lora.alpha,
                "dropout": config.lora.dropout, "target_modules": [],
            }
        depth_parameters = adapter_parameters(decoder)
        decoder.train()
    quantize_frozen_linears(language_model, config, device=device, log_event=log_event)
    quantize_frozen_linears(decoder, config, device=device, log_event=log_event)
    parameters = adapter_parameters(language_model) + depth_parameters
    from arrietty.training.music3_core.adapters import adapter_optimizer

    optimizer = adapter_optimizer(config, parameters, language_model, decoder, lr=music3.ar_learning_rate)
    token_rows = [load_rvq_tokens(row["rvq_tokens"], manifest_dir=config.dataset.manifest_csv.parent) for row in rows]  # type: ignore[union-attr]
    accumulation = max(config.trainer.gradient_accumulation, 1)
    batches_per_epoch = math.ceil(len(rows) / config.trainer.batch_size)
    total_steps = config.trainer.epochs * math.ceil(batches_per_epoch / accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_scale(step, total=total_steps, warmup=config.trainer.warmup_steps, schedule=config.trainer.scheduler_type),
    )
    global_step = 0
    start_epoch = 0
    state_path = resume_root / "trainer_state.pt" if resume_root is not None and resume_root.is_dir() else None
    if state_path is not None and state_path.is_file():
        state = torch.load(state_path, map_location=device, weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = int(state.get("global_step", 0))
        start_epoch = int(state.get("epoch", 0))
        log_event("info", "resume", f"Resumed Music 3 AR optimizer at epoch {start_epoch} step {global_step}.", {"path": str(resume_root)})
    language_model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, config.trainer.epochs):
        epoch_losses: list[float] = []
        paired_rows = list(zip(rows, token_rows))
        for batch_index in range(batches_per_epoch):
            batch = paired_rows[batch_index * config.trainer.batch_size:(batch_index + 1) * config.trainer.batch_size]
            component_losses = [
                teacher_forced_losses(
                    language_model, decoder, tokenizer, row["caption"], row["lyrics"], codes,
                    compute_local=music3.train_depth_decoder,
                )
                for row, codes in batch
            ]
            global_loss = torch.stack([item[0] for item in component_losses]).mean()
            local_loss = torch.stack([item[1] for item in component_losses]).mean()
            loss = global_loss + (local_loss if music3.train_depth_decoder else 0)
            (loss / accumulation).backward()
            epoch_losses.extend(float((global_item + (local_item if music3.train_depth_decoder else 0)).detach()) for global_item, local_item in component_losses)
            flush = (batch_index + 1) % accumulation == 0 or batch_index + 1 == batches_per_epoch
            if flush:
                torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                update_metrics(global_step, total_steps, {"loss": epoch_losses[-1], "global_ar_loss": float(global_loss.detach()), "local_rvq_loss": float(local_loss.detach()), "learning_rate": float(scheduler.get_last_lr()[0]), "epoch": float(epoch + 1)})
        log_event("info", "epoch", f"Music 3 AR epoch {epoch + 1}/{config.trainer.epochs}: loss={sum(epoch_losses) / len(epoch_losses):.6f}", None)
        if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
            _save_ar_bundle(language_model, decoder, run_dir / "checkpoints" / f"epoch-{epoch + 1:04d}", config, native_spec, depth_spec, _trainer_state(optimizer, scheduler, epoch + 1, global_step))
    output = run_dir / "final_adapter"
    _save_ar_bundle(language_model, decoder, output, config, native_spec, depth_spec, _trainer_state(optimizer, scheduler, config.trainer.epochs, global_step))
    log_event("info", "complete", "MiniMax Music 3 autoregressive LoRA training complete.", {"final_adapter": str(output)})
    return output


def _trainer_state(optimizer, scheduler, epoch: int, global_step: int) -> dict[str, Any]:
    return {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "global_step": global_step}


def _save_ar_bundle(language_model, decoder, output: Path, config: RunConfig, ar_spec: dict[str, Any], depth_spec: dict[str, Any] | None, trainer_state: dict[str, Any]) -> None:
    del config  # Component specs may intentionally differ from the current run's LoRA defaults.
    output.mkdir(parents=True, exist_ok=True)
    save_adapter(
        language_model, output / "ar", rank=ar_spec["rank"], alpha=ar_spec["alpha"],
        dropout=ar_spec["dropout"], target_modules=ar_spec["target_modules"],
    )
    components = ["ar"]
    if depth_spec is not None:
        save_adapter(
            decoder, output / "depth", rank=depth_spec["rank"], alpha=depth_spec["alpha"],
            dropout=depth_spec["dropout"], target_modules=depth_spec["target_modules"],
        )
        components.append("depth")
    torch.save(trainer_state, output / "trainer_state.pt")
    (output / "adapter_bundle.json").write_text(json.dumps({"backend": "minimax_music3", "format_version": 1, "components": components}, indent=2) + "\n", encoding="utf-8")
