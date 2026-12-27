"""LoRA training and token-domain inference for the released LaDA-Band 1B contract."""

from __future__ import annotations

import json
import math
import random
import gc
import os
import shutil
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.training.lada_band_data import collate, load_tensor, load_token_ids, prepare_row, read_rows, window_item
from arrietty.training.lada_band_moa import inject_lada_band_moa, moa_state_dict
from arrietty.training.lada_band_runtime import (
    MOA_ADAPTER_FORMAT,
    inject_lora,
    load_predictor,
    masked_ce_rtd_loss,
    official_masked_ce_loss,
    sample_accompaniment,
    sample_training_mask,
    sample_official_training_mask,
)
from arrietty.training.lora_utils import json_ready
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.lada_band_audio import audio_preflight, check_cancelled, codec_call, file_hash, prepare_training_rows

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _precision(config: RunConfig, device: Any) -> Any:
    import torch

    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.trainer.precision in {"bf16", "bfloat16"} else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _batch_loss(model: Any, batch: dict[str, Any], rtd_weight: float, progress: Any, *,
                objective_preset: str = "legacy") -> tuple[Any, Any, Any]:
    import torch

    vocal, target, valid = batch["vocal_ids"], batch["accompaniment_ids"], batch["valid"]
    masked = (sample_official_training_mask(valid, progress) if objective_preset == "official"
              else sample_training_mask(valid, progress))
    if objective_preset == "legacy":
        # A zero-mask Bernoulli draw is possible for very short sequences.
        for row in range(masked.shape[0]):
            if valid[row].any() and not masked[row].any():
                masked[row, valid[row].nonzero()[0]] = True
    elif not masked.any():
        raise ConfigError("LaDA-Band official masking needs at least one token after the preserved first token")
    corrupted = torch.where(masked, torch.full_like(target, 16_384), target)
    logits = model(vocal, corrupted, valid, batch["prefix"], batch["prefix_mask"])
    prefix_len = 0 if batch["prefix"] is None else batch["prefix"].shape[1]
    token_logits = logits[:, prefix_len:]
    if objective_preset == "official":
        return official_masked_ce_loss(token_logits, target, masked)
    sampled = token_logits.detach().argmax(dim=-1)
    replaced = torch.where(masked, sampled, target)
    with torch.no_grad():
        _, hidden = model(vocal, replaced, valid, batch["prefix"], batch["prefix_mask"], return_hidden=True)
    hidden = hidden[:, prefix_len:].detach()
    rtd_logits = model.compute_rtd_logits(hidden)
    rtd_labels = (replaced != target) & valid
    return masked_ce_rtd_loss(token_logits, target, masked, rtd_logits, rtd_labels, valid, rtd_weight=rtd_weight)


def apply_condition_dropout(prefix: Any, probability: float, generator: Any) -> Any:
    import torch

    if probability <= 0:
        return prefix
    if probability >= 1:
        return torch.zeros_like(prefix)
    dropped = torch.rand(prefix.shape[:2], device=prefix.device, generator=generator) < probability
    return prefix.masked_fill(dropped.unsqueeze(-1), 0)


def _accumulation_group_size(batch_index: int, total_batches: int, accumulation: int) -> int:
    """Scale a short final accumulation group by its actual batch count."""
    first = ((batch_index - 1) // accumulation) * accumulation + 1
    return min(accumulation, total_batches - first + 1)


def train_lada_band_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn,
                         cancel_requested: Callable[[], bool] | None = None) -> None:
    import torch

    from functools import cache as memoize

    from arrietty.training.encoder_cache import EncoderCache, file_identity
    from arrietty.training.lada_band_audio import preflight_pairs

    device = torch.device(config.trainer.device)
    section = config.lada_band
    sources = read_rows(config)
    cache = None

    @memoize
    def preflight():
        return preflight_pairs(config, sources, cancel_requested)

    def prepare(items):
        return prepare_training_rows(config, items, run_dir=run_dir, cancel_requested=cancel_requested,
                                     preflight=preflight)

    def source_key(row):
        check_cancelled(cancel_requested)
        return {k: file_identity(v) if k.endswith("_path") and v else v for k, v in row.items()}

    if config.trainer.precompute_conditioning_embeddings:
        cache = EncoderCache(
            config, sources, lambda row: prepare_row(prepare([row])[0]), lambda: None, log_event,
            device=device, section=section, rate=48000, duration=section.duration_seconds, key=source_key,
        )
        rows = cache.cpu_rows()
    else:
        rows = [prepare_row(row) for row in prepare(sources)]
    check_cancelled(cancel_requested)
    model = load_predictor(config).to(device)
    if section.adapter_kind == "moa":
        if section.objective_preset != "official":
            raise ConfigError("LaDA-Band MoA training requires objective_preset=official")
        target_modules = tuple(item.strip() for item in section.moa_target_modules.split(",") if item.strip())
        resolved_modules = inject_lada_band_moa(
            model,
            rank=section.moa_rank,
            num_experts=section.moa_num_experts,
            alpha=section.moa_alpha,
            dropout=section.moa_dropout,
            router_temperature=section.moa_router_temperature,
            target_modules=target_modules,
            layers=section.moa_layers or None,
            last_n_layers=section.moa_last_n_layers,
        )
        peft = None
    else:
        resolved_modules = []
        peft = inject_lora(model, config)
    model.train()
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: tuple(model.lm.layers)):
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config, betas=(0.9, 0.999), eps=1e-08)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        batches = math.ceil(len(rows) / batch_size)
        total_steps = max(1, config.trainer.epochs * math.ceil(batches / accumulation))
        scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
                                       scheduler_type=config.trainer.scheduler_type)
        generator = torch.quasirandom.SobolEngine(1, scramble=True, seed=8)
        condition_generator = torch.Generator(device=device).manual_seed(config.eval.seed)
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            epoch_rng = random.Random(config.eval.seed + epoch)
            epoch_rng.shuffle(rows)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for index, start in enumerate(range(0, len(rows), batch_size), 1):
                check_cancelled(cancel_requested)
                selected = [window_item(item, config.lada_band.duration_seconds, epoch_rng)
                            for item in rows[start:start + batch_size]]
                batch = collate(selected, device)
                batch["prefix"] = apply_condition_dropout(batch["prefix"], config.lada_band.condition_dropout, condition_generator)
                progress = generator.draw(batch["vocal_ids"].shape[0], dtype=torch.float32)[:, 0].to(device)
                with _precision(config, device):
                    loss, ce, rtd = _batch_loss(
                        model, batch, config.lada_band.rtd_weight, progress,
                        objective_preset=config.lada_band.objective_preset,
                    )
                    scaled = loss / _accumulation_group_size(index, batches, accumulation)
                if not torch.isfinite(loss):
                    raise ConfigError(f"LaDA-Band loss is not finite at epoch {epoch}")
                scaled.backward()
                losses.append(float(loss.detach()))
                if index % accumulation == 0 or start + batch_size >= len(rows):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "ce_loss": float(ce.detach()),
                                                       "rtd_loss": float(rtd.detach()), "epoch": float(epoch)})
            log_event("info", "epoch", f"LaDA-Band epoch {epoch}/{config.trainer.epochs}: loss={sum(losses) / len(losses):.6f}", None)
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                _save_training_adapter(model, peft, run_dir / "checkpoints" / f"epoch-{epoch:04d}", section, resolved_modules)
    if cache:
        cache.finish()
    _save_training_adapter(model, peft, run_dir / "final_adapter", section, resolved_modules)


def _save_training_adapter(model: Any, peft: Any, path: Path, section: Any, resolved_modules: list[str]) -> None:
    if section.adapter_kind == "moa":
        save_moa_adapter(model, path, section, resolved_modules)
    else:
        save_adapter(model, peft, path)


def save_adapter(model: Any, peft: Any, path: Path) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(model).items()}
    state.update({f"rtd_head.{key}": value.detach().cpu().contiguous() for key, value in model.rtd_head.state_dict().items()})
    save_file(state, path / "adapter_model.safetensors")
    payload = {"format": "arrietty-lada-band-lora-v1", "variant": "lada-band-1b", "peft": json_ready(peft.to_dict()),
               "targets": "last four Llama layers: q_proj, v_proj, o_proj", "rank": 4,
               "trainable": "172032 LoRA parameters plus the 2049-parameter RTD head"}
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_moa_adapter(model: Any, path: Path, section: Any, resolved_modules: list[str]) -> None:
    """Save only MoA parameters plus an exact, loader-stable injection recipe."""
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    save_file(moa_state_dict(model), path / "adapter_model.safetensors")
    targets = [item.strip() for item in section.moa_target_modules.split(",") if item.strip()]
    payload = {
        "format": MOA_ADAPTER_FORMAT,
        "variant": "lada-band-1b",
        "moa": {
            "rank": section.moa_rank,
            "num_experts": section.moa_num_experts,
            "alpha": section.moa_alpha,
            "dropout": section.moa_dropout,
            "router_temperature": section.moa_router_temperature,
            "target_modules": targets,
            "layers": list(section.moa_layers) if section.moa_layers else None,
            "last_n_layers": section.moa_last_n_layers,
            "resolved_modules": list(resolved_modules),
        },
    }
    (path / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _prefixes(config: RunConfig, device: Any) -> tuple[Any | None, Any | None]:
    import torch

    section = config.lada_band
    paths = {"text": section.text_embedding_path, "reference": section.reference_embedding_path}
    order = ("reference", "text") if section.prefix_order == "release" else ("text", "reference")
    values = [torch.zeros(1, 768) if paths[name] is None else load_tensor(paths[name]).float().reshape(1, 768)
              for name in order]
    if any(not torch.isfinite(value).all() for value in values):
        raise ConfigError("LaDA-Band conditioning embeddings must contain finite values")
    prefix = torch.cat(values, dim=0).unsqueeze(0).to(device)
    return prefix, torch.ones((1, prefix.shape[1]), dtype=torch.bool, device=device)


def _generate_tokens(config: RunConfig, vocal_path: Path,
                     cancel_requested: Callable[[], bool] | None) -> Any:
    import torch

    section = config.lada_band
    vocal = load_token_ids(vocal_path, where="LaDA-Band generation vocal").reshape(1, -1)
    vocal = vocal[:, : max(1, int(section.duration_seconds * 25.0) + 1)]
    device = torch.device(config.trainer.device)
    # Validate actual embeddings before allocating the full predictor.
    prefixes, prefix_mask = _prefixes(config, device)
    check_cancelled(cancel_requested)
    adapter = config.eval.adapter_path
    model = freeze_loaded_model(load_predictor(config, adapter).to(device).eval())
    vocal = vocal.to(device)
    valid = torch.ones_like(vocal, dtype=torch.bool)
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with optimize_loaded_model(model, config, device=device, blocks=lambda: tuple(model.lm.layers), mode="generate"), torch.no_grad(), _precision(config, device):
        accompaniment = sample_accompaniment(
            model, vocal, valid, prefixes, prefix_mask, steps=section.sampling_steps, top_k=section.top_k,
            top_p=section.top_p, temperature=section.temperature, mask_temperature=section.mask_temperature,
            generator=generator,
        )
    check_cancelled(cancel_requested)
    return accompaniment[0].detach().cpu().numpy().astype("int64")


def generate_lada_band(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn,
                       cancel_requested: Callable[[], bool] | None = None) -> None:
    import numpy as np
    import torch

    section = config.lada_band
    if (section.vocal_path is None) == (section.vocal_tokens_path is None):
        raise ConfigError("LaDA-Band requires exactly one raw vocal or vocal token input")
    if (config.eval.style_prompt.strip() or config.eval.lyrics.strip()) and section.text_embedding_path is None:
        raise ConfigError("LaDA-Band nonempty text requires actual CLaMP3 text embeddings")
    if section.output_mode not in {"audio", "tokens"}:
        raise ConfigError("LaDA-Band output_mode must be audio or tokens")
    suffix = ".wav" if section.output_mode == "audio" else ".npy"
    output = config.eval.audio_output or run_dir
    output = (output if output.suffix else output / f"lada_band_accompaniment{suffix}").resolve()
    if output.suffix.lower() != suffix:
        raise ConfigError(f"LaDA-Band output_mode={section.output_mode} requires eval.audio_output ending in {suffix}")
    if output.exists():
        raise ConfigError(f"LaDA-Band refuses to overwrite an existing output: {output}")
    work = run_dir.resolve() / "lada-audio" / uuid.uuid4().hex
    work.mkdir(parents=True, exist_ok=False)
    vocal_path = section.vocal_tokens_path
    source_samples = round(section.duration_seconds * 48000)
    input_evidence = None
    if section.vocal_path is not None:
        input_evidence = audio_preflight(section.vocal_path, cancel_requested)
        receipt = codec_call(config, "encode-vocal", {"input": str(section.vocal_path)}, work / "encode", cancel_requested)
        if file_hash(section.vocal_path) != input_evidence["sha256"]:
            raise ConfigError("LaDA-Band vocal changed during encoding")
        vocal_path = Path(receipt["result"]["outputs"]["output"])
        source_samples = min(source_samples, receipt["result"]["source_samples"])
        (work / "input.json").write_text(json.dumps({"input": input_evidence, "codec": receipt}, indent=2), encoding="utf-8")
    if section.output_mode == "audio":
        from arrietty.configs.lada_band import require_lada_codec

        require_lada_codec(section)
        available = load_token_ids(vocal_path, where="LaDA-Band generation vocal").numel()
        if min(available, int(section.duration_seconds * 25) + 1) * 1920 < source_samples:
            raise ConfigError("LaDA-Band vocal tokens cannot cover requested audio duration")
    # Returning only CPU NumPy data ends every predictor tensor/model lifetime.
    try:
        accompaniment = _generate_tokens(config, vocal_path, cancel_requested)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    check_cancelled(cancel_requested)
    token_path = output if section.output_mode == "tokens" else work / "accompaniment.npy"
    token_path.parent.mkdir(parents=True, exist_ok=True)
    with token_path.open("xb") as handle:
        np.save(handle, accompaniment, allow_pickle=False)
    payload = {"path": str(token_path), "tokens": int(accompaniment.size), "token_rate": 25.0,
               "sampling_steps": section.sampling_steps, "prefix_order": section.prefix_order,
               "vocal_input": str(section.vocal_path or section.vocal_tokens_path), "input_provenance": config.eval.prompt_id,
               "adapter_path": str(config.eval.adapter_path) if config.eval.adapter_path else None}
    if section.output_mode == "audio":
        receipt = codec_call(config, "decode-tokens", {"tokens": str(token_path), "source_samples": source_samples,
                             "steps": section.decoder_steps, "seed": section.decoder_seed}, work / "decode", cancel_requested)
        check_cancelled(cancel_requested)
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_name(f".{output.name}.{uuid.uuid4().hex}.pending")
        with Path(receipt["result"]["outputs"]["output"]).open("rb") as source, pending.open("xb") as target:
            shutil.copyfileobj(source, target)
        if file_hash(pending) != file_hash(Path(receipt["result"]["outputs"]["output"])):
            raise ConfigError("LaDA-Band decoded WAV copy failed hash verification")
        check_cancelled(cancel_requested)
        # Exclusive atomic publication; the retained sibling is failure evidence.
        os.link(pending, output)
        payload.update({"path": str(output), "tokens_path": str(token_path), "sample_rate": 48000, "channels": 2,
                        "duration_seconds": source_samples / 48000, "decoder_seed": section.decoder_seed,
                        "decoder_steps": section.decoder_steps})
        message = "LaDA-Band generated accompaniment decoded to WAV."
    else:
        message = "LaDA-Band accompaniment tokens generated."
    (work / "complete.json").write_text(json.dumps({"sample": payload, "token_sha256": file_hash(token_path),
                                                    "output_sha256": file_hash(output),
                                                    "codec": receipt if section.output_mode == "audio" else None}, indent=2), encoding="utf-8")
    log_event("info", "sample", message, payload)
    update_metrics(1, 1, {"tokens": float(accompaniment.size)})


__all__ = ["apply_condition_dropout", "generate_lada_band", "save_adapter", "save_moa_adapter", "train_lada_band_lora"]
