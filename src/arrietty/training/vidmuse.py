"""Native VidMuse LoRA training and video-conditioned generation."""

from __future__ import annotations

import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.precompute_store import PrecomputeStore, precompute_requested, source_signature
from arrietty.training.vidmuse_data import read_video_conditions, read_vidmuse_rows
from arrietty.training.vidmuse_runtime import inject_lora, load_vidmuse, save_adapter

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def vidmuse_cross_entropy(logits: Any, targets: Any, mask: Any) -> Any:
    """Official AudioCraft objective: mean masked CE over EnCodec codebooks."""
    import torch

    if logits.shape[:-1] != targets.shape or mask.shape != targets.shape:
        raise ValueError("VidMuse logits, targets and mask shapes do not align")
    losses = []
    for index in range(targets.shape[1]):
        selected = mask[:, index].reshape(-1)
        losses.append(torch.nn.functional.cross_entropy(
            logits[:, index].reshape(-1, logits.shape[-1])[selected],
            targets[:, index].reshape(-1)[selected],
        ))
    return torch.stack(losses).mean()


def train_vidmuse_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    rows = read_vidmuse_rows(config)
    device = torch.device(config.trainer.device)
    model = load_vidmuse(config)
    model.to(device, dtype=_runtime_dtype(config.trainer.precision, device))
    peft = inject_lora(config, model.lm)
    if config.trainer.gradient_checkpointing:
        model.lm.transformer.checkpointing = "torch"
        model.lm.transformer._arrietty_gc_installed = True
    model.lm.train(); model.compression_model.eval()
    training_rows: list[dict[str, Any]] = _build_cache(config, model, rows, device) or rows
    if precompute_requested(config) and config.trainer.offload_after_precompute:
        if config.trainer.precompute_vae_latents:
            model.compression_model.to("cpu")
        if config.trainer.precompute_conditioning_embeddings:
            model.lm.visual_encoder_model.to("cpu")
        torch = __import__("torch")
        if str(config.trainer.device).startswith("cuda"):
            torch.cuda.empty_cache()
    parameters = [parameter for parameter in model.lm.parameters() if parameter.requires_grad]
    if not parameters:
        raise ConfigError("VidMuse LoRA selected no trainable modules")
    with optimize_loaded_model(model.lm.transformer, config, device=device, log_event=log_event,
                               blocks=model.lm.transformer.layers):
        optimizer = torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay,
                                      betas=(0.9, 0.95))
        batches = math.ceil(len(training_rows) / config.trainer.batch_size)
        total_steps = max(1, config.trainer.epochs * math.ceil(batches / config.trainer.gradient_accumulation))
        scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
                                       scheduler_type=config.trainer.scheduler_type)
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            random.shuffle(training_rows); losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for index, start in enumerate(range(0, len(training_rows), config.trainer.batch_size), 1):
                chunk = training_rows[start:start + config.trainer.batch_size]
                with _precision(config, device):
                    loss = torch.stack([_sample_loss(config, model, row, device) for row in chunk]).mean()
                    scaled = loss / config.trainer.gradient_accumulation
                scaled.backward(); losses.append(float(loss.detach()))
                if index % config.trainer.gradient_accumulation == 0 or start + len(chunk) == len(training_rows):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    update_metrics(step, total_steps, {"loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
            mean = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"VidMuse epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                save_adapter(config, model.lm, peft, run_dir / "checkpoints" / f"epoch-{epoch:04d}")
        save_adapter(config, model.lm, peft, run_dir / "final_adapter")


def generate_vidmuse(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    import torchaudio

    if config.vidmuse.video_path is None:
        raise ConfigError("VidMuse generation requires vidmuse.video_path")
    duration = config.vidmuse.duration_seconds
    local, global_frames = read_video_conditions(
        config.vidmuse.video_path, seek_seconds=0, duration_seconds=duration, fps=config.vidmuse.fps,
        global_frames=config.vidmuse.global_frames,
    )
    # Reject an unreadable user video before loading the multi-gigabyte model.
    model = load_vidmuse(config, config.eval.adapter_path)
    device = torch.device(config.trainer.device)
    model.to(device, dtype=_runtime_dtype(config.trainer.precision, device)); model.lm.eval()
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.lm.transformer.requires_grad_(False)
    with optimize_loaded_model(model.lm.transformer, config, device=device, log_event=log_event, mode="infer",
                               blocks=model.lm.transformer.layers), torch.no_grad(), _precision(config, device):
        tokens = _generate_long_tokens(config, model, local.unsqueeze(0).to(device), global_frames.unsqueeze(0).to(device))
        audio = model.compression_model.decode(tokens, None)
    requested = max(1, round(duration * model.sample_rate)); audio = audio[..., :requested]
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "vidmuse.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(output, audio[0].detach().float().cpu(), model.sample_rate)
    log_event("info", "sample", "VidMuse music generated from video.", {"path": str(output)})
    update_metrics(1, 1, {"duration_seconds": float(config.vidmuse.duration_seconds)})


def _generate_long_tokens(config: RunConfig, model: Any, local: Any, global_frames: Any) -> Any:
    import torch

    values = (config.vidmuse.duration_seconds, config.vidmuse.window_seconds,
              config.vidmuse.extend_stride_seconds, config.vidmuse.fps, model.frame_rate)
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ConfigError("VidMuse duration, rates, window and stride must be finite and positive")
    if config.vidmuse.extend_stride_seconds >= config.vidmuse.window_seconds:
        raise ConfigError("VidMuse stride must be shorter than its generation window")
    total = max(1, int(config.vidmuse.duration_seconds * model.frame_rate))
    maximum = int(config.vidmuse.window_seconds * model.frame_rate)
    stride = int(config.vidmuse.extend_stride_seconds * model.frame_rate)
    if min(maximum, stride) < 1:
        raise ConfigError("VidMuse window and stride must each represent at least one audio token at the model frame rate")

    # Video decoding pads short videos to the requested rounded frame count.
    # A final fractional audio window can require one more frame after rounding.
    expected_frames = max(1, round(config.vidmuse.duration_seconds * config.vidmuse.fps))
    required_frames = math.ceil(total / model.frame_rate * config.vidmuse.fps)
    if local.shape[2] < expected_frames or local.shape[2] == 0:
        raise ConfigError("VidMuse local video conditioning is shorter than the requested duration")
    if required_frames > local.shape[2]:
        if required_frames - local.shape[2] != 1:
            raise ConfigError("VidMuse local video conditioning is shorter than the required frame count")
        local = torch.cat((local, local[:, :, -1:]), dim=2)
    offset = 0; prompt = None; pieces = []
    while offset + (0 if prompt is None else prompt.shape[-1]) < total:
        chunk_tokens = min(maximum, total - offset)
        chunk_frames = max(1, math.ceil(chunk_tokens / model.frame_rate * config.vidmuse.fps))
        local_start = int(offset / model.frame_rate * config.vidmuse.fps)
        chunk_local = local[:, :, local_start:local_start + chunk_frames]
        generated = model.lm.generate(
            prompt, [chunk_local, global_frames], max_gen_len=chunk_tokens,
            use_sampling=True, temp=config.vidmuse.temperature, top_k=config.vidmuse.top_k,
            top_p=config.vidmuse.top_p, cfg_coef=config.vidmuse.guidance_scale,
        )
        pieces.append(generated if prompt is None else generated[:, :, prompt.shape[-1]:])
        if offset + generated.shape[-1] >= total:
            break
        prompt = generated[:, :, stride:]
        offset += stride
    return torch.cat(pieces, dim=-1)[..., :total]


def _sample_loss(config: RunConfig, model: Any, row: dict[str, Any], device: Any) -> Any:
    import torch

    codes = row.get("codes")
    if codes is None:
        audio = _load_audio(Path(row["audio_path"]), model.sample_rate, config.vidmuse.window_seconds, device)
        with torch.no_grad():
            codes, scale = model.compression_model.encode(audio)
        if scale is not None:
            raise ConfigError("VidMuse expects unscaled EnCodec tokens")
    else:
        codes = codes.to(device)
    video_emb = row.get("video_emb")
    if video_emb is None:
        local, global_frames = read_video_conditions(Path(row["video_path"]), seek_seconds=0,
            duration_seconds=config.vidmuse.window_seconds, fps=config.vidmuse.fps, global_frames=config.vidmuse.global_frames)
        conditions = [local.unsqueeze(0).to(device), global_frames.unsqueeze(0).to(device)]
        output = model.lm.compute_predictions(codes, [], conditions)
    else:
        # Decoder-only cache: preserve exact LST/CLIP/fusion output and avoid re-encoding frames.
        output = _predictions_with_video_embedding(model.lm, codes, video_emb.to(device))
    return vidmuse_cross_entropy(output.logits, codes, output.mask)


def _predictions_with_video_embedding(lm: Any, codes: Any, video_emb: Any) -> Any:
    pattern = lm.pattern_provider.get_pattern(codes.shape[-1])
    sequence, _indexes, _mask = pattern.build_pattern_sequence(codes.contiguous(), lm.special_token_id, keep_only_valid_steps=True)
    logits = lm(sequence, [], [], precomputed_video_emb=video_emb).permute(0, 3, 1, 2)
    logits, _indexes, mask = pattern.revert_pattern_logits(logits, float("nan"), keep_only_valid_steps=True)
    logits = logits.permute(0, 2, 3, 1)
    mask = mask[None].expand(codes.shape[0], -1, -1)
    return type("VidMuseOutput", (), {"logits": logits, "mask": mask})()


def _build_cache(config: RunConfig, model: Any, rows: list[dict[str, str]], device: Any) -> list[dict[str, Any]] | None:
    import torch

    if not precompute_requested(config):
        return None
    store = PrecomputeStore(config, "vidmuse_encoded")
    output = []
    for row in rows:
        identity = {"variant": config.trainer.model_variant, "audio": source_signature(Path(row["audio_path"])),
                    "video": source_signature(Path(row["video_path"])), "fps": config.vidmuse.fps,
                    "global_frames": config.vidmuse.global_frames, "scope": config.vidmuse.adaptation_scope}
        def build(row: dict[str, str] = row) -> dict[str, Any]:
            item: dict[str, Any] = dict(row)
            if config.trainer.precompute_vae_latents:
                audio = _load_audio(Path(row["audio_path"]), model.sample_rate, config.vidmuse.window_seconds, device)
                with torch.no_grad():
                    item["codes"], scale = model.compression_model.encode(audio)
                if scale is not None:
                    raise ConfigError("VidMuse expects unscaled EnCodec tokens")
                item["codes"] = item["codes"].cpu()
            if config.trainer.precompute_conditioning_embeddings:
                local, global_frames = read_video_conditions(Path(row["video_path"]), seek_seconds=0,
                    duration_seconds=config.vidmuse.window_seconds, fps=config.vidmuse.fps, global_frames=config.vidmuse.global_frames)
                with torch.no_grad():
                    item["video_emb"] = model.lm.compute_video_emb(
                        [local.unsqueeze(0).to(device), global_frames.unsqueeze(0).to(device)], device=device,
                    ).cpu()
            return item
        cached, _reused = store.get(identity, build); output.append(cached)
    return output


def _load_audio(path: Path, sample_rate: int, seconds: float, device: Any) -> Any:
    import torch
    import torchaudio

    waveform, rate = torchaudio.load(path)
    if rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, rate, sample_rate)
    waveform = waveform.mean(0, keepdim=True)
    length = int(seconds * sample_rate); waveform = waveform[..., :length]
    if waveform.shape[-1] < length:
        waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[-1]))
    return waveform.unsqueeze(0).to(device)


def _precision(config: RunConfig, device: Any) -> Any:
    import torch

    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)


def _runtime_dtype(precision: str, device: Any) -> Any | None:
    """Cast the frozen base on CUDA; keep CPU tensors in full precision."""
    import torch

    if device.type != "cuda" or precision == "fp32":
        return None
    return torch.bfloat16 if precision == "bf16" else torch.float16
