from __future__ import annotations

from arrietty.training import music_flow
from arrietty.training.music_guidance import projected_sampler

import csv
import math
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.diffrhythm_runtime import inject_lora, load_diffrhythm, save_adapter, source_context
from arrietty.training.diffrhythm_cache import build_diffrhythm_cache, tensors_to
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lr_schedule import build_lr_scheduler

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def train_diffrhythm_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    pairs = music_flow.pairs_for(config)
    rows = (music_flow.pair_items(pairs, lambda path, p: {
        "audio_path": str(path), "lyrics": p.lyrics or "instrumental", "style": p.prompt,
    }) if pairs else _rows(config))
    cfm, tokenizer, muq, vae = load_diffrhythm(config)
    _set_cfm_precision(cfm, config.trainer.precision)
    device = torch.device(config.trainer.device)
    encoder_device = torch.device("cpu") if config.trainer.offload_encoder else device
    for module in (cfm, vae): module.to(device)
    muq.to(encoder_device)
    cfm.train(); muq.eval(); vae.eval()
    if getattr(config.lora, "fisher_ppx_enabled", False) and not config.lora.fisher_rank_map:
        peft = music_flow.inject_native(
            config, cfm.transformer, fisher_batches=rows[:4],
            fisher_loss_fn=lambda _, row: _training_loss(config, cfm, tokenizer, muq, vae, row, device),
        )
    else:
        peft = inject_lora(config, cfm.transformer)
    flow = music_flow.FlowTraining(config, cfm.transformer, config.diffrhythm)
    with optimize_loaded_model(cfm.transformer, config, device=device, log_event=log_event):
        cached = build_diffrhythm_cache(
            config, rows, lambda row: _training_inputs(config, tokenizer, muq, vae, row, device, for_cache=True),
        )
        training_rows: list[Any] = cached if cached is not None else rows
        if pairs:
            training_rows = list(zip(training_rows[:len(pairs)], training_rows[len(pairs):], pairs, strict=True))
        if cached is not None and config.trainer.offload_after_precompute:
            if config.trainer.precompute_vae_latents: vae.to("cpu")
            if config.trainer.precompute_conditioning_embeddings: muq.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        parameters = [parameter for parameter in cfm.transformer.parameters() if parameter.requires_grad]
        if not parameters: raise ConfigError("DiffRhythm LoRA selected no trainable modules")
        optimizer = music_flow.optimizer(cfm.transformer, config)
        batches = math.ceil(len(training_rows) / config.trainer.batch_size)
        total = max(1, config.trainer.epochs * math.ceil(batches / config.trainer.gradient_accumulation))
        scheduler = build_lr_scheduler(optimizer, total_steps=total, warmup_steps=config.trainer.warmup_steps,
                                       scheduler_type=config.trainer.scheduler_type)
        step = 0
        for epoch in range(1, config.trainer.epochs + 1):
            random.shuffle(training_rows); losses: list[float] = []; optimizer.zero_grad(set_to_none=True)
            for index, start in enumerate(range(0, len(training_rows), config.trainer.batch_size), 1):
                chunk = training_rows[start:start + config.trainer.batch_size]
                with _precision(config, device):
                    if flow.custom_loss:
                        weights = [entry[2].weight for entry in chunk] if pairs else None
                        batch = [entry[i] for i in (0, 1) for entry in chunk] if pairs else chunk
                        inputs = [_flow_input(config, cfm, tokenizer, muq, vae, row, device) for row in batch]
                        loss = music_flow.rhythm_loss(flow, inputs, _velocity, weights=weights)
                    else:
                        loss = torch.stack([_training_loss(config, cfm, tokenizer, muq, vae, row, device) for row in chunk]).mean()
                (loss / config.trainer.gradient_accumulation).backward(); losses.append(float(loss.detach()))
                if index % config.trainer.gradient_accumulation == 0 or start + len(chunk) == len(training_rows):
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); step += 1
                    update_metrics(step, total, {**flow.step(), "loss": losses[-1], "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
            mean = sum(losses) / max(1, len(losses)); log_event("info", "epoch", f"DiffRhythm epoch {epoch}: loss={mean:.6f}", {"loss": mean})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                save_adapter(config, cfm.transformer, peft, run_dir / "checkpoints" / f"epoch-{epoch:04d}")
        flow.finalize()
        save_adapter(config, cfm.transformer, peft, run_dir / "final_adapter")


def generate_diffrhythm(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    cfm, tokenizer, muq, vae = load_diffrhythm(config, config.eval.adapter_path)
    device = torch.device(config.trainer.device)
    _set_cfm_precision(cfm, config.trainer.precision)
    encoder_device = torch.device("cpu") if config.trainer.offload_encoder else device
    for module in (cfm, vae): module.to(device).eval()
    muq.to(encoder_device).eval()
    max_frames = 6144 if config.trainer.model_variant.endswith("full") else 2048
    lyrics = _normalize_lyrics(
        config.eval.lyrics or "instrumental", config.diffrhythm.duration_seconds,
        base_variant=max_frames == 2048,
    )
    style_text = config.eval.style_prompt or "instrumental music"
    style_audio = config.eval.reference_audio
    if style_audio is None and config.eval.style_prompt:
        legacy = Path(config.eval.style_prompt)
        if legacy.is_file():
            style_audio = legacy
    assert config.trainer.vendor_repo is not None
    with source_context(config.trainer.vendor_repo):
        from infer.infer_utils import decode_audio, get_lrc_token, get_negative_style_prompt, get_style_prompt
        text, start, duration, song_duration = get_lrc_token(max_frames, lyrics, tokenizer, config.diffrhythm.duration_seconds, device)
        model_dtype = next(cfm.parameters()).dtype
        style = (get_style_prompt(muq, wav_path=str(style_audio)).to(device=device, dtype=model_dtype)
                 if style_audio is not None else
                 get_style_prompt(muq, prompt=style_text).to(device=device, dtype=model_dtype))
        negative = get_negative_style_prompt(device).to(dtype=model_dtype)
        start = start.to(dtype=model_dtype)
        song_duration = song_duration.to(dtype=model_dtype)
        cond = torch.zeros(1, max_frames, 64, device=device, dtype=model_dtype)
        if config.trainer.quantization_mode != "none":
            cfm.transformer.requires_grad_(False)
        with (torch.no_grad(), music_flow.stack(cfm.transformer, config),
              projected_sampler(cfm.transformer, config.diffrhythm, "diffrhythm"), optimize_loaded_model(
            cfm.transformer, config, device=device, log_event=log_event, mode="infer",
        )):
            latents, _ = cfm.sample(cond=cond, text=text, duration=duration, style_prompt=style,
                max_duration=duration, song_duration=song_duration, negative_style_prompt=negative,
                steps=config.diffrhythm.sample_steps, cfg_strength=config.diffrhythm.guidance_scale,
                seed=config.eval.seed, start_time=start,
                latent_pred_segments=[(0, max_frames)], batch_infer_num=1)
            waveform = decode_audio(latents[0].float().transpose(1, 2), vae, chunked=config.diffrhythm.chunked_decode)[0]
            requested_samples = max(1, round(config.diffrhythm.duration_seconds * 44_100))
            waveform = waveform[..., :requested_samples]
            if waveform.shape[-1] < requested_samples:
                # Latent decode quantizes to whole 2048-sample frames; cover the
                # declared duration exactly with a silent tail.
                waveform = torch.nn.functional.pad(waveform, (0, requested_samples - waveform.shape[-1]))
    output = config.eval.audio_output or (run_dir / "generated.wav"); output = output if output.suffix else output / "diffrhythm.wav"
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(output, waveform, 44100, subtype="PCM_16")
    log_event("info", "sample", "DiffRhythm audio generated.", {"path": str(output)}); update_metrics(1, 1, {"output": str(output)})


def _flow_input(config, cfm, tokenizer, muq, vae, row, device):
    payload = tensors_to(row, device)
    if not {"target", "text", "style_prompt", "start_time"}.issubset(payload):
        payload.update(_training_inputs(config, tokenizer, muq, vae, payload, device))
    payload["target"] = payload["target"].to(next(cfm.parameters()).dtype)
    payload["transformer"] = cfm.transformer
    for key, probability in (("drop_audio_cond", cfm.audio_drop_prob), ("drop_text", cfm.lrc_drop_prob),
                             ("drop_prompt", cfm.style_drop_prob)):
        payload[key] = not music_flow.preference_training(config) and random.random() < probability
    return payload


def _velocity(row, noisy, time):
    target = row["target"]
    length = row["latent_length"]
    cond = target.clone()
    cond[:, :int(length)] = 0
    return row["transformer"](
        x=noisy, cond=cond, text=row["text"], time=time, style_prompt=row["style_prompt"].to(target),
        start_time=row["start_time"].to(target), duration=length.to(target) / target.shape[1],
        drop_audio_cond=row["drop_audio_cond"], drop_text=row["drop_text"], drop_prompt=row["drop_prompt"],
    )


def _training_loss(config: RunConfig, cfm: Any, tokenizer: Any, muq: Any, vae: Any, row: dict[str, str], device: Any) -> Any:
    import inspect
    payload = tensors_to(row, device)
    if not {"target", "text", "style_prompt", "start_time"}.issubset(payload):
        payload.update(_training_inputs(config, tokenizer, muq, vae, payload, device))
    model_dtype = next(cfm.parameters()).dtype
    forward_args = (payload["target"].to(dtype=model_dtype), payload["text"])
    forward_kwargs = {"style_prompt": payload["style_prompt"].to(dtype=model_dtype),
                      "lens": payload["latent_length"],
                      "start_time": payload["start_time"].to(dtype=model_dtype)}
    transformer = getattr(cfm, "transformer", None)
    forward = getattr(transformer, "forward", None)
    if forward is None or "duration" not in inspect.signature(forward).parameters:
        return cfm(*forward_args, **forward_kwargs)[0]
    # Upstream cfm.forward never plumbs `duration` to the DiT, but the
    # 6144-frame variant requires duration_time_embed(duration). Supply the
    # inference normalization (valid frames / max_frames) for each row.
    max_frames = getattr(cfm, "max_frames", None) or payload["target"].shape[1]
    duration = payload["latent_length"].to(dtype=model_dtype) / float(max_frames)
    original_forward = transformer.forward

    def _forward(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("duration", duration)
        return original_forward(*args, **kwargs)

    transformer.forward = _forward
    try:
        return cfm(*forward_args, **forward_kwargs)[0]
    finally:
        transformer.forward = original_forward


def _training_inputs(config: RunConfig, tokenizer: Any, muq: Any, vae: Any,
                     row: dict[str, str], device: Any, *, for_cache: bool = False) -> dict[str, Any]:
    import torch
    max_frames = 6144 if config.trainer.model_variant.endswith("full") else 2048
    payload: dict[str, Any] = dict(row)
    assert config.trainer.vendor_repo is not None
    with source_context(config.trainer.vendor_repo):
        from infer.infer_utils import encode_audio, get_lrc_token, get_style_prompt, normalize_audio, prepare_audio, vae_sample
        if (for_cache and config.trainer.precompute_vae_latents) or (not for_cache and "target" not in payload):
            import torchaudio
            waveform, rate = torchaudio.load(row["audio_path"])
            original_samples = waveform.shape[-1]
            waveform = prepare_audio(waveform, in_sr=rate, target_sr=44100, target_length=int(config.diffrhythm.duration_seconds * 44100), target_channels=2, device=device)
            waveform = normalize_audio(waveform, -6)
            # The upstream chunk encoder requires at least one full 128-frame
            # chunk and an input length divisible by the VAE stride.
            padding = (-waveform.shape[-1]) % 2048
            if padding:
                waveform = torch.nn.functional.pad(waveform, (0, padding))
            with torch.no_grad():
                encoded = encode_audio(waveform, vae, chunked=waveform.shape[-1] >= 128 * 2048)
                mean, scale = encoded.chunk(2, dim=1)
                target, _ = vae_sample(mean, scale); target = target.transpose(1, 2)
                payload["latent_length"] = torch.tensor(
                    [_valid_latent_length(
                        input_samples=original_samples, input_rate=rate,
                        encoded_frames=target.shape[1], duration_seconds=config.diffrhythm.duration_seconds,
                        max_frames=max_frames, audio_path=row["audio_path"],
                    )],
                    dtype=torch.long, device=device,
                )
                if target.shape[1] < max_frames: target = torch.nn.functional.pad(target, (0, 0, 0, max_frames - target.shape[1]))
                payload["target"] = target[:, :max_frames]
        missing_conditioning = not {"text", "style_prompt", "start_time"}.issubset(payload)
        if (for_cache and config.trainer.precompute_conditioning_embeddings) or (not for_cache and missing_conditioning):
            with torch.no_grad(): payload["style_prompt"] = get_style_prompt(muq, prompt=row["style"]).to(device)
            lyrics = _normalize_lyrics(
                row["lyrics"], config.diffrhythm.duration_seconds,
                base_variant=max_frames == 2048,
            )
            text, start, _duration, _song_duration = get_lrc_token(max_frames, lyrics, tokenizer, config.diffrhythm.duration_seconds, device)
            payload.update(text=text, start_time=start)
    # The DiT aligns text positions with the latent sequence, so short LRC
    # token spans must be zero-padded to max_frames like the target latents.
    if "text" in payload and payload["text"].shape[1] < max_frames:
        payload["text"] = torch.nn.functional.pad(payload["text"], (0, max_frames - payload["text"].shape[1]))
    return tensors_to(payload, "cpu") if for_cache else payload


def _rows(config: RunConfig) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv; assert manifest is not None
    rows = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), 1):
            raw = str(row.get("audio_path") or "").strip(); path = Path(raw) if Path(raw).is_absolute() else (manifest.parent / raw).resolve()
            lyrics = str(row.get(config.diffrhythm.lyrics_column) or "").strip(); style = str(row.get(config.diffrhythm.style_column) or "").strip()
            if not path.is_file() or not lyrics or not style: raise ConfigError(f"DiffRhythm row {index} needs audio, lyrics, and style")
            rows.append({"audio_path": str(path), "lyrics": lyrics, "style": style})
    if not rows: raise ConfigError("DiffRhythm manifest is empty")
    return rows


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32": return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)


_LRC_LINE = re.compile(r"^\[(\d{1,3}):(\d{1,2}(?:\.\d+)?)\]\s*(.*)$")
_TIMESTAMP_LIKE = re.compile(r"^\[[^\]]*:[^\]]*\]")


def _normalize_lyrics(lyrics: str, duration_seconds: float, *, base_variant: bool) -> str:
    """Produce the exact LRC shape consumed by the pinned upstream parser."""
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    if not lines:
        raise ConfigError("DiffRhythm lyrics must not be empty")
    matches = [_LRC_LINE.fullmatch(line) for line in lines]
    if any(_TIMESTAMP_LIKE.match(line) and match is None for line, match in zip(lines, matches)):
        raise ConfigError("DiffRhythm lyric timestamps must use numeric [MM:SS.xx] values")
    if any(matches) and not all(matches):
        raise ConfigError("DiffRhythm lyrics must use [MM:SS.xx] on every line, or no timestamps")
    if all(matches):
        normalized = []
        previous = -1
        for match in matches:
            assert match is not None
            seconds = float(match.group(2))
            if seconds >= 60:
                raise ConfigError("DiffRhythm lyric timestamp seconds must be less than 60")
            centiseconds = round((int(match.group(1)) * 60 + seconds) * 100)
            if centiseconds < previous:
                raise ConfigError("DiffRhythm lyric timestamps must be in chronological order")
            if centiseconds / 100 >= duration_seconds:
                raise ConfigError("DiffRhythm lyric timestamps must be earlier than duration_seconds")
            previous = centiseconds
            minutes, remainder = divmod(centiseconds, 6000)
            normalized.append(f"[{minutes:02d}:{remainder / 100:05.2f}] {match.group(3).strip()}")
    else:
        normalized = ["[00:00.00] " + " ".join(lines)]
    has_sentinel = bool(matches[-1] and matches[-1].group(3).strip() in {"", "."})
    if base_variant and has_sentinel:
        normalized[-1] = normalized[-1].split("]", 1)[0] + "] end"
    if base_variant and not has_sentinel:
        # The official 2048-frame tokenizer removes its final entry as an end marker.
        centiseconds = max(0, math.ceil(duration_seconds * 100) - 1)
        minutes, remainder = divmod(centiseconds, 6000)
        # Upstream tokenizes the marker before discarding it; punctuation-only
        # or empty markers fail its English/Chinese language detector.
        normalized.append(f"[{minutes:02d}:{remainder / 100:05.2f}] end")
    return "\n".join(normalized)


def _set_cfm_precision(cfm: Any, precision: str) -> None:
    import torch
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    cfm.to(dtype=dtype)


def _valid_latent_length(*, input_samples: int, input_rate: int, encoded_frames: int,
                         duration_seconds: float, max_frames: int, audio_path: str) -> int:
    if input_samples <= 0:
        raise ConfigError(f"DiffRhythm audio is empty: {audio_path}")
    resampled = round(input_samples * 44_100 / input_rate)
    valid_samples = min(resampled, int(duration_seconds * 44_100))
    return min(encoded_frames, max_frames, max(1, math.ceil(valid_samples / 2048)))
