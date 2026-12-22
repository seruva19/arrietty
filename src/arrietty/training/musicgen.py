"""Native MusicGen and MusicGen Melody PEFT training and generation."""

from __future__ import annotations

import csv
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio

from arrietty.training import music_ar
from arrietty.checkpoints import expected_variant_dir, verify_musicgen_stereo_checkpoint
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.grad_accum import accumulation_sample_weight
from arrietty.training.musicgen_cache import materialize_musicgen_cache, pad_cached
from arrietty.training.lr_schedule import build_lr_scheduler


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _model_classes(melody: bool):
    if melody:
        from transformers import MusicgenMelodyForConditionalGeneration as Model
    else:
        from transformers import MusicgenForConditionalGeneration as Model
    from transformers import AutoProcessor
    return Model, AutoProcessor


def _read_rows(config: RunConfig) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("MusicGen requires an existing dataset.manifest_csv")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    usable = [row for row in rows if row.get("audio_path") and row.get(config.musicgen.caption_column)]
    for row in usable:
        for column in ("audio_path", config.musicgen.melody_audio_column):
            value = row.get(column)
            if value and not Path(value).is_absolute():
                row[column] = str((manifest.parent / value).resolve())
    if not usable:
        raise ConfigError("MusicGen manifest has no rows with audio_path and caption text")
    return usable


def _load_audio(path: Path, *, sample_rate: int, channels: int, seconds: float) -> torch.Tensor:
    if not path.is_file():
        raise ConfigError(f"MusicGen audio file not found: {path}")
    waveform, source_rate = torchaudio.load(path)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    if channels == 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    elif waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    else:
        waveform = waveform[:2]
    target_length = int(seconds * sample_rate)
    waveform = waveform[..., :target_length]
    if waveform.shape[-1] < target_length:
        waveform = torch.nn.functional.pad(waveform, (0, target_length - waveform.shape[-1]))
    return waveform


@torch.no_grad()
def _audio_labels(model: Any, audio: torch.Tensor) -> torch.Tensor:
    encoder = model.audio_encoder
    if model.decoder.config.audio_channels == 2:
        left = encoder.encode(audio[:, :1]).audio_codes
        right = encoder.encode(audio[:, 1:2]).audio_codes
        codes = left.new_empty((1, audio.shape[0], left.shape[2] * 2, left.shape[3]))
        codes[:, :, ::2] = left
        codes[:, :, 1::2] = right
    else:
        codes = encoder.encode(audio).audio_codes
    if codes.shape[0] != 1:
        raise ConfigError("MusicGen EnCodec chunking must be disabled (expected one encoded frame)")
    return codes[0].transpose(1, 2).contiguous()


def _precision_context(config: RunConfig, device: torch.device):
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _load_base(config: RunConfig):
    melody = "melody" in config.trainer.model_variant
    Model, AutoProcessor = _model_classes(melody)
    root = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="musicgen")
    if not (root / "config.json").is_file():
        raise ConfigError(f"MusicGen checkpoint is incomplete: {root}")
    verify_musicgen_stereo_checkpoint(root, config.trainer.model_variant)
    processor = AutoProcessor.from_pretrained(root)
    # The released stereo-small safetensors are fp16. Honor an explicit fp32
    # training policy: an fp16 decoder can overflow its first cross-entropy
    # before LoRA has a chance to update, even when the caller asks for fp32.
    dtype = torch.float32 if config.trainer.precision == "fp32" else "auto"
    model = Model.from_pretrained(root, torch_dtype=dtype)
    _repair_legacy_special_tokens(model)
    if config.trainer.model_variant.startswith("musicgen-stereo-"):
        _validate_stereo_contract(model)
    return model, processor, melody


def _validate_stereo_contract(model: Any) -> None:
    decoder = model.decoder.config
    if decoder.audio_channels != 2 or decoder.num_codebooks != 8:
        raise ConfigError("MusicGen Stereo checkpoint must use two audio channels and eight interleaved codebooks")


def _repair_legacy_special_tokens(model: Any) -> None:
    """Restore decoder tokens stored only in legacy generation_config files."""
    decoder_config = model.decoder.config
    if decoder_config.decoder_start_token_id is not None:
        return
    start_token = model.generation_config.decoder_start_token_id
    if start_token is None:
        start_token = decoder_config.bos_token_id
    if start_token is None:
        raise ConfigError("MusicGen checkpoint does not define a decoder start token")
    decoder_config.decoder_start_token_id = int(start_token)


def _disable_frozen_stereo_dropout(decoder: Any) -> None:
    """Match stereo LoRA's frozen backbone to inference without muting LoRA dropout."""
    for module in decoder.modules():
        if not type(module).__module__.startswith("transformers.models.musicgen.modeling_musicgen"):
            continue
        for field in ("dropout", "activation_dropout"):
            value = getattr(module, field, None)
            if isinstance(value, float):
                setattr(module, field, 0.0)


def _save_adapter_metadata(config: RunConfig, path: Path) -> None:
    payload = {"format": "arrietty-musicgen-lora-v1", "backend": "musicgen",
               "base_model": config.trainer.model_variant}
    (path / "arrietty_adapter.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _validate_adapter_metadata(config: RunConfig, path: Path) -> None:
    metadata = path / "arrietty_adapter.json"
    if not metadata.is_file():
        if config.trainer.model_variant.startswith("musicgen-stereo-"):
            raise ConfigError("MusicGen Stereo adapter requires Arrietty base-model metadata")
        return  # Older mono adapters predate this metadata.
    try:
        payload = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Invalid MusicGen adapter metadata: {exc}") from exc
    if (not isinstance(payload, dict) or payload.get("format") != "arrietty-musicgen-lora-v1"
            or payload.get("backend") != "musicgen" or payload.get("base_model") != config.trainer.model_variant):
        raise ConfigError("MusicGen adapter metadata does not match the selected base model")


def train_musicgen_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    from peft import LoraConfig, get_peft_model

    reviews = music_ar.records(config)
    rows = music_ar.candidates(reviews, lambda path, rec, key: {
        "review_id": key,
        "audio_path": str(path), config.musicgen.caption_column: rec.prompt,
        config.musicgen.melody_audio_column: str(music_ar.paths(rec)[0]),
    }) if reviews else _read_rows(config)
    model, processor, melody = _load_base(config)
    device = torch.device(config.trainer.device)
    model.to(device)
    model.text_encoder.requires_grad_(False)
    model.audio_encoder.requires_grad_(False)
    sample_rate = int(model.audio_encoder.config.sampling_rate)
    channels = int(model.decoder.config.audio_channels)
    cached = materialize_musicgen_cache(
        config, rows, model=model, processor=processor, melody=melody,
        load_audio=_load_audio, audio_labels=_audio_labels, log_event=log_event,
    )
    if cached and config.trainer.offload_after_precompute:
        if config.trainer.precompute_conditioning_embeddings:
            model.text_encoder.to("cpu")
        if config.trainer.precompute_vae_latents:
            model.audio_encoder.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if music_ar.enabled(config):
        music_ar.inject(model.decoder, config)
    else:
        model.decoder = get_peft_model(model.decoder, LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            bias=config.lora.bias, target_modules=config.lora.target_modules,
        ))
    if config.trainer.model_variant.startswith("musicgen-stereo-"):
        _disable_frozen_stereo_dropout(model.decoder)
    model.decoder.to(device)
    with optimize_loaded_model(model.decoder, config, device=device, log_event=log_event):
        model.train()
        model.text_encoder.eval()
        model.audio_encoder.eval()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = music_ar.adamw(model.decoder, config, parameters)
        preferences = music_ar.Preferences(config, model.decoder)
        average = music_ar.Average(model.decoder, config, optimizer, preferences=preferences)
        rows = music_ar.grouped(reviews, rows)
        batches_per_epoch = math.ceil(len(rows) / config.trainer.batch_size)
        total_steps = config.trainer.epochs * math.ceil(batches_per_epoch / config.trainer.gradient_accumulation)
        scheduler = build_lr_scheduler(
            optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
            scheduler_type=config.trainer.scheduler_type,
        )
        global_step = 0
        log_event("info", "model", f"Loaded {config.trainer.model_variant} with {sum(p.numel() for p in parameters):,} trainable parameters.", None)

        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            losses: list[float] = []
            batches = [rows[start:start + config.trainer.batch_size] for start in range(0, len(rows), config.trainer.batch_size)]
            for index, batch in enumerate(batches):
                size = len(batch)
                if reviews:
                    records = [r for r, _ in batch]
                    batch = [row for _, pair in batch for row in pair]
                payloads = [cached.get(row.get("review_id", row["audio_path"]), {}) for row in batch]
                if payloads and all("labels" in payload for payload in payloads):
                    labels = torch.cat([payload["labels"] for payload in payloads]).to(device)
                else:
                    target = torch.stack([
                        _load_audio(Path(row["audio_path"]), sample_rate=sample_rate, channels=channels, seconds=config.dataset.max_duration)
                        for row in batch
                    ]).to(device)
                    labels = _audio_labels(model, target)
                if payloads and all("encoder_hidden_states" in payload for payload in payloads):
                    hidden = pad_cached(payloads, "encoder_hidden_states").to(device)
                    inputs = {"encoder_hidden_states": hidden} if melody else {
                        "encoder_outputs": (hidden,), "attention_mask": pad_cached(payloads, "attention_mask").to(device),
                    }
                else:
                    text = processor(text=[row[config.musicgen.caption_column] for row in batch], padding=True, return_tensors="pt")
                    inputs = {key: value.to(device) for key, value in text.items()}
                    if melody:
                        conditioning = [
                            _load_audio(
                                Path(row.get(config.musicgen.melody_audio_column) or row["audio_path"]),
                                sample_rate=sample_rate, channels=1, seconds=config.dataset.max_duration,
                            ).squeeze(0).numpy()
                            for row in batch
                        ]
                        features = processor(audio=conditioning, sampling_rate=sample_rate, padding=True, return_tensors="pt")
                        inputs["input_features"] = features["input_features"].to(device)
                with _precision_context(config, device):
                    if reviews:
                        def predict():
                            logits = model(**inputs, labels=labels).logits
                            targets = labels.transpose(1, 2)
                            logits = logits.reshape(*targets.shape, -1)
                            return [music_ar.token_logps(x, y) for x, y in zip(logits, targets)]

                        raw_loss = preferences.batch(records, predict)
                    else:
                        raw_loss = model(**inputs, labels=labels).loss
                    loss = raw_loss * accumulation_sample_weight(
                        index + 1, len(rows), config.trainer.batch_size,
                        config.trainer.gradient_accumulation, size,
                    )
                loss.backward()
                losses.append(float(raw_loss.detach()))
                flush = (index + 1) % config.trainer.gradient_accumulation == 0 or index + 1 == len(batches)
                if flush:
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    update_metrics(global_step, total_steps, {
                        "loss": losses[-1], "epoch": float(epoch + 1),
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                    })
            mean_loss = sum(losses) / len(losses)
            log_event("info", "epoch", f"MusicGen epoch {epoch + 1}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
                checkpoint = run_dir / "checkpoints" / f"epoch-{epoch + 1:04d}"
                average.checkpoint(checkpoint)
                music_ar.save(model.decoder, checkpoint)
                _save_adapter_metadata(config, checkpoint)
        final_dir = run_dir / "final_adapter"
        average.checkpoint(final_dir, final=True)
        music_ar.save(model.decoder, final_dir)
        _save_adapter_metadata(config, final_dir)
        log_event("info", "complete", "MusicGen LoRA training complete.", {"final_adapter": str(final_dir)})


def generate_musicgen(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    model, processor, melody = _load_base(config)
    adapter = config.eval.adapter_path
    if adapter is not None:
        _validate_adapter_metadata(config, adapter)
        from peft import PeftModel
        if not music_ar.load(model.decoder, config, adapter):
            model.decoder = PeftModel.from_pretrained(model.decoder, adapter)
    device = torch.device(config.trainer.device)
    model.to(device).eval()
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)
    prompt = config.eval.style_prompt or "instrumental music"
    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    sample_rate = int(model.audio_encoder.config.sampling_rate)
    token_rate = float(model.audio_encoder.config.frame_rate)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.decoder.requires_grad_(False)
    with optimize_loaded_model(model.decoder, config, device=device, log_event=log_event, mode="infer"), music_ar.stack(model.decoder, config), torch.inference_mode():
        audio = model.generate(
            **inputs, do_sample=True, temperature=config.musicgen.temperature, top_k=config.musicgen.top_k,
            guidance_scale=config.musicgen.guidance_scale,
            max_new_tokens=max(1, int(config.musicgen.duration_seconds * token_rate)),
        )
    output = config.eval.audio_output or (run_dir / "generated.wav")
    if output.suffix.lower() not in {".wav", ".flac", ".ogg"}:
        output = output / "musicgen.wav"
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(output, audio[0], int(sample_rate))
    update_metrics(1, 1, {"duration_seconds": audio.shape[-1] / sample_rate})
    log_event("info", "sample", "MusicGen audio generated.", {"path": str(output)})
