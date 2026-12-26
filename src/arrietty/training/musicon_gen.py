"""MusiConGen chord/rhythm training over the pinned upstream Audiocraft model."""

from __future__ import annotations

import csv
import importlib
import json
import math
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torchaudio

from arrietty.training import encoder_cache
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.musicon_gen import INFERENCE_REVISION, verify_musicon_gen_checkpoints
from arrietty.training.musicon_gen_conditioning import (
    chord_lab_to_frames,
    chord_text_to_frames,
    rhythm_from_bpm,
    rhythm_npy_to_frames,
)
from arrietty.training.musicon_gen_lora import (
    ARCHITECTURE,
    LORA_LAYERS,
    apply_musicon_gen_lora,
    load_musicon_gen_adapter,
    save_musicon_gen_adapter,
    validate_musicon_gen_model,
)
from arrietty.training.lr_schedule import build_lr_scheduler


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def codebook_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Average masked CE over codebooks, matching the upstream MusicGen objective."""
    if logits.ndim != 4 or targets.ndim != 3 or logits.shape[:-1] != targets.shape:
        raise ValueError("expected logits [B,K,T,V] and targets [B,K,T]")
    valid = torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape != targets.shape:
        raise ValueError("mask must have shape [B,K,T]")
    losses: list[torch.Tensor] = []
    for codebook in range(targets.shape[1]):
        selected = valid[:, codebook].reshape(-1)
        if not selected.any():
            raise ValueError(f"codebook {codebook} has no valid target positions")
        codebook_logits = logits[:, codebook].reshape(-1, logits.shape[-1])[selected]
        codebook_targets = targets[:, codebook].reshape(-1)[selected]
        losses.append(F.cross_entropy(codebook_logits, codebook_targets))
    return torch.stack(losses).mean(), [loss.detach() for loss in losses]


def _read_rows(config: RunConfig, *, require_audio: bool = True) -> list[dict[str, str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("MusiConGen requires an existing dataset.manifest_csv")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    usable: list[dict[str, str]] = []
    for row in rows:
        if (require_audio and not row.get("audio_path")) or not row.get(config.musicon_gen.caption_column):
            continue
        has_chord = row.get(config.musicon_gen.chord_column) or row.get(config.musicon_gen.chord_path_column)
        if not has_chord:
            continue
        for column in ("audio_path", config.musicon_gen.chord_path_column, config.musicon_gen.beat_path_column):
            value = str(row.get(column, "") or "").strip()
            if value and not Path(value).is_absolute():
                row[column] = str((manifest.parent / value).resolve())
        usable.append(row)
    if not usable:
        requirement = "audio, caption, and chord controls" if require_audio else "caption and chord controls"
        raise ConfigError(f"MusiConGen manifest has no rows with {requirement}")
    return usable


def _load_audio(path: Path, *, sample_rate: int, seconds: float) -> tuple[torch.Tensor, int]:
    if not path.is_file():
        raise ConfigError(f"MusiConGen audio file not found: {path}")
    waveform, source_rate = torchaudio.load(path)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    waveform = waveform.mean(dim=0, keepdim=True)
    target = int(sample_rate * seconds)
    valid_samples = min(target, waveform.shape[-1])
    if valid_samples <= 0:
        raise ConfigError(f"MusiConGen audio file is empty: {path}")
    waveform = waveform[..., :target]
    return F.pad(waveform, (0, max(0, target - waveform.shape[-1]))), valid_samples


def _upstream_root(vendor_repo: Path) -> Path:
    candidates = (vendor_repo / "audiocraft", vendor_repo)
    for candidate in candidates:
        if (candidate / "audiocraft" / "models" / "musicgen.py").is_file():
            return candidate.resolve()
    raise ConfigError(f"Pinned MusiConGen Audiocraft source not found under {vendor_repo}")


def _import_upstream(vendor_repo: Path):
    root = _upstream_root(vendor_repo)
    existing = sys.modules.get("audiocraft")
    if existing is not None:
        origin = Path(getattr(existing, "__file__", "")).resolve()
        if root not in origin.parents:
            raise ConfigError(
                "A different audiocraft package is already imported; run MusiConGen in its dedicated environment"
            )
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    musicgen_module = importlib.import_module("audiocraft.models.musicgen")
    conditioners_module = importlib.import_module("audiocraft.modules.conditioners")
    return musicgen_module.MusicGen, conditioners_module


def _load_model(config: RunConfig):
    assert config.trainer.vendor_repo is not None
    model_class, conditioners = _import_upstream(config.trainer.vendor_repo)
    root = config.trainer.checkpoints_dir / config.trainer.model_variant
    for filename in ("state_dict.bin", "compression_state_dict.bin"):
        if not (root / filename).is_file():
            raise ConfigError(f"MusiConGen checkpoint is incomplete: missing {root / filename}")
    try:
        verify_musicon_gen_checkpoints(config.trainer.checkpoints_dir)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc
    model = model_class.get_pretrained(str(root), device=config.trainer.device)
    if config.trainer.precision == "fp32":
        model.lm.float()
    elif config.trainer.precision == "bf16":
        model.lm.bfloat16()
    validate_musicon_gen_model(model)
    return model, conditioners


def _row_number(row: dict[str, str], column: str, default: float) -> float:
    raw = str(row.get(column, "") or "").strip()
    return float(raw) if raw else default


def _row_controls(
    config: RunConfig, row: dict[str, str], *, seconds: float
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    bpm = _row_number(row, config.musicon_gen.bpm_column, 120.0)
    meter = int(_row_number(row, config.musicon_gen.meter_column, 4))
    chord_path = str(row.get(config.musicon_gen.chord_path_column, "") or "").strip()
    if chord_path:
        chord = chord_lab_to_frames(Path(chord_path), duration_seconds=seconds)
    else:
        chord = chord_text_to_frames(
            row[config.musicon_gen.chord_column],
            bpm=bpm,
            meter=meter,
            duration_seconds=seconds,
        )
    beat_path = str(row.get(config.musicon_gen.beat_path_column, "") or "").strip()
    if beat_path:
        rhythm, detected_meter = rhythm_npy_to_frames(Path(beat_path), duration_seconds=seconds)
        meter = detected_meter or meter
    else:
        rhythm = rhythm_from_bpm(bpm=bpm, meter=meter, duration_seconds=seconds)
    return chord, rhythm, bpm, meter


def _attributes(config: RunConfig, rows: list[dict[str, str]], conditioners: Any, *, seconds: float) -> list[Any]:
    attributes: list[Any] = []
    for row in rows:
        chord, rhythm, bpm, _meter = _row_controls(config, row, seconds=seconds)
        item = conditioners.ConditioningAttributes(text={"description": row[config.musicon_gen.caption_column]})
        length = torch.tensor([chord.shape[0]], dtype=torch.long)
        item.chord["chord"] = conditioners.ChordCondition(
            chord.T.unsqueeze(0), length, [bpm], [None], [0]
        )
        item.beat["beat"] = conditioners.BeatCondition(
            rhythm.T.unsqueeze(0), length.clone(), [bpm], [None], [0]
        )
        attributes.append(item)
    return attributes


def _precision_context(config: RunConfig, device: torch.device):
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def train_musicon_gen_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    if config.lora.dropout != 0:
        raise ConfigError("MusiConGen packed-projection LoRA requires dropout=0")
    rows = _read_rows(config)
    musicgen, conditioners = _load_model(config)
    lm = musicgen.lm
    targets = apply_musicon_gen_lora(lm, rank=config.lora.rank, alpha=config.lora.alpha)
    device = torch.device(config.trainer.device)
    parameters = [parameter for parameter in lm.parameters() if parameter.requires_grad]
    with optimize_loaded_model(lm, config, device=device, log_event=log_event, blocks=lm.transformer.layers):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(lm, config)
        batches_per_epoch = math.ceil(len(rows) / config.trainer.batch_size)
        total_steps = config.trainer.epochs * math.ceil(batches_per_epoch / config.trainer.gradient_accumulation)
        scheduler = build_lr_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=config.trainer.warmup_steps,
            scheduler_type=config.trainer.scheduler_type,
        )
        global_step = 0
        sample_rate = int(musicgen.sample_rate)
        seconds = float(config.dataset.max_duration)
        frame_rate = float(musicgen.compression_model.frame_rate)
        cache = None
        if encoder_cache.enabled(config):
            def _mg_key(row: dict[str, str]) -> Any:
                return encoder_cache.identity((Path(row["audio_path"]), sample_rate, seconds))

            def _mg_encode(row: dict[str, str]) -> tuple[torch.Tensor, int]:
                waveform, valid_samples = _load_audio(Path(row["audio_path"]), sample_rate=sample_rate, seconds=seconds)
                with torch.no_grad():
                    row_codes, scale = musicgen.compression_model.encode(waveform.unsqueeze(0).to(device))
                    if scale is not None:
                        raise ConfigError("MusiConGen does not support scaled EnCodec tokens")
                return row_codes[0].detach().cpu(), int(valid_samples)

            def _mg_release() -> None:
                if config.trainer.offload_after_precompute and hasattr(musicgen.compression_model, "to"):
                    musicgen.compression_model.to("cpu")

            cache = encoder_cache.EncoderCache(
                config, rows, _mg_encode, _mg_release, log_event,
                device=device, section=(sample_rate, seconds), rate=sample_rate,
                duration=seconds, key=_mg_key,
            )
        log_event(
            "info",
            "model",
            f"Loaded MusiConGen with {sum(parameter.numel() for parameter in parameters):,} trainable LoRA parameters.",
            {"targets": targets, "layers": list(LORA_LAYERS), "gpu_verified": False},
        )
        lm.train()
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(config.trainer.epochs):
            losses: list[float] = []
            batches = [
                rows[start : start + config.trainer.batch_size]
                for start in range(0, len(rows), config.trainer.batch_size)
            ]
            for batch_index, batch in enumerate(batches):
                if cache is not None:
                    batch_start = batch_index * config.trainer.batch_size
                    cached_items = [cache.get(batch_start + offset, epoch, batch_index) for offset in range(len(batch))]
                    codes = torch.stack([item[0] for item in cached_items]).to(device)
                    sample_counts = [int(item[1]) for item in cached_items]
                    with torch.no_grad():
                        attrs = _attributes(config, batch, conditioners, seconds=seconds)
                else:
                    loaded_audio = [
                        _load_audio(Path(row["audio_path"]), sample_rate=sample_rate, seconds=seconds) for row in batch
                    ]
                    audio = torch.stack([waveform for waveform, _valid_samples in loaded_audio]).to(device)
                    with torch.no_grad():
                        codes, scale = musicgen.compression_model.encode(audio)
                        if scale is not None:
                            raise ConfigError("MusiConGen does not support scaled EnCodec tokens")
                        attrs = _attributes(config, batch, conditioners, seconds=seconds)
                    sample_counts = [samples for _, samples in loaded_audio]
                valid_frames = torch.tensor(
                    [
                        max(1, min(codes.shape[-1], math.ceil(samples / sample_rate * frame_rate)))
                        for samples in sample_counts
                    ],
                    device=codes.device,
                )
                positions = torch.arange(codes.shape[-1], device=codes.device).view(1, 1, -1)
                audio_mask = positions < valid_frames.view(-1, 1, 1)
                audio_mask = audio_mask.expand(-1, codes.shape[1], -1)
                with _precision_context(config, device):
                    # Passing attributes (rather than precomputed tensors) preserves
                    # upstream classifier-free and per-attribute training dropout.
                    output = lm.compute_predictions(codes, attrs)
                    loss, per_codebook = codebook_cross_entropy(output.logits, codes, output.mask & audio_mask)
                    scaled_loss = loss / config.trainer.gradient_accumulation
                scaled_loss.backward()
                losses.append(float(loss.detach()))
                flush = (batch_index + 1) % config.trainer.gradient_accumulation == 0 or batch_index + 1 == len(batches)
                if flush:
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    metrics = {
                        "loss": losses[-1],
                        "epoch": float(epoch + 1),
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                    }
                    metrics.update({f"codebook_{index}_ce": float(value) for index, value in enumerate(per_codebook)})
                    update_metrics(global_step, total_steps, metrics)
            mean_loss = sum(losses) / len(losses)
            log_event(
                "info",
                "epoch",
                f"MusiConGen epoch {epoch + 1}/{config.trainer.epochs}: loss={mean_loss:.6f}",
                {"loss": mean_loss},
            )
            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
                save_musicon_gen_adapter(
                    lm,
                    run_dir / "checkpoints" / f"epoch-{epoch + 1:04d}",
                    rank=config.lora.rank,
                    alpha=config.lora.alpha,
                    base_revision=INFERENCE_REVISION,
                )
        if cache is not None:
            cache.finish()
        final_dir = save_musicon_gen_adapter(
            lm,
            run_dir / "final_adapter",
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            base_revision=INFERENCE_REVISION,
        )
        log_event("info", "complete", "MusiConGen LoRA training complete.", {"final_adapter": str(final_dir)})


def _adapter_hyperparameters(path: Path) -> tuple[int, int]:
    root = path if path.is_dir() else path.parent
    metadata_path = root / "adapter_config.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        architecture = metadata["architecture"]
        expected_architecture = json.loads(json.dumps(asdict(ARCHITECTURE)))
        if metadata.get("format") != "arrietty-musicon-gen-parametrization-v1":
            raise ValueError("unsupported adapter format")
        if architecture != expected_architecture or metadata.get("base_revision") != INFERENCE_REVISION:
            raise ValueError("adapter provenance mismatch")
        rank, alpha = int(metadata["rank"]), int(metadata["alpha"])
        if rank != 8 or alpha <= 0 or metadata.get("dropout") != 0.0:
            raise ValueError("adapter hyperparameter mismatch")
        return rank, alpha
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"Invalid MusiConGen adapter metadata: {metadata_path}") from exc


def generate_musicon_gen(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    adapter = config.eval.adapter_path
    musicgen, _conditioners = _load_model(config)
    if adapter is not None:
        rank, alpha = _adapter_hyperparameters(adapter)
        apply_musicon_gen_lora(musicgen.lm, rank=rank, alpha=alpha)
        load_musicon_gen_adapter(musicgen.lm, adapter, expected_base_revision=INFERENCE_REVISION)
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)
    rows = _read_rows(config, require_audio=False)
    row = rows[0]
    chord, rhythm, bpm, _meter = _row_controls(
        config, row, seconds=float(config.musicon_gen.duration_seconds)
    )
    prompt = config.eval.style_prompt or row[config.musicon_gen.caption_column]
    musicgen.set_generation_params(
        use_sampling=True,
        top_k=config.musicon_gen.top_k,
        top_p=config.musicon_gen.top_p,
        temperature=config.musicon_gen.temperature,
        duration=config.musicon_gen.duration_seconds,
        cfg_coef=config.musicon_gen.guidance_scale,
    )
    with optimize_loaded_model(musicgen.lm, config, device=torch.device(config.trainer.device), log_event=log_event, blocks=musicgen.lm.transformer.layers, mode="infer"), torch.inference_mode():
        audio = musicgen.generate_for_eval(
            [prompt], [chord.T], [rhythm.T], [bpm]
        )
    output = config.eval.audio_output or (run_dir / "generated.wav")
    if output.suffix.lower() not in {".wav", ".flac", ".ogg"}:
        output = output / "musicon_gen.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(
        output,
        audio[0].detach().float().cpu(),
        int(musicgen.sample_rate),
        encoding="PCM_S",
        bits_per_sample=16,
    )
    update_metrics(1, 1, {"output": str(output), "duration_seconds": audio.shape[-1] / float(musicgen.sample_rate)})
    log_event("info", "sample", "MusiConGen audio generated.", {"path": str(output)})
