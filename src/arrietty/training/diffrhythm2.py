from __future__ import annotations

from arrietty.training import flow_losses, music_flow
from arrietty.training.music_guidance import projected_sampler

import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from arrietty.training import lora_utils as native_lora
from arrietty.transformers_compat import Adafactor, get_scheduler

from arrietty.checkpoints import expected_variant_dir
from arrietty.checkpoint_catalog import (
    DIFFRHYTHM2_MULAN_REVISION,
    DIFFRHYTHM2_REVISION,
)
from arrietty.config import ConfigError, RunConfig
from arrietty.training.diffrhythm2_helpers import CNENTokenizer, _parse_lyrics, _style_embedding, music_vae_target
from arrietty.diffrhythm2_inputs import resolve_row_conditioning, resolve_style, validate_lyrics
from arrietty.training.diffrhythm2_generate import _decoder_sample_rate, generate_diffrhythm2
from arrietty.training.diffrhythm2_cache import materialize_diffrhythm2_cache
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.diffrhythm_runtime import _load_local_muq
from arrietty.training.lora_utils import apply_lora_adapters, freeze_module, iter_trainable_parameters, load_lora_state, save_final_lora_adapter, save_lora_checkpoint

__all__ = ["train_diffrhythm2_lora", "generate_diffrhythm2"]

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


@dataclass(slots=True)
class DiffRhythm2Row:
    example_id: str
    audio_path: Path
    lyrics: str
    style_prompt: str


class DiffRhythm2Dataset(Dataset[DiffRhythm2Row]):
    def __init__(self, rows: list[DiffRhythm2Row]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> DiffRhythm2Row:
        return self.rows[index]


def _precision_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _scheduler_name(name: str) -> str:
    return "cosine_with_restarts" if name == "cosine_restarts" else name


def _optimizer(config: RunConfig, params: list[torch.nn.Parameter]):
    if config.trainer.optimizer_type == "adamw":
        return torch.optim.AdamW(params, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    if config.trainer.optimizer_type == "adafactor":
        return Adafactor(
            params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    raise ConfigError(f"Unsupported DiffRhythm2 optimizer_type: {config.trainer.optimizer_type}")


def _read_rows(config: RunConfig) -> list[DiffRhythm2Row]:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for DiffRhythm2.")
    manifest_path = config.dataset.manifest_csv.resolve()
    rows: list[DiffRhythm2Row] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("split") or "train").strip() != "train":
                continue
            example_id = str(row.get("id") or "").strip()
            audio_value = str(row.get("audio_path") or "").strip()
            if not example_id or not audio_value:
                continue
            try:
                lyrics_value, style_value = resolve_row_conditioning(row, config.diffrhythm2, manifest_path.parent)
            except ConfigError as exc:
                raise ConfigError(f"DiffRhythm2 manifest row {reader.line_num}: {exc}") from exc
            rows.append(
                DiffRhythm2Row(
                    example_id=example_id,
                    audio_path=(manifest_path.parent / audio_value).resolve(),
                    lyrics=lyrics_value,
                    style_prompt=str(style_value),
                )
            )
    if not rows:
        raise ConfigError("DiffRhythm2 manifest has no train rows with audio, lyrics, and style prompts.")
    return rows


def _load_waveform(path: Path, *, sample_rate: int, max_seconds: float) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    waveform = waveform.mean(dim=0, keepdim=True)
    max_frames = int(sample_rate * max_seconds)
    if waveform.shape[-1] > max_frames:
        start = 0 if waveform.shape[-1] == max_frames else random.randint(0, waveform.shape[-1] - max_frames)
        waveform = waveform[..., start : start + max_frames]
    return waveform


def _latent_target(
    waveform: torch.Tensor,
    *,
    sample_rate: int,
    mel_dim: int,
) -> torch.Tensor:
    hop_length = 9600
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=2048,
        win_length=2048,
        hop_length=hop_length,
        n_mels=mel_dim,
        power=1.0,
    ).to(waveform.device)
    mel = transform(waveform).clamp_min(1.0e-5).log()
    return mel.transpose(1, 2)


def _predict_velocity(
    model: Any,
    *,
    text_tokens: torch.Tensor,
    style_prompt: torch.Tensor,
    target_latent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x0 = torch.randn_like(target_latent)
    t = flow_losses.sample_timestep(device=target_latent.device).clamp(0.05, 0.95)
    noisy = (1 - t.view(1, 1, 1)) * x0 + t.view(1, 1, 1) * target_latent
    return _velocity(model, text_tokens, style_prompt, noisy, t), target_latent - x0


def _velocity(model, text_tokens, style_prompt, noisy, t):
    from diffrhythm2.cache_utils import BlockFlowMatchingCache

    device = noisy.device
    text_lengths = torch.tensor([text_tokens.shape[1]], device=device)
    cache = BlockFlowMatchingCache(text_lengths=text_lengths)

    text_emb = model.transformer.text_embed(text_tokens)
    text_time = torch.full((1, text_emb.shape[1]), -1.0, device=device, dtype=noisy.dtype)
    text_pos = torch.arange(text_emb.shape[1], device=device).unsqueeze(0)
    text_mask = torch.ones(1, 1, text_emb.shape[1], text_emb.shape[1], device=device, dtype=torch.bool)
    with cache.cache_text():
        model.transformer(
            x=text_emb,
            time=text_time,
            position_ids=text_pos,
            style_prompt=style_prompt.unsqueeze(0),
            attn_mask=text_mask,
            use_cache=True,
            past_key_value=cache,
        )

    noisy_embed = model.transformer.latent_embed(noisy)
    noisy_time = t[:, None].repeat(1, noisy.shape[1])
    noisy_pos = torch.arange(noisy.shape[1], device=device).unsqueeze(0)
    noisy_mask = torch.ones(1, 1, noisy.shape[1], text_emb.shape[1] + noisy.shape[1], device=device, dtype=torch.bool)
    pred, _, _ = model.transformer(
        x=noisy_embed,
        time=noisy_time,
        position_ids=noisy_pos,
        style_prompt=style_prompt.unsqueeze(0),
        attn_mask=noisy_mask,
        use_cache=True,
        past_key_value=cache,
    )
    return pred


def train_diffrhythm2_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    encoder_path = getattr(config.diffrhythm2, "music_vae_encoder_path", None)
    if not encoder_path and getattr(config.diffrhythm2, "allow_experimental_logmel_targets", False) is not True:
        raise ConfigError(
            "DiffRhythm2 training requires explicit allow_experimental_logmel_targets=true; "
            "the released model omits its native v2 Music VAE encoder."
        )
    encode = music_vae_target(encoder_path, config.trainer.device) if encoder_path else _latent_target
    pairs = music_flow.pairs_for(config)
    if pairs:
        rows = [DiffRhythm2Row(str(i), path, p.lyrics or "[inst]", p.prompt)
                for i, (path, p) in enumerate(music_flow.pair_items(pairs, lambda path, p: (path, p)))]
    else:
        rows = _read_rows(config)
    if config.trainer.sample_every_n_epochs > 0:
        if config.eval.lyrics:
            validate_lyrics(config.eval.lyrics)
        if config.eval.reference_audio is not None or config.eval.style_prompt:
            resolve_style(config.eval.reference_audio or config.eval.style_prompt)
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for DiffRhythm2.")
    if str(vendor_repo) not in sys.path:
        sys.path.insert(0, str(vendor_repo))

    from muq import MuQMuLan
    from safetensors.torch import load_file
    from diffrhythm2.cfm import CFM
    from diffrhythm2.backbones.dit import DiT
    from bigvgan.model import Generator

    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="diffrhythm2")
    model_config = json.loads((variant_dir / "config.json").read_text(encoding="utf-8"))
    model_config["use_flex_attn"] = False
    model = CFM(
        transformer=DiT(**model_config),
        num_channels=model_config["mel_dim"],
        block_size=model_config["block_size"],
    ).to(config.trainer.device)
    model.load_state_dict(load_file(variant_dir / "model.safetensors"))

    freeze_module(model)
    tokenizer = CNENTokenizer(vendor_repo, config.trainer.checkpoints_dir / "g2p" / "poly_bert_model.onnx")
    mulan = _load_local_muq(MuQMuLan, config.trainer.checkpoints_dir / "muq").to(config.trainer.device)
    mulan_offloaded = False

    def _compute_style(value: str | Path, target_device: torch.device) -> torch.Tensor:
        needs_stage = mulan_offloaded or bool(getattr(config.trainer, "offload_encoder", False))
        if needs_stage:
            mulan.to(target_device)
            try:
                return _style_embedding(mulan, value, target_device)
            finally:
                mulan.to("cpu")
                if torch.cuda.is_available() and str(target_device).startswith("cuda"):
                    torch.cuda.empty_cache()
        return _style_embedding(mulan, value, target_device)

    def inputs(item, payload):
        device = torch.device(config.trainer.device)
        if "target_latent" in payload:
            target = payload["target_latent"].to(device)
        else:
            waveform = _load_waveform(item.audio_path, sample_rate=24000,
                                      max_seconds=min(config.dataset.max_duration, config.diffrhythm2.max_secs))
            target = encode(waveform.to(device), sample_rate=24000, mel_dim=int(model_config["mel_dim"]))
        text, style = payload.get("text_tokens"), payload.get("style_prompt")
        if style is not None:
            style_tensor = style.to(device)
        else:
            style_tensor = _compute_style(item.style_prompt, device)
        return {"target": target,
                "text": text.to(device) if text is not None else _parse_lyrics(tokenizer, item.lyrics).unsqueeze(0).to(device),
                "style": style_tensor}

    def example_loss(row):
        pred, velocity = _predict_velocity(model, text_tokens=row["text"], style_prompt=row["style"],
                                           target_latent=row["target"])
        return F.mse_loss(pred, velocity)

    resume_path = config.trainer.resume_from
    metadata = native_lora.load_lora_metadata(resume_path) if resume_path else {}
    for key, expected in (("lora_alpha", config.lora.alpha), ("lora_rank", config.lora.rank),
                          ("alpha", config.lora.alpha), ("rank", config.lora.rank),
                          ("backend", config.trainer.backend), ("model_variant", config.trainer.model_variant)):
        if key in metadata and (isinstance(metadata[key], bool) or metadata[key] != expected):
            raise ConfigError(f"DiffRhythm2 resume {key} mismatch")
    options = native_lora.resume_options(config, metadata) if resume_path else native_lora.adapter_options(config)
    calibration = {}
    if not resume_path and options.get("fisher_ppx_enabled") and not options.get("rank_map"):
        calibration = dict(fisher_batches=rows[:4], fisher_loss_fn=lambda _, item: example_loss(inputs(item, {})))
    matched = apply_lora_adapters(
        model.transformer,
        target_modules=config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        rank=config.lora.rank,
        alpha=config.lora.alpha,
        dropout=config.lora.dropout,
        bias_mode=config.lora.bias,
        **options, **calibration,
    )
    if not matched:
        raise ConfigError("No DiffRhythm2 linear modules matched the requested LoRA target_modules.")
    if hasattr(model.transformer, "fisher_rank_map"):
        options["rank_map"] = model.transformer.fisher_rank_map
    # LoRA params are created on CPU by apply_lora_adapters; move them onto the model's device.
    model.to(config.trainer.device)
    model.train()

    with optimize_loaded_model(
        model, config, device=torch.device(config.trainer.device), log_event=log_event,
        blocks=getattr(model.transformer, "transformer_blocks", None), mode="train",
    ):
        # resume_from: load the latest saved LoRA weights and restore global_step.
        start_epoch = 0
        global_step = 0
        if resume_path is not None:
            loaded_modules = load_lora_state(model, resume_path)
            global_step = int(metadata.get("step", 0))
            log_event(
                "info",
                "resume",
                f"Resumed DiffRhythm2 LoRA from {resume_path}.",
                {"loaded_modules": loaded_modules, "global_step": global_step},
            )

        flow = music_flow.FlowTraining(config, model, config.diffrhythm2)
        dataset = list(zip(rows[:len(pairs)], rows[len(pairs):], pairs, strict=True)) if pairs else DiffRhythm2Dataset(rows)
        loader = DataLoader(
            dataset, batch_size=config.trainer.batch_size,
            shuffle=True, collate_fn=lambda batch: batch,
        )
        decoder = Generator(str(variant_dir / "decoder.json"), str(variant_dir / "decoder.bin")).to(config.trainer.device)
        cached = materialize_diffrhythm2_cache(
            config, rows, tokenizer=tokenizer, mulan=mulan, mel_dim=int(model_config["mel_dim"]),
            load_waveform=_load_waveform, latent_target=encode, parse_lyrics=_parse_lyrics,
            style_embedding=_style_embedding, log_event=log_event,
        )
        if (
            (cached and config.trainer.precompute_conditioning_embeddings and config.trainer.offload_after_precompute)
            or getattr(config.trainer, "offload_encoder", False)
        ):
            mulan.to("cpu")
            mulan_offloaded = True
            if torch.cuda.is_available() and str(config.trainer.device).startswith("cuda"):
                torch.cuda.empty_cache()
        if (getattr(config.lora, "loraplus_lr_ratio", 1) != 1
                or getattr(config.lora, "loraplus_lr_embedding", 0) > 0
                or getattr(config.trainer, "optimizer_type", "adamw") in ("muon", "came", "adamw8bit", "prodigy")):
            optimizer = native_lora.configured_optimizer(model, config)
        else:
            optimizer = _optimizer(config, list(iter_trainable_parameters(model)))
        grad_accum = max(config.trainer.gradient_accumulation, 1)
        # total_steps counts optimizer steps (not raw batches) so the LR schedule is correct.
        updates_per_epoch = max(math.ceil(len(loader) / grad_accum), 1)
        total_steps = max(updates_per_epoch * config.trainer.epochs, 1)
        scheduler = get_scheduler(
            _scheduler_name(config.trainer.scheduler_type),
            optimizer=optimizer,
            num_warmup_steps=config.trainer.warmup_steps,
            num_training_steps=total_steps,
        )
        dtype = _precision_dtype(config.trainer.precision)
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16 and str(config.trainer.device).startswith("cuda"))

        log_event("info", "model", "Initialized DiffRhythm2 LoRA training.", {"matched_modules": matched, "examples": len(rows)})
        optimizer.zero_grad(set_to_none=True)
        sample_every = max(config.trainer.sample_every_n_epochs, 0)

        def checkpoint_metadata(*, epoch: int, loss: float) -> dict[str, Any]:
            return {
                "backend": config.trainer.backend,
                "model_variant": config.trainer.model_variant,
                "base_repo": "ASLP-lab/DiffRhythm2",
                "base_revision": DIFFRHYTHM2_REVISION,
                "mulan_revision": DIFFRHYTHM2_MULAN_REVISION,
                "vendor_revision": "13a7b091f45124f611e36ee674973234f38d55b6",
                "target_modules": config.lora.target_modules,
                "lora_rank": config.lora.rank,
                "lora_alpha": config.lora.alpha,
                "epoch": epoch,
                "step": global_step,
                "loss": loss,
                **({"adapter_options": options} if options else {}),
                "matched_modules": matched,
            }

        initial_step = global_step
        for epoch in range(start_epoch, config.trainer.epochs):
            epoch_start = global_step
            epoch_loss = 0.0
            for batch_index, batch in enumerate(loader):
                weights = [entry[2].weight for entry in batch] if pairs else None
                items = [entry[i] for i in (0, 1) for entry in batch] if pairs else batch
                examples = [inputs(item, cached.get(item.example_id, {})) for item in items]
                with torch.cuda.amp.autocast(enabled=dtype is not None and str(config.trainer.device).startswith("cuda"), dtype=dtype):
                    if flow.custom_loss:
                        loss = music_flow.rhythm_loss(
                            flow, examples, lambda row, x, t: _velocity(model, row["text"], row["style"], x, t),
                            weights=weights, clamp=True,
                        )
                    else:
                        loss = torch.stack([example_loss(row) for row in examples]).mean()
                scaled_loss = loss / grad_accum

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_loss += float(loss.detach()) * len(batch)

                # Step the optimizer every grad_accum batches, or at the end of the epoch.
                # With grad_accum=1, step after each batch.
                should_step = (batch_index + 1) % grad_accum == 0 or batch_index == len(loader) - 1
                if not should_step:
                    continue

                from arrietty.training.peft_native import optimizer_step

                if not optimizer_step(optimizer, scheduler, scaler, iter_trainable_parameters(model),
                                      config.trainer.max_grad_norm):
                    continue
                global_step += 1
                update_metrics(global_step, total_steps, {**flow.step(), "loss": round(float(loss.detach().cpu()), 6), "lr": scheduler.get_last_lr()[0]})

            mean_loss = epoch_loss / max(len(dataset), 1)
            log_event("info", "epoch", f"Completed DiffRhythm2 epoch {epoch + 1}/{config.trainer.epochs}.", {"loss": round(mean_loss, 6)})
            if global_step == epoch_start:
                continue
            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0:
                save_lora_checkpoint(
                    run_dir=run_dir,
                    model=model,
                    step=global_step,
                    metadata=checkpoint_metadata(epoch=epoch + 1, loss=mean_loss),
                )
            if sample_every and (epoch + 1) % sample_every == 0:
                sample_row = rows[0]
                sample_payload = cached.get(sample_row.example_id, {})
                sample_tokens = sample_payload.get("text_tokens")
                sample_style = sample_payload.get("style_prompt")
                sample_lyrics = config.eval.lyrics or sample_row.lyrics
                sample_style_value = config.eval.reference_audio if config.eval.reference_audio is not None else (config.eval.style_prompt or sample_row.style_prompt)
                sample_tokens = sample_tokens.to(config.trainer.device) if sample_tokens is not None and not config.eval.lyrics else _parse_lyrics(tokenizer, sample_lyrics).unsqueeze(0).to(config.trainer.device)
                sample_style = sample_style.to(config.trainer.device) if sample_style is not None and config.eval.reference_audio is None and not config.eval.style_prompt else _compute_style(sample_style_value, torch.device(config.trainer.device))
                with torch.no_grad(), projected_sampler(model.transformer, config.diffrhythm2, "diffrhythm2"):
                    # The model runs in bf16/fp16; the sampler's internal matmuls otherwise mix
                    # Half weights with Float text/style inputs ("mat1 and mat2 ... Half and Float").
                    # Autocast the generation like the training forward, then decode in fp32.
                    with torch.cuda.amp.autocast(
                        enabled=dtype is not None and str(config.trainer.device).startswith("cuda"),
                        dtype=dtype,
                    ):
                        latent = model.sample_block_cache(
                            text=sample_tokens,
                            duration=max(1, int(config.diffrhythm2.max_secs * 5)),
                            style_prompt=sample_style.unsqueeze(0),
                            steps=config.diffrhythm2.sample_steps,
                            cfg_strength=config.diffrhythm2.cfg_strength,
                            process_bar=False,
                        ).transpose(1, 2)
                    audio = decoder.decode_audio(latent.float(), overlap=5, chunk_size=20).squeeze(0).cpu()
                sample_dir = run_dir / config.trainer.sample_subdir
                from arrietty.training.runtime_io import save_audio_tensor

                save_audio_tensor(
                    sample_dir / f"epoch-{epoch + 1:03d}.wav",
                    audio,
                    int(_decoder_sample_rate(decoder)),
                )
        if global_step == initial_step:
            raise ConfigError("DiffRhythm2 training completed zero optimizer updates")
        flow.finalize()
        final_metadata = checkpoint_metadata(epoch=config.trainer.epochs, loss=mean_loss)
        final_dir = save_final_lora_adapter(run_dir=run_dir, model=model, metadata=final_metadata)
        log_event("info", "checkpoint", "Saved final DiffRhythm2 LoRA adapter.",
                  {"path": str(final_dir), "global_step": global_step})
