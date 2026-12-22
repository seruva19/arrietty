"""Native (no-Megatron) LoRA trainer for the Shao backbone.

The Shao backbone (converted distcp -> HF LlamaForCausalLM, vocab 130432) is a flat causal LM
over ``[text prompt tokens] + interleaved [q0, q1] DAC tokens`` per frame
(q0 = 128256 + code0, q1 = 129280 + code1, DAC RVQ codebooks 0/1). LoRA fine-tuning is a standard
PEFT causal-LM loop over those sequences (loss masked onto the audio tokens only) — no Megatron
required. Mirrors the other native arrietty backends (yue_native, songgeneration, diffrhythm2).
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from peft import LoraConfig, get_peft_model

from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training import shao_support as ks
from arrietty.training.shao_generate import generate_shao as generate_shao  # noqa: F401  re-export
from arrietty.training.precompute_store import PrecomputeStore, source_signature
from arrietty.training.lr_schedule import build_lr_scheduler

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


@dataclass(slots=True)
class ShaoRow:
    example_id: str
    audio_path: Path
    metadata: str
    duration_sec: float


def _read_rows(config: RunConfig) -> list[ShaoRow]:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for Shao.")
    manifest_path = config.dataset.manifest_csv.resolve()
    tags_col = config.shao.tags_column
    caption_col = config.shao.caption_column
    rows: list[ShaoRow] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("split") or "train").strip() != "train":
                continue
            example_id = (row.get("id") or "").strip()
            audio_rel = (row.get("audio_path") or "").strip()
            if not example_id or not audio_rel:
                continue
            metadata = str(row.get(tags_col) or row.get(caption_col) or "").strip() or "electronic"
            raw_dur = str(row.get("duration_sec") or "").strip()
            try:
                duration_sec = float(raw_dur) if raw_dur else 0.0
            except ValueError:
                duration_sec = 0.0
            rows.append(
                ShaoRow(
                    example_id=example_id,
                    audio_path=(manifest_path.parent / audio_rel).resolve(),
                    metadata=metadata,
                    duration_sec=duration_sec,
                )
            )
    if not rows:
        raise ConfigError("Shao manifest has no train rows with id and audio_path.")
    return rows


def train_shao_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for Shao.")
    if config.trainer.checkpoints_dir is None:
        raise ConfigError("trainer.checkpoints_dir is required for Shao.")
    device = config.trainer.device

    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="shao")
    dac_ckpt = variant_dir / "dac_rvq_2490000.ckpt"
    if not dac_ckpt.is_file():
        raise ConfigError(f"Shao DAC codec not found at {dac_ckpt}.")

    # Convert the Megatron distcp backbone to an HF Llama directory on first run.
    backbone_hf = ks.ensure_backbone_hf(variant_dir, log_event=log_event)

    tokenizer = ks.load_tokenizer(vendor_repo, variant_dir)
    dtype = torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16
    max_seq = int(config.shao.max_sequence_length)
    max_audio_sec = float(min(config.dataset.max_duration, config.shao.max_audio_seconds))

    rows = _read_rows(config)

    # DAC tokenization is content-addressed when the Precompute Cache node is enabled.
    store = PrecomputeStore(config, "shao")
    dac: Any | None = None
    seqs: list[tuple[str, list[int], int]] = []
    for row in rows:
        prompt = ks.build_instrumental_prompt(row.metadata, duration=int(config.shao.duration_token))
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        def build_tokens() -> dict[str, Any]:
            nonlocal dac
            if dac is None:
                log_event("info", "model", "Loading Shao DAC codec for target tokenization.", {"examples": len(rows)})
                dac = ks.load_dac(dac_ckpt, vendor_repo, device)
            codes = ks.encode_codes(dac, row.audio_path, device, max_sec=max_audio_sec)
            return {"audio_ids": ks.codes_to_audio_ids(codes)}

        payload, reused = store.get({
            "audio": source_signature(row.audio_path), "metadata": row.metadata,
            "duration_token": config.shao.duration_token, "max_audio_seconds": max_audio_sec,
            "max_sequence_length": max_seq,
        }, build_tokens)
        seq = (prompt_ids + [int(value) for value in payload["audio_ids"]])[:max_seq]
        seqs.append((row.example_id, seq, len(prompt_ids)))
        log_event("info", "cache" if reused else "encode", f"{'Reused' if reused else 'Encoded'} {row.example_id}: {len(seq)} tokens.", {"tokens": len(seq)})
    if dac is not None:
        del dac
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    from transformers import LlamaForCausalLM

    log_event("info", "model", "Loading Shao backbone for LoRA training.", {"backbone_hf": str(backbone_hf)})
    model = LlamaForCausalLM.from_pretrained(str(backbone_hf), torch_dtype=dtype).to(device)

    target_modules = config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        model.train()

        trainable = [p for p in model.parameters() if p.requires_grad]
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        grad_accum = max(config.trainer.gradient_accumulation, 1)
        batches_per_epoch = math.ceil(len(seqs) / config.trainer.batch_size)
        total_steps = max(config.trainer.epochs * math.ceil(batches_per_epoch / grad_accum), 1)
        scheduler = build_lr_scheduler(
            optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
            scheduler_type=config.trainer.scheduler_type,
        )

        log_event(
            "info",
            "model",
            "Initialized Shao LoRA training.",
            {"examples": len(seqs), "trainable_parameters": sum(p.numel() for p in trainable), "target_modules": target_modules},
        )

        global_step = 0
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(config.trainer.epochs):
            epoch_loss = 0.0
            for batch_index in range(batches_per_epoch):
                batch = seqs[batch_index * config.trainer.batch_size:(batch_index + 1) * config.trainer.batch_size]
                example_losses = []
                for _example_id, seq, prompt_len in batch:
                    ids = torch.tensor([seq], dtype=torch.long, device=device)
                    labels = ids.clone()
                    labels[:, :prompt_len] = -100
                    example_losses.append(model(input_ids=ids, labels=labels).loss)
                loss = torch.stack(example_losses).mean()
                (loss / grad_accum).backward()
                epoch_loss += sum(float(item.detach().cpu()) for item in example_losses)

                should_step = (batch_index + 1) % grad_accum == 0 or batch_index == batches_per_epoch - 1
                if should_step:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    metrics = {
                        "loss": round(float(loss.detach().cpu()), 6), "epoch": epoch + 1,
                        "backend": "shao", "learning_rate": float(scheduler.get_last_lr()[0]),
                    }
                    update_metrics(global_step, total_steps, metrics)
                    if global_step % max(config.trainer.log_every, 1) == 0 or global_step == 1:
                        log_event("info", "step", f"Step {global_step}, Loss: {metrics['loss']:.6f}", metrics)

            mean_loss = epoch_loss / max(len(seqs), 1)
            epoch_payload: dict[str, Any] = {"epoch": epoch + 1, "mean_loss": round(mean_loss, 6)}
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                epoch_payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            log_event("info", "epoch", f"Shao epoch {epoch + 1}/{config.trainer.epochs} complete. mean_loss={mean_loss:.6f}", epoch_payload)

            if config.trainer.save_every > 0 and (epoch + 1) % config.trainer.save_every == 0 and (epoch + 1) < config.trainer.epochs:
                ckpt_dir = run_dir / "checkpoints" / f"epoch-{epoch + 1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                log_event("info", "checkpoint", f"Saved Shao LoRA checkpoint to {ckpt_dir}.", {"path": str(ckpt_dir)})

        final_dir = run_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir))
        (run_dir / "shao.training.json").write_text(
            json.dumps(
                {"backend": "shao", "variant": config.trainer.model_variant, "examples": len(seqs), "epochs": config.trainer.epochs},
                indent=2,
            ),
            encoding="utf-8",
        )
        log_event("info", "done", f"Shao LoRA adapter saved to {final_dir}.", {"path": str(final_dir)})
