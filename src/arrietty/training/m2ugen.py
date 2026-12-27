"""Trainer and generation for M2UGen.

Training restates upstream's stage-3 objective (`M2UGen.forward` + `engine_train.py`): cross-entropy on the reply tokens
plus, for rows with a music caption, the MSE between the output projector and 10x MusicGen's T5 encoding of the caption.
Upstream tunes its own rank-16 low-rank weights, biases, norms, token embeddings and prefix queries; this backend adds a
PEFT LoRA over the same seven projections of all 32 layers (`wq, wk, wv, wo, w1, w2, w3`) and keeps the release frozen.
AdamW uses upstream's betas (0.9, 0.95).

Generation samples the reply from the Alpaca prompt and, when the reply introduces music (`[AUD0]`..`[AUD7]` in order),
renders the reply text with MusicGen-medium. A reply without the tokens is written as text only and the run fails, since
the deliverable of this backend is audio.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.m2ugen import MODEL_REPO, variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.m2ugen_data import build_examples, read_rows, report
from arrietty.training.m2ugen_runtime import LORA_TARGETS, collate, load_m2ugen

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _root(config: RunConfig) -> Path:
    return variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No M2UGen adapter found under {path}")
    return candidates[-1].parent


def attach_lora(model: Any, config: RunConfig) -> Any:
    from peft import LoraConfig, get_peft_model

    targets = list(config.lora.target_modules) or list(LORA_TARGETS)
    unknown = [t for t in targets if t not in LORA_TARGETS]
    if unknown:
        raise ConfigError(f"M2UGen LoRA targets must be among {', '.join(LORA_TARGETS)}; got {unknown}")
    lora = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      target_modules=targets, bias="none")
    model.llama = get_peft_model(model.llama, lora)
    return model


def _llama_blocks(model: Any) -> Any:
    # Do not discover MusicGen's unrelated transformer stacks on this model.
    return getattr(model.llama, "layers", None)


def train_m2ugen_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    if config.trainer.scheduler_type not in {"cosine", "linear", "constant"}:
        raise ConfigError(f"Unsupported M2UGen scheduler: {config.trainer.scheduler_type}")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    rows = read_rows(config)
    model, tokenizer = load_m2ugen(_root(config), device, dtype=torch.bfloat16, music=any(r["caption"] for r in rows))
    examples = build_examples(tokenizer, rows, config.m2ugen.max_words)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model = attach_lora(model, config)
    for name, parameter in model.llama.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    with optimize_loaded_model(model, config, device=device, log_event=log_event,
                               blocks=_llama_blocks(model), mode="train"):
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("M2UGen LoRA matched nothing")
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config, betas=(0.9, 0.95))
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        batches = math.ceil(len(examples) / batch_size)
        total = max(1, math.ceil(batches / accumulation) * config.trainer.epochs)
        warmup = max(0, int(getattr(config.trainer, "warmup_steps", 0) or 0))
        scheduler = build_lr_scheduler(optimizer, total_steps=total, warmup_steps=warmup,
                                       scheduler_type=config.trainer.scheduler_type)
        autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision in ("bf16", "fp16"))
        from arrietty.training.encoder_cache import EncoderCache

        cache = None
        targets = {}
        if model.music is not None:
            captions = {i: ex["caption"] for i, ex in enumerate(examples) if ex["caption"]}

            def release_decoder():
                model.music, model.processor = None, None
                torch.cuda.empty_cache()

            with autocast:
                if config.trainer.precompute_conditioning_embeddings and captions:
                    cache = EncoderCache(
                        config, captions.values(), lambda text: model.caption_target([text]).float(),
                        release_decoder, log_event, device=device, section=config.m2ugen,
                    )
                    targets = dict(zip(captions, cache.cpu_rows(), strict=True))
                else:
                    targets = {i: model.caption_target([text]).float() for i, text in captions.items()}
                    release_decoder()
        log_event("info", "launch", "Launching arrietty-native M2UGen LoRA.", {
            **report(examples), "trainable_parameters": sum(p.numel() for p in trainable), "steps": total})

        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(examples)))
            random.shuffle(order)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches):
                chosen = order[position * batch_size:(position + 1) * batch_size]
                batch = collate([examples[i] for i in chosen], device)
                captioned = [i for i in chosen if i in targets]
                stacked = torch.cat([targets[i] for i in captioned]).to(device) if captioned else None
                with autocast:
                    c_loss, mse = model.loss(batch["tokens"], batch["labels"], batch["captions"], stacked)
                loss = c_loss + mse
                if not torch.isfinite(loss):
                    raise ConfigError(f"M2UGen loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {"loss": losses[-1], "c_loss": float(c_loss.detach()), "mse": float(mse.detach()), "epoch": float(epoch)})
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"M2UGen epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0 and epoch < config.trainer.epochs:
                _save(model, run_dir / "checkpoints" / f"epoch-{epoch:04d}", config)

        if cache:
            cache.finish()
        final = run_dir / "final_adapter"
        _save(model, final, config)
        peak = float(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else 0.0
        log_event("info", "complete", "M2UGen LoRA training completed.", {"adapter": str(final), "steps": step, "peak_vram_gib": round(peak, 2)})


def _save(model: Any, path: Path, config: RunConfig) -> None:
    model.llama.save_pretrained(str(path))
    metadata = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    metadata["arrietty"] = {"backend": "m2ugen", "variant": config.trainer.model_variant, "base": f"{MODEL_REPO[0]}@{MODEL_REPO[1]}",
                            "adapts": "the LLaMA-2 7B inside M2UGen (module names of arrietty.training.m2ugen_runtime.Llama)",
                            "terms": "Llama 2 Community License; MusicGen-medium CC BY-NC 4.0: non-commercial"}
    (path / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def generate_m2ugen(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from peft import PeftModel

    section = config.m2ugen
    if not section.instruction.strip():
        raise ConfigError("M2UGen generation needs m2ugen.instruction")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, tokenizer = load_m2ugen(_root(config), device, dtype=torch.bfloat16, music=True)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        model.llama = PeftModel.from_pretrained(model.llama, str(adapter)).merge_and_unload()
    if config.trainer.quantization_mode != "none":
        # Merge any adapter while the base weights are still floating point.
        model.requires_grad_(False)
    model.eval()
    with optimize_loaded_model(model, config, device=device, log_event=log_event,
                               blocks=_llama_blocks(model), mode="infer"):
        generator = torch.Generator(device=device).manual_seed(int(config.eval.seed))
        reply = model.reply(tokenizer, section.instruction, max_gen_len=section.max_gen_len, temperature=section.temperature,
                            top_p=section.top_p, generator=generator)
        configured = config.eval.audio_output or (run_dir / "m2ugen.wav")
        wav = (configured if configured.suffix else configured / "m2ugen.wav").with_suffix(".wav")
        wav.parent.mkdir(parents=True, exist_ok=True)
        wav.with_suffix(".txt").write_text(reply["text"], encoding="utf-8")
        payload = {"instruction": section.instruction, "reply": reply["text"], "reply_tokens": reply["tokens"],
                   "adapter": str(adapter) if adapter else None}
        if not reply["music"]:
            log_event("warning", "sample", "M2UGen replied without introducing music.", payload)
            raise ConfigError(f"M2UGen's reply has no [AUD0]..[AUD7]; nothing to render. The reply is at {wav.with_suffix('.txt')}.")
        audio, rate = model.render(reply["text"], section.audio_seconds, section.guidance_scale)
        sf.write(str(wav), audio, rate, subtype="PCM_16")
        payload.update({"path": str(wav), "seconds": round(len(audio) / rate, 2), "sample_rate": rate})
        log_event("info", "sample", "M2UGen rendered the reply with MusicGen.", payload)
        update_metrics(1, 1, {"output": str(wav), "seconds": float(len(audio) / rate)})


__all__ = ["train_m2ugen_lora", "generate_m2ugen", "attach_lora"]
