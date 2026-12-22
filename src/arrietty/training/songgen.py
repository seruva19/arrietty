"""Native SongGen PEFT training and mixed/dual-track generation."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.lr_schedule import build_lr_scheduler
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.songgen_runtime import (
    build_songgen_text_inputs,
    ensure_peft_distributed_probe,
    import_songgen,
    load_songgen_model,
    materialize_preprocessed_dataset,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]

_XCODEC_FRAME_RATE = 50


def _generation_token_limit(config: RunConfig, model: Any) -> int:
    """Convert requested audio duration to SongGen decoder time positions."""
    frames = math.ceil(config.songgen.duration_seconds * _XCODEC_FRAME_RATE)
    delay = int(model.decoder.config.num_codebooks) - 1
    positions = frames + delay
    if config.trainer.model_variant == "interleaving_A_V":
        positions *= 2
    limit = min(config.songgen.max_new_tokens, positions)
    if limit <= (2 * delay if config.trainer.model_variant == "interleaving_A_V" else delay):
        raise ConfigError("songgen.max_new_tokens is too small to decode an audio frame")
    return limit


def _precision(config: RunConfig, device: Any):
    import torch
    if device.type != "cuda" or config.trainer.precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config.trainer.precision == "bf16" else torch.float16)


def _enable_gradient_checkpointing(model: Any) -> None:
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


def _decoder_blocks(model: Any) -> tuple[Any, ...]:
    named_modules = getattr(model.decoder, "named_modules", None)
    if callable(named_modules):
        for name, module in named_modules():
            if name.endswith("model.decoder.layers"):
                return tuple(module)
    return ()


def _batch_examples(batch: dict[str, Any]) -> int:
    for value in batch.values():
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
    raise ConfigError("SongGen training batch contains no batched tensor")


def _normalize_accumulated_gradients(parameters: list[Any], examples: int) -> None:
    if examples <= 0:
        raise ConfigError("SongGen accumulation group contains no examples")
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(examples)


def _training_objects(config: RunConfig, dataset_path: Path):
    from datasets import load_from_disk
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    # Import once through the unified-environment compatibility boundary before
    # upstream's collator imports the package with strict auto registrations.
    songgen = import_songgen()
    from training.data import DataCollatorSongGenWithPadding

    model, checkpoint, _vendor = load_songgen_model(config)
    model.requires_grad_(False)
    ensure_peft_distributed_probe()
    model.decoder = get_peft_model(model.decoder, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        bias=config.lora.bias, target_modules=config.lora.target_modules,
    ))
    if config.trainer.gradient_checkpointing:
        _enable_gradient_checkpointing(model)
        model._arrietty_gc_installed = True
    dataset = load_from_disk(str(dataset_path))["train"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="right")
    specials = {"mask": 1030, "random": {"bos": 1031, "eos": 1032}, "melody": {"bos": 1033, "eos": 1034}, "drum": {"bos": 1035, "eos": 1036}, "vocal": {"bos": 1037, "eos": 1038}, "acc": {"bos": 1039, "eos": 1040}}
    dual = config.trainer.model_variant == "interleaving_A_V"
    collator = DataCollatorSongGenWithPadding(
        voicebpe_tokenizer=songgen.VoiceBpeTokenizer(), prompt_tokenizer=tokenizer, description_tokenizer=tokenizer,
        audio_encoder_bos_token_id=model.generation_config.decoder_start_token_id,
        audio_encoder_eos_token_id=model.config.decoder.eos_token_id, audio_encoder_special_token_ids=specials,
        label_atype="acc+vocal" if dual else "labels", track_pattern=getattr(model.config, "track_pattern", "interleaving_A_V") if dual else None,
        num_codebooks=model.decoder.config.num_codebooks,
    )
    loader = DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True, collate_fn=collator, num_workers=0)
    return model, loader


def train_songgen_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    dataset_path = materialize_preprocessed_dataset(config, log_event=log_event)
    model, loader = _training_objects(config, dataset_path)
    device = torch.device(config.trainer.device)
    model.to(device)
    model.train()
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="train",
                               blocks=_decoder_blocks(model)):
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        steps_per_epoch = math.ceil(len(loader) / config.trainer.gradient_accumulation)
        total_steps = max(1, config.trainer.epochs * steps_per_epoch)
        scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps, scheduler_type=config.trainer.scheduler_type)
        step = 0
        log_event("info", "model", f"Loaded SongGen with {sum(p.numel() for p in parameters):,} trainable LoRA parameters.", None)
        for epoch in range(1, config.trainer.epochs + 1):
            epoch_loss_sum = 0.0
            epoch_examples = 0
            group_loss_sum = 0.0
            group_examples = 0
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(loader, 1):
                batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
                batch_examples = _batch_examples(batch)
                with _precision(config, device):
                    loss = model(**batch, use_cache=False).loss
                (loss * batch_examples).backward()
                batch_loss_sum = float(loss.detach()) * batch_examples
                group_loss_sum += batch_loss_sum
                group_examples += batch_examples
                epoch_loss_sum += batch_loss_sum
                epoch_examples += batch_examples
                if index % config.trainer.gradient_accumulation == 0 or index == len(loader):
                    _normalize_accumulated_gradients(parameters, group_examples)
                    torch.nn.utils.clip_grad_norm_(parameters, config.trainer.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {"loss": group_loss_sum / group_examples, "epoch": float(epoch), "learning_rate": scheduler.get_last_lr()[0]})
                    group_loss_sum = 0.0
                    group_examples = 0
            mean_loss = epoch_loss_sum / max(1, epoch_examples)
            log_event("info", "epoch", f"SongGen epoch {epoch}/{config.trainer.epochs}: loss={mean_loss:.6f}", {"loss": mean_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                model.decoder.save_pretrained(run_dir / "checkpoints" / f"epoch-{epoch:04d}")
        model.decoder.save_pretrained(run_dir / "final_adapter")
        log_event("info", "complete", "SongGen LoRA training complete.", {"final_adapter": str(run_dir / "final_adapter")})


def generate_songgen(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    adapter = config.eval.adapter_path
    model, checkpoint, _vendor = load_songgen_model(config, adapter=adapter)
    songgen = import_songgen()
    device = torch.device(config.trainer.device)
    model.to(device).eval()
    torch.manual_seed(config.eval.seed)
    inputs = build_songgen_text_inputs(
        songgen,
        checkpoint,
        device,
        text=config.eval.style_prompt or "a polished song",
        lyrics=config.eval.lyrics or "la la la",
    )
    token_limit = _generation_token_limit(config, model)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("lora_" in name)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer",
                               blocks=_decoder_blocks(model)), torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=config.songgen.do_sample,
            guidance_scale=config.songgen.guidance_scale,
            min_new_tokens=token_limit,
            max_new_tokens=token_limit,
            num_return_sequences=1,
            use_cache=False,
        )
    output = config.eval.audio_output or (run_dir / "generated.wav")
    output = output if output.suffix else output / "songgen.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = int(model.config.sampling_rate)
    max_samples = int(config.songgen.duration_seconds * sample_rate)
    if isinstance(generated, tuple):
        acc, vocal = (np.asarray(item.detach().float().cpu().numpy()).squeeze() for item in generated)
        length = min(acc.size, vocal.size, max_samples)
        acc = acc.reshape(-1)[:length]
        vocal = vocal.reshape(-1)[:length]
        audio = acc + vocal
        sf.write(output.with_name(output.stem + "-accompaniment.wav"), acc, sample_rate)
        sf.write(output.with_name(output.stem + "-vocals.wav"), vocal, sample_rate)
    else:
        audio = np.asarray(generated.detach().float().cpu().numpy()).squeeze().reshape(-1)[:max_samples]
    sf.write(output, audio, sample_rate)
    update_metrics(1, 1, {"duration_seconds": len(audio) / sample_rate, "output": str(output)})
    log_event("info", "sample", "SongGen audio generated.", {"path": str(output)})
