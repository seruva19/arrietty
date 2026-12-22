from __future__ import annotations

import functools
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.midi_llm import variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.midi_llm_data import (
    LLAMA_VOCAB_SIZE,
    MIDI_BOS_TOKEN,
    MidiLlmManifestDataset,
    caption_prefix,
    collate_midi_llm,
    has_excessive_notes,
    tokens_to_midi,
    trim_to_events,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"MIDI-LLM checkpoint is missing: {path}")
    return path


def _load_tokenizer(base: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    if tokenizer.pad_token_id is None:
        # Llama ships no pad row; padded positions are masked out anyway, so any
        # in-vocabulary row works and EOS keeps generation behaviour unchanged.
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_base_model(base: Path, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype, torch.float32)
    return AutoModelForCausalLM.from_pretrained(str(base), dtype=torch_dtype)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "midi_llm",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic MIDI",
                "objective": "causal LM over caption tokens and Anticipation MIDI events",
                "loss_on_text": config.midi_llm.loss_on_text,
                "context_length": config.midi_llm.context_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_midi_llm_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    base = _base_dir(config)
    tokenizer = _load_tokenizer(base)
    model = _load_base_model(base, config.trainer.precision)
    adapter_config = LoraConfig(
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=list(config.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, adapter_config).to(device)

    dataset = MidiLlmManifestDataset(config, tokenizer)
    pad_token_id = int(tokenizer.pad_token_id)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=functools.partial(collate_midi_llm, pad_token_id=pad_token_id),
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError("MIDI-LLM LoRA did not match any Llama projection modules")
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        optimizer = torch.optim.AdamW(
            trainable, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay
        )
        total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size))
        step = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        final = run_dir / "final_adapter"
        for epoch in range(1, config.trainer.epochs + 1):
            losses: list[float] = []
            for inputs, labels, attention in loader:
                outputs = model(
                    input_ids=inputs.to(device),
                    attention_mask=attention.to(device),
                    labels=labels.to(device),
                )
                loss = outputs.loss / config.trainer.gradient_accumulation
                loss.backward()
                step += 1
                if step % config.trainer.gradient_accumulation == 0 or step == total:
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()) * config.trainer.gradient_accumulation)
            average = sum(losses) / max(1, len(losses))
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                target = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
                model.save_pretrained(str(target))
                _adapter_metadata(target, base, config)
            update_metrics(min(step, total), total, {"loss": average, "epoch": float(epoch)})
        model.save_pretrained(str(final))
        _adapter_metadata(final, base, config)
        log_event("info", "complete", "MIDI-LLM LoRA training completed.", {"adapter": str(final), "base": str(base)})


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MIDI-LLM PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed_generation(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _render_audio(midi_path: Path, wav_path: Path, soundfont: Path | None) -> None:
    import soundfile as sf

    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
        return
    import pretty_midi

    waveform = pretty_midi.PrettyMIDI(str(midi_path)).synthesize(fs=44_100)
    sf.write(str(wav_path), waveform, 44_100, subtype="PCM_16")


def generate_midi_llm(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    prompt = (config.eval.style_prompt or "").strip()
    if not prompt:
        raise ConfigError("eval.style_prompt is required: MIDI-LLM generates from a text description")

    base = _base_dir(config)
    device = torch.device(config.trainer.device)
    tokenizer = _load_tokenizer(base)
    model = _load_base_model(base, config.trainer.precision)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path)))
    model = model.to(device).eval()
    _seed_generation(config.eval.seed)

    encoded = tokenizer(caption_prefix(config, prompt), return_tensors="pt")
    input_ids = torch.cat(
        [encoded["input_ids"], torch.tensor([[MIDI_BOS_TOKEN]], dtype=torch.long)], dim=1
    ).to(device)
    # `pad_token` falls back to EOS, so transformers cannot infer the mask from the
    # input and warns that results may be unreliable. The prompt is never padded, so
    # the correct mask is simply all-ones.
    attention_mask = torch.ones_like(input_ids)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"), torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            max_new_tokens=config.midi_llm.max_new_tokens,
            temperature=config.midi_llm.temperature,
            top_p=config.midi_llm.top_p,
            pad_token_id=int(tokenizer.pad_token_id),
        )
    generated = [int(token) - LLAMA_VOCAB_SIZE for token in outputs[0, input_ids.shape[1] :].tolist()]
    events = trim_to_events(generated)
    if has_excessive_notes(events, config.midi_llm.max_notes_per_time):
        log_event(
            "warning",
            "sample",
            "MIDI-LLM output stacks more simultaneous notes than the configured limit.",
            {"limit": config.midi_llm.max_notes_per_time},
        )

    configured = config.eval.audio_output or (run_dir / "midi_llm.wav")
    wav = configured if configured.suffix else configured / "midi_llm.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    midi = wav.with_suffix(".mid")
    event_count, note_events = tokens_to_midi(events, midi)
    _render_audio(midi, wav, config.midi_llm.soundfont_path)
    log_event(
        "info",
        "sample",
        "MIDI-LLM score and playback rendered.",
        {"midi": str(midi), "path": str(wav), "events": event_count, "note_events": note_events},
    )
    update_metrics(1, 1, {"output": str(wav), "events": float(event_count), "note_events": float(note_events)})
