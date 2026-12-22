from __future__ import annotations

import functools
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.mupt import variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.mupt_data import MuptManifestDataset, collate_mupt
from arrietty.training.mupt_tokenizer import load_tokenizer

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"MuPT checkpoint is missing: {path}")
    return path


def _load_base_model(base: Path, precision: str):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    return AutoModelForCausalLM.from_pretrained(str(base), dtype=dtype)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "mupt",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic multitrack ABC",
                "objective": "causal LM over the released SMT vocabulary",
                "tokenizer": "released MuPT tokenizer over <n>/<pad>-prepared text",
                "context_length": config.mupt.context_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_mupt_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    base = _base_dir(config)
    tokenizer = load_tokenizer(str(base))
    model = _load_base_model(base, config.trainer.precision)
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).to(device)

    dataset = MuptManifestDataset(config, tokenizer)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=functools.partial(collate_mupt, pad_token_id=tokenizer.pad_token_id),
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError("MuPT LoRA did not match any Llama projection modules")
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        optimizer = torch.optim.AdamW(
            trainable, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay
        )
        total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size))
        step = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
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
        final = run_dir / "final_adapter"
        model.save_pretrained(str(final))
        _adapter_metadata(final, base, config)
        log_event("info", "complete", "MuPT LoRA training completed.", {"adapter": str(final), "base": str(base)})


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MuPT PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed_generation(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _render_score(abc_text: str, abc_path: Path, midi_path: Path, wav_path: Path, soundfont: Path | None) -> int:
    """Write the ABC, convert to MIDI, and render playback. Returns the note count."""
    import soundfile as sf
    from music21 import converter

    abc_path.write_text(abc_text, encoding="utf-8")
    score = converter.parse(abc_text, format="abc").makeMeasures(inPlace=False)
    score.write("midi", fp=str(midi_path))

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        waveform = midi.synthesize(fs=44_100)
        sf.write(str(wav_path), waveform, 44_100, subtype="PCM_16")
    return notes


def generate_mupt(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    base = _base_dir(config)
    device = torch.device(config.trainer.device)
    tokenizer = load_tokenizer(str(base))
    model = _load_base_model(base, config.trainer.precision)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path)))
    model = model.to(device).eval()
    _seed_generation(config.eval.seed)

    # MuPT continues a score rather than following a description, so the prompt is
    # an ABC header; non-ABC natural-language style prompts (e.g. Studio defaults)
    # fall back to a valid ABC header so music21 can render the generated score.
    default_header = "X:1\nL:1/8\nQ:1/4=120\nM:4/4\nK:C\nV:1\n"
    raw_prompt = (config.eval.style_prompt or "").strip()
    is_abc_prompt = bool(raw_prompt) and any(
        raw_prompt.startswith(tag) or f"\n{tag}" in raw_prompt
        for tag in ("X:", "L:", "K:")
    )
    prompt = raw_prompt if is_abc_prompt else default_header
    if not prompt.endswith("\n"):
        prompt += "\n"
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ConfigError("MuPT prompt produced no tokens")
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    section = config.mupt
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"), torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=True,
            max_new_tokens=section.max_new_tokens,
            temperature=section.temperature,
            top_p=section.top_p,
            top_k=section.top_k if section.top_k > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
        )
    abc_text = tokenizer.decode(outputs[0].tolist())

    configured = config.eval.audio_output or (run_dir / "mupt.wav")
    wav = configured if configured.suffix else configured / "mupt.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    abc, midi = wav.with_suffix(".abc"), wav.with_suffix(".mid")
    try:
        notes = _render_score(abc_text, abc, midi, wav, section.soundfont_path)
    except Exception as error:  # noqa: BLE001 - a malformed score must not lose the ABC
        abc.write_text(abc_text, encoding="utf-8")
        raise ConfigError(
            f"MuPT produced ABC that does not render ({error}). The raw score is at {abc}."
        ) from error
    log_event(
        "info",
        "sample",
        "MuPT score and playback rendered.",
        {"abc": str(abc), "midi": str(midi), "path": str(wav), "notes": notes},
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})
