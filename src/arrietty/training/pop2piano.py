"""Trainer and generation for Pop2Piano.

Pop2Piano is a T5 encoder-decoder that reads log-mel features of a pop recording and
writes the token stream of a piano cover. Training uses the model's sequence loss
with delta-encoded labels from `pop2piano_tokens.py`; the released forward tokenizer is
not the decoder's inverse. `get_mel_conditioner_outputs` prepends the composer token
to training inputs, matching the conditioning used in generation.
"""

from __future__ import annotations

import functools
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.pop2piano import variant_dir
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.training.pop2piano_data import Pop2PianoManifestDataset, collate_pop2piano

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"Pop2Piano checkpoint is missing: {path}")
    return path


def _load(config: RunConfig):
    from transformers import Pop2PianoForConditionalGeneration, Pop2PianoProcessor

    base = _base_dir(config)
    processor = Pop2PianoProcessor.from_pretrained(str(base))
    model = Pop2PianoForConditionalGeneration.from_pretrained(str(base))
    return model, processor, base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Pop2Piano PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _condition(model: Any, features: Any, composers: list[str]) -> Any:
    """Prepend the composer token, the way `generate` does before the encoder runs.

    `get_mel_conditioner_outputs` applies one composer to the whole batch, so a batch
    carrying several is conditioned per composer and reassembled in order rather than
    silently taking the first one.
    """
    import torch

    generation_config = model.generation_config
    conditioned = [None] * len(composers)
    for name in dict.fromkeys(composers):
        positions = [index for index, value in enumerate(composers) if value == name]
        # It returns `(features, attention_mask)` on both branches - the mask is None
        # when none was passed in, but the tuple is not.
        chunk, _mask = model.get_mel_conditioner_outputs(
            input_features=features[positions], composer=name, generation_config=generation_config
        )
        for offset, index in enumerate(positions):
            conditioned[index] = chunk[offset]
    return torch.stack(conditioned)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "pop2piano",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "audio in, symbolic out",
                "objective": "sequence cross-entropy over piano-cover tokens",
                "conditioning": f"composer identity ({config.pop2piano.composer} by default)",
                "note": (
                    "Labels are encoded with delta TOKEN_TIME, matching the decoder. The "
                    "released forward tokenizer writes absolute indices and is not its "
                    "inverse."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        return (*tuple(base.encoder.block), *tuple(base.decoder.block))
    except (AttributeError, TypeError) as exc:
        raise ConfigError("Pop2Piano T5 block layout changed") from exc


def train_pop2piano_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, processor, base = _load(config)
    pad_token_id = int(model.config.pad_token_id)

    wrapped = get_peft_model(
        model,
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
        ),
    ).to(device)
    inner = wrapped.get_base_model()
    trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError(
            "Pop2Piano LoRA matched nothing. This is a T5 stack: its attention "
            "projections are named q / k / v / o, not q_proj and friends."
        )
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        dataset = Pop2PianoManifestDataset(config, processor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=functools.partial(collate_pop2piano, pad_token_id=pad_token_id),
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Pop2Piano.",
            {
                "recordings": len(dataset),
                "composer": config.pop2piano.composer,
                "vocab_size": int(model.config.vocab_size),
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                features = batch["input_features"].to(device, dtype=torch.float32)
                labels = batch["labels"].to(device)
                conditioned = _condition(inner, features, batch["composers"])
                loss = wrapped(inputs_embeds=conditioned, labels=labels).loss
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(
                        step, total_steps,
                        {"loss": float(loss.detach()), "epoch": epoch + 1.0,
                         "chunks": float(features.shape[0])},
                    )

    adapter = run_dir / "final_adapter"
    wrapped.save_pretrained(str(adapter))
    _adapter_metadata(adapter, base, config)
    log_event(
        "info", "complete", "Pop2Piano LoRA training completed.",
        {"adapter": str(adapter), "base": str(base)},
    )


def generate_pop2piano(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Transcribe the first manifest recording into a piano cover."""
    preflight = Pop2PianoManifestDataset(config, processor=None, require_midi=False)
    path = preflight.audio_path(0)
    if not path.is_file():
        origin = "source audio file" if config.pop2piano.source_audio is not None else "manifest row 2 audio file"
        raise ConfigError(f"Pop2Piano {origin} is missing: {path}")

    import torch
    from peft import PeftModel

    section = config.pop2piano
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    model, processor, _ = _load(config)
    wrapped = (PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))) if config.eval.adapter_path else model)
    wrapped = wrapped.to(device).eval()
    dataset = Pop2PianoManifestDataset(config, processor, require_midi=False)
    inputs = dataset.features(0)
    composer = dataset.composer(0)
    freeze_loaded_model(wrapped)
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped), mode="generate"), torch.no_grad():
        generator = wrapped.get_base_model() if config.eval.adapter_path else wrapped
        tokens = generator.generate(
            input_features=inputs["input_features"].to(device),
            composer=composer,
            num_beams=section.num_beams,
        )

    decoded = processor.batch_decode(
        token_ids=tokens.cpu(), feature_extractor_output=inputs
    )
    midi = decoded["pretty_midi_objects"][0]

    configured = config.eval.audio_output or (run_dir / "pop2piano.wav")
    wav = configured if configured.suffix else configured / "pop2piano.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    midi_path = wav.with_suffix(".mid")
    midi.write(str(midi_path))
    notes = _render(config, midi_path, wav)

    log_event(
        "info", "sample", "Pop2Piano transcribed the recording into a piano cover.",
        {
            "midi": str(midi_path), "path": str(wav), "notes": notes,
            "composer": composer, "source": str(dataset.audio_path(0)),
            "chunks": int(inputs["input_features"].shape[0]),
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _render(config: RunConfig, midi_path: Path, wav_path: Path) -> int:
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    soundfont = config.pop2piano.soundfont_path
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
