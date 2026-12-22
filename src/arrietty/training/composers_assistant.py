"""Trainer and generation for Composer's Assistant (plugin releases 2.1 and 1.1.3).

Training examples are upstream's own, from the pipeline of the checkpoint's release. Each MIDI file is cleaned once by
`preprocess_midi_to_save_dict`; every epoch, `_build_finetune_train_data_infill` draws that song's examples again -
masked slices of 4 to 20 measures, upstream's mask patterns (and, in 2.x, its instructions and permuted extra ids), and a
transposition that depends on the epoch - exactly as its data builder does per epoch. The objective is T5's
cross-entropy on the label string, with inputs padded by the pad token and labels by -100 (`batch_padder`), and examples
longer than 1,650 tokens dropped. LoRA adapts the attention projections.

Generation reads a MIDI file, masks the requested tracks over the requested measures, widens the unmasked context while
the prompt fits 1,650 tokens, samples with the plugin's settings, writes each generated span back to its cell, and saves
the song as MIDI.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.composers_assistant import release_for, variant_dir
from arrietty.training.composers_assistant_data import collate, epoch_examples, read_midis
from arrietty.training.composers_assistant_runtime import (
    choose_slice,
    canonical_anchors,
    dump,
    generate_fill,
    load_model,
    load_song,
    load_vendor,
    save_dict,
    tokenizer,
    vendor_root,
    write_fill,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> random.Random:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return random.Random(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Composer's Assistant adapter found under {path}")
    return candidates[-1].parent


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        return (*tuple(base.encoder.block), *tuple(base.decoder.block))
    except (AttributeError, TypeError) as exc:
        raise ConfigError("Composer's Assistant T5 block layout changed") from exc


def train_composers_assistant_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    section = config.composers_assistant
    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    vendor = vendor_root(config)
    upstream = load_vendor(vendor)
    tok = tokenizer(upstream)
    songs = []
    for path in read_midis(config):
        data = save_dict(upstream, path)
        if data is None:
            log_event("warning", "skip", f"Composer's Assistant could not read {path.name}", {"path": str(path)})
            continue
        songs.append((path.name, data))
    if not songs:
        raise ConfigError("No readable MIDI files in the Composer's Assistant manifest")

    model = load_model(variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant), device)
    model = get_peft_model(model, LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                                             target_modules=list(config.lora.target_modules), task_type="SEQ_2_SEQ_LM"))
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model)):
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("Composer's Assistant LoRA matched nothing; T5 attention projections are q, k, v, o")
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision == "bf16")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log_event("info", "launch", "Launching arrietty-native Composer's Assistant.", {
            "variant": config.trainer.model_variant, "pipeline": str(vendor), "songs": len(songs),
            "trainable_parameters": sum(p.numel() for p in trainable),
        })

        started = time.monotonic()
        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            examples = epoch_examples(upstream, tok, songs, epoch, section.examples_per_epoch_scale)
            if not examples:
                raise ConfigError(f"Upstream's builder produced no infill examples at epoch {epoch}; the songs may be too short")
            rng.shuffle(examples)
            batches = math.ceil(len(examples) / batch_size)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches):
                batch = collate(examples[position * batch_size:(position + 1) * batch_size], tok.pad_id(), device)
                with autocast:
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise ConfigError(f"Composer's Assistant loss is not finite at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, config.trainer.max_grad_norm, error_if_nonfinite=True,
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, step, {
                        "loss": losses[-1], "epoch": float(epoch), "examples": float(len(examples)),
                        "grad_norm": float(grad_norm), "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    })
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"Composer's Assistant epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}",
                      {"loss": mean, "examples": len(examples)})

    final = run_dir / "final_adapter"
    model.save_pretrained(str(final))
    repository, tag, _ = release_for(config.trainer.model_variant)
    metadata = json.loads((final / "adapter_config.json").read_text(encoding="utf-8"))
    metadata["arrietty"] = {"backend": "composers_assistant", "variant": config.trainer.model_variant,
                            "base": f"{repository} {tag}", "terms": "MIT"}
    (final / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    log_event("info", "complete", "Composer's Assistant LoRA training completed.", {
        "adapter": str(final), "steps": step, "train_seconds": round(time.monotonic() - started, 1), "peak_vram_gb": round(peak, 3),
    })


def generate_composers_assistant(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    section = config.composers_assistant
    if section.midi_path is None:
        raise ConfigError("composers_assistant.midi_path is required: Composer's Assistant rewrites measures of a MIDI song")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    upstream = load_vendor(vendor_root(config))
    tok = tokenizer(upstream)
    song = load_song(upstream, Path(section.midi_path))
    n_measures = song.get_n_measures()
    end = min(section.end_measure, n_measures)
    if section.start_measure >= end:
        raise ConfigError(f"{Path(section.midi_path).name} has {n_measures} measures; start_measure {section.start_measure} is past its end")
    tracks = section.tracks or list(range(len(song.tracks)))
    if any(t >= len(song.tracks) for t in tracks):
        raise ConfigError(f"{Path(section.midi_path).name} has {len(song.tracks)} tracks after cleaning; tracks {tracks} are out of range")
    # measure by measure, track by track: the order both releases number extra ids in
    masks = [(track, measure) for measure in range(section.start_measure, end) for track in sorted(tracks)]
    if len(masks) > 256:
        raise ConfigError("Composer's Assistant can fill at most 256 track-measures at once (its extra ids)")

    model = load_model(variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant), device)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter))
    freeze_loaded_model(model.eval())
    measure_slice, prompt = choose_slice(upstream, tok, song, masks, section.start_measure, end)
    expected_anchors = canonical_anchors(upstream, song, masks)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model), mode="generate"):
        output = generate_fill(model, tok, prompt, section.temperature, device)
    written = write_fill(upstream, song, masks, output)
    configured = config.eval.audio_output or (run_dir / "composers_assistant.wav")
    wav = configured if configured.suffix else configured / "composers_assistant.wav"
    wav = wav.with_suffix(".wav")
    midi = wav.with_suffix(".mid")
    dump(upstream, song, midi, masks=masks, expected_anchors=expected_anchors)
    rendered_notes = _render(section.soundfont_path, midi, wav)
    payload = {"path": str(wav), "midi": str(midi), "rendered_notes": rendered_notes, "measure_slice": list(measure_slice),
               "prompt_tokens": len(tok.Encode(prompt)), "adapter": str(adapter) if adapter else None,
               "variant": config.trainer.model_variant, **written}
    log_event("info", "sample", "Composer's Assistant filled the masked measures.", payload)
    update_metrics(1, 1, {"output": str(midi), "notes_written": float(written["notes_written"])})


def _render(soundfont: Path | None, midi_path: Path, wav_path: Path) -> int:
    """Playback audio for the filled song, as the other MIDI backends render it."""
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if soundfont is not None and Path(soundfont).is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
