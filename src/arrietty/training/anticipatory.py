"""Trainer and infilling for the Anticipatory Music Transformer.

The model is a GPT-2 over the anticipation vocabulary, so the objective is the plain
causal loss. The interesting part is what the sequence contains: `anticipatory_data.py`
interleaves controls ahead of the events they describe, which is what the released
model was trained on and what makes infilling possible at all.

Generation is not `model.generate`. The library's `sample.generate` walks the sequence
in time rather than in tokens, so it can be told to produce exactly the span between
two moments while the surrounding music is supplied as context and controls. That is
the capability this backend exists for.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.assets.anticipatory import variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.anticipatory_data import (
    EVENT_SIZE,
    AnticipatoryManifestDataset,
    as_controls,
    collate_anticipatory,
    load_events,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
    """Hash each state tensor individually while building the training-state audit."""
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    trainable: dict[str, dict[str, Any]] = {}
    trainable_digest = hashlib.sha256()
    frozen_digest = hashlib.sha256()
    frozen_tensors = 0
    for name, value in model.state_dict().items():
        digest = _tensor_sha256(value)
        encoded = f"{name}\0{value.dtype}\0{tuple(value.shape)}\0{digest}\n".encode()
        if name in trainable_names:
            trainable[name] = {
                "dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest,
            }
            trainable_digest.update(encoded)
        else:
            frozen_digest.update(encoded)
            frozen_tensors += 1
    if set(trainable) != trainable_names:
        missing = sorted(trainable_names - set(trainable))
        raise ConfigError(f"Anticipatory state_dict omits trainable tensors: {missing[:8]}")
    return {
        "trainable": trainable, "trainable_sha256": trainable_digest.hexdigest(),
        "frozen_sha256": frozen_digest.hexdigest(), "frozen_tensors": frozen_tensors,
    }


def _optimizer_step(optimizer: Any, trainable: list[Any], max_grad_norm: float) -> tuple[float, float]:
    import torch

    norm = torch.nn.utils.clip_grad_norm_(
        trainable, max_grad_norm, error_if_nonfinite=True,
    )
    grad_norm = float(norm)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ConfigError(
            f"Anticipatory gradient norm must be finite and positive; got {grad_norm}"
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(
            f"Anticipatory learning rate must be finite and positive; got {learning_rate}"
        )
    optimizer.step()
    return grad_norm, learning_rate


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"Anticipatory checkpoint is missing: {path}")
    return path


def _load(config: RunConfig):
    from transformers import AutoModelForCausalLM

    base = _base_dir(config)
    # The checkpoints carry a `token_out_embeddings` key that transformers reports as
    # UNEXPECTED. It is a null placeholder: the released model ties its embeddings, so
    # nothing is being discarded.
    model = AutoModelForCausalLM.from_pretrained(str(base))
    return model, base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Anticipatory PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    # The released extractors draw from `np.random` directly, so seeding torch alone
    # would leave the control pattern unreproducible.
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    section = config.anticipatory
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "anticipatory",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic",
                "objective": "causal language modelling over anticipated event streams",
                "control_extraction": {
                    "mode": section.train_control_mode,
                    "ratio": section.control_ratio,
                    "instruments": list(section.control_instruments),
                    "delta_centiseconds": section.anticipation_delta,
                },
                "note": (
                    "Trained with controls interleaved ahead of their events. An adapter "
                    "trained with control_ratio 0 is a plain LM adapter and will not "
                    "infill."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_anticipatory_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, base = _load(config)
    # The vocabulary has no pad token; padding rides on the attention mask and the
    # -100 labels, so any in-range id would do. Zero is the time-zero token.
    pad_token_id = 0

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
    trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError(
            "Anticipatory LoRA matched nothing. This is a GPT-2 stack: its projections "
            "are Conv1D modules named c_attn and c_proj, not q_proj and friends."
        )
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event):
        state_before = _training_state_audit(wrapped)

        dataset = AnticipatoryManifestDataset(config, seed=config.eval.seed)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=functools.partial(collate_anticipatory, pad_token_id=pad_token_id),
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Anticipatory Music Transformer.",
            {
                "pieces": len(dataset),
                "control_mode": config.anticipatory.train_control_mode,
                "control_ratio": config.anticipatory.control_ratio,
                "vocab_size": int(model.config.vocab_size),
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, (inputs, labels, attention) in enumerate(loader):
                loss = wrapped(
                    input_ids=inputs.to(device),
                    attention_mask=attention.to(device),
                    labels=labels.to(device),
                ).loss
                if not torch.isfinite(loss):
                    raise ConfigError(
                        f"Anticipatory loss is non-finite before optimizer step {step + 1}"
                    )
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    grad_norm, learning_rate = _optimizer_step(
                        optimizer, trainable, config.trainer.max_grad_norm,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_steps, {
                        "loss": float(loss.detach()), "grad_norm": grad_norm,
                        "learning_rate": learning_rate, "optimizer_steps": float(step),
                        "epoch": epoch + 1.0,
                    })

        state_after = _training_state_audit(wrapped)
        changed_trainable = sorted(
            name for name, digest in state_after["trainable"].items()
            if state_before["trainable"].get(name) != digest
        )
        if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
            raise ConfigError("Anticipatory training changed frozen base state")
        if not any("lora_B" in name for name in changed_trainable):
            raise ConfigError("Anticipatory training did not update any lora_B tensor")

        adapter = run_dir / "final_adapter"
        wrapped.save_pretrained(str(adapter))
        _adapter_metadata(adapter, base, config)
        audit_path = adapter / "training_audit.json"
        audit_path.write_text(json.dumps({
            "format_version": 1, "optimizer_steps": step,
            "frozen_before_sha256": state_before["frozen_sha256"],
            "frozen_after_sha256": state_after["frozen_sha256"],
            "frozen_tensors": state_after["frozen_tensors"],
            "trainable_before": state_before["trainable"],
            "trainable_after": state_after["trainable"],
            "trainable_before_sha256": state_before["trainable_sha256"],
            "trainable_after_sha256": state_after["trainable_sha256"],
            "changed_trainable": changed_trainable,
        }, indent=2), encoding="utf-8")
        log_event(
            "info", "complete", "Anticipatory LoRA training completed.",
            {
                "adapter": str(adapter), "base": str(base), "optimizer_steps": step,
                "training_audit": str(audit_path), "changed_trainable": len(changed_trainable),
                "frozen_equal": True,
            },
        )


def _tempo_segments(midi: Any) -> list[tuple[int, float, int]]:
    """Return (absolute tick, absolute seconds, tempo) for a MIDI tempo map."""
    import mido

    changes = [(0, 500_000)]
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                changes.append((tick, int(message.tempo)))
    ordered: list[tuple[int, int]] = []
    for tick, tempo in sorted(changes, key=lambda item: item[0]):
        if ordered and ordered[-1][0] == tick:
            ordered[-1] = (tick, tempo)
        else:
            ordered.append((tick, tempo))
    result, seconds = [], 0.0
    previous_tick, previous_tempo = ordered[0]
    result.append((previous_tick, seconds, previous_tempo))
    for tick, tempo in ordered[1:]:
        seconds += mido.tick2second(tick - previous_tick, midi.ticks_per_beat, previous_tempo)
        result.append((tick, seconds, tempo))
        previous_tick, previous_tempo = tick, tempo
    return result


def _tick_to_seconds(tick: int, midi: Any, segments: list[tuple[int, float, int]]) -> float:
    import mido

    start_tick, start_seconds, tempo = segments[0]
    for candidate in segments[1:]:
        if candidate[0] > tick:
            break
        start_tick, start_seconds, tempo = candidate
    return start_seconds + mido.tick2second(tick - start_tick, midi.ticks_per_beat, tempo)


def _seconds_to_tick(seconds: float, midi: Any, segments: list[tuple[int, float, int]]) -> int:
    import mido

    start_tick, start_seconds, tempo = segments[0]
    for candidate in segments[1:]:
        if candidate[1] > seconds:
            break
        start_tick, start_seconds, tempo = candidate
    return start_tick + int(round(mido.second2tick(seconds - start_seconds, midi.ticks_per_beat, tempo)))


def _merge_generated_span(
    source_path: Path, generated_midi: Any, output_path: Path, *, start: float, end: float
) -> int:
    """Preserve the source MIDI and replace only notes whose onsets are in the span."""
    import mido

    source = mido.MidiFile(str(source_path))
    source_segments = _tempo_segments(source)
    generated_segments = _tempo_segments(generated_midi)
    used_channels: set[int] = set()

    # Remove a source note-on and its matching note-off only when its onset belongs
    # to the target span. Notes crossing either boundary keep their original duration.
    for track in source.tracks:
        absolute = 0
        active: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        remove: set[int] = set()
        for index, message in enumerate(track):
            absolute += message.time
            if hasattr(message, "channel"):
                used_channels.add(int(message.channel))
            if message.type == "note_on" and message.velocity > 0:
                in_span = start <= _tick_to_seconds(absolute, source, source_segments) < end
                active.setdefault((message.channel, message.note), []).append((index, in_span))
                if in_span:
                    remove.add(index)
            elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
                queue = active.get((message.channel, message.note), [])
                if queue:
                    onset_index, in_span = queue.pop(0)
                    if in_span:
                        remove.update((onset_index, index))
        absolute = 0
        kept: list[tuple[int, Any]] = []
        for index, message in enumerate(track):
            absolute += message.time
            if index not in remove:
                kept.append((absolute, message))
        previous = 0
        rebuilt = []
        for tick, message in kept:
            rebuilt.append(message.copy(time=tick - previous))
            previous = tick
        track[:] = rebuilt

    # Read only real decoded model notes. Programs and drum identity come from the
    # decoded MIDI; unused channels prevent program changes from altering source music.
    decoded: list[tuple[float, float, int, int, int, bool]] = []
    for track in generated_midi.tracks:
        absolute = 0
        programs = {channel: 0 for channel in range(16)}
        active: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
        for message in track:
            absolute += message.time
            seconds = _tick_to_seconds(absolute, generated_midi, generated_segments)
            if message.type == "program_change":
                programs[message.channel] = int(message.program)
            elif message.type == "note_on" and message.velocity > 0:
                active.setdefault((message.channel, message.note), []).append(
                    (seconds, int(message.velocity), programs[message.channel])
                )
            elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
                queue = active.get((message.channel, message.note), [])
                if queue:
                    onset, velocity, program = queue.pop(0)
                    if start <= onset < end and seconds > onset:
                        decoded.append((onset, seconds, int(message.note), velocity, program, message.channel == 9))
    if not decoded:
        raise ConfigError("Anticipatory model decoded no notes with onsets inside the requested span")

    groups: dict[tuple[int, bool], list[tuple[float, float, int, int]]] = {}
    for onset, offset, note, velocity, program, drum in decoded:
        groups.setdefault((program, drum), []).append((onset, offset, note, velocity))
    free_channels = [channel for channel in range(16) if channel != 9 and channel not in used_channels]
    for (program, drum), notes in sorted(groups.items()):
        if drum:
            continue
        if free_channels:
            channel = free_channels.pop(0)
        else:
            raise ConfigError("Anticipatory output needs an unused MIDI channel to preserve source programs")
        events: list[tuple[int, int, Any]] = []
        if not drum:
            events.append((0, 0, mido.Message("program_change", channel=channel, program=program, time=0)))
        for onset, offset, note, velocity in notes:
            on_tick = _seconds_to_tick(onset, source, source_segments)
            off_tick = max(on_tick + 1, _seconds_to_tick(offset, source, source_segments))
            events.extend([
                (on_tick, 1, mido.Message("note_on", channel=channel, note=note, velocity=velocity, time=0)),
                (off_tick, 0, mido.Message("note_off", channel=channel, note=note, velocity=0, time=0)),
            ])
        events.sort(key=lambda item: (item[0], item[1]))
        track = mido.MidiTrack()
        previous = 0
        for tick, _order, message in events:
            track.append(message.copy(time=tick - previous))
            previous = tick
        source.tracks.append(track)

    drum_notes = [item for (program, drum), notes in groups.items() if drum
                  for item in ((onset, offset, note, velocity, program) for onset, offset, note, velocity in notes)]
    if drum_notes:
        source_drum_notes: list[tuple[int, int, int]] = []
        channel_state: list[int] = []
        program_event_ticks: list[int] = []
        program_changes: list[tuple[int, int]] = [(0, 0)]
        for track in source.tracks:
            absolute = 0
            active: dict[int, list[int]] = {}
            for message in track:
                absolute += message.time
                if not hasattr(message, "channel") or message.channel != 9:
                    continue
                if message.type == "program_change":
                    program_changes.append((absolute, int(message.program)))
                    program_event_ticks.append(absolute)
                elif message.type in {"control_change", "pitchwheel", "aftertouch", "polytouch"}:
                    channel_state.append(absolute)
                elif message.type == "note_on" and message.velocity > 0:
                    active.setdefault(message.note, []).append(absolute)
                elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
                    queue = active.get(message.note, [])
                    if queue:
                        source_drum_notes.append((queue.pop(0), absolute, int(message.note)))

        converted = [
            (_seconds_to_tick(onset, source, source_segments),
             max(_seconds_to_tick(onset, source, source_segments) + 1,
                 _seconds_to_tick(offset, source, source_segments)),
             note, velocity, program)
            for onset, offset, note, velocity, program in drum_notes
        ]
        for on_tick, off_tick, note, _velocity, _program in converted:
            if any(max(on_tick, source_on) < min(off_tick, source_off)
                   for source_on, source_off, _source_note in source_drum_notes):
                raise ConfigError(
                    "Anticipatory decoded drums overlap preserved source drums on MIDI channel 9"
                )
            if any(on_tick < tick < off_tick for tick in program_event_ticks):
                raise ConfigError(
                    "Anticipatory decoded drums overlap preserved channel-9 program events"
                )
            if any(tick < off_tick for tick in channel_state):
                raise ConfigError(
                    "Anticipatory decoded drums cannot isolate persistent source channel-9 controller state"
                )
            if any(off_tick == source_on and note == source_note
                   for source_on, _source_off, source_note in source_drum_notes):
                raise ConfigError(
                    "Anticipatory decoded drum note-off collides with a preserved source drum onset"
                )
        for index, left in enumerate(converted):
            for right in converted[index + 1:]:
                if max(left[0], right[0]) < min(left[1], right[1]):
                    if left[4] != right[4] or left[2] == right[2]:
                        raise ConfigError(
                            "Anticipatory decoded drums have an ambiguous overlapping channel-9 program or pitch"
                        )

        def source_drum_program(tick: int) -> int:
            value = 0
            for change_tick, program in sorted(program_changes, key=lambda item: item[0]):
                if change_tick > tick:
                    break
                value = program
            return value

        # Overlapping different pitches with the same kit form one safe cluster.
        clusters: list[tuple[int, int, int, list[tuple[int, int, int, int, int]]]] = []
        for note in sorted(converted):
            if clusters and note[0] < clusters[-1][1]:
                start_tick, end_tick, program, members = clusters[-1]
                clusters[-1] = (start_tick, max(end_tick, note[1]), program, members + [note])
            else:
                clusters.append((note[0], note[1], note[4], [note]))
        drum_events: list[tuple[int, int, Any]] = []
        for start_tick, end_tick, program, members in clusters:
            drum_events.append((start_tick, 2, mido.Message(
                "program_change", channel=9, program=program, time=0
            )))
            for on_tick, off_tick, note, velocity, _program in members:
                drum_events.extend([
                    (on_tick, 3, mido.Message(
                        "note_on", channel=9, note=note, velocity=velocity, time=0
                    )),
                    (off_tick, 0, mido.Message(
                        "note_off", channel=9, note=note, velocity=0, time=0
                    )),
                ])
            drum_events.append((end_tick, 1, mido.Message(
                "program_change", channel=9, program=source_drum_program(end_tick), time=0
            )))
        drum_events.sort(key=lambda item: (item[0], item[1]))
        track = mido.MidiTrack()
        previous = 0
        for tick, _order, message in drum_events:
            track.append(message.copy(time=tick - previous))
            previous = tick
        source.tracks.append(track)
    source.save(str(output_path))
    return len(decoded)


def _sample_payload(
    *, midi_path: Path, wav_path: Path, notes: int, adapter: Path | None, span: tuple[float, float],
    mode: str, generated_events: int, generated_notes: int, source_events: int, source_path: Path,
) -> dict[str, Any]:
    return {
        "midi": str(midi_path), "path": str(wav_path), "notes": notes,
        "adapter": str(adapter.resolve()) if adapter else None, "span_seconds": list(span), "mode": mode,
        "generated_events": generated_events, "generated_notes": generated_notes,
        "source_events": source_events, "source": str(source_path),
    }


def generate_anticipatory(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Fill the configured span of the first manifest piece.

    Three modes, all using the same released sampler:

    * `anticipate`  - the whole piece is handed over, so the sampler anticipates the
      music after the gap and writes a span that leads into it.
    * `continue`    - only the music before the gap is given; the span is a continuation.
    * `autoregress` - no surrounding material at all; the span is written from nothing.
    """
    import torch
    from peft import PeftModel

    section = config.anticipatory
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    from anticipation import ops
    from anticipation.convert import events_to_midi
    from anticipation.sample import generate

    # Validate the selected score before loading checkpoint weights.
    source_path = _generation_source_path(config)
    source = load_events(source_path)
    total = ops.max_time(source, seconds=True)
    if section.infill_start >= total:
        raise ConfigError(
            f"anticipatory.infill_start {section.infill_start}s is past the end of "
            f"{source_path.name} ({total:.2f}s)"
        )

    model, _ = _load(config)
    adapter = _adapter_dir(config.eval.adapter_path).resolve() if config.eval.adapter_path else None
    wrapped = (PeftModel.from_pretrained(model, str(adapter)) if adapter else model)
    wrapped = wrapped.to(device).eval()
    # The sampler calls the model directly, so it needs the merged module rather than
    # the PEFT wrapper's `generate`, which is the Transformers one.
    inner = wrapped.get_base_model() if adapter else wrapped

    # Handing `generate` the whole piece does NOT infill. It treats everything after
    # `start_time` in `inputs` as controls, so the model would be given the very notes
    # it is meant to invent, and returns them verbatim. The gap has to be removed from
    # the inputs, and the music that follows it offered separately as controls.
    # `clip_duration=False` on both sides: the default truncates a note's duration at
    # the boundary, which silently shortens the music outside the span - and zeroes the
    # very last note, whose onset sits exactly at `max_time`, so it vanishes entirely.
    # Infilling must leave everything outside the gap exactly as it was.
    history = [] if section.control_mode == "autoregress" else ops.clip(
        source, 0.0, section.infill_start, clip_duration=False
    )
    tail: list[int] = []
    if section.control_mode == "anticipate":
        tail = ops.clip(source, section.infill_end, total, clip_duration=False)

    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, mode="infer"), torch.no_grad():
        generated = generate(
            inner,
            start_time=section.infill_start,
            end_time=section.infill_end,
            inputs=history or None,
            controls=as_controls(tail) if tail else None,
            top_p=section.top_p,
            delta=section.anticipation_delta,
        )
    filled = ops.clip(generated, section.infill_start, section.infill_end)

    configured = config.eval.audio_output or (run_dir / "anticipatory.wav")
    wav = configured if configured.suffix else configured / "anticipatory.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    midi_path = wav.with_suffix(".mid")
    generated_notes = _merge_generated_span(
        source_path, events_to_midi(filled), midi_path,
        start=section.infill_start, end=section.infill_end,
    )
    notes = _render(config, midi_path, wav)

    log_event(
        "info", "sample", "Anticipatory Music Transformer filled the span.",
        _sample_payload(
            midi_path=midi_path, wav_path=wav, notes=notes, adapter=adapter,
            span=(section.infill_start, section.infill_end), mode=section.control_mode,
            generated_events=len(filled) // EVENT_SIZE, generated_notes=generated_notes,
            source_events=len(source) // EVENT_SIZE, source_path=source_path,
        ),
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes),
                          "generated_events": float(len(filled) // EVENT_SIZE)})


def _generation_source_path(config: RunConfig) -> Path:
    """Resolve the selected source without reading a manifest an override bypasses."""
    explicit = config.anticipatory.source_midi_path
    if explicit is not None:
        return Path(explicit)
    return AnticipatoryManifestDataset(config, seed=config.eval.seed).midi_path(0)


def _render(config: RunConfig, midi_path: Path, wav_path: Path) -> int:
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    soundfont = config.anticipatory.soundfont_path
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
