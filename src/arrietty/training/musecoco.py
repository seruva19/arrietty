"""Trainer and generation for MuseCoco.

Training adapts the attribute-to-music transformer. MIDI files are cut and described by upstream's extractor once; every
epoch draws each piece's given attributes again. The objective is fairseq's `cross_entropy` criterion as the checkpoint
was trained with it: the summed NLL of the music tokens and the final `</s>` - prefix positions padded out - divided by
the number of source tokens (`CommandDataset.collater`'s `ntokens`, which counts the prefix). Adam uses upstream's betas
(0.9, 0.98) and eps 1e-9. PEFT LoRA adapts the attention projections of all 24 layers.

The text-to-attribute classifier is not trained: its objective needs English descriptions paired with attribute labels,
which upstream synthesises with ChatGPT and templates, while a training row here is a MIDI file.

Generation reads the description with the classifier (or starts from "not given" everywhere), overrides the attributes
the config names, writes the attribute prefix, samples REMIGEN2 tokens and decodes them to MIDI, one file per sample,
and renders the first as audio.
"""

from __future__ import annotations

import json
import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.musecoco import BARS, GENRES, INSTRUMENTS, KEYS, RHYTHM_INTENSITIES, TEMPOS, TIME_SIGNATURES
from arrietty.assets.musecoco import A2M_REPO, A2M_SAFETENSORS, T2A_DIR, validate_musecoco_assets
from arrietty.training.musecoco_data import epoch_examples, fixed_examples, prepare_pieces, read_midis
from arrietty.training.musecoco_runtime import (
    EOS,
    SEP,
    collate,
    decode_midi,
    dictionary,
    inference_command,
    load_attribute_to_music,
    load_text_to_attribute,
    load_vendor,
    predict_labels,
    sample_music,
    token_nll,
    vendor_root,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")


def _tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    adapted = {name: _tensor_sha256(value) for name, value in model.state_dict().items() if name in trainable}
    frozen = hashlib.sha256()
    count = 0
    for name, value in model.state_dict().items():
        if name in trainable:
            continue
        frozen.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0{_tensor_sha256(value)}\n".encode())
        count += 1
    return {"adapted": adapted, "frozen_sha256": frozen.hexdigest(), "frozen_tensors": count}


def _seed(seed: int) -> Any:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MuseCoco adapter found under {path}")
    return candidates[-1].parent


def train_musecoco_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    rng = _seed(config.eval.seed)
    vendor = vendor_root(config)
    upstream = load_vendor(vendor)
    vocab = dictionary(vendor)
    pieces = prepare_pieces(upstream, read_midis(config), lambda message, data: log_event("warning", "skip", message, data))
    if not pieces:
        raise ConfigError("No MIDI file in the MuseCoco manifest yielded a piece upstream's extractor accepts")

    assets = validate_musecoco_assets(config.trainer.checkpoints_dir, config.trainer.model_variant)
    model = load_attribute_to_music(assets / A2M_SAFETENSORS, device)
    model.gradient_checkpointing = bool(config.trainer.gradient_checkpointing)
    targets = list(config.lora.target_modules) or list(LORA_TARGETS)
    model = get_peft_model(model, LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout, target_modules=targets))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ConfigError("MuseCoco LoRA matched nothing; the attention projections are q_proj, k_proj, v_proj, out_proj")
    if config.trainer.gradient_checkpointing:
        model._arrietty_gc_installed = True
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        state_before = _training_state_audit(model)
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config, betas=(0.9, 0.98), eps=1e-09)
        warmup = max(0, int(getattr(config.trainer, "warmup_steps", 0) or 0))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        updates_per_epoch = math.ceil(math.ceil(len(pieces) / batch_size) / accumulation)
        total_updates = updates_per_epoch * config.trainer.epochs
        autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.trainer.precision == "bf16")
        log_event("info", "launch", "Launching arrietty-native MuseCoco attribute-to-music LoRA.", {
            "variant": config.trainer.model_variant, "pieces": len(pieces), "trainable_parameters": sum(p.numel() for p in trainable),
            "music_tokens": sum(len(p["music"]) for p in pieces),
        })

        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            examples = epoch_examples(vocab, pieces, rng)
            order = rng.permutation(len(examples)).tolist()
            batches = math.ceil(len(examples) / batch_size)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for position in range(batches):
                batch = collate([examples[i] for i in order[position * batch_size:(position + 1) * batch_size]], device)
                with autocast:
                    nll, _ = token_nll(model, batch)
                loss = nll / batch["ntokens"]
                if not torch.isfinite(loss) or float(loss.detach()) <= 0:
                    raise ConfigError(f"MuseCoco loss is not finite and positive at epoch {epoch}")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == batches:
                    norm = torch.nn.utils.clip_grad_norm_(
                        trainable, config.trainer.max_grad_norm, error_if_nonfinite=True,
                    )
                    active_learning_rate = float(optimizer.param_groups[0]["lr"])
                    if not math.isfinite(float(norm)) or float(norm) <= 0:
                        raise ConfigError(f"MuseCoco gradient norm is not finite and positive at step {step}")
                    if not math.isfinite(active_learning_rate) or active_learning_rate <= 0:
                        raise ConfigError(f"MuseCoco learning rate is not finite and positive at step {step}")
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total_updates, {
                        "loss": losses[-1], "grad_norm": float(norm),
                        "learning_rate": active_learning_rate,
                        "next_learning_rate": scheduler.get_last_lr()[0],
                        "epoch": float(epoch), "positions": float(batch["ntokens"]),
                    })
            mean = sum(losses) / len(losses)
            log_event("info", "epoch", f"MuseCoco epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean, "pieces": len(examples)})

        state_after = _training_state_audit(model)
        changed = sorted(
            name for name, digest in state_after["adapted"].items()
            if state_before["adapted"].get(name) != digest
        )
        if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
            raise ConfigError("MuseCoco training changed frozen base state")
        if not any("lora_B" in name for name in changed):
            raise ConfigError("MuseCoco training did not update any lora_B tensor")
        final = run_dir / "final_adapter"
        model.save_pretrained(str(final))
        metadata = json.loads((final / "adapter_config.json").read_text(encoding="utf-8"))
        metadata["arrietty"] = {"backend": "musecoco", "variant": config.trainer.model_variant, "base": f"{A2M_REPO[0]}@{A2M_REPO[1]}",
                                "terms": "Apache-2.0 weights; MIT code"}
        (final / "adapter_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (final / "training_audit.json").write_text(json.dumps({
            "format_version": 1, "steps": step,
            "frozen_before_sha256": state_before["frozen_sha256"],
            "frozen_after_sha256": state_after["frozen_sha256"],
            "frozen_tensors": state_after["frozen_tensors"],
            "adapted_before": state_before["adapted"], "adapted_after": state_after["adapted"],
            "changed_adapted": changed,
        }, indent=2), encoding="utf-8")
        log_event("info", "complete", "MuseCoco LoRA training completed.", {"adapter": str(final), "steps": step})


def not_given_labels() -> dict[str, Any]:
    """Every attribute "not given": the last class of each head (`att_key.json` / `num_labels.json` sizes)."""
    na = lambda n: [0] * (n - 1) + [1]  # noqa: E731
    return {"I1s2": [na(3) for _ in INSTRUMENTS], "R1": na(3), "R3": na(4), "S2s1": na(18), "S4": [na(3) for _ in GENRES],
            "B1s1": na(5), "TS1s1": na(8), "K1": na(3), "T1s1": na(4), "P4": na(13), "EM1": na(5), "TM1": na(6)}


def apply_attributes(labels: dict[str, Any], section: Any) -> dict[str, Any]:
    """Named attributes replace the classifier's reading: listed instruments and genres are given as present (the rest
    of that attribute "not given"), and each single-valued attribute is one-hot at its class."""
    one_hot = lambda n, i: [1 if j == i else 0 for j in range(n)]  # noqa: E731
    labels = json.loads(json.dumps(labels))
    if section.instruments:
        labels["I1s2"] = [[1, 0, 0] if name in section.instruments else [0, 0, 1] for name in INSTRUMENTS]
    if section.genres:
        labels["S4"] = [[1, 0, 0] if name in section.genres else [0, 0, 1] for name in GENRES]
    for key, value, classes, size in (("T1s1", section.tempo, TEMPOS, 4), ("TS1s1", section.time_signature, TIME_SIGNATURES, 8),
                                      ("K1", section.key, KEYS, 3), ("B1s1", section.bars, BARS, 5), ("R3", section.rhythm_intensity, RHYTHM_INTENSITIES, 4)):
        if value:
            labels[key] = one_hot(size, classes.index(value))
    return labels


def generate_musecoco(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    section = config.musecoco
    if not section.prompt and not section.has_attributes():
        raise ConfigError("MuseCoco generation needs musecoco.prompt or at least one attribute")
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    vendor = vendor_root(config)
    upstream = load_vendor(vendor)
    vocab = dictionary(vendor)
    root = validate_musecoco_assets(config.trainer.checkpoints_dir, config.trainer.model_variant)

    labels = not_given_labels()
    if section.prompt:
        classifier, tokenizer, att_key = load_text_to_attribute(root / T2A_DIR, vendor, device)
        labels = predict_labels(classifier, tokenizer, att_key, [section.prompt], device)[0]
        del classifier
    labels = apply_attributes(labels, section)
    command = inference_command(labels)
    prefix = vocab.encode(command) + [vocab.index(SEP)]
    sep_pos = len(prefix) if section.positions == "training" else len(prefix) - 1  # upstream: the prefix without <sep>

    model = load_attribute_to_music(root / A2M_SAFETENSORS, device)
    adapter = None
    if config.eval.adapter_path is not None:
        adapter = _adapter_dir(config.eval.adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.requires_grad_(False)
    generator = torch.Generator(device=device).manual_seed(int(config.eval.seed))
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"):
        rows = sample_music(model, prefix, sep_pos, section.num_samples, top_k=section.top_k, temperature=section.temperature,
                            min_len=section.min_length, max_len=section.max_length, generator=generator)

    configured = config.eval.audio_output or (run_dir / "musecoco.wav")
    wav = (configured if configured.suffix else configured / "musecoco.wav").with_suffix(".wav")
    midis, lengths = [], []
    for index, row in enumerate(rows):
        music = row[len(prefix) + 1:]
        if music and music[-1] == EOS:
            music = music[:-1]
        midi_path = wav.with_suffix(".mid") if index == 0 else wav.with_name(f"{wav.stem}_{index}.mid")
        try:
            decode_midi(upstream, vocab.string(music), midi_path)
        except Exception as error:
            raise ConfigError(f"MuseCoco sample {index} did not decode to MIDI ({len(music)} tokens): {error}") from error
        midis.append(str(midi_path))
        lengths.append(len(music))
    rendered = _render(section.soundfont_path, Path(midis[0]), wav)
    payload = {"path": str(wav), "midi": midis, "tokens": lengths, "rendered_notes": rendered, "attribute_tokens": command,
               "prompt": section.prompt, "adapter": str(adapter) if adapter else None, "positions": section.positions}
    log_event("info", "sample", "MuseCoco wrote MIDI from the attributes.", payload)
    update_metrics(1, 1, {"output": midis[0], "tokens": float(lengths[0])})


def _render(soundfont: Path | None, midi_path: Path, wav_path: Path) -> int:
    """Playback audio for the first sample, as the other MIDI backends render it."""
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


__all__ = ["train_musecoco_lora", "generate_musecoco", "apply_attributes", "not_given_labels", "fixed_examples"]
