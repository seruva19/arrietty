"""Offline V4 RST VEL 4L adapter runtime.

The full-token training objective is reconstructed from the adjacent published
8L maker, not a claim about the released 4L checkpoint's training history.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model, tensor_bytes_for_audit
from arrietty.file_hashing import sha256_stream
from arrietty.configs.ultimate_drums import (
    CHECKPOINT_BYTES, CHECKPOINT_FILENAME, CHECKPOINT_REVISION, CHECKPOINT_SHA256,
    MAX_SEQUENCE_LENGTH, MODEL_DEPTH, MODEL_DIM, MODEL_HEADS, PAD_TOKEN,
    SOURCE_REVISION, VOCAB_SIZE,
)


def _clamp(value: int, upper: int = 127) -> int:
    return min(upper, max(0, value))


def _notes(tmidix: Any, path: Path) -> list[list[Any]]:
    score = tmidix.midi2single_track_ms_score(str(path))
    enhanced = tmidix.advanced_score_processor(score, return_enhanced_score_notes=True)
    if not enhanced or not isinstance(enhanced[0], list) or not enhanced[0]:
        raise ConfigError(f"No valid MIDI notes: {path}")
    return tmidix.augment_enhanced_score_notes(enhanced[0], timings_divider=32)


def composition_tokens(notes: list[list[Any]]) -> list[int]:
    times = sorted({int(n[1]) for n in notes if n[3] != 9})
    if not times:
        raise ConfigError("Condition MIDI requires non-drum notes")
    previous = 0
    result: list[int] = []
    for time in times:
        delta = _clamp(time - previous)
        if delta:
            result.append(delta)
        previous = time
    if not result:
        raise ConfigError("Condition MIDI has no nonzero composition delta")
    return result


def encode_pair(tmidix: Any, condition: Path, target: Path) -> list[int]:
    """Reconstruct the V4 builder's interleaved, full-token example.

    The condition must equal the target's non-drum score: this prevents training
    on an unrelated arrangement while preserving the builder's mixed chords.
    """
    cond = _notes(tmidix, condition)
    notes = _notes(tmidix, target)
    melodic = lambda seq: sorted((int(n[1]), int(n[2]), int(n[4]), int(n[5])) for n in seq if n[3] != 9)
    if not melodic(cond) or melodic(cond) != melodic(notes):
        raise ConfigError("Condition must match the target's non-drum notes")
    if not any(n[3] == 9 for n in notes):
        raise ConfigError("Target MIDI requires channel-9 drums")
    return encode_quantized_notes(tmidix, notes)


def encode_quantized_notes(tmidix: Any, notes: list[list[Any]]) -> list[int]:
    """Pinned V4 builder lines 154–239, excluding pickle and corpus filters."""
    if not any(n[3] == 9 for n in notes):
        raise ConfigError("Target MIDI requires channel-9 drums")
    chords = tmidix.chordify_score([1000, notes])
    if not chords:
        raise ConfigError("No MIDI chords")
    previous = chords[0]
    previous.sort(key=lambda n: n[4])
    tokens: list[int] = []
    abs_time = ntime = pabs_time = pe = 0
    active = False
    for index, chord in enumerate(chords[:-1]):
        chord.sort(key=lambda n: n[4])
        current_channels = sorted({n[3] for n in chord})
        following = chords[index + 1]
        following_channels = sorted({n[3] for n in following})
        pabs_time = abs_time
        abs_time += _clamp(following[0][1] - previous[0][1])
        previous = following
        ndtime = _clamp(abs_time - ntime)
        if 9 in current_channels and len(current_channels) > 1:
            active = True
        if active and following_channels != [9]:
            tokens.append(ndtime)
            ntime = abs_time
            pe = pabs_time
        if 9 in current_channels:
            for note in chord:
                if note[3] != 9:
                    continue
                cdtime = _clamp(int(pabs_time - pe))
                pitch = max(1, min(127, int(note[4])))
                velocity = round(max(8, min(127, int(note[5]))) / 15)
                if abs_time - ntime < 128:
                    if cdtime:
                        tokens.append(128 + cdtime)
                    tokens.extend((256 + pitch, 384 + velocity))
                pe = pabs_time
        if 9 not in current_channels and active:
            tokens.extend((256, 384))
        if len(tokens) > MAX_SEQUENCE_LENGTH:
            break
    if not tokens:
        raise ConfigError("V4 builder produced no tokens for this MIDI pair")
    return tokens[:MAX_SEQUENCE_LENGTH + 1]


def padded_example(tokens: list[int]) -> list[int]:
    if len(tokens) < 2 or len(tokens) > MAX_SEQUENCE_LENGTH + 1 or any(not 0 <= t < PAD_TOKEN for t in tokens):
        raise ConfigError("Invalid V4 full-token example")
    return tokens + [PAD_TOKEN] * (MAX_SEQUENCE_LENGTH + 1 - len(tokens))


def active_example(example: list[int]) -> list[int]:
    """Remove ignored trailing targets for batch-one attention efficiency."""
    first_pad = example.index(PAD_TOKEN) if PAD_TOKEN in example else len(example)
    return example[:max(2, first_pad)]


def _source(section: Any) -> tuple[Path, Path]:
    root = Path(section.source_dir).resolve()
    manifest = root / "ultimate-drums-assets.json"
    if not manifest.is_file():
        raise ConfigError("Pinned Ultimate Drums provisioner manifest is required")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    source = Path(data["source_path"]).resolve()
    checkpoint = Path(section.checkpoint_path).resolve()
    expected = data["checkpoint"]
    if (data["source_commit"] != SOURCE_REVISION or source != (root / "source").resolve()
            or expected["revision"] != CHECKPOINT_REVISION
            or Path(expected["path"]).resolve() != checkpoint
            or expected["name"] != CHECKPOINT_FILENAME
            or expected["sha256"] != CHECKPOINT_SHA256
            or expected["size"] != CHECKPOINT_BYTES):
        raise ConfigError("Ultimate Drums manifest does not match selected pinned assets")
    if not (source / "TMIDIX.py").is_file() or not (source / "x_transformer_1_23_2.py").is_file():
        raise ConfigError("Pinned Ultimate Drums source files are missing")
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ConfigError("Ultimate Drums source revision changed")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip():
        raise ConfigError("Pinned Ultimate Drums source has modified tracked files")
    return source, checkpoint


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ConfigError(f"Cannot import pinned source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base(section: Any) -> tuple[Any, Any]:
    import torch
    source, checkpoint = _source(section)
    if checkpoint.name != CHECKPOINT_FILENAME or checkpoint.stat().st_size != CHECKPOINT_BYTES:
        raise ConfigError("Incorrect selected checkpoint")
    with checkpoint.open("rb") as stream:
        digest = sha256_stream(stream)
    if digest != CHECKPOINT_SHA256:
        raise ConfigError("Checkpoint SHA-256 mismatch")
    transformer = _module(source / "x_transformer_1_23_2.py", "ultimate_drums_x_transformer")
    midi = _module(source / "TMIDIX.py", "ultimate_drums_tmidix")
    net = transformer.TransformerWrapper(num_tokens=VOCAB_SIZE, max_seq_len=MAX_SEQUENCE_LENGTH,
        attn_layers=transformer.Decoder(dim=MODEL_DIM, depth=MODEL_DEPTH, heads=MODEL_HEADS, attn_flash=True))
    model = transformer.AutoregressiveWrapper(net, ignore_index=PAD_TOKEN, pad_value=PAD_TOKEN)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    expected = model.state_dict()
    validate_state_dict(state, expected)
    model.load_state_dict(state, strict=True)
    return model, midi


def validate_state_dict(state: Any, expected: Any) -> None:
    """Reject extra/missing keys, opaque objects, altered shapes/dtypes and NaNs."""
    import torch
    if type(state) not in (dict, OrderedDict) or set(state) != set(expected):
        raise ConfigError("Checkpoint keys do not match the selected V4 model")
    if sum(v.numel() * v.element_size() for v in expected.values()) > CHECKPOINT_BYTES:
        raise ConfigError("Expected checkpoint tensor budget exceeds selected asset size")
    for key, reference in expected.items():
        value = state[key]
        if (not isinstance(key, str) or type(value) is not torch.Tensor
                or value.shape != reference.shape or value.dtype != reference.dtype
                or value.layout != torch.strided or value.device.type != "cpu"
                or not bool(torch.isfinite(value).all())):
            raise ConfigError(f"Incompatible V4 checkpoint tensor: {key}")


def _adapter(section: Any, model: Any, *, load: bool = False) -> Any:
    from peft import LoraConfig, PeftModel, get_peft_model
    if load:
        path = Path(section.adapter_path)
        metadata = json.loads((path / "ultimate_drums.json").read_text(encoding="utf-8"))
        if metadata.get("base_sha256") != CHECKPOINT_SHA256 or metadata.get("source_commit") != SOURCE_REVISION:
            raise ConfigError("Adapter base identity mismatch")
        return PeftModel.from_pretrained(model, str(path))
    targets = sorted({name.rsplit(".", 1)[-1] for name, module in model.named_modules()
                      if name.endswith(("to_q", "to_k", "to_v", "to_out"))
                      and isinstance(module, __import__("torch").nn.Linear)})
    if not targets:
        raise ConfigError("Vendored attention projections are incompatible with LoRA")
    return get_peft_model(model, LoraConfig(r=section.rank, lora_alpha=section.alpha,
                                            target_modules=targets, bias="none"))


def _tensor_record(value: Any) -> dict[str, Any]:
    tensor = value.detach().cpu().contiguous()
    raw = tensor_bytes_for_audit(tensor)
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _records_digest(records: dict[str, dict[str, Any]]) -> str:
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _model_audit_records(model: Any) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], int, int]:
    trainable = {name: _tensor_record(value) for name, value in model.named_parameters()
                 if value.requires_grad}
    frozen_parameters = {f"parameter:{name}": _tensor_record(value)
                         for name, value in model.named_parameters() if not value.requires_grad}
    buffers = {f"buffer:{name}": _tensor_record(value) for name, value in model.named_buffers()}
    frozen = {**frozen_parameters, **buffers}
    return trainable, frozen, len(frozen_parameters), len(buffers)


def _canonical_records(records: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    canonical: dict[str, dict[str, Any]] = {}
    for name, record in records.items():
        key = name.replace(".default", "")
        if key in canonical:
            raise ConfigError(f"Canonical adapter tensor collision: {key}")
        canonical[key] = record
    return canonical


def _validate_saved_adapter(path: Path, trainable_after: dict[str, dict[str, Any]]) -> tuple[int, str]:
    from safetensors.torch import load_file
    weights_path = path / "adapter_model.safetensors"
    weights = load_file(str(weights_path), device="cpu")
    saved = _canonical_records({name: _tensor_record(value) for name, value in weights.items()})
    expected = _canonical_records(trainable_after)
    if saved != expected:
        raise ConfigError("Saved Ultimate Drums adapter does not match live post-step tensors")
    with weights_path.open("rb") as stream:
        digest = sha256_stream(stream)
    return len(saved), digest


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    """Attention and feed-forward blocks in the pinned x-transformer decoder."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    net = getattr(base, "net", None)
    attention_layers = getattr(net, "attn_layers", None)
    layers = getattr(attention_layers, "layers", None)
    if layers is None:
        raise ConfigError("Ultimate Drums transformer block layout changed")
    blocks = tuple(block for _norm, block, _residual in layers)
    if len(blocks) != MODEL_DEPTH * 2:
        raise ConfigError("Ultimate Drums transformer block count mismatch")
    return blocks


def train_ultimate_drums(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    section = config.ultimate_drums
    model, midi = _base(section)
    model = _adapter(section, model).to(config.trainer.device)
    with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), log_event=log_event, blocks=lambda: _optimization_blocks(model)):
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                       lr=section.learning_rate, weight_decay=section.weight_decay)
        with Path(config.dataset.manifest_csv).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ConfigError("Empty paired MIDI manifest")
        base = Path(config.dataset.manifest_csv).parent
        examples = [padded_example(encode_pair(midi, base / row[section.condition_midi_column],
                                                base / row[section.midi_column])) for row in rows]
        trainable_before, frozen_before, frozen_parameters, frozen_buffers = _model_audit_records(model)
        optimizer_steps = 0
        model.train()
        for step in range(section.max_steps):
            lr_scale = _learning_rate_scale(step, section)
            for group in optimizer.param_groups:
                group["lr"] = section.learning_rate * lr_scale
            batch = torch.tensor([active_example(examples[step % len(examples)])], device=config.trainer.device)
            loss, _accuracy = model(batch)
            if not torch.isfinite(loss):
                raise ConfigError("Nonfinite Ultimate Drums training loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), config.trainer.max_grad_norm)
            if not torch.isfinite(grad_norm) or float(grad_norm) <= 0:
                raise ConfigError("Ultimate Drums produced no finite positive trainable gradient")
            active_lr = float(optimizer.param_groups[0]["lr"])
            if not math.isfinite(active_lr) or active_lr <= 0:
                raise ConfigError("Ultimate Drums optimizer learning rate is not finite and positive")
            optimizer.step()
            optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
            update_metrics(step + 1, section.max_steps,
                           {"loss": float(loss.detach()), "grad_norm": float(grad_norm),
                            "learning_rate": active_lr, "optimizer_steps": optimizer_steps})
    trainable_after, frozen_after, after_frozen_parameters, after_frozen_buffers = _model_audit_records(model)
    if set(trainable_before) != set(trainable_after):
        raise ConfigError("Ultimate Drums trainable tensor inventory changed during training")
    if ((frozen_parameters, frozen_buffers) != (after_frozen_parameters, after_frozen_buffers)
            or frozen_before != frozen_after):
        raise ConfigError("Frozen Ultimate Drums parameters or buffers changed during training")
    changed_trainable = sorted(name for name in trainable_before
                               if trainable_before[name] != trainable_after.get(name))
    if not changed_trainable or not any("lora_B" in name for name in changed_trainable):
        raise ConfigError("Ultimate Drums training did not update a LoRA B tensor")
    path = run_dir / "final_adapter"
    model.save_pretrained(str(path), safe_serialization=True)
    saved_tensors, saved_sha256 = _validate_saved_adapter(path, trainable_after)
    (path / "ultimate_drums.json").write_text(json.dumps({"base_sha256": CHECKPOINT_SHA256,
        "source_commit": SOURCE_REVISION, "objective": "reconstructed shifted full-token CE; pad ignored"}), encoding="utf-8")
    audit = {
        "format_version": 1, "optimizer_steps": optimizer_steps,
        "frozen_parameters": frozen_parameters, "frozen_buffers": frozen_buffers,
        "frozen_before_sha256": _records_digest(frozen_before),
        "frozen_after_sha256": _records_digest(frozen_after),
        "trainable_before_sha256": _records_digest(trainable_before),
        "trainable_after_sha256": _records_digest(trainable_after),
        "trainable_after": trainable_after, "changed_trainable": changed_trainable,
        "saved_adapter_tensors": saved_tensors, "saved_adapter_sha256": saved_sha256,
    }
    audit_path = path / "training_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log_event("info", "complete", "Ultimate Drums adapter saved", {
        "adapter": str(path), "training_audit": str(audit_path),
        "optimizer_steps": optimizer_steps, "changed_trainable": len(changed_trainable),
        "frozen_equal": True, "saved_adapter_sha256": saved_sha256,
    })


def generated_notes(tokens: list[int], *, max_notes: int = 1024) -> list[list[Any]]:
    time = dtime = pitch = 0
    result: list[list[Any]] = []
    for token in tokens:
        if 0 < token < 128:
            dtime = time
            time += token * 32
        elif 128 <= token < 256:
            dtime += (token - 128) * 32
        elif 256 <= token < 384:
            pitch = token - 256
        elif 384 < token < 393 and pitch > 0 and len(result) < max_notes:
            result.append(["note", dtime, 32, 9, pitch, (token - 384) * 15, 128])
    return result


def original_notes_ms(quantized: list[list[Any]]) -> list[list[Any]]:
    """Restore the 32 ms quantization units before TMIDIX MIDI serialization."""
    notes: list[list[Any]] = []
    for item in quantized:
        note = item.copy()
        note[1] = int(note[1]) * 32
        note[2] = max(32, int(note[2]) * 32)
        notes.append(note)
    return notes


def _learning_rate_scale(step: int, section: Any) -> float:
    if step < section.warmup_steps:
        return (step + 1) / section.warmup_steps
    if section.scheduler == "linear":
        return max(0.0, (section.max_steps - step) / (section.max_steps - section.warmup_steps))
    return 1.0


def generate_ultimate_drums(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    section = config.ultimate_drums
    model, midi = _base(section)
    adapter_payload = None
    if section.adapter_path is not None:
        model = _adapter(section, model, load=True)
        adapter_path = Path(section.adapter_path).resolve()
        weights_path = adapter_path / "adapter_model.safetensors"
        if not weights_path.is_file():
            raise ConfigError("Ultimate Drums adapter safetensors are missing")
        with weights_path.open("rb") as stream:
            adapter_payload = {"path": str(adapter_path),
                               "sha256": sha256_stream(stream)}
    model = freeze_loaded_model(model.to(config.trainer.device).eval())
    original = _notes(midi, Path(section.condition_midi))
    if any(n[3] == 9 for n in original):
        raise ConfigError("Condition MIDI must not contain channel-9 notes")
    prime = composition_tokens(original)
    # The pinned notebook repeats the last nonzero delta as a terminator so
    # its final composition chord gets a generation step.
    prime.append(prime[-1])
    if len(prime) >= MAX_SEQUENCE_LENGTH:
        raise ConfigError("Condition exceeds V4 context")
    base_path = Path(section.output_midi or run_dir / "ultimate_drums.mid")
    patches = [0] * 16
    patches[9] = 9
    melody = original_notes_ms(original)
    with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), log_event=log_event, blocks=lambda: _optimization_blocks(model), mode="generate"):
        for index in range(section.num_outputs):
            torch.manual_seed(config.eval.seed + index)
            sequence: list[int] = []
            budget = min(section.max_new_tokens, MAX_SEQUENCE_LENGTH - len(prime))
            with torch.no_grad():
                for delta in prime:
                    sequence.append(delta)
                    offset = drum_count = 0
                    while budget and len(sequence) < MAX_SEQUENCE_LENGTH and offset < delta and drum_count < 3:
                        context = torch.tensor([sequence], dtype=torch.long, device=config.trainer.device)
                        logits = model.net(context)[0, -1].float() / section.temperature
                        logits[PAD_TOKEN] = -float("inf")
                        if section.top_k:
                            threshold = torch.topk(logits, section.top_k).values[-1]
                            logits[logits < threshold] = -float("inf")
                        next_token = int(torch.multinomial(torch.softmax(logits, -1), 1))
                        budget -= 1
                        if 128 <= next_token < 256:
                            offset += next_token - 128
                            drum_count = 0
                        if 384 < next_token < 393:
                            drum_count += 1
                        if next_token < 128:
                            break
                        if offset < delta:
                            sequence.append(next_token)
                    if not budget:
                        break
            drums = generated_notes(sequence)
            if not drums:
                raise ConfigError(f"Model produced no complete drum notes for output {index + 1}")
            path = (base_path if section.num_outputs == 1 else
                    base_path.with_name(f"{base_path.stem}_{index + 1:03d}{base_path.suffix}"))
            path.parent.mkdir(parents=True, exist_ok=True)
            midi.Tegridy_ms_SONG_to_MIDI_Converter(melody + drums,
                output_signature="Ultimate Drums", output_file_name=str(path.with_suffix("")),
                track_name="Arrietty", list_of_MIDI_patches=patches, verbose=False)
            condition_path = Path(section.condition_midi).resolve()
            with condition_path.open("rb") as stream:
                condition_sha256 = sha256_stream(stream)
            log_event("info", "sample", "Ultimate Drums MIDI generated", {
                "midi": str(path), "drums": len(drums), "adapter": adapter_payload,
                "condition_sha256": condition_sha256,
            })
            update_metrics(index + 1, section.num_outputs, {"drums": float(len(drums))})
