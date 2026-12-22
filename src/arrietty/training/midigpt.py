"""Pinned MIDI-GPT yellow-small fine-tuning and bar continuation.

Upstream MIT source: Metacreation-Lab/MIDI-GPT at 89621cc1f4db2a53ffe29c12578e949c730de0ab.
The selected model weights are CC-BY-NC-4.0; adapters remain tied to that base.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.file_hashing import sha256_stream
from arrietty.configs.midigpt import CHECKPOINTS, SOURCE_REVISION


def _assets(section: Any, variant: str = "midigpt-yellow-small") -> Path:
    root = Path(section.source_dir).resolve()
    source = (root / "source").resolve()
    checkpoint = Path(section.checkpoint_path).resolve()
    from arrietty.assets.midigpt import verify_midigpt_assets
    verify_midigpt_assets(root, variant=variant, source_dir=source, checkpoint_path=checkpoint)
    return source


def _upstream(source: Path) -> Any:
    from arrietty.assets.midigpt import verify_installed_midigpt
    verify_installed_midigpt(source)
    import midigpt
    return midigpt


def _base(section: Any, variant: str = "midigpt-yellow-small") -> tuple[Any, Any]:
    source = _assets(section, variant)
    _upstream(source)
    from midigpt.tokenizer.checkpoint import load_checkpoint
    bundle = load_checkpoint(str(section.checkpoint_path), device="cpu")
    if bundle.model is None:
        raise ConfigError("Expected safe MIDI-GPT safetensors model")
    model = bundle.model
    if model.cfg.vocab_size < 1 or model.cfg.n_positions < 2:
        raise ConfigError("Invalid MIDI-GPT checkpoint architecture")
    return model, bundle.encoder_config


def _attach_lora(model: Any, *, rank: int, alpha: int) -> None:
    import torch
    from midigpt.inference.model.gpt2 import Conv1D

    class ConvLoRA(torch.nn.Module):
        def __init__(self, base: Conv1D):
            super().__init__()
            self.base = base
            for parameter in base.parameters():
                parameter.requires_grad_(False)
            self.a = torch.nn.Parameter(torch.empty(base.weight.shape[0], rank))
            self.b = torch.nn.Parameter(torch.zeros(rank, base.weight.shape[1]))
            torch.nn.init.kaiming_uniform_(self.a, a=5**0.5)

        def forward(self, x: Any) -> Any:
            return self.base(x) + ((x @ self.a) @ self.b) * (alpha / rank)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    targets = 0
    for block in model.transformer.h:
        for parent in (block.attn, block.mlp):
            for name in (("c_attn", "c_proj") if parent is block.attn else ("c_fc", "c_proj")):
                base = getattr(parent, name)
                if type(base) is not Conv1D:
                    raise ConfigError("MIDI-GPT LoRA projection layout changed")
                setattr(parent, name, ConvLoRA(base))
                targets += 1
    if targets != model.cfg.n_layer * 4:
        raise ConfigError("MIDI-GPT LoRA targets incomplete")


def _adapter_state(model: Any) -> dict[str, Any]:
    return {name: parameter.detach().cpu().contiguous()
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def _tensor_record(tensor: Any) -> dict[str, Any]:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(__import__("torch").uint8).numpy().tobytes()
    return {
        "dtype": str(value.dtype), "shape": list(value.shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _training_state_audit(model: Any) -> dict[str, Any]:
    """Hash frozen parameters and buffers without retaining a second model copy."""
    frozen = hashlib.sha256()
    frozen_count = 0
    trainable: dict[str, dict[str, Any]] = {}
    for name, value in sorted(model.named_parameters()):
        record = _tensor_record(value)
        if value.requires_grad:
            trainable[name] = record
        else:
            frozen.update(json.dumps(["parameter", name, record], sort_keys=True).encode())
            frozen_count += 1
    for name, value in sorted(model.named_buffers()):
        record = _tensor_record(value)
        frozen.update(json.dumps(["buffer", name, record], sort_keys=True).encode())
        frozen_count += 1
    return {
        "frozen_sha256": frozen.hexdigest(), "frozen_tensors": frozen_count,
        "trainable": trainable,
    }


def _optimizer_step(optimizer: Any, trainable: list[Any], max_grad_norm: float) -> tuple[float, float]:
    import math
    import torch

    learning_rate = float(optimizer.param_groups[0]["lr"])
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm))
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise ConfigError(f"MIDI-GPT gradient norm must be finite and positive; got {grad_norm}")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(f"MIDI-GPT learning rate must be finite and positive; got {learning_rate}")
    optimizer.step()
    return grad_norm, learning_rate


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256_stream(stream)


def _saved_adapter_binding(path: Path, live: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from safetensors.torch import load_file

    weights_path = path / "adapter.safetensors"
    saved = load_file(str(weights_path), device="cpu")
    if set(saved) != set(live):
        raise ConfigError("MIDI-GPT saved adapter keys differ from live trainable state")
    inventory = {name: _tensor_record(value) for name, value in sorted(saved.items())}
    if inventory != live:
        raise ConfigError("MIDI-GPT saved adapter tensors differ from live trainable state")
    return {"sha256": _file_sha256(weights_path), "tensors": inventory}


def _save_adapter(model: Any, section: Any, path: Path, variant: str = "midigpt-yellow-small") -> None:
    from safetensors.torch import save_file
    path.mkdir(parents=True, exist_ok=True)
    save_file(_adapter_state(model), str(path / "adapter.safetensors"))
    (path / "midigpt.json").write_text(json.dumps({"base_sha256": CHECKPOINTS[variant][2],
        "source_commit": SOURCE_REVISION, "rank": section.rank, "alpha": section.alpha,
        "objective": "shifted next-token cross-entropy"}), encoding="utf-8")


def _load_adapter(model: Any, path: Path, variant: str = "midigpt-yellow-small") -> None:
    import torch
    from safetensors.torch import load_file
    meta = json.loads((path / "midigpt.json").read_text(encoding="utf-8"))
    if meta.get("base_sha256") != CHECKPOINTS[variant][2] or meta.get("source_commit") != SOURCE_REVISION:
        raise ConfigError("MIDI-GPT adapter base identity mismatch")
    rank, alpha = meta["rank"], meta["alpha"]
    if type(rank) is not int or type(alpha) is not int or rank < 1 or alpha < 1:
        raise ConfigError("Invalid MIDI-GPT adapter dimensions")
    _attach_lora(model, rank=rank, alpha=alpha)
    tensors = load_file(str(path / "adapter.safetensors"), device="cpu")
    expected = dict(model.named_parameters())
    trainable = _adapter_state(model)
    if set(tensors) != set(trainable):
        raise ConfigError("MIDI-GPT adapter tensor keys mismatch")
    with torch.no_grad():
        for name, value in tensors.items():
            if value.shape != expected[name].shape or value.dtype != expected[name].dtype or not bool(torch.isfinite(value).all()):
                raise ConfigError(f"Invalid MIDI-GPT adapter tensor: {name}")
            expected[name].copy_(value)


def _lr_scale(step: int, section: Any) -> float:
    if step < section.warmup_steps:
        return (step + 1) / section.warmup_steps
    if section.scheduler == "linear":
        return (section.max_steps - step) / (section.max_steps - section.warmup_steps)
    return 1.0


def _preserve_context(candidate: Any, output: Any, count: int, bars_to_generate: int) -> None:
    import copy

    # Session output is at the model decode PPQ, which can differ from the
    # input score's PPQ. Scale context timings before copying the source bars.
    original_score = candidate.resample(output.resolution)
    if len(output.tracks) != len(candidate.tracks) or any(
        len(track.bars) < count + bars_to_generate for track in output.tracks
    ):
        raise ConfigError("MIDI-GPT generation returned an incomplete score")
    # Native decoding can add notes to context bars. Only new bars may change.
    for original, generated in zip(original_score.tracks, output.tracks):
        generated.bars[:count] = copy.deepcopy(original.bars[:count])


def _new_bar_note_count(output: Any, context_bars: int, bars_to_generate: int) -> int:
    bars = (
        bar for track in output.tracks
        for bar in track.bars[context_bars:context_bars + bars_to_generate]
    )
    return sum(len(bar.notes) for bar in bars)


def _token_count_in_window(score: Any, tokenizer: Any, window_bars: int) -> int:
    """Tokenize a copied score after padding every track to one supported window."""
    import copy
    from midigpt._types import Bar

    candidate = copy.deepcopy(score)
    if any(len(track.bars) > window_bars for track in candidate.tracks):
        raise ConfigError("MIDI-GPT score exceeds the selected encoder window")
    for track in candidate.tracks:
        template = track.bars[-1] if track.bars else candidate.tracks[0].bars[-1]
        while len(track.bars) < window_bars:
            track.bars.append(Bar(ts_numerator=template.ts_numerator,
                                  ts_denominator=template.ts_denominator,
                                  beat_length=template.beat_length))
    return len(tokenizer.encode(candidate))


def train_midigpt(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    import torch.nn.functional as F
    from midigpt._types import Score
    from midigpt.tokenizer.tokenizer import Tokenizer

    section = config.midigpt
    variant = config.trainer.model_variant
    model, encoder = _base(section, variant)
    tokenizer = Tokenizer(encoder)
    if tokenizer.vocab_size() != model.cfg.vocab_size:
        raise ConfigError("MIDI-GPT tokenizer/model vocabulary mismatch")
    manifest = Path(config.dataset.manifest_csv)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ConfigError("Empty MIDI-GPT MIDI manifest")
    sequences = []
    for row in rows:
        score = Score.from_midi(str(manifest.parent / row[section.midi_column]))
        tokens = tokenizer.encode(score)
        if len(tokens) < 2 or any(not 0 <= t < model.cfg.vocab_size for t in tokens):
            raise ConfigError("Invalid MIDI-GPT tokenized training example")
        sequences.append(tokens[:model.cfg.n_positions])
    _attach_lora(model, rank=section.rank, alpha=section.alpha)
    model = model.to(config.trainer.device).train()
    with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), log_event=log_event, blocks=lambda: tuple(model.transformer.h)):
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("MIDI-GPT LoRA has no trainable tensors")
        state_before = _training_state_audit(model)
        from arrietty.training.lora_utils import configured_optimizer

        roles = {key: "fast" for key, p in model.named_parameters() if p.requires_grad and key.endswith(".b")}
        optimizer = configured_optimizer(model, config, lr=section.learning_rate, weight_decay=section.weight_decay, role_overrides=roles)
        optimizer_steps = 0
        last_grad_norm = last_learning_rate = 0.0
        for step in range(section.max_steps):
            for group in optimizer.param_groups:
                group["lr"] = section.learning_rate * _lr_scale(step, section)
            tokens = torch.tensor([sequences[step % len(sequences)]], dtype=torch.long, device=config.trainer.device)
            logits, _ = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise ConfigError("Nonfinite MIDI-GPT training loss")
            loss.backward()
            last_grad_norm, last_learning_rate = _optimizer_step(
                optimizer, trainable, config.trainer.max_grad_norm
            )
            optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
            update_metrics(step + 1, section.max_steps, {
                "loss": float(loss.detach()), "grad_norm": last_grad_norm,
                "learning_rate": last_learning_rate, "optimizer_steps": optimizer_steps,
            })
    state_after = _training_state_audit(model)
    if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
        raise ConfigError("MIDI-GPT training changed frozen parameters or buffers")
    changed = sorted(
        name for name, record in state_after["trainable"].items()
        if state_before["trainable"].get(name) != record
    )
    if not any(name.endswith(".b") for name in changed):
        raise ConfigError("MIDI-GPT training did not update a LoRA B tensor")
    path = run_dir / "final_adapter"
    _save_adapter(model, section, path, variant)
    binding = _saved_adapter_binding(path, state_after["trainable"])
    audit_path = path / "training_audit.json"
    audit_path.write_text(json.dumps({
        "format_version": 1, "optimizer_steps": optimizer_steps,
        "grad_norm": last_grad_norm, "learning_rate": last_learning_rate,
        "frozen_before_sha256": state_before["frozen_sha256"],
        "frozen_after_sha256": state_after["frozen_sha256"],
        "frozen_tensors": state_after["frozen_tensors"],
        "trainable_before": state_before["trainable"],
        "trainable_after": state_after["trainable"],
        "changed_trainable": changed,
        "saved_adapter_sha256": binding["sha256"],
    }, indent=2) + "\n", encoding="utf-8")
    log_event("info", "complete", "MIDI-GPT adapter saved", {
        "adapter": str(path.resolve()), "adapter_sha256": binding["sha256"],
        "training_audit": str(audit_path.resolve()), "optimizer_steps": optimizer_steps,
        "changed_trainable": len(changed), "frozen_equal": True,
    })


def generate_midigpt(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import copy
    import torch
    from midigpt._types import Bar, Score
    from midigpt.inference.config import GenerationRequest, InferenceConfig, TrackPrompt
    from midigpt.inference.engine import InferenceEngine
    from midigpt.tokenizer.tokenizer import Tokenizer
    from midigpt.attributes.base import AttributeAnalyzer

    section = config.midigpt
    variant = config.trainer.model_variant
    model, encoder = _base(section, variant)
    if section.adapter_path is not None:
        _load_adapter(model, Path(section.adapter_path), variant)
    model = freeze_loaded_model(model.to(config.trainer.device).eval())
    analyzer = AttributeAnalyzer.from_config(encoder)
    tokenizer = Tokenizer(encoder, analyzer)
    engine = InferenceEngine(model, tokenizer, analyzer)
    available_dims = [int(value) for value in json.loads(encoder.to_json()).get("num_bars_map", [])]
    if not available_dims:
        raise ConfigError("MIDI-GPT encoder has no supported bar context lengths")
    score = Score.from_midi(str(section.input_midi))
    if not score.tracks or not any(track.bars for track in score.tracks):
        raise ConfigError("MIDI-GPT input requires existing MIDI bars")
    count = max(len(t.bars) for t in score.tracks)
    requested_bars = count + section.bars_to_generate
    validation_window = next((dimension for dimension in sorted(available_dims)
                              if dimension >= requested_bars), None)
    if validation_window is None:
        raise ConfigError("MIDI-GPT requested continuation exceeds supported encoder windows")
    input_tokens = _token_count_in_window(score, tokenizer, validation_window)
    base_path = Path(section.output_midi or run_dir / "midigpt.mid")
    with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), log_event=log_event, blocks=lambda: tuple(model.transformer.h), mode="generate"):
        for index in range(section.num_outputs):
            candidate = copy.deepcopy(score)
            for track in candidate.tracks:
                template = track.bars[-1] if track.bars else score.tracks[0].bars[-1]
                while len(track.bars) < count + section.bars_to_generate:
                    track.bars.append(Bar(ts_numerator=template.ts_numerator, ts_denominator=template.ts_denominator,
                                          beat_length=template.beat_length))
            prompts = [TrackPrompt(id=i, bars=list(range(count, count + section.bars_to_generate)), autoregressive=True)
                       for i in range(len(candidate.tracks))]
            request = GenerationRequest(tracks=prompts, config=InferenceConfig(
                temperature=section.temperature, top_k=section.top_k, model_dim=min(available_dims),
                seed=config.eval.seed + index, max_attempts=1, novelty_check=False,
                silence_check=False, mask_mode="attention"))
            with torch.no_grad():
                output = engine.session(candidate, request).run()
            _preserve_context(candidate, output, count, section.bars_to_generate)
            output_tokens = _token_count_in_window(output, tokenizer, validation_window)
            if output_tokens <= input_tokens:
                raise ConfigError("MIDI-GPT generation produced no new tokenized score content")
            new_notes = _new_bar_note_count(output, count, section.bars_to_generate)
            if new_notes <= 0:
                raise ConfigError("MIDI-GPT generation produced no notes in the requested new bars")
            path = base_path if section.num_outputs == 1 else base_path.with_name(f"{base_path.stem}_{index + 1:03d}{base_path.suffix}")
            path.parent.mkdir(parents=True, exist_ok=True)
            output.to_midi(str(path))
            adapter = None
            if section.adapter_path is not None:
                adapter_path = Path(section.adapter_path).resolve()
                adapter = {
                    "path": str(adapter_path),
                    "sha256": _file_sha256(adapter_path / "adapter.safetensors"),
                }
            log_event("info", "sample", "MIDI-GPT MIDI generated", {
                "midi": str(path.resolve()), "adapter": adapter,
                "tracks": len(output.tracks), "source_context_bars": count,
                "new_bars": section.bars_to_generate, "input_tokens": input_tokens,
                "output_tokens": output_tokens, "new_token_delta": output_tokens - input_tokens,
                "new_notes": new_notes,
            })
            update_metrics(index + 1, section.num_outputs, {"bars": float(section.bars_to_generate)})
