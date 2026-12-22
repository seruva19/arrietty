"""Native Moonbeam LoRA fine-tuning and symbolic MIDI generation."""

from __future__ import annotations

import csv
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.moonbeam import (
    ASSETS,
    HF_REPO,
    HF_REVISION,
    MODEL_CONFIGS,
    SOURCE_REPO,
    TERMS,
    variant_dir,
)
from arrietty.training.moonbeam_model import MoonbeamForCausalLM
from arrietty.training.moonbeam_tokenizer import MoonbeamTokenizer

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
TARGET_FAMILIES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "decoder_embedding",
    "summary_projection", "lm_head", "fc_out",
)


class LoRAEmbedding:
    """Factory namespace used only for ``isinstance``-free duck typing below."""


def _lora_embedding(base: Any, *, rank: int, alpha: int, dropout: float) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as functional

    class _LoRAEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base
            self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_A = nn.Parameter(torch.empty(rank, base.num_embeddings))
            self.lora_B = nn.Parameter(torch.empty(base.embedding_dim, rank))
            nn.init.zeros_(self.lora_A)
            nn.init.normal_(self.lora_B, std=0.02)
            self.base.weight.requires_grad = False

        @property
        def weight(self):
            return self.base.weight

        def forward(self, tokens):
            result = self.base(tokens)
            low = functional.embedding(tokens, self.lora_A.t())
            return result + self.dropout(low) @ self.lora_B.t() * self.scaling

    result = _LoRAEmbedding()
    result._moonbeam_lora_embedding = True
    return result


def _resolve_parent(model: Any, name: str) -> tuple[Any, str]:
    parent = model
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_moonbeam_lora(model: Any, *, rank: int, alpha: int, dropout: float) -> list[str]:
    from torch import nn

    from arrietty.training.lora_utils import LoRALinear, freeze_module

    if rank < 1:
        raise ConfigError("Moonbeam LoRA rank must be positive")
    freeze_module(model)
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in TARGET_FAMILIES:
            continue
        parent, attribute = _resolve_parent(model, name)
        if leaf == "decoder_embedding" and isinstance(module, nn.Embedding):
            setattr(parent, attribute, _lora_embedding(module, rank=rank, alpha=alpha, dropout=dropout))
        elif isinstance(module, nn.Linear):
            setattr(parent, attribute, LoRALinear(module, rank=rank, alpha=alpha,
                                                  dropout=dropout, bias_mode="none"))
        else:
            continue
        replaced.append(name)
    expected = int(model.config["num_hidden_layers"]) * 4 + 4
    families = {name.rsplit(".", 1)[-1] for name in replaced}
    if len(replaced) != expected or families != set(TARGET_FAMILIES):
        raise ConfigError(
            f"Moonbeam LoRA target mismatch: expected {expected} modules across {TARGET_FAMILIES}, "
            f"replaced {len(replaced)} across {sorted(families)}"
        )
    return replaced


def moonbeam_lora_state_dict(model: Any) -> dict[str, Any]:
    from arrietty.training.lora_utils import LoRALinear

    state: dict[str, Any] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear) or getattr(module, "_moonbeam_lora_embedding", False):
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu()
    return state


def _architecture(root: Path, variant: str) -> dict[str, Any]:
    path = root / "model_config.json"
    if not path.is_file():
        raise ConfigError(f"Moonbeam model config missing under {root}; run download-checkpoints")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload != MODEL_CONFIGS[variant]:
        raise ConfigError(f"Moonbeam architecture metadata is incompatible: {path}")
    return payload


def _instantiate(config: RunConfig) -> MoonbeamForCausalLM:
    import torch
    from safetensors.torch import load_file

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    weights = root / "model.safetensors"
    if not weights.is_file():
        raise ConfigError(f"Moonbeam checkpoint missing under {root}; run download-checkpoints")
    architecture = _architecture(root, config.trainer.model_variant)
    with torch.device("meta"):
        model = MoonbeamForCausalLM(architecture)
    state = load_file(str(weights), device="cpu")
    try:
        result = model.load_state_dict(state, strict=True, assign=True)
    except TypeError:  # pragma: no cover - old torch compatibility
        model = MoonbeamForCausalLM(architecture)
        result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ConfigError(
            f"Moonbeam base weights mismatch: missing {result.missing_keys[:8]}, "
            f"unexpected {result.unexpected_keys[:8]}"
        )
    model.gradient_checkpointing = bool(config.trainer.gradient_checkpointing)
    return model


def _adapter_identity(config: RunConfig) -> dict[str, Any]:
    asset = ASSETS[config.trainer.model_variant]
    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    return {
        "format_version": 1,
        "backend": "moonbeam",
        "variant": config.trainer.model_variant,
        "base_repo": HF_REPO,
        "base_revision": HF_REVISION,
        "base_filename": asset.filename,
        "base_sha256": asset.sha256,
        "source_revision": SOURCE_REPO[1],
        "architecture": _architecture(root, config.trainer.model_variant),
    }


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file() and (path / ADAPTER_CONFIG).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Moonbeam adapter found under {path}")
    root = candidates[-1].parent
    if not (root / ADAPTER_CONFIG).is_file():
        raise ConfigError(f"Moonbeam adapter metadata missing under {root}")
    return root


def _load_adapter(model: Any, adapter: Path, config: RunConfig) -> None:
    from safetensors.torch import load_file

    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    for key, expected in _adapter_identity(config).items():
        if settings.get(key) != expected:
            raise ConfigError(f"Moonbeam adapter {key}={settings.get(key)!r}; expected {expected!r}")
    if settings.get("target_modules") != list(TARGET_FAMILIES):
        raise ConfigError(f"Moonbeam adapter targets must be exactly {list(TARGET_FAMILIES)}")
    modules = inject_moonbeam_lora(
        model, rank=int(settings.get("rank", 0)), alpha=int(settings.get("alpha", 0)),
        dropout=float(settings.get("dropout", 0.0)),
    )
    if settings.get("module_count") != len(modules):
        raise ConfigError(f"Moonbeam adapter module_count must be {len(modules)}")
    state = load_file(str(adapter / ADAPTER_FILE), device="cpu")
    expected = moonbeam_lora_state_dict(model)
    if sorted(state) != sorted(expected):
        raise ConfigError("Moonbeam adapter tensor inventory does not exactly cover injected LoRA modules")
    current = model.state_dict()
    if any(name not in current or current[name].shape != value.shape for name, value in state.items()):
        raise ConfigError("Moonbeam adapter tensor name or shape mismatch")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(name.endswith(("lora_A", "lora_B")) for name in missing):
        raise ConfigError(f"Moonbeam adapter load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")


def load_moonbeam(config: RunConfig, device: Any, adapter: Path | None = None) -> MoonbeamForCausalLM:
    model = _instantiate(config)
    if adapter is None:
        inject_moonbeam_lora(model, rank=config.lora.rank, alpha=config.lora.alpha,
                             dropout=config.lora.dropout)
    else:
        _load_adapter(model, adapter, config)
    return model.to(device)


def _model_autocast(model: Any, device: Any):
    import torch

    base = next((parameter for parameter in model.parameters() if not parameter.requires_grad), None)
    dtype = base.dtype if base is not None else next(model.parameters()).dtype
    if device.type in {"cpu", "cuda"} and dtype in {torch.bfloat16, torch.float16}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def read_event_sequences(config: RunConfig, tokenizer: MoonbeamTokenizer) -> tuple[list[tuple[list[list[int]], list[list[int]]]], list[str]]:
    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError("Moonbeam requires dataset.manifest_csv")
    sequences: list[tuple[list[list[int]], list[list[int]]]] = []
    skipped: list[str] = []
    with Path(manifest).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        column = config.moonbeam.midi_column
        if column not in (reader.fieldnames or []):
            raise ConfigError(f"Moonbeam manifest lacks column {column!r}")
        for row in reader:
            raw = str(row.get(column, "") or "").strip()
            path = Path(raw)
            if not path.is_absolute():
                path = Path(manifest).parent / path
            try:
                compounds = tokenizer.encode_compounds(
                    tokenizer.midi_to_compounds(path), add_sos=True, add_eos=True
                )
                labels = tokenizer.labels_for_compounds(compounds)
                if len(compounds) < 3:
                    raise ValueError("fewer than one note event")
                sequences.append((compounds, labels))
            except Exception as exc:
                skipped.append(f"{path}: {exc}")
    return sequences, skipped


def collate_event_sequences(sequences: list[tuple[list[list[int]], list[list[int]]]], *,
                            max_seq_len: int, device: Any, rng: random.Random,
                            random_window: bool) -> tuple[Any, Any, Any]:
    import torch

    windows: list[tuple[list[list[int]], list[list[int]]]] = []
    for compounds, labels in sequences:
        width = min(max_seq_len, len(compounds))
        start = rng.randint(0, len(compounds) - width) if random_window and len(compounds) > width else 0
        windows.append((compounds[start:start + width], labels[start:start + width]))
    width = max(len(compounds) for compounds, _labels in windows)
    inputs, targets, masks = [], [], []
    for compounds, labels in windows:
        padding = width - len(compounds)
        inputs.append(compounds + [[-3] * 6 for _ in range(padding)])
        targets.append(labels + [[-100] * 7 for _ in range(padding)])
        masks.append([True] * len(compounds) + [False] * padding)
    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.bool, device=device),
    )


def _fixed_eval(model: Any, sequence: tuple[list[list[int]], list[list[int]]], section: Any,
                device: Any) -> float:
    import torch

    inputs, labels, mask = collate_event_sequences(
        [sequence], max_seq_len=section.max_seq_len, device=device,
        rng=random.Random(0), random_window=False,
    )
    was_training = model.training
    model.eval()
    with torch.no_grad(), _model_autocast(model, device):
        output = model(inputs, labels=labels, attention_mask=mask)
    model.train(was_training)
    if output.loss is None:
        raise ConfigError("Moonbeam fixed evaluation produced no loss")
    return float(output.loss)


def train_moonbeam(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    device = torch.device(config.trainer.device)
    architecture = MODEL_CONFIGS[config.trainer.model_variant]
    tokenizer = MoonbeamTokenizer(architecture)
    rng = random.Random(config.eval.seed)
    random.seed(config.eval.seed)
    torch.manual_seed(config.eval.seed)
    sequences, skipped = read_event_sequences(config, tokenizer)
    for message in skipped:
        log_event("warning", "skip", f"Moonbeam skipped {message}", None)
    if not sequences:
        raise ConfigError("Moonbeam found no usable MIDI sequences")
    model = load_moonbeam(config, device)
    if config.trainer.gradient_checkpointing:
        model._arrietty_gc_installed = True
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any(not name.endswith(("lora_A", "lora_B")) for name in trainable_names):
        raise ConfigError(f"Moonbeam LoRA injection produced invalid trainable tensors: {trainable_names[:8]}")
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        optimizer = torch.optim.AdamW(trainable, lr=config.trainer.learning_rate,
                                      weight_decay=config.trainer.weight_decay, betas=(0.9, 0.95), eps=1e-5)
        batch_size, accumulation = max(1, config.trainer.batch_size), max(1, config.trainer.gradient_accumulation)
        steps_per_epoch = max(1, math.ceil(len(sequences) / (batch_size * accumulation)))
        total_steps = steps_per_epoch * max(1, config.trainer.epochs)
        warmup = min(max(0, config.trainer.warmup_steps), max(0, total_steps - 1))

        def lr_factor(step: int) -> float:
            if warmup and step < warmup:
                return max(1e-6, (step + 1) / warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 1.0 - 0.9 * min(1.0, max(0.0, progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        fixed_before = _fixed_eval(model, sequences[0], config.moonbeam, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started, step = time.time(), 0
        modules = sum(1 for _name, module in model.named_modules()
                      if hasattr(module, "lora_A") and hasattr(module, "lora_B"))
        log_event("info", "launch", "Launching native Moonbeam compound-event LoRA fine-tuning.", {
            "variant": config.trainer.model_variant,
            "sequences": len(sequences), "skipped": len(skipped),
            "events": sum(len(compounds) for compounds, _labels in sequences),
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "lora_modules": modules, "targets": list(TARGET_FAMILIES),
            "fixed_eval_before": fixed_before, "steps": total_steps,
        })
        for epoch in range(1, config.trainer.epochs + 1):
            order = list(range(len(sequences)))
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            epoch_losses: list[float] = []
            for offset in range(0, len(order), batch_size):
                selected = [sequences[index] for index in order[offset:offset + batch_size]]
                inputs, labels, mask = collate_event_sequences(
                    selected, max_seq_len=config.moonbeam.max_seq_len, device=device,
                    rng=rng, random_window=True,
                )
                with _model_autocast(model, device):
                    output = model(inputs, labels=labels, attention_mask=mask)
                    if output.loss is None:
                        raise ConfigError("Moonbeam training forward produced no loss")
                    objective = output.loss / accumulation
                objective.backward()
                value = float(output.loss.detach())
                epoch_losses.append(value)
                should_step = ((offset // batch_size + 1) % accumulation == 0) or offset + batch_size >= len(order)
                if not should_step:
                    continue
                norm = torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                update_metrics(step, total_steps, {
                    "loss": value, "perplexity": math.exp(min(value, 50)),
                    "subevents": float(output.valid_subevents), "grad_norm": float(norm),
                    "learning_rate": scheduler.get_last_lr()[0], "epoch": float(epoch),
                })
            log_event("info", "epoch", f"Moonbeam epoch {epoch}: loss={sum(epoch_losses) / len(epoch_losses):.6f}", None)
        fixed_after = _fixed_eval(model, sequences[0], config.moonbeam, device)
        state = moonbeam_lora_state_dict(model)
        final = run_dir / "final_adapter"
        final.mkdir(parents=True, exist_ok=True)
        save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(final / ADAPTER_FILE),
                  metadata={"format": "moonbeam-lora", "base_sha256": ASSETS[config.trainer.model_variant].sha256})
        metadata = {
            **_adapter_identity(config), "rank": config.lora.rank, "alpha": config.lora.alpha,
            "dropout": config.lora.dropout, "target_modules": list(TARGET_FAMILIES),
            "module_count": modules, "tensor_names": sorted(state),
            "objective": "next compound event; six teacher-forced attribute cross-entropies",
            "steps": step, "terms": TERMS,
        }
        (final / ADAPTER_CONFIG).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log_event("info", "complete", "Moonbeam fine-tuning complete.", {
            "adapter": str(final), "steps": step, "seconds": round(time.time() - started, 1),
            "peak_vram_gb": round(peak, 3), "fixed_eval_before": fixed_before,
            "fixed_eval_after": fixed_after,
        })


def _sample_events(model: Any, tokenizer: MoonbeamTokenizer, prompt: list[list[int]], *,
                   count: int, temperature: float, top_p: float, device: Any,
                   seed: int) -> list[list[int]]:
    import torch

    generated = [event.copy() for event in prompt]
    generator = torch.Generator(device=device.type).manual_seed(seed)
    model.eval()
    for _ in range(count):
        context = generated[-1024:]
        tensor = torch.tensor([context], dtype=torch.long, device=device)
        mask = torch.ones(tensor.shape[:2], dtype=torch.bool, device=device)
        with torch.no_grad(), _model_autocast(model, device):
            summary = model(tensor, attention_mask=mask).hidden_states[:, -1]
            language, ended = model.decode_event(summary, tokenizer, temperature=temperature,
                                                  top_p=top_p, generator=generator)
        values = tokenizer.decode_language_tokens(language)
        if ended or any(value == eos for value, eos in zip(values, tokenizer.eos_values)):
            break
        previous_onset = 0 if generated[-1] == tokenizer.sos_compound else generated[-1][0]
        timeshift, duration, octave, pitch, instrument, velocity = values
        event = [previous_onset + timeshift, duration, octave, pitch, instrument, velocity]
        if octave * 12 + pitch > 127 or velocity > 127 or instrument > 128:
            continue
        generated.append(event)
    return [event for event in generated if event not in (tokenizer.sos_compound, tokenizer.eos_compound)]


def generate_moonbeam(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    from arrietty.training.magenta_rnn import render_wav

    section = config.moonbeam
    if section.generation_mode != "continuation":
        raise ConfigError(
            "Moonbeam's published ComMU conditional artifact is not self-contained: indexed_tokens_dict.json is "
            "absent from Git and Hugging Face, and no ATEPP-Bach adapter is published. Arrietty exposes the "
            "controls but refuses to claim conditional generation or infilling without a reproducible release."
        )
    device = torch.device(config.trainer.device)
    tokenizer = MoonbeamTokenizer(MODEL_CONFIGS[config.trainer.model_variant])
    prompt = [tokenizer.sos_compound.copy()]
    if section.prompt_midi is not None:
        events = tokenizer.midi_to_compounds(section.prompt_midi)
        prompt += events[:section.prompt_events]
    adapter = _adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path else None
    model = load_moonbeam(config, device, adapter)
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.requires_grad_(False)
    configured = config.eval.audio_output or (run_dir / "moonbeam.wav")
    base_wav = (configured if configured.suffix else configured / "moonbeam.wav").with_suffix(".wav")
    outputs: list[dict[str, Any]] = []
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"):
        for index in range(section.num_outputs):
            events = _sample_events(
                model, tokenizer, prompt, count=section.max_new_events,
                temperature=section.temperature, top_p=section.top_p, device=device,
                seed=config.eval.seed + index,
            )
            midi_path = base_wav.with_suffix(".mid") if index == 0 else base_wav.with_name(f"{base_wav.stem}_{index}.mid")
            wav_path = base_wav if index == 0 else base_wav.with_name(f"{base_wav.stem}_{index}.wav")
            midi_path.parent.mkdir(parents=True, exist_ok=True)
            tokenizer.compounds_to_midi(events).save(midi_path)
            notes = render_wav(section.soundfont_path, midi_path, wav_path)
            outputs.append({"midi": str(midi_path), "wav": str(wav_path), "events": len(events), "notes": notes})
    payload = {
        "outputs": outputs, "adapter": str(adapter) if adapter else None,
        "variant": config.trainer.model_variant,
        "prompt_midi": str(section.prompt_midi) if section.prompt_midi else None,
        "mode": section.generation_mode, "seed": config.eval.seed,
    }
    base_wav.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"Moonbeam wrote {len(outputs)} MIDI continuation(s).", payload)
    update_metrics(1, 1, {"output": outputs[0]["midi"], "events": float(sum(item["events"] for item in outputs))})
