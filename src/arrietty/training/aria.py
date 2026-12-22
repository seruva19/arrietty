"""Native LoRA fine-tuning and offline MIDI continuation for Aria.

The training objective matches upstream pretraining: next-token cross entropy,
with padding removed before reduction.  Only the five linear projection
families in each transformer block receive LoRA adapters; embeddings, norms,
the LM head and all base projection weights stay frozen.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.assets.aria import (
    ASSETS,
    HF_REPO,
    HF_REVISION,
    SOURCE_REPO,
    TERMS,
    UTILS_REPO,
    validate_aria_checkpoint,
    validate_aria_override_source,
    validate_bundled_aria_source,
    variant_dir,
)
from arrietty.config import ConfigError, RunConfig
from arrietty.training.artifact_index import retain_generated_output_files

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
ADAPTER_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
TARGET_FAMILIES = (
    "mixed_qkv",
    "att_proj_linear",
    "ff_gate_proj",
    "ff_up_proj",
    "ff_down_proj",
)
EXPECTED_VOCAB_SIZE = 17_727
EXPECTED_SPECIAL_IDS = {"bos": 0, "eos": 1, "pad": 2, "unk": 3, "dim": 4, "time": 5}
EXPECTED_LORA_MODULES = 16 * len(TARGET_FAMILIES)


def _tensor_sha256(tensor: Any) -> str:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(__import__("torch").uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    lora = {
        name: _tensor_sha256(value)
        for name, value in model.state_dict().items()
        if name in trainable
    }
    frozen = hashlib.sha256()
    frozen_count = 0
    for name, value in model.state_dict().items():
        if name in trainable:
            continue
        encoded = f"{name}\0{value.dtype}\0{tuple(value.shape)}\0{_tensor_sha256(value)}\n".encode()
        frozen.update(encoded)
        frozen_count += 1
    return {"lora": lora, "frozen_sha256": frozen.hexdigest(), "frozen_tensors": frozen_count}


def _source_context(config: RunConfig):
    vendor = config.trainer.vendor_repo
    if vendor is None:
        return nullcontext()
    root = Path(vendor)
    try:
        validate_aria_override_source(root)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc

    class _PathContext:
        def __enter__(self):
            sys.path.insert(0, str(root))

        def __exit__(self, *_args):
            try:
                sys.path.remove(str(root))
            except ValueError:
                pass

    return _PathContext()


def _model_types(config: RunConfig, *, optimized_inference: bool) -> tuple[Any, Any]:
    """Load the explicit checkout override or the release-bundled Aria runtime."""
    with _source_context(config):
        try:
            if config.trainer.vendor_repo is not None:
                from aria.model import ModelConfig
                if optimized_inference:
                    from aria.inference.model_cuda import TransformerLM
                else:
                    from aria.model import TransformerLM
            else:
                validate_bundled_aria_source()
                from arrietty.vendors.aria.model import ModelConfig
                if optimized_inference:
                    from arrietty.vendors.aria.inference.model_cuda import TransformerLM
                else:
                    from arrietty.vendors.aria.model import TransformerLM
        except ImportError as exc:
            raise ConfigError('Aria runtime is missing; install the "aria" backend extra') from exc
    return ModelConfig, TransformerLM


def _inference_prompt(config: RunConfig, midi_dict: Any, tokenizer: Any, prompt_len_ms: int) -> list[Any]:
    with _source_context(config):
        if config.trainer.vendor_repo is not None:
            from aria.inference import get_inference_prompt
        else:
            validate_bundled_aria_source()
            from arrietty.vendors.aria.inference import get_inference_prompt
    return get_inference_prompt(midi_dict=midi_dict, tokenizer=tokenizer, prompt_len_ms=prompt_len_ms)


def aria_tokenizer() -> Any:
    try:
        from ariautils.tokenizer import AbsTokenizer
    except ImportError as exc:
        raise ConfigError('Aria tokenizer is missing; install the "aria" backend extra') from exc
    tokenizer = AbsTokenizer()
    actual = {
        "bos": tokenizer.tok_to_id[tokenizer.bos_tok],
        "eos": tokenizer.tok_to_id[tokenizer.eos_tok],
        "pad": tokenizer.tok_to_id[tokenizer.pad_tok],
        "unk": tokenizer.tok_to_id[tokenizer.unk_tok],
        "dim": tokenizer.tok_to_id[tokenizer.dim_tok],
        "time": tokenizer.tok_to_id[tokenizer.time_tok],
    }
    if tokenizer.name != "abs" or tokenizer.vocab_size != EXPECTED_VOCAB_SIZE or actual != EXPECTED_SPECIAL_IDS:
        raise ConfigError(
            "Aria AbsTokenizer contract changed: "
            f"name={tokenizer.name!r}, vocab={tokenizer.vocab_size}, special_ids={actual}"
        )
    return tokenizer


def pad_masked_cross_entropy(logits: Any, targets: Any, pad_id: int) -> tuple[Any, Any]:
    """Mean next-token CE over non-PAD labels, including legitimate token id 0."""
    import torch.nn.functional as functional

    mask = targets.ne(pad_id)
    if not bool(mask.any()):
        return logits.sum() * 0.0, mask
    losses = functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    return losses.masked_select(mask).mean(), mask


def _model_autocast(model: Any, device: Any):
    """Match BF16/FP16 release weights while keeping LoRA parameters in FP32."""

    import torch

    base_parameter = next((parameter for parameter in model.parameters() if not parameter.requires_grad), None)
    dtype = base_parameter.dtype if base_parameter is not None else next(model.parameters()).dtype
    if device.type in {"cpu", "cuda"} and dtype in {torch.bfloat16, torch.float16}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def inject_aria_lora(model: Any, *, rank: int, alpha: int, dropout: float, **options) -> list[str]:
    from arrietty.training.lora_utils import apply_lora_adapters, freeze_module

    freeze_module(model)
    replaced = apply_lora_adapters(
        model,
        target_modules=list(TARGET_FAMILIES),
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        bias_mode="none",
        **options,
    )
    families = {name.rsplit(".", 1)[-1] for name in replaced}
    if (not replaced or families != set(TARGET_FAMILIES)
            or (options.get("block_scope", "all") == "all" and len(replaced) != EXPECTED_LORA_MODULES)):
        raise ConfigError(
            "Aria LoRA target mismatch: expected 80 modules across "
            f"{TARGET_FAMILIES}, replaced {len(replaced)} across {sorted(families)}"
        )
    return replaced


def _model_config(root: Path) -> dict[str, Any]:
    path = root / "model_config.json"
    if not path.is_file():
        raise ConfigError(f"Aria model config missing under {root}; run download-checkpoints")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("vocab_size") != EXPECTED_VOCAB_SIZE or payload.get("n_layers") != 16:
        raise ConfigError(f"Aria model architecture metadata is incompatible: {payload}")
    return payload


def _instantiate_model(config: RunConfig, *, optimized_inference: bool) -> Any:
    import torch
    from safetensors.torch import load_file

    try:
        root = validate_aria_checkpoint(config.trainer.checkpoints_dir, config.trainer.model_variant)
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc
    weights = root / "model.safetensors"
    tokenizer = aria_tokenizer()
    ModelConfig, TransformerLM = _model_types(config, optimized_inference=optimized_inference)
    model_settings = _model_config(root)
    model_settings["grad_checkpoint"] = bool(config.trainer.gradient_checkpointing)
    model_config = ModelConfig(**model_settings)
    model_config.set_vocab_size(tokenizer.vocab_size)
    with torch.device("meta"):
        model = TransformerLM(model_config)
    state = load_file(str(weights), device="cpu")
    try:
        result = model.load_state_dict(state, strict=True, assign=True)
    except TypeError:  # pragma: no cover - compatibility with older supported torch
        model = TransformerLM(model_config)
        result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ConfigError(
            f"Aria base weights mismatch: missing {result.missing_keys[:8]}, "
            f"unexpected {result.unexpected_keys[:8]}"
        )
    return model


def _adapter_dir(path: Path) -> Path:
    if (path / ADAPTER_FILE).is_file() and (path / ADAPTER_CONFIG).is_file():
        return path
    candidates = sorted(path.glob(f"**/{ADAPTER_FILE}"))
    if not candidates:
        raise ConfigError(f"No Aria adapter found under {path}")
    root = candidates[-1].parent
    if not (root / ADAPTER_CONFIG).is_file():
        raise ConfigError(f"Aria adapter metadata missing under {root}")
    return root


def _adapter_identity(config: RunConfig) -> dict[str, Any]:
    asset = ASSETS[config.trainer.model_variant]
    architecture = _model_config(
        variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    )
    return {
        "format_version": 1,
        "backend": "aria",
        "variant": config.trainer.model_variant,
        "base_repo": HF_REPO,
        "base_revision": HF_REVISION,
        "base_filename": asset.filename,
        "base_sha256": asset.sha256,
        "source_revision": SOURCE_REPO[1],
        "tokenizer_revision": UTILS_REPO[1],
        "tokenizer": "AbsTokenizer",
        "vocab_size": EXPECTED_VOCAB_SIZE,
        "special_ids": EXPECTED_SPECIAL_IDS,
        "architecture": architecture,
    }


def _load_adapter(model: Any, adapter: Path, config: RunConfig) -> None:
    from safetensors.torch import load_file

    from arrietty.training import lora_utils as native_lora

    settings = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    for key, expected in _adapter_identity(config).items():
        if settings.get(key) != expected:
            raise ConfigError(f"Aria adapter {key}={settings.get(key)!r}; expected {expected!r}")
    expected_targets = list(TARGET_FAMILIES)
    if settings.get("target_modules") != expected_targets:
        raise ConfigError(f"Aria adapter targets must be exactly {expected_targets}")
    matched = inject_aria_lora(
        model,
        rank=int(settings.get("rank", 0)),
        alpha=int(settings.get("alpha", 0)),
        dropout=float(settings.get("dropout", 0.0)),
        **native_lora.adapter_options(config, settings),
    )
    if settings.get("module_count") != len(matched):
        raise ConfigError(f"Aria adapter module_count must be {len(matched)}")
    state = load_file(str(adapter / ADAPTER_FILE), device="cpu")
    expected_names = sorted(settings.get("tensor_names", []))
    if sorted(state) != expected_names:
        raise ConfigError("Aria adapter tensor inventory does not match adapter_config.json")
    current = model.state_dict()
    if any(name not in current or current[name].shape != value.shape for name, value in state.items()):
        raise ConfigError("Aria adapter tensor names or shapes do not match the injected model")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ConfigError(f"Aria adapter has unexpected tensors: {unexpected[:8]}")
    lora_names = set(native_lora.lora_state_dict(model))
    if set(state) != lora_names:
        raise ConfigError("Aria adapter does not exactly cover all injected LoRA tensors")


def load_aria(config: RunConfig, device: Any, adapter: Path | None = None, *, optimized_inference: bool = False) -> Any:
    from arrietty.training import lora_utils as native_lora

    model = _instantiate_model(config, optimized_inference=optimized_inference)
    if adapter is None:
        inject_aria_lora(
            model,
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=config.lora.dropout,
            **native_lora.adapter_options(config),
        )
    else:
        _load_adapter(model, adapter, config)
    if not optimized_inference and config.trainer.gradient_checkpointing:
        # Checkpointed frozen blocks need at least one differentiable input so
        # gradients can flow onward into the LoRA projections.  The embedding
        # weights remain frozen; only their activation participates in autograd.
        model.model.tok_embeddings.register_forward_hook(
            lambda _module, _inputs, output: output.requires_grad_(True)
        )
    return model.to(device)


def read_token_sequences(config: RunConfig, tokenizer: Any) -> tuple[list[list[int]], list[str]]:
    try:
        from ariautils.midi import MidiDict
    except ImportError as exc:
        raise ConfigError('Aria MIDI tooling is missing; install the "aria" backend extra') from exc

    manifest = config.dataset.manifest_csv
    if manifest is None:
        raise ConfigError("Aria requires dataset.manifest_csv")
    sequences: list[list[int]] = []
    skipped: list[str] = []
    with Path(manifest).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if config.aria.midi_column not in (reader.fieldnames or []):
            raise ConfigError(f"Aria manifest lacks column {config.aria.midi_column!r}")
        for row in reader:
            raw = str(row.get(config.aria.midi_column, "") or "").strip()
            path = Path(raw)
            if not path.is_absolute():
                path = Path(manifest).parent / path
            try:
                tokens = tokenizer.tokenize(MidiDict.from_midi(path))
                ids = tokenizer.encode(tokens)
                if len(ids) < 2:
                    raise ValueError("fewer than two tokens")
                sequences.append(ids)
            except Exception as exc:  # one malformed performance must not discard the corpus
                skipped.append(f"{path}: {exc}")
    return sequences, skipped


def collate_token_sequences(
    sequences: list[list[int]],
    *,
    max_seq_len: int,
    pad_id: int,
    device: Any,
    rng: random.Random,
    random_window: bool,
) -> tuple[Any, Any]:
    import torch

    windows: list[list[int]] = []
    width = min(max_seq_len + 1, max(len(sequence) for sequence in sequences))
    for sequence in sequences:
        if len(sequence) > width:
            start = rng.randint(0, len(sequence) - width) if random_window else 0
            window = sequence[start : start + width]
        else:
            window = sequence
        windows.append(window + [pad_id] * (width - len(window)))
    batch = torch.tensor(windows, dtype=torch.long, device=device)
    return batch[:, :-1], batch[:, 1:]


def augment_pitch_tokens(sequence: list[int], tokenizer: Any, max_pitch_aug: int) -> list[int]:
    """Apply aria-utils' pitch augmentation while preserving the token vocabulary."""

    if max_pitch_aug <= 0:
        return sequence
    augment = tokenizer.export_pitch_aug(max_pitch_aug)
    return tokenizer.encode(augment(tokenizer.decode(sequence)))


def _fixed_eval(model: Any, sequence: list[int], tokenizer: Any, section: Any, device: Any) -> float:
    import torch

    src, target = collate_token_sequences(
        [sequence], max_seq_len=section.max_seq_len, pad_id=tokenizer.pad_id,
        device=device, rng=random.Random(0), random_window=False,
    )
    was_training = model.training
    model.eval()
    with torch.no_grad():
        with _model_autocast(model, device):
            loss, _ = pad_masked_cross_entropy(model(src), target, tokenizer.pad_id)
    model.train(was_training)
    return float(loss)


def train_aria(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from safetensors.torch import save_file

    from arrietty.training import lora_utils as native_lora
    from arrietty.training.lora_utils import iter_trainable_parameters, lora_state_dict

    device = torch.device(config.trainer.device)
    section = config.aria
    tokenizer = aria_tokenizer()
    rng = random.Random(config.eval.seed)
    random.seed(config.eval.seed)
    torch.manual_seed(config.eval.seed)
    sequences, skipped = read_token_sequences(config, tokenizer)
    for message in skipped:
        log_event("warning", "skip", f"Aria skipped {message}", None)
    if not sequences:
        raise ConfigError("Aria found no usable MIDI performances")
    model = load_aria(config, device)
    if config.trainer.gradient_checkpointing:
        model._arrietty_gc_installed = True
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        state_before = _training_state_audit(model)
        trainable = list(iter_trainable_parameters(model))
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or not set(trainable_names) <= native_lora.lora_state_dict(model).keys():
            raise ConfigError(f"Aria LoRA injection produced invalid trainable tensors: {trainable_names[:8]}")
        optimizer = native_lora.configured_optimizer(model, config, betas=(0.9, 0.95), eps=1e-5)
        batch_size = max(1, config.trainer.batch_size)
        accumulation = max(1, config.trainer.gradient_accumulation)
        per_epoch = max(1, math.ceil(len(sequences) / (batch_size * accumulation)))
        total = per_epoch * max(1, config.trainer.epochs)
        warmup = min(max(0, config.trainer.warmup_steps), max(0, total - 1))
        pitch_augmentation = section.pitch_augmentation if section.apply_augmentation else 0

        def lr_factor(step: int) -> float:
            if warmup and step < warmup:
                return max(1e-6, (step + 1) / warmup)
            progress = (step - warmup) / max(1, total - warmup)
            return 1.0 - 0.9 * min(1.0, max(0.0, progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        fixed_before = _fixed_eval(model, sequences[0], tokenizer, section, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log_event("info", "launch", "Launching native Aria PAD-masked CE LoRA fine-tuning.", {
            "variant": config.trainer.model_variant,
            "sequences": len(sequences),
            "skipped": len(skipped),
            "tokens": sum(len(sequence) for sequence in sequences),
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "lora_modules": len({name.rsplit(".", 1)[0] for name in trainable_names}),
            "target_families": list(TARGET_FAMILIES),
            "fixed_eval_before": fixed_before,
            "steps": total,
        })
        stream: list[int] = []

        def next_batch() -> list[list[int]]:
            while len(stream) < batch_size:
                order = list(range(len(sequences)))
                rng.shuffle(order)
                stream.extend(order)
            batch = [sequences[index] for index in stream[:batch_size]]
            del stream[:batch_size]
            return [
                augment_pitch_tokens(sequence, tokenizer, pitch_augmentation)
                for sequence in batch
            ]

        started = time.time()
        step = 0
        model.train()
        for epoch in range(1, max(1, config.trainer.epochs) + 1):
            losses: list[float] = []
            for _ in range(per_epoch):
                optimizer.zero_grad(set_to_none=True)
                for _ in range(accumulation):
                    src, target = collate_token_sequences(
                        next_batch(), max_seq_len=section.max_seq_len, pad_id=tokenizer.pad_id,
                        device=device, rng=rng, random_window=True,
                    )
                    with _model_autocast(model, device):
                        logits = model(src)
                    loss, mask = pad_masked_cross_entropy(logits, target, tokenizer.pad_id)
                    if not torch.isfinite(loss):
                        raise ConfigError(f"Aria loss is non-finite at step {step}")
                    (loss / accumulation).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    trainable, config.trainer.max_grad_norm, error_if_nonfinite=True,
                )
                active_learning_rate = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
                step += 1
                value = float(loss.detach())
                losses.append(value)
                update_metrics(step, total, {
                    "loss": value,
                    "perplexity": math.exp(min(value, 50.0)),
                    "positions": float(mask.sum()),
                    "grad_norm": float(norm),
                    "learning_rate": active_learning_rate,
                    "next_learning_rate": scheduler.get_last_lr()[0],
                    "epoch": float(epoch),
                })
            log_event("info", "epoch", f"Aria epoch {epoch}: loss={sum(losses) / len(losses):.6f}", None)

        fixed_after = _fixed_eval(model, sequences[0], tokenizer, section, device)
        state_after = _training_state_audit(model)
        changed_lora = sorted(
            name for name, digest in state_after["lora"].items()
            if state_before["lora"].get(name) != digest
        )
        if state_before["frozen_sha256"] != state_after["frozen_sha256"]:
            raise ConfigError("Aria training changed frozen base state")
        if not native_lora.adapter_options(config):
            if not any(name.endswith("lora_B") for name in changed_lora):
                raise ConfigError("Aria training did not update any lora_B tensor")
        else:
            from arrietty.training.peft_native import validate_effective_update

            validate_effective_update(model)
        state = lora_state_dict(model)
        tensor_names = sorted(state)
        final = run_dir / "final_adapter"
        final.mkdir(parents=True, exist_ok=True)
        save_file(
            {name: state[name].detach().cpu().contiguous() for name in tensor_names},
            str(final / ADAPTER_FILE),
            metadata={"format": "aria-lora", "base_sha256": ASSETS[config.trainer.model_variant].sha256},
        )
        metadata = {
            **_adapter_identity(config),
            **native_lora.adapter_metadata(config),
            "rank": config.lora.rank,
            "alpha": config.lora.alpha,
            "dropout": config.lora.dropout,
            "target_modules": list(TARGET_FAMILIES),
            "module_count": len({key.rsplit(".", 1)[0] for key in state}),
            "tensor_names": tensor_names,
            "objective": "next-token cross entropy, reduced only over target != PAD",
            "steps": step,
            "terms": TERMS,
        }
        (final / ADAPTER_CONFIG).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (final / "training_audit.json").write_text(json.dumps({
            "format_version": 1,
            "steps": step,
            "frozen_before_sha256": state_before["frozen_sha256"],
            "frozen_after_sha256": state_after["frozen_sha256"],
            "frozen_tensors": state_after["frozen_tensors"],
            "lora_before": state_before["lora"],
            "lora_after": state_after["lora"],
            "changed_lora": changed_lora,
        }, indent=2), encoding="utf-8")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log_event("info", "complete", "Aria fine-tuning complete.", {
            "adapter": str(final),
            "steps": step,
            "seconds": round(time.time() - started, 1),
            "peak_vram_gb": round(peak, 3),
            "fixed_eval_before": fixed_before,
            "fixed_eval_after": fixed_after,
        })


def _cpu_sample(model: Any, tokenizer: Any, prompt: list[Any], config: RunConfig, device: Any) -> list[list[Any]]:
    """Portable fallback; CUDA generation uses upstream's KV-cached implementation."""
    import torch

    section = config.aria
    results: list[list[Any]] = []
    for _ in range(section.num_outputs):
        ids = tokenizer.encode(prompt)
        for _step in range(section.max_new_tokens):
            context = ids[-8192:]
            with _model_autocast(model, device):
                logits = model(torch.tensor([context], dtype=torch.long, device=device))[0, -1].float()
            if section.temperature == 0:
                next_id = int(logits.argmax())
            else:
                probabilities = torch.softmax(logits / section.temperature, dim=-1)
                if section.top_p is not None:
                    ordered, indices = probabilities.sort(descending=True)
                    remove = ordered.cumsum(-1) - ordered > section.top_p
                    ordered[remove] = 0
                    ordered /= ordered.sum()
                    next_id = int(indices[torch.multinomial(ordered, 1)])
                else:
                    threshold = probabilities.max() * section.min_p
                    probabilities[probabilities < threshold] = 0
                    probabilities /= probabilities.sum()
                    next_id = int(torch.multinomial(probabilities, 1))
            ids.append(next_id)
            if next_id == EXPECTED_SPECIAL_IDS["eos"]:
                break
        results.append(tokenizer.decode(ids))
    return results


def generate_aria(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch

    from arrietty.training.magenta_rnn import render_wav

    try:
        from ariautils.midi import MidiDict
    except ImportError as exc:
        raise ConfigError('Aria MIDI tooling is missing; install the "aria" backend extra') from exc
    section = config.aria
    device = torch.device(config.trainer.device)
    tokenizer = aria_tokenizer()
    torch.manual_seed(config.eval.seed)
    random.seed(config.eval.seed)
    if section.prompt_midi is None:
        raise ConfigError("Aria continuation requires aria.prompt_midi")
    prompt = _inference_prompt(
        config, MidiDict.from_midi(section.prompt_midi), tokenizer,
        round(section.prompt_duration_seconds * 1000),
    )
    if len(prompt) + section.max_new_tokens > 8096:
        raise ConfigError(
            f"Aria prompt ({len(prompt)} tokens) plus max_new_tokens ({section.max_new_tokens}) exceeds 8096"
        )
    adapter = _adapter_dir(Path(config.eval.adapter_path)) if config.eval.adapter_path else None
    optimized = device.type == "cuda"
    model = load_aria(config, device, adapter, optimized_inference=optimized).eval()
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.requires_grad_(False)
    from arrietty.training.lora_utils import inference_stack

    with (optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"),
          inference_stack(model, config, "lm", base_hash=ASSETS[config.trainer.model_variant].sha256)):
        if optimized:
            with _source_context(config):
                if config.trainer.vendor_repo is not None:
                    from aria.inference.sample_cuda import sample_batch
                else:
                    from arrietty.vendors.aria.inference.sample_cuda import sample_batch

                # Upstream calls ``model.cuda()`` without a device argument.  The
                # context keeps an explicitly requested cuda:N on that same GPU.
                with torch.cuda.device(device):
                    decoded = sample_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=prompt,
                        num_variations=section.num_outputs,
                        max_new_tokens=section.max_new_tokens,
                        temp=section.temperature,
                        force_end=section.force_end,
                        top_p=section.top_p,
                        min_p=None if section.top_p is not None else section.min_p,
                        compile=False,
                    )
        else:
            log_event("warning", "runtime", "Aria CPU generation uses the portable uncached fallback.", None)
            decoded = _cpu_sample(model, tokenizer, prompt, config, device)

    configured = config.eval.audio_output or (run_dir / "aria.wav")
    base_wav = (configured if configured.suffix else configured / "aria.wav").with_suffix(".wav")
    outputs: list[dict[str, Any]] = []
    for index, tokens in enumerate(decoded):
        midi = base_wav.with_suffix(".mid") if index == 0 else base_wav.with_name(f"{base_wav.stem}_{index}.mid")
        wav = base_wav if index == 0 else base_wav.with_name(f"{base_wav.stem}_{index}.wav")
        midi.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.detokenize(tokens).to_midi().save(midi)
        notes = render_wav(section.soundfont_path, midi, wav)
        run_midi, run_wav = retain_generated_output_files(run_dir, [midi, wav])
        outputs.append({"midi": str(midi), "wav": str(wav), "run_midi": str(run_midi),
                        "run_wav": str(run_wav), "tokens": len(tokens), "notes": notes})
    payload = {
        "outputs": outputs,
        "adapter": str(adapter) if adapter else None,
        "variant": config.trainer.model_variant,
        "prompt_midi": str(section.prompt_midi),
        "prompt_tokens": len(prompt),
        "optimized_kv_cache": optimized,
        "seed": config.eval.seed,
    }
    base_wav.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_event("info", "sample", f"Aria wrote {len(outputs)} MIDI continuation(s).", payload)
    update_metrics(1, 1, {"output": outputs[0]["midi"], "tokens": float(sum(x["tokens"] for x in outputs))})
