"""Trainer and generation for Textune.

The objective is the stock sequence loss a BART computes from `labels`. Generation
requires the checkpoint's original sampling convention.

**`model.generate` replaces the first token of every tune.** The checkpoint has
`decoder_start_token_id = 2` and `forced_bos_token_id = 0`; `generate` prepends the
start token and then *forces* the bos into the next position, which is the position the
first real token should occupy. Upstream starts from `[decoder_start_token_id]` and
appends sampled ids, preserving that token. This module therefore implements the
upstream sampling loop directly.
"""

from __future__ import annotations

import json
import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model, tensor_bytes_for_audit
from arrietty.configs.textune import MAX_LENGTH
from arrietty.assets.textune import validate_textune_checkpoint
from arrietty.training.textune_data import (
    TextuneManifestDataset,
    collate_textune,
    normalise_prompt,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _tensor_sha256(tensor: Any) -> str:

    raw = tensor_bytes_for_audit(tensor)
    return hashlib.sha256(raw).hexdigest()


def _training_state_audit(model: Any) -> dict[str, Any]:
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
        raise ConfigError(f"Textune state_dict omits trainable tensors: {missing[:8]}")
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
        raise ConfigError(f"Textune gradient norm must be finite and positive; got {grad_norm}")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(f"Textune learning rate must be finite and positive; got {learning_rate}")
    optimizer.step()
    return grad_norm, learning_rate


def _base_dir(config: RunConfig) -> Path:
    try:
        return validate_textune_checkpoint(
            config.trainer.checkpoints_dir, config.trainer.model_variant,
        )
    except RuntimeError as exc:
        raise ConfigError(str(exc)) from exc


def _load(config: RunConfig):
    from transformers import AutoTokenizer, BartForConditionalGeneration

    base = _base_dir(config)
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = BartForConditionalGeneration.from_pretrained(str(base))
    return model, tokenizer, base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Textune PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "textune",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "text in, notated music out",
                "objective": "sequence cross-entropy over ABC tokens",
                "notation": "ABC, tokenised with the model's own RoBERTa BPE",
                "prompt_format": (
                    "prose, optionally followed by `Note Length-...`, `Meter-...` and "
                    "`Key-...` lines"
                ),
                "terms": "MIT",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def sample_token(logits: Any, *, top_p: float, temperature: float, generator: Any) -> int:
    """Top-p then temperature, in upstream's order.

    Upstream narrows to the nucleus first and only then applies temperature to what
    survives. Doing it the other way round changes which tokens are in the nucleus at
    all, so the order is part of the contract rather than an implementation detail.
    """
    import torch

    probabilities = torch.softmax(logits.float(), dim=-1)
    ordered, order = torch.sort(probabilities, descending=True)
    keep = torch.cumsum(ordered, dim=-1) <= top_p
    keep[0] = True  # never empty the nucleus
    ordered = torch.where(keep, ordered, torch.zeros_like(ordered))
    ordered = ordered / ordered.sum()
    if temperature != 1.0:
        ordered = ordered ** (1.0 / temperature)
        ordered = ordered / ordered.sum()
    picked = torch.multinomial(ordered, 1, generator=generator)
    return int(order[picked].item())


def write_tune(
    model: Any, tokenizer: Any, prompt: str, section: Any, *, device: Any, generator: Any
) -> str:
    """Upstream's decoding loop. See the module docstring for why not `generate`."""
    import torch

    inputs = tokenizer(
        normalise_prompt(prompt), return_tensors="pt", truncation=True,
        max_length=min(section.max_length, MAX_LENGTH),
    ).to(device)
    ids = [model.config.decoder_start_token_id]
    for _ in range(min(section.max_length, MAX_LENGTH)):
        with torch.no_grad():
            logits = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                decoder_input_ids=torch.tensor([ids], device=device),
            ).logits
        token = sample_token(
            logits[0][-1], top_p=section.top_p, temperature=section.temperature,
            generator=generator,
        )
        if token == model.config.eos_token_id:
            break
        ids.append(token)
    # Decoded per token, as upstream does, and skipping only the start token it began
    # with - nothing else in the sequence is special.
    return "".join(tokenizer.decode([token]) for token in ids[1:])


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    bart = getattr(base, "model", base)
    try:
        return (*tuple(bart.encoder.layers), *tuple(bart.decoder.layers))
    except (AttributeError, TypeError) as exc:
        raise ConfigError("Textune BART block layout changed") from exc


def train_textune_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import functools

    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, tokenizer, base = _load(config)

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
            "Textune LoRA matched nothing. This is a stock BART: its projections are "
            "q_proj / k_proj / v_proj / out_proj with fc1 and fc2 in the feed-forward."
        )
    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        state_before = _training_state_audit(wrapped)

        dataset = TextuneManifestDataset(config, tokenizer)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=functools.partial(
                collate_textune, pad_token_id=int(tokenizer.pad_token_id)
            ),
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Textune.",
            {
                "tunes": len(dataset),
                "vocab_size": int(model.config.vocab_size),
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                loss = wrapped(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                ).loss
                if not torch.isfinite(loss):
                    raise ConfigError(f"Textune loss is non-finite before optimizer step {step + 1}")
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
            raise ConfigError("Textune training changed frozen base state")
        if not any("lora_B" in name for name in changed_trainable):
            raise ConfigError("Textune training did not update any lora_B tensor")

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
        "info", "complete", "Textune LoRA training completed.",
        {
            "adapter": str(adapter), "base": str(base), "optimizer_steps": step,
            "training_audit": str(audit_path), "changed_trainable": len(changed_trainable),
            "frozen_equal": True,
        },
    )


def generate_textune(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Write tunes from a description, and render the first one."""
    import torch
    from peft import PeftModel

    section = config.textune
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    model, tokenizer, _base = _load(config)
    adapter = _adapter_dir(config.eval.adapter_path).resolve() if config.eval.adapter_path else None
    merged = (PeftModel.from_pretrained(model, str(adapter)).merge_and_unload() if adapter else model).to(device).eval()
    freeze_loaded_model(merged)

    prompt = section.build_prompt() or config.eval.prompt or ""
    if not prompt:
        raise ConfigError("Textune needs a prompt; set textune.prompt or eval.prompt")

    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    tunes = []
    with optimize_loaded_model(merged, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(merged), mode="generate"):
        for index in range(section.tunes):
            body = write_tune(
                merged, tokenizer, prompt, section, device=device, generator=generator
            )
            # The tune number is the caller's, as upstream has it.
            tunes.append(f"X:{index + 1}\n{body}")

    configured = config.eval.audio_output or (run_dir / "textune.wav")
    wav = configured if configured.suffix else configured / "textune.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    abc_path = wav.with_suffix(".abc")
    abc_path.write_text("\n\n".join(tunes) + "\n", encoding="utf-8")

    notes = _render(config, tunes[0], wav)
    headers = sum(
        1 for line in tunes[0].splitlines() if len(line) > 1 and line[1] == ":"
    )
    log_event(
        "info", "sample", "Textune wrote a tune from the description.",
        {
            "abc": str(abc_path), "path": str(wav), "notes": notes,
            "tunes": len(tunes), "headers": headers, "prompt": prompt,
            "adapter": str(adapter) if adapter else None,
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _render(config: RunConfig, abc: str, wav_path: Path) -> int:
    """ABC to audio, via music21's converter and the built-in synthesiser."""
    import soundfile as sf

    try:
        from music21 import converter

        score = converter.parse(abc, format="abc")
    except Exception as error:  # pragma: no cover - depends on the generated notation
        raise ConfigError(
            f"the generated ABC did not parse, which usually means the header is "
            f"malformed: {error}"
        ) from error

    midi_path = wav_path.with_suffix(".mid")
    score.write("midi", fp=str(midi_path))

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
