"""Trainer and generation for ChatMusician.

Upstream fine-tunes with LoRA on every LLaMA projection (r 64, alpha 16) under DeepSpeed;
this backend runs the same targets on one device. Generation follows upstream's README:
the instruction-tuned model is primed with `Human: ... </s> Assistant: ` and sampled at
temperature 0.2 / top-k 40 / top-p 0.9 / repetition penalty 1.1, and the first
`X:` block of the reply is the score.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Callable

from arrietty.assets.chatmusician import variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.chatmusician import INSTRUCTION_TUNED, base_abc_primer
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.chatmusician_data import ChatMusicianManifestDataset, collate, prompt_text

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]

# Upstream's own extraction (README): the first `X:<n>` header and every line after it.
ABC_PATTERN = re.compile(r"(X:\d+\n(?:[^\n]*\n)+)")


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "config.json").is_file():
        raise ConfigError(f"ChatMusician checkpoint is missing: {path}")
    return path


def load_tokenizer(base: Path) -> Any:
    from transformers import AutoTokenizer

    # Slow, as upstream's preprocessing loads it; the fast conversion is not what trained.
    return AutoTokenizer.from_pretrained(str(base), use_fast=False)


def load_model(base: Path, precision: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    return AutoModelForCausalLM.from_pretrained(str(base), dtype=dtype)


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def extract_abc(reply: str) -> str | None:
    match = ABC_PATTERN.search(reply + "\n")
    return match.group(1) if match else None


def generation_prompt(config: RunConfig) -> str:
    """Build the prompt in the text form used by the selected released model."""
    section = config.chatmusician
    if INSTRUCTION_TUNED[config.trainer.model_variant]:
        return prompt_text(section.instruction, section.instruction_input)
    # Accept ABC supplied through the shared style field, while keeping its
    # generic prose default away from the plain-ABC checkpoint.
    if config.eval.style_prompt:
        try:
            return base_abc_primer(config.eval.style_prompt)
        except ConfigError:
            pass
    return base_abc_primer(section.base_abc_primer)


def stop_exempt_repetition_penalty(penalty: float, stop_token_id: int) -> Any:
    """Upstream's repetition penalty, minus the stop token.

    The instruction-tuned prompt contains `</s>` (`Human: ... </s> Assistant: `), so a plain
    repetition penalty treats the stop token as already used and pushes it down at every
    step. Exempting it keeps the penalty on every music token while allowing the model to
    end the piece.
    """
    import torch
    from transformers import LogitsProcessor

    class _StopExempt(LogitsProcessor):
        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if penalty == 1.0:
                return scores
            stop = scores[:, stop_token_id].clone()
            seen = torch.gather(scores, 1, input_ids)
            seen = torch.where(seen < 0, seen * penalty, seen / penalty)
            scores = scores.scatter(1, input_ids, seen)
            scores[:, stop_token_id] = stop
            return scores

    return _StopExempt()


def train_chatmusician_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    base = _base_dir(config)
    _seed(config.eval.seed)
    tokenizer = load_tokenizer(base)
    model = get_peft_model(
        load_model(base, config.trainer.precision),
        LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                   target_modules=list(config.lora.target_modules), bias="none", task_type="CAUSAL_LM"),
    ).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError("ChatMusician LoRA did not match any LLaMA projection")

    dataset = ChatMusicianManifestDataset(config, tokenizer)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True,
                                         num_workers=0, collate_fn=collate)
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event("info", "launch", "Launching arrietty-native ChatMusician.",
                  {**dataset.report(), "trainable_parameters": sum(p.numel() for p in trainable)})

        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            losses: list[float] = []
            for position, (inputs, labels, attention) in enumerate(loader):
                outputs = model(input_ids=inputs.to(device), attention_mask=attention.to(device), labels=labels.to(device))
                losses.append(float(outputs.loss.detach()))
                (outputs.loss / accumulation).backward()
                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {"loss": float(outputs.loss.detach()), "epoch": float(epoch)})
            mean = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"ChatMusician epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0 and epoch < config.trainer.epochs:
                _save(model, run_dir / "checkpoints" / f"epoch-{epoch:04d}", base, config)
        final = run_dir / "final_adapter"
        _save(model, final, base, config)
        log_event("info", "complete", "ChatMusician LoRA training completed.", {"adapter": str(final)})


def _save(model: Any, path: Path, base: Path, config: RunConfig) -> None:
    model.save_pretrained(str(path))
    (path / "arrietty_adapter.json").write_text(json.dumps({
        "backend": "chatmusician", "base_checkpoint": str(base.resolve()), "variant": config.trainer.model_variant,
        "text_form": "Human: <instruction>\\n<input> </s> Assistant: <ABC> </s>"
        if INSTRUCTION_TUNED[config.trainer.model_variant] else "plain ABC",
        "terms": "MIT",
    }, indent=2), encoding="utf-8")


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No ChatMusician PEFT adapter found under {path}")
    return candidates[-1].parent


def generate_chatmusician(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import PeftModel

    from arrietty.training.mupt import _render_score

    section = config.chatmusician
    base = _base_dir(config)
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    tokenizer = load_tokenizer(base)
    model = load_model(base, config.trainer.precision)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path)))
    model = model.to(device).eval()

    instruction_tuned = INSTRUCTION_TUNED[config.trainer.model_variant]
    prompt = generation_prompt(config)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"), torch.inference_mode():
        output = model.generate(
            input_ids=inputs["input_ids"].to(device), attention_mask=inputs["attention_mask"].to(device),
            do_sample=True, temperature=section.temperature, top_k=section.top_k or None, top_p=section.top_p,
            logits_processor=[stop_exempt_repetition_penalty(section.repetition_penalty, tokenizer.eos_token_id)],
            min_new_tokens=10, max_new_tokens=section.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=0,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
    text = reply if instruction_tuned else prompt + reply

    configured = config.eval.audio_output or (run_dir / "chatmusician.wav")
    wav = configured if configured.suffix else configured / "chatmusician.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.with_suffix(".txt").write_text(text, encoding="utf-8")
    abc_text = extract_abc(text)
    if abc_text is None:
        raise ConfigError(f"ChatMusician's reply contains no X: score. The reply is at {wav.with_suffix('.txt')}.")
    abc, midi = wav.with_suffix(".abc"), wav.with_suffix(".mid")
    try:
        notes = _render_score(abc_text, abc, midi, wav, section.soundfont_path)
    except Exception as error:  # noqa: BLE001 - a malformed score must not lose the ABC
        abc.write_text(abc_text, encoding="utf-8")
        raise ConfigError(f"ChatMusician produced ABC that does not render ({error}). The score is at {abc}.") from error
    log_event("info", "sample", "ChatMusician score rendered.", {
        "abc": str(abc), "midi": str(midi), "path": str(wav), "notes": notes,
        "new_tokens": int(new_tokens.shape[0]), "ended_with_eos": bool((new_tokens == tokenizer.eos_token_id).any()),
    })
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})
