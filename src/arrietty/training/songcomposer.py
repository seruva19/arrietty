"""Trainer and generation entry points for SongComposer.

Training is below. Generation lives in `songcomposer_generate` (a cache-free sampling loop, because the
model's own cache code expects legacy tuples) and is re-exported here, so the backend's runtime
contract resolves both functions from this module.

Upstream's shipped recipe is full-parameter fine-tuning (bf16, lr 1e-5, weight decay 0.1, cosine,
max_length 2048). Its LoRA arguments name Llama modules (`self_attn.q_proj`, `mlp.up_proj`...) that do not
exist in this InternLM2. This backend adapts the available
projections - `attention.wqkv`, `attention.wo`, `feed_forward.w1`/`w2`/`w3` - which are `PLoRA`
subclasses of `nn.Linear` called as `layer(hidden, im_mask)`; PEFT wraps an `nn.Linear` subclass and
passes the extra argument through to the base layer. The loss is upstream's: the whole conversation,
padding excluded.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.songcomposer import variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.songcomposer_data import SongComposerManifestDataset, collate
from arrietty.training.songcomposer_generate import generate_songcomposer  # noqa: F401 - runtime contract
from arrietty.training.songcomposer_runtime import load_model, load_tokenizer

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def train_songcomposer_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    checkpoint = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    _seed(config.eval.seed)
    tokenizer = load_tokenizer(checkpoint, config.trainer.model_variant)
    model = load_model(config, checkpoint, device)
    model = get_peft_model(model, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
        target_modules=list(config.lora.target_modules), bias="none", task_type="CAUSAL_LM",
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ConfigError("SongComposer LoRA matched nothing; the projections are wqkv, wo, w1, w2, w3")

    dataset = SongComposerManifestDataset(config, tokenizer)
    pad_id = int(tokenizer.pad_token_id)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True,
                                         num_workers=0, collate_fn=lambda items: collate(items, pad_id))
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(model, config)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event("info", "launch", "Launching arrietty-native SongComposer.",
                  {**dataset.report(), "trainable_parameters": sum(p.numel() for p in trainable)})

        step = 0
        model.train()
        for epoch in range(1, config.trainer.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            losses: list[float] = []
            for position, (inputs, labels, attention) in enumerate(loader):
                outputs = model(input_ids=inputs.to(device), attention_mask=attention.to(device),
                                labels=labels.to(device), use_cache=False)
                if not torch.isfinite(outputs.loss):
                    raise ConfigError(f"SongComposer loss is not finite at epoch {epoch}")
                losses.append(float(outputs.loss.detach()))
                (outputs.loss / accumulation).backward()
                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, total, {"loss": losses[-1], "epoch": float(epoch)})
            mean = sum(losses) / max(1, len(losses))
            log_event("info", "epoch", f"SongComposer epoch {epoch}/{config.trainer.epochs}: loss={mean:.6f}", {"loss": mean})

        final = run_dir / "final_adapter"
        model.save_pretrained(str(final))
        (final / "arrietty_adapter.json").write_text(json.dumps({
            "backend": "songcomposer", "variant": config.trainer.model_variant, "base_checkpoint": str(checkpoint.resolve()),
            "text_form": "<bos>[UNUSED_TOKEN_146]user\\n{question}[UNUSED_TOKEN_145]\\n[UNUSED_TOKEN_146]assistant\\n{answer}[UNUSED_TOKEN_145]\\n",
            "terms": "Apache-2.0",
        }, indent=2), encoding="utf-8")
        log_event("info", "complete", "SongComposer LoRA training completed.", {"adapter": str(final)})
