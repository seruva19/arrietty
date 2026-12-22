"""Trainer and generation for the Orpheus Music Transformer.

This backend adapts the attention projections with LoRA - `to_q`, `to_k`, `to_v` and
`to_out`, which is x-transformers' naming - and saves the fine-tune as an adapter.

Sampling is `AutoregressiveWrapper.generate` with x-transformers' `top_p`, which keeps the
first token whose cumulative probability crosses the threshold and filters *before* the
temperature is applied. That is a working nucleus; it is used as is.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.orpheus import END_TOKEN, MAX_PRIME_TOKENS, OUTRO_TOKEN, START_TOKEN
from arrietty.training.orpheus_data import OrpheusManifestDataset
from arrietty.training.orpheus_runtime import build_model, load_weights, upstream_context
from arrietty.training.orpheus_tokens import decode_tokens, encode_midi, sanitize_tokens, write_midi

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Orpheus PEFT adapter found under {path}")
    return candidates[-1].parent


def train_orpheus_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model = build_model(upstream, config.trainer.model_variant)
        checkpoint = load_weights(model, config)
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
        trainable = [p for p in wrapped.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError(
                "Orpheus LoRA matched nothing. x-transformers names its attention "
                "projections to_q / to_k / to_v / to_out - not q_proj or c_attn."
            )

        dataset = OrpheusManifestDataset(
            config, upstream.TMIDIX, window=config.orpheus.train_window
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=config.trainer.batch_size, shuffle=True, num_workers=0
        )
        with optimize_loaded_model(wrapped, config, device=device, log_event=log_event):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
            log_event(
                "info", "launch", "Launching arrietty-native Orpheus.",
                {**dataset.report(), "trainable_parameters": sum(p.numel() for p in trainable)},
            )

            autocast = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
            step = 0
            wrapped.train()
            for epoch in range(config.trainer.epochs):
                optimizer.zero_grad(set_to_none=True)
                for position, batch in enumerate(loader):
                    with autocast:
                        loss, accuracy = wrapped(batch.to(device))
                    (loss / accumulation).backward()
                    if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(
                            step, total_steps,
                            {"loss": float(loss.detach()), "accuracy": float(accuracy), "epoch": epoch + 1.0},
                        )

            adapter = run_dir / "final_adapter"
            wrapped.save_pretrained(str(adapter))
            (adapter / "arrietty_adapter.json").write_text(
                json.dumps(
                    {
                        "backend": "orpheus",
                        "base_checkpoint": str(checkpoint.resolve()),
                        "variant": config.trainer.model_variant,
                        "modality": "multi-instrument MIDI",
                        "objective": "next-token cross-entropy, padding ignored",
                        "tokens": "delta, then (128*patch+pitch, 8*duration+velocity) per note",
                        "terms": "Apache-2.0 (weights, TMIDIX); MIT (x-transformers)",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            log_event("info", "complete", "Orpheus LoRA training completed.", {"adapter": str(adapter)})


def build_prime(TMIDIX: Any, section: Any) -> list[int]:
    """A token prefix: a MIDI file's opening, or the start token and a zero delta."""
    if section.prime_midi is not None:
        tokens = encode_midi(TMIDIX, section.prime_midi, with_outro=False, with_end=False)
        tokens = tokens[: min(section.prime_tokens, MAX_PRIME_TOKENS)]
    else:
        tokens = [START_TOKEN, 0]
    if section.add_outro:
        tokens = tokens + [OUTRO_TOKEN]
    return tokens


def generate_orpheus(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from peft import PeftModel

    section = config.orpheus
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model = build_model(upstream, config.trainer.model_variant)
        load_weights(model, config)
        if config.eval.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
        merged = model.to(device).eval()
        prime = build_prime(upstream.TMIDIX, section)
        with optimize_loaded_model(merged, config, device=device, log_event=log_event, mode="infer"), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = merged.generate(
                torch.tensor([prime], dtype=torch.long, device=device),
                section.generate_tokens,
                filter_logits_fn=upstream.top_p,
                filter_kwargs={"thres": section.top_p},
                temperature=section.temperature,
                eos_token=END_TOKEN,
                return_prime=False,
                verbose=False,
            )
        generated = out[0].tolist()
        cleaned = sanitize_tokens(generated)

        configured = config.eval.audio_output or (run_dir / "orpheus.wav")
        wav = configured if configured.suffix else configured / "orpheus.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        notes = decode_tokens(prime + cleaned)
        if not notes:
            raise ConfigError("Orpheus generated no complete notes")
        midi = write_midi(upstream.TMIDIX, notes, wav.with_suffix(""))

        import pretty_midi

        rendered = pretty_midi.PrettyMIDI(str(midi))
        note_count = sum(len(instrument.notes) for instrument in rendered.instruments)
        if section.soundfont_path is not None:
            from midi2audio import FluidSynth

            FluidSynth(sound_font=str(section.soundfont_path)).midi_to_audio(str(midi), str(wav))
        else:
            sf.write(str(wav), rendered.synthesize(fs=44_100), 44_100, subtype="PCM_16")

        log_event(
            "info", "sample", "Orpheus wrote a continuation.",
            {
                "midi": str(midi), "path": str(wav), "notes": note_count,
                "prime_tokens": len(prime), "generated_tokens": len(generated),
                "dropped_by_sanitiser": len(generated) - len(cleaned),
                "ended_with_end_token": END_TOKEN in generated,
                "instruments": len(rendered.instruments),
            },
        )
        update_metrics(1, 1, {"output": str(wav), "notes": float(note_count)})
