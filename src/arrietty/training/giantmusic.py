"""Trainer and generation for the Giant Music Transformer.

Upstream fine-tunes by unfreezing the last layers; this backend uses LoRA on x-transformers'
attention projections. Generation follows the author's app: prime with a MIDI's tokens (or
the intro token alone), optionally append the outro token, sample with the nucleus filter,
and strip the aux range from the output unless an outro was requested.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.giantmusic import END_TOKEN, INTRO_TOKEN, OUTRO_TOKEN, TOKEN_ORDER_SWAPPED
from arrietty.training.giantmusic_data import GiantMusicManifestDataset
from arrietty.training.giantmusic_runtime import build_model, load_weights, upstream_context
from arrietty.training.giantmusic_tokens import decode_tokens, encode_midi, strip_aux, write_midi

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
        raise ConfigError(f"No Giant Music Transformer PEFT adapter found under {path}")
    return candidates[-1].parent


def train_giantmusic_lora(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    swapped = TOKEN_ORDER_SWAPPED[config.trainer.model_variant]
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model = build_model(upstream)
        checkpoint = load_weights(model, config)
        wrapped = get_peft_model(
            model,
            LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                       target_modules=list(config.lora.target_modules), bias="none"),
        ).to(device)
        trainable = [p for p in wrapped.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError("Giant Music Transformer LoRA matched nothing; x-transformers names its projections to_q / to_k / to_v / to_out")

        dataset = GiantMusicManifestDataset(config, upstream.TMIDIX, swapped=swapped)
        loader = torch.utils.data.DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True, num_workers=0)
        with optimize_loaded_model(wrapped, config, device=device, log_event=log_event):
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
            log_event("info", "launch", "Launching arrietty-native Giant Music Transformer.",
                      {**dataset.report(), "swapped_order": swapped, "trainable_parameters": sum(p.numel() for p in trainable)})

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
                        update_metrics(step, total_steps, {"loss": float(loss.detach()), "accuracy": float(accuracy), "epoch": epoch + 1.0})

            adapter = run_dir / "final_adapter"
            wrapped.save_pretrained(str(adapter))
            (adapter / "arrietty_adapter.json").write_text(json.dumps({
                "backend": "giantmusic", "base_checkpoint": str(checkpoint.resolve()),
                "variant": config.trainer.model_variant, "swapped_order": swapped,
                "tokens": "per note: delta, then duration-velocity and patch-pitch (order by variant)",
                "terms": "Apache-2.0 (weights, TMIDIX); MIT (vendored x-transformers)",
            }, indent=2), encoding="utf-8")
            log_event("info", "complete", "Giant Music Transformer LoRA training completed.", {"adapter": str(adapter)})


def build_prime(TMIDIX: Any, section: Any, *, swapped: bool) -> list[int]:
    if section.prime_midi is not None:
        tokens = encode_midi(TMIDIX, section.prime_midi, swapped=swapped)[: section.prime_tokens]
    else:
        tokens = [INTRO_TOKEN]
    if section.add_outro:
        tokens = tokens + [OUTRO_TOKEN]
    return tokens


def generate_giantmusic(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import soundfile as sf
    import torch
    from peft import PeftModel

    section = config.giantmusic
    swapped = TOKEN_ORDER_SWAPPED[config.trainer.model_variant]
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model = build_model(upstream)
        load_weights(model, config)
        if config.eval.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
        merged = model.to(device).eval()
        prime = build_prime(upstream.TMIDIX, section, swapped=swapped)
        with optimize_loaded_model(merged, config, device=device, log_event=log_event, mode="infer"), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = merged.generate(
                torch.tensor([prime], dtype=torch.long, device=device), section.generate_tokens,
                filter_logits_fn=upstream.top_p, filter_kwargs={"thres": section.top_p},
                temperature=section.temperature, eos_token=END_TOKEN, return_prime=False, verbose=False,
            )
        generated = out[0].tolist()
        kept = generated if section.add_outro else strip_aux(generated)

        configured = config.eval.audio_output or (run_dir / "giantmusic.wav")
        wav = configured if configured.suffix else configured / "giantmusic.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        notes, patches = decode_tokens(prime + kept, swapped=swapped)
        if not notes:
            raise ConfigError("Giant Music Transformer generated no complete notes")
        midi = write_midi(upstream.TMIDIX, notes, patches, wav.with_suffix(""))

        import pretty_midi

        rendered = pretty_midi.PrettyMIDI(str(midi))
        note_count = sum(len(instrument.notes) for instrument in rendered.instruments)
        if section.soundfont_path is not None:
            from midi2audio import FluidSynth

            FluidSynth(sound_font=str(section.soundfont_path)).midi_to_audio(str(midi), str(wav))
        else:
            sf.write(str(wav), rendered.synthesize(fs=44_100), 44_100, subtype="PCM_16")
        log_event("info", "sample", "Giant Music Transformer wrote a continuation.", {
            "midi": str(midi), "path": str(wav), "notes": note_count, "prime_tokens": len(prime),
            "generated_tokens": len(generated), "aux_tokens_stripped": len(generated) - len(kept),
            "ended_with_end_token": END_TOKEN in generated, "instruments": len(rendered.instruments),
        })
        update_metrics(1, 1, {"output": str(wav), "notes": float(note_count)})
