"""Trainer and generation for Text2Score.

The objective is the character cross-entropy the NotaGen halves compute; what is
specific here is the conditioning and the sampler.

**The sampler's order is the reverse of its siblings'.** TunesFormer and MelodyT5 apply
nucleus, then top-k, then temperature. Text2Score applies **top-k, then nucleus, then
temperature**, with a renormalisation between every stage. That is not a detail that can
be normalised away: with `top_k=9` and `top_p=0.9`, k-first takes the nine most likely
characters and then keeps the nucleus *of those nine*, while p-first would take a
nucleus of the whole distribution and then cut it to nine - a different set whenever the
distribution is flat.

**The plan reaches the model through cross-attention, not through the sequence.** There
is no prefix to inspect and no marker in the generated text: the plan affects the score
only through that cross-attention input.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.text2score import PATCH_LENGTH, PATCH_SIZE
from arrietty.training.artifact_index import retain_generated_output_files
from arrietty.training.text2score_data import (
    Text2ScoreManifestDataset,
    collate_text2score,
)
from arrietty.training.text2score_runtime import (
    PlanEncoder,
    build_patchilizer,
    load_model,
    upstream_context,
)
from arrietty.assets.text2score import text_encoder_dir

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
        raise ConfigError(f"No Text2Score PEFT adapter found under {path}")
    return candidates[-1].parent


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "text2score",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "a per-measure plan in, a score out",
                "objective": "character cross-entropy over the next 16-character patch",
                "notation": "interleaved ABC in NotaGen's dialect",
                "conditioning": (
                    "cross-attention to a frozen ModernBERT-base over the plan; the "
                    "plan never enters the generated sequence"
                ),
                "terms": (
                    "Apache-2.0 weights (Hugging Face card metadata). The upstream code "
                    "repository carries no licence and is not vendored; the shared "
                    "halves come from NotaGen, which is MIT."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def sample_token(probabilities: Any, *, top_k: int, top_p: float, temperature: float, generator: Any) -> int:
    """Top-k, then nucleus, then temperature - upstream's order, which is its own.

    Its sibling models narrow by nucleus first. Doing it the other way round changes the
    candidate set whenever the distribution is flat enough for the nucleus to reach past
    position `k`, so the order is part of the contract rather than a preference.
    """
    import torch

    probabilities = probabilities.double()
    probabilities = probabilities / probabilities.sum()
    ordered, order = torch.sort(probabilities, descending=True)

    keep = torch.ones_like(ordered, dtype=torch.bool)
    if top_k > 0:
        keep[top_k:] = False
    ordered = torch.where(keep, ordered, torch.zeros_like(ordered))
    ordered = ordered / ordered.sum()

    nucleus = torch.cumsum(ordered, dim=-1) - ordered < top_p
    nucleus[0] = True
    ordered = torch.where(nucleus, ordered, torch.zeros_like(ordered))
    ordered = ordered / ordered.sum()

    if temperature != 1.0:
        ordered = ordered ** (1.0 / temperature)
        ordered = ordered / ordered.sum()
    picked = torch.multinomial(ordered, 1, generator=generator)
    return int(order[picked].item())


def write_score(
    model: Any, patchilizer: Any, plan: Any, section: Any, *, device: Any, generator: Any
) -> tuple[str, dict[str, float]]:
    """Generate a score patch by patch, sixteen characters at a time.

    The context is a flat character stream that grows by a whole patch each round, as
    NotaGen's does. Two details carried over from it: the end-of-piece signal is a patch
    whose first two tokens are bos then eos, and everything after an eos inside a patch
    is overwritten with the padding id before the patch is appended - otherwise the
    model reads its own trailing rubbish back as context.
    """
    import torch

    context = torch.tensor(
        [[patchilizer.bos_token_id] * (PATCH_SIZE - 1) + [patchilizer.eos_token_id]],
        dtype=torch.long, device=device,
    ).reshape(1, -1)
    plan = plan.unsqueeze(0).to(device)
    output: list[str] = []
    patches = 0

    with torch.inference_mode():
        while patches < section.max_patch:
            encoded = model.encode_patches(plan, context)
            tokens = torch.tensor(
                [patchilizer.bos_token_id], dtype=torch.long, device=device
            )
            predicted: list[int] = []
            # Exactly PATCH_SIZE characters, because a patch is a fixed-width slot and a
            # short one leaves the context stream unaligned: the reshape that turns it
            # back into patches then fails, or worse, silently splits bars at the wrong
            # offset. Upstream appends BEFORE testing the length, which is the detail
            # that makes the count 16 rather than 15.
            while True:
                probabilities = model.char_level_decoder.generate(encoded[0][-1], tokens)
                token = sample_token(
                    probabilities,
                    top_k=section.top_k,
                    top_p=section.top_p,
                    temperature=section.temperature,
                    generator=generator,
                )
                predicted.append(token)
                if len(tokens) >= PATCH_SIZE:
                    break
                tokens = torch.cat(
                    (tokens, torch.tensor([token], device=device)), dim=0
                )

            if (
                len(predicted) >= 2
                and predicted[0] == patchilizer.bos_token_id
                and predicted[1] == patchilizer.eos_token_id
            ):
                break
            text = patchilizer.patch2chars(predicted)
            if not text:
                break
            output.append(text)
            patches += 1

            seen_end = False
            for index, token in enumerate(predicted):
                if seen_end:
                    predicted[index] = patchilizer.special_token_id
                if token == patchilizer.eos_token_id:
                    seen_end = True
            context = torch.cat(
                (context, torch.tensor([predicted], dtype=torch.long, device=device)),
                dim=1,
            )
            maximum = PATCH_LENGTH * PATCH_SIZE
            if context.shape[1] >= maximum:
                context = context[:, -maximum:]

    text = "".join(output)
    return text, {"patches": float(patches), "characters": float(len(text))}


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    blocks: list[Any] = []
    patch = getattr(base, "patch_level_decoder", None) or getattr(base, "patch_level_model", None)
    patch_base = getattr(patch, "base", None)
    if patch_base is not None:
        if hasattr(patch_base, "h"):
            blocks.extend(tuple(patch_base.h))
        encoder = getattr(patch_base, "encoder", None)
        decoder = getattr(patch_base, "decoder", None)
        if hasattr(encoder, "h"):
            blocks.extend(tuple(encoder.h))
        decoder_transformer = getattr(decoder, "transformer", None)
        if hasattr(decoder_transformer, "h"):
            blocks.extend(tuple(decoder_transformer.h))
    char = getattr(base, "char_level_decoder", None)
    char_transformer = getattr(getattr(char, "base", None), "transformer", None)
    if hasattr(char_transformer, "h"):
        blocks.extend(tuple(char_transformer.h))
    if not blocks:
        raise ConfigError("hierarchical GPT-2 block layout changed")
    return tuple(blocks)


def train_text2score_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model, base = load_model(config, upstream)
        patchilizer = build_patchilizer(upstream)
        plan_encoder = PlanEncoder(
            text_encoder_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
        )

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
                "Text2Score LoRA matched nothing. Both decoders are GPT-2 stacks, whose "
                "projections are the Conv1D layers c_attn / c_proj."
            )
        # Keep the upstream text encoder frozen; ModernBERT uses `Wqkv` and `Wo`
        # for its projections, distinct from the GPT-2 adapter target names.
        reached = [
            name for name, parameter in wrapped.named_parameters()
            if parameter.requires_grad and "patch_level_encoder" in name
        ]
        if reached:
            raise ConfigError(
                f"the LoRA configuration reached the FROZEN text encoder: {reached[:3]}. "
                "Choose LoRA targets that keep the text encoder frozen."
            )

        dataset = Text2ScoreManifestDataset(config, patchilizer, plan_encoder)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_text2score,
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)

        report = dataset.report()
        log_event(
            "info", "launch", "Launching arrietty-native Text2Score.",
            {**report, "trainable_parameters": sum(p.numel() for p in trainable)},
        )
        if report["plans_truncated"]:
            log_event(
                "warning", "dataset",
                f"{report['plans_truncated']} plan(s) exceed 4096 tokens and were cut.",
                {"consequence": "the last measures of those plans conditioned nothing"},
            )

        with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
            step = 0
            wrapped.train()
            for epoch in range(config.trainer.epochs):
                optimizer.zero_grad(set_to_none=True)
                for position, batch in enumerate(loader):
                    patches, plan, masks = (tensor.to(device) for tensor in batch)
                    loss = wrapped(plan, patches, masks).loss
                    (loss / accumulation).backward()

                    if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(
                            step, total_steps,
                            {"loss": float(loss.detach()), "epoch": epoch + 1.0},
                        )

        adapter = run_dir / "final_adapter"
        wrapped.save_pretrained(str(adapter))
        _adapter_metadata(adapter, base, config)
        log_event(
            "info", "complete", "Text2Score LoRA training completed.",
            {"adapter": str(adapter), "base": str(base)},
        )


def generate_text2score(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Realise a plan as a score, and render it."""
    import torch
    from peft import PeftModel

    section = config.text2score
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        model, _base = load_model(config, upstream)
        patchilizer = build_patchilizer(upstream)
        plan_encoder = PlanEncoder(
            text_encoder_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
        )
        if config.eval.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
        merged = model.to(device).eval()
        freeze_loaded_model(merged)

        plan_text = section.resolved_plan()
        encoded_plan, truncated = plan_encoder.encode(plan_text)
        generator = torch.Generator(device=device).manual_seed(config.eval.seed)

        scores = []
        with optimize_loaded_model(merged, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(merged), mode="generate"):
            for _index in range(section.scores):
                text, statistics = write_score(
                    merged, patchilizer, encoded_plan, section,
                    device=device, generator=generator,
                )
                scores.append((text, dict(statistics)))

        configured = config.eval.audio_output or (run_dir / "text2score.wav")
        wav = configured if configured.suffix else configured / "text2score.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)

        for index, (text, statistics) in enumerate(scores):
            score_wav = wav if index == 0 else wav.with_name(f"{wav.stem}_{index}{wav.suffix}")
            abc_path = score_wav.with_suffix(".abc")
            midi_path = score_wav.with_suffix(".mid")
            notes = _render(text, abc_path, midi_path, score_wav, section.soundfont_path)
            run_abc, run_midi, run_wav = retain_generated_output_files(run_dir, [abc_path, midi_path, score_wav])
            log_event(
                "info", "sample", "Text2Score realised the plan.",
                {
                    "abc": str(abc_path), "midi": str(midi_path), "path": str(score_wav), "notes": notes,
                    "run_abc": str(run_abc), "run_midi": str(run_midi), "run_path": str(run_wav),
                    "score_index": index + 1, "score_count": len(scores),
                    "plan_measures": section.measures(),
                    "plan_truncated": truncated,
                    "patches": int(statistics.get("patches", 0)),
                    "characters": int(statistics.get("characters", 0)),
                },
            )
            update_metrics(index + 1, len(scores), {"output": str(score_wav), "notes": float(notes)})


def _render(
    abc_text: str, abc_path: Path, midi_path: Path, wav_path: Path, soundfont: Path | None
) -> int:
    """Interleaved ABC to audio.

    The same dialect NotaGen emits, so the same normalisation applies: the `[r:i/n]`
    stream markers have to go and the global headers have to be present before any
    renderer will accept it.
    """
    import soundfile as sf
    from music21 import converter

    from arrietty.training.notagen import _normalize_renderable_abc

    renderable = _normalize_renderable_abc(abc_text)
    abc_path.write_text(renderable, encoding="utf-8")
    try:
        score = converter.parse(renderable, format="abc").makeMeasures(inPlace=False)
    except Exception as error:  # pragma: no cover - depends on the generated notation
        raise ConfigError(
            f"the generated score did not parse. For this model that usually means the "
            f"voice structure is incomplete - it writes interleaved multi-voice ABC, not "
            f"a single tune: {error}"
        ) from error
    score.write("midi", fp=str(midi_path))

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    if soundfont is not None and Path(soundfont).is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
