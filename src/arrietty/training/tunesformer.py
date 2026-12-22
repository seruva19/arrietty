"""Trainer and generation for TunesFormer.

The objective is the character cross-entropy the paired decoders compute in
`tunesformer_model`; there is nothing to establish here. What this module carries is the
two things that are not in the paper and not in the README.

**The forward pass takes one tune at a time.** `TunesFormer.forward` reshapes to
`(patches, PATCH_SIZE)` and then calls `.squeeze(0)`, so a batch of two silently
becomes a shape error - and upstream never hit it because it sets
`batch_size = torch.cuda.device_count()` and relies on `DataParallel` to hand each
replica exactly one example. The config validator therefore requires `batch_size: 1`
and points at gradient accumulation, rather than letting the run die after the first
step.

**Prompting continues mid-bar, and the seam is computed by string length.** Upstream
encodes the prompt, decodes the patches back, and takes whatever the round trip did not
consume as a partial character sequence:

    prefix = patchilizer.decode(input_patches[0])
    remaining = prompt[len(prefix):]

That works only if `decode(encode(x))` is a prefix of `x`. It is, for ASCII input -
but `encode` transliterates and re-flows newlines, so on input where it is not, the
slice silently takes the wrong characters and the tune continues from the wrong place.
`split_prompt` checks the prefix relation instead of assuming it.

Sampling is upstream's three stages in upstream's order - nucleus, then top-k, then
temperature - applied to probabilities rather than logits. See `sample_token`.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.tunesformer import PATCH_SIZE
from arrietty.assets.tunesformer import STATE_DICT, variant_dir
from arrietty.training.tunesformer_data import (
    EOS_TOKEN_ID,
    Patchilizer,
    TunesFormerManifestDataset,
    collate_tunesformer,
    normalise_abc,
    strip_control_codes,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / STATE_DICT).is_file():
        raise ConfigError(
            f"TunesFormer checkpoint is missing: {path / STATE_DICT}. Provisioning "
            f"downloads upstream's weights.pth and reduces it to that state dict."
        )
    return path


# The released checkpoint was saved with transformers 4.18, which registered GPT-2's
# causal mask as a persistent buffer. Current versions build it on the fly, so those
# names come back as "unexpected". They are the mask and its -1e4 fill, not learned
# values, and dropping them changes nothing - but the filter is named explicitly rather
# than done with `strict=False`, so that a genuinely missing weight still fails.
#
# The leading dots distinguish attention mask buffers from the learned
# `attn.c_attn.bias` fused QKV projection bias.
LEGACY_BUFFERS = (".attn.bias", ".attn.masked_bias")


def load_model(config: RunConfig) -> Any:
    """Build the released shape and load the reduced state dict strictly.

    Strict, because the two decoders are constructed from constants rather than from a
    `config.json`: if any of them drifts, the mismatch has to be an error here and not a
    randomly initialised layer that generates slightly worse ABC.
    """
    import torch

    from arrietty.training.tunesformer_model import build_model

    base = _base_dir(config)
    model = build_model()
    state = torch.load(str(base / STATE_DICT), map_location="cpu", weights_only=True)
    state = {
        name: tensor
        for name, tensor in state.items()
        if not name.endswith(LEGACY_BUFFERS)
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(
            f"TunesFormer state dict does not match the constructed model. Missing: "
            f"{sorted(missing)[:6]}; unexpected: {sorted(unexpected)[:6]}"
        )
    return model, base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No TunesFormer PEFT adapter found under {path}")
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
                "backend": "tunesformer",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "control codes in, notated music out",
                "objective": "character cross-entropy over the next bar patch",
                "notation": "ABC, bar-patched into 32-slot patches of raw ord(c)",
                "conditioning": "S: sections, B: bars per section, E: section similarity",
                "terms": "MIT",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def sample_token(
    probabilities: Any, *, top_p: float, top_k: int, temperature: float, generator: Any
) -> int:
    """Nucleus, then top-k, then temperature - upstream's order, on probabilities.

    Upstream composes three calls from the `samplings` package in exactly this order.
    The order is not cosmetic: nucleus membership is decided on the untempered
    distribution, so raising the temperature widens *how* the survivors are weighted
    without letting new tokens in. Applying temperature first would change the set.

    A `torch.Generator` makes a run reproducible from one seed; its sequence is not
    bit-identical to upstream's chained `random.seed` sequence.
    """
    import torch

    probabilities = probabilities.double()
    ordered, order = torch.sort(probabilities, descending=True)

    keep = torch.cumsum(ordered, dim=-1) - ordered < top_p
    keep[0] = True  # never empty the nucleus
    if top_k > 0:
        keep[top_k:] = False
    ordered = torch.where(keep, ordered, torch.zeros_like(ordered))
    ordered = ordered / ordered.sum()

    if temperature != 1.0:
        ordered = ordered ** (1.0 / temperature)
        ordered = ordered / ordered.sum()
    picked = torch.multinomial(ordered, 1, generator=generator)
    return int(order[picked].item())


def split_prompt(prompt: str, patchilizer: Patchilizer) -> tuple[list[list[int]], str]:
    """Complete bars as patches, plus the unfinished tail as characters.

    The tail is how a tune is continued mid-bar: `split_bars` drops a trailing fragment
    that has no bar line after it, and those characters are seeded into the character
    decoder instead. The prefix relation is checked rather than assumed - see the module
    docstring for why a length-based slice is not safe in general.
    """
    normalised = normalise_abc(prompt)
    # `[:-1]` drops the eos patch: the sequence is not finished, it is being continued.
    patches = patchilizer.encode(normalised, add_special_patches=True)[:-1]
    prefix = patchilizer.decode(patches)
    if not normalised.startswith(prefix):
        raise ConfigError(
            "TunesFormer could not line the prompt up with its own patches: the bar "
            "encoding is not a prefix of the prompt, so the unfinished tail cannot be "
            f"recovered by length. Prompt begins {normalised[:40]!r}, patches decode to "
            f"{prefix[:40]!r}."
        )
    return patches, normalised[len(prefix):]


def write_patch(
    model: Any, encoded: Any, tokens: Any, section: Any, *, generator: Any
) -> list[int]:
    """Sample one bar, character by character, from the last patch vector."""
    import torch

    generated: list[int] = []
    while True:
        probabilities = model.char_level_decoder.next_token_probabilities(
            encoded[0][-1], tokens
        )
        token = sample_token(
            probabilities,
            top_p=section.top_p,
            top_k=section.top_k,
            temperature=section.temperature,
            generator=generator,
        )
        generated.append(token)
        if token == EOS_TOKEN_ID or len(tokens) >= PATCH_SIZE - 1:
            break
        tokens = torch.cat(
            (tokens, torch.tensor([token], device=tokens.device)), dim=0
        )
    return generated


def write_tune(
    model: Any, prompt: str, section: Any, *, device: Any, generator: Any
) -> str:
    """Upstream's outer loop: one bar per iteration, each appended as a new patch."""
    import torch

    patchilizer = Patchilizer()
    patches, remaining = split_prompt(prompt, patchilizer)
    input_patches = torch.tensor([patches], dtype=torch.long, device=device)
    tokens = torch.tensor(
        [patchilizer.bos_token_id] + [ord(c) for c in remaining],
        dtype=torch.long,
        device=device,
    )

    body = prompt
    while input_patches.shape[1] < section.max_patch:
        with torch.no_grad():
            encoded = model.encode_patches(input_patches)
            generated = write_patch(model, encoded, tokens, section, generator=generator)
        tokens = torch.tensor(
            [patchilizer.bos_token_id], dtype=torch.long, device=device
        )
        if generated[0] == EOS_TOKEN_ID:
            break
        next_bar = patchilizer.decode([generated])
        if not next_bar:
            break
        # The characters the decoder was seeded with belong to this bar too.
        next_bar = remaining + next_bar
        remaining = ""
        body += patchilizer.decode([generated])
        input_patches = torch.cat(
            [
                input_patches,
                torch.tensor(
                    [[patchilizer.bar2patch(next_bar)]], dtype=torch.long, device=device
                ),
            ],
            dim=1,
        )
    return body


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


def train_tunesformer_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    model, base = load_model(config)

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
            "TunesFormer LoRA matched nothing. Both decoders are GPT-2 stacks, whose "
            "projections are the Conv1D layers c_attn / c_proj - not q_proj / k_proj."
        )

    patchilizer = Patchilizer()
    dataset = TunesFormerManifestDataset(config, patchilizer)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=collate_tunesformer,
    )
    from arrietty.training.lora_utils import configured_optimizer

    optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
    accumulation = max(1, config.trainer.gradient_accumulation)
    total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)

    oversized = sum(len(patchilizer.oversized_bars(dataset.text(index))) for index in range(len(dataset)))
    log_event(
        "info", "launch", "Launching arrietty-native TunesFormer.",
        {
            "tunes": len(dataset),
            "trainable_parameters": sum(p.numel() for p in trainable),
            # A bar longer than 30 characters loses its tail and its eos. Reported
            # rather than rejected: lead-sheet ABC with chord symbols often has a few.
            "oversized_bars": oversized,
        },
    )

    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                loss = wrapped(batch.to(device)).loss
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(
                        step, total_steps, {"loss": float(loss.detach()), "epoch": epoch + 1.0}
                    )

    adapter = run_dir / "final_adapter"
    wrapped.save_pretrained(str(adapter))
    _adapter_metadata(adapter, base, config)
    log_event(
        "info", "complete", "TunesFormer LoRA training completed.",
        {"adapter": str(adapter), "base": str(base)},
    )


def generate_tunesformer(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Write tunes from the control block, and render the first one."""
    import torch
    from peft import PeftModel

    section = config.tunesformer
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    model, _base = load_model(config)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
    merged = model.to(device).eval()
    freeze_loaded_model(merged)

    prompt = section.build_prompt()
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    tunes = []
    with optimize_loaded_model(merged, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(merged), mode="generate"):
        for index in range(section.tunes):
            body = write_tune(merged, prompt, section, device=device, generator=generator)
            # The tune number is the caller's, as upstream has it.
            tunes.append(f"X:{index + 1}\n{body}")

    configured = config.eval.audio_output or (run_dir / "tunesformer.wav")
    wav = configured if configured.suffix else configured / "tunesformer.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)

    # Two files, because the control codes are not ABC. The `.abc` is what a parser can
    # read; the control block is preserved as a comment line, which is valid ABC, so the
    # conditioning stays attached to the output it produced.
    abc_path = wav.with_suffix(".abc")
    playable = [
        f"% control: {' '.join(section.control_code().split(chr(10)))}\n"
        + strip_control_codes(tune)
        for tune in tunes
    ]
    abc_path.write_text("\n\n".join(playable) + "\n", encoding="utf-8")
    (wav.with_suffix(".raw.abc")).write_text("\n\n".join(tunes) + "\n", encoding="utf-8")

    notes = _render(playable[0], wav)
    log_event(
        "info", "sample", "TunesFormer wrote a tune from the control block.",
        {
            "abc": str(abc_path), "path": str(wav), "notes": notes,
            "tunes": len(tunes), "control": section.control_code().replace("\n", " "),
            "bars": playable[0].count("|"),
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _render(abc: str, wav_path: Path) -> int:
    """ABC to audio, via music21 and pretty_midi's synthesiser."""
    import soundfile as sf

    try:
        from music21 import converter

        score = converter.parse(abc, format="abc")
    except Exception as error:  # pragma: no cover - depends on the generated notation
        raise ConfigError(
            f"the generated ABC did not parse, which for this model usually means a bar "
            f"was truncated at the 32-character patch limit: {error}"
        ) from error

    midi_path = wav_path.with_suffix(".mid")
    score.write("midi", fp=str(midi_path))

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
