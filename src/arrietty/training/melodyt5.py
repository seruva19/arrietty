"""Trainer and generation for MelodyT5.

The objective is the character cross-entropy of `melodyt5_model`; there is nothing to
establish there. Two things about *generation* are undocumented and consequential.

**Harmonization and segmentation do not generate their melody - they copy it.** For
those two tasks upstream's sampler overrides the model token by token: it walks the
corresponding input patch in step with the output and substitutes the input's character,
letting the model's own sample through only while inside a `"` (chord symbol) or `!`
(segment marker) pair. Turn it off and the model writes a *different* tune with chords
on it: valid ABC, plausible music, not the input harmonised. Nothing errors.

    with the copy     "B" B, |"F#/A#" F"B" D/C/"G#m" B,"D#m" F | ...
    without it        the same bars, freely rewritten

**The alignment is by patch index, and the two sides are only in step because of the
task marker.** `reference_patch = patches[0][decoder_patches.shape[1]]` - so output
patch *n* copies input patch *n*. The input side opens with `%%harmonization`; for the
sides to line up the output side needs a patch of its own in front of its header, and in
upstream's published example it has one: `E:5`. Get that wrong and every bar copies its
neighbour, silently. `config_melodyt5` refuses an output prefix that does not start with
`E:` for these two tasks.

Sampling is upstream's three stages in upstream's order - nucleus, then top-k, then
temperature - reusing TunesFormer's implementation, because it is the same code in the
same author's repository.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.configs.melodyt5 import COPY_TASKS, PATCH_SIZE
from arrietty.assets.melodyt5 import STATE_DICT, variant_dir
from arrietty.training.bar_patching import EOS_TOKEN_ID
from arrietty.training.melodyt5_data import (
    MelodyT5ManifestDataset,
    Patchilizer,
    collate_melodyt5,
)
# Same upstream author, same repository family: the sampler and the legacy-buffer
# filter are shared rather than copied.
from arrietty.training.tunesformer import LEGACY_BUFFERS as _SELF_ATTENTION_BUFFERS, sample_token

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


# The released checkpoint was saved with an older transformers, which kept GPT-2's
# attention masks as persistent buffers. TunesFormer's list covers the self-attention
# pair; the bar-level decoder here also has CROSS-attention, whose mask was persisted
# under `crossattention.bias` and `crossattention.masked_bias`; the released checkpoint
# contains both self-attention and cross-attention buffer keys.
#
# The leading dots matter for the same reason they do in TunesFormer: without them
# `endswith("crossattention.bias")` would also match `crossattention.c_attn.bias` and
# `crossattention.q_attn.bias`, which are real weights.
LEGACY_BUFFERS = _SELF_ATTENTION_BUFFERS + (
    ".crossattention.bias",
    ".crossattention.masked_bias",
)


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / STATE_DICT).is_file():
        raise ConfigError(
            f"MelodyT5 checkpoint is missing: {path / STATE_DICT}. Provisioning "
            f"downloads upstream's weights.pth and reduces it to that state dict."
        )
    return path


def load_model(config: RunConfig) -> tuple[Any, Path]:
    """Build the released shape and load the reduced state dict strictly.

    Strict because the patch stacks are *tied*, and an untied pair has both more
    parameters and different names. Nothing else would notice a construction that failed
    to tie: it would train, and the decoder side would stay near its initialisation.
    """
    import torch

    from arrietty.training.melodyt5_model import build_model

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
            f"MelodyT5 state dict does not match the constructed model. Missing: "
            f"{sorted(missing)[:6]}; unexpected: {sorted(unexpected)[:6]}. If the "
            f"missing names are all under `patch_level_decoder.base.decoder`, the two "
            f"patch stacks were not tied."
        )
    return model, base


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MelodyT5 PEFT adapter found under {path}")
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
                "backend": "melodyt5",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "a score in, a score out",
                "objective": "character cross-entropy over the next output bar patch",
                "notation": "ABC, bar-patched into 64-slot patches of raw ord(c)",
                "task": config.melodyt5.task,
                "conditioning": "the whole input score, with its task named on the first line",
                "terms": "MIT",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class CopyGuard:
    """Upstream's copy mechanism for harmonization and segmentation.

    The output for these tasks is the input plus annotation, so the melody is taken from
    the input rather than sampled. `feed` receives the token the model proposed and
    returns the token to emit: the reference character while outside an annotation, the
    model's own while inside one.

    The delimiter toggles. An odd number of delimiters seen so far means the cursor is
    inside an annotation; the delimiter itself is only accepted when it differs from the
    reference, which is how a `"` that genuinely belongs to the melody passes through.
    """

    def __init__(self, reference: list[int], delimiter: str, *, start: int = 0) -> None:
        self.reference = reference
        self.special = ord(delimiter)
        self.index = start
        self.copying = True
        # Delimiters among the tokens EMITTED so far - which includes any the copy
        # itself produced, because a chord symbol already present in the input is
        # substituted like any other character. Upstream recounts this from its token
        # buffer on every step; counting it here is the same quantity.
        self.delimiters_emitted = 0
        self.substituted = 0
        self.passed = 0

    def feed(self, token: int) -> int:
        reference_token = (
            self.reference[self.index] if self.index < len(self.reference) else token
        )
        self.index += 1

        if token == self.special and token != reference_token:
            # The model is opening or closing an annotation of its own, so the input
            # cursor does not advance.
            self.index -= 1
            # An even count so far means this delimiter OPENS one: stop copying.
            self.copying = self.delimiters_emitted % 2 != 0

        if token != self.special:
            if self.copying:
                self.substituted += 1
                token = reference_token
            else:
                # Inside an annotation the model writes freely and the input cursor
                # stays put.
                self.index -= 1

        if token == self.special:
            self.delimiters_emitted += 1
        self.passed += 1
        return token


def write_score(
    model: Any, patchilizer: Patchilizer, prompt: str, section: Any, *,
    device: Any, generator: Any,
) -> tuple[str, dict[str, float]]:
    """Upstream's outer loop: one output bar per iteration, appended as a patch."""
    import torch

    if "%%output" not in prompt:
        raise ConfigError("the MelodyT5 prompt must contain a %%output marker")
    source_text = prompt.split("%%output")[0].replace("%%input\n", "")
    target_text = prompt.split("%%output")[1].lstrip("\n")

    source = torch.tensor(
        [patchilizer.encode(source_text, add_special_patches=True)],
        dtype=torch.long, device=device,
    )
    # `[:-1]` drops the eos patch: the output is being continued, not finished.
    target = torch.tensor(
        [patchilizer.encode(target_text, add_special_patches=True)[:-1]],
        dtype=torch.long, device=device,
    )

    delimiter = COPY_TASKS.get(section.task)
    body = target_text
    substituted = 0
    emitted = 0
    while target.shape[1] < section.max_patch:
        with torch.no_grad():
            encoded = model.encode_patches(source, target)

        guard = None
        if delimiter is not None and target.shape[1] > 1:
            position = target.shape[1]
            if position < source.shape[1]:
                guard = CopyGuard(
                    [int(value) for value in source[0][position]], delimiter, start=1
                )

        tokens = torch.tensor([patchilizer.bos_token_id], dtype=torch.long, device=device)
        generated: list[int] = []
        while True:
            with torch.no_grad():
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
            if token == EOS_TOKEN_ID or len(tokens) >= PATCH_SIZE - 1:
                generated.append(token)
                break
            if guard is not None:
                token = guard.feed(token)
            generated.append(token)
            tokens = torch.cat(
                (tokens, torch.tensor([token], device=device)), dim=0
            )

        if guard is not None:
            substituted += guard.substituted
            emitted += guard.passed

        if generated[0] == EOS_TOKEN_ID:
            break
        next_bar = patchilizer.decode([generated])
        if not next_bar:
            break
        body += next_bar
        target = torch.cat(
            [
                target,
                torch.tensor(
                    [[patchilizer.bar2patch(next_bar)]], dtype=torch.long, device=device
                ),
            ],
            dim=1,
        )

    statistics = {
        "patches": float(target.shape[1]),
        "copied_characters": float(substituted),
        "annotated_characters": float(emitted - substituted),
    }
    return body, statistics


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


def train_melodyt5_lora(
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
    trainable = [p for p in wrapped.parameters() if p.requires_grad]
    if not trainable:
        raise ConfigError(
            "MelodyT5 LoRA matched nothing. Every stack here is a GPT-2, whose "
            "projections are the Conv1D layers c_attn / c_proj - not q_proj / k_proj."
        )

    patchilizer = Patchilizer()
    dataset = MelodyT5ManifestDataset(config, patchilizer)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.trainer.batch_size,
        shuffle=True,
        num_workers=config.trainer.num_workers,
        collate_fn=collate_melodyt5,
    )
    from arrietty.training.lora_utils import configured_optimizer

    optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
    accumulation = max(1, config.trainer.gradient_accumulation)
    total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)

    dropped = dataset.dropped_tails()
    log_event(
        "info", "launch", "Launching arrietty-native MelodyT5.",
        {
            "pairs": len(dataset),
            "tasks": dataset.task_counts(),
            "trainable_parameters": sum(p.numel() for p in trainable),
            # An output ending mid-bar loses its tail silently. Reported rather than
            # rejected, because a corpus may legitimately contain a few.
            "outputs_ending_mid_bar": len(dropped),
        },
    )
    if dropped:
        log_event(
            "warning", "dataset",
            f"{len(dropped)} output score(s) end mid-bar; the bar split drops the tail.",
            {"examples": [f"row {index}: {tail!r}" for index, tail in dropped[:3]]},
        )

    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        step = 0
        wrapped.train()
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, batch in enumerate(loader):
                source, source_mask, target, target_mask = (
                    tensor.to(device) for tensor in batch
                )
                loss = wrapped(source, source_mask, target, target_mask)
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
        "info", "complete", "MelodyT5 LoRA training completed.",
        {"adapter": str(adapter), "base": str(base)},
    )


def generate_melodyt5(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Transform one score into another, and render the result."""
    import torch
    from peft import PeftModel

    section = config.melodyt5
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    model, _base = load_model(config)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
    merged = model.to(device).eval()
    freeze_loaded_model(merged)

    patchilizer = Patchilizer()
    prompt = section.build_prompt()
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    scores = []
    statistics: dict[str, float] = {}
    with optimize_loaded_model(merged, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(merged), mode="generate"):
        for index in range(section.tunes):
            body, statistics = write_score(
                merged, patchilizer, prompt, section, device=device, generator=generator
            )
            scores.append(f"X:{index + 1}\n{body.strip()}")

    configured = config.eval.audio_output or (run_dir / "melodyt5.wav")
    wav = configured if configured.suffix else configured / "melodyt5.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)

    abc_path = wav.with_suffix(".abc")
    # The `E:` control code is MelodyT5's, not ABC's - a parser stops at it - so the
    # playable file keeps it as a comment and the raw file keeps it verbatim.
    playable = [_playable(score) for score in scores]
    abc_path.write_text("\n\n".join(playable) + "\n", encoding="utf-8")
    wav.with_suffix(".raw.abc").write_text("\n\n".join(scores) + "\n", encoding="utf-8")

    notes = _render(playable[0], wav)
    log_event(
        "info", "sample", "MelodyT5 transformed the score.",
        {
            "abc": str(abc_path), "path": str(wav), "notes": notes,
            "task": section.task, "tunes": len(scores),
            "copied_characters": int(statistics.get("copied_characters", 0)),
            "annotated_characters": int(statistics.get("annotated_characters", 0)),
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _playable(score: str) -> str:
    """Comment out MelodyT5's own control lines so the rest is parseable ABC."""
    return "\n".join(
        f"% {line}" if line.startswith(("E:", "%%")) else line
        for line in score.split("\n")
    )


def _render(abc: str, wav_path: Path) -> int:
    """ABC to audio, via music21 and pretty_midi's synthesiser."""
    import soundfile as sf

    try:
        from music21 import converter

        score = converter.parse(abc, format="abc")
    except Exception as error:  # pragma: no cover - depends on the generated notation
        raise ConfigError(
            f"the generated ABC did not parse, which for this model usually means a bar "
            f"was truncated at the {PATCH_SIZE}-character patch limit: {error}"
        ) from error

    midi_path = wav_path.with_suffix(".mid")
    _write_midi(score, midi_path)

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes


def _write_midi(score: Any, midi_path: Path) -> None:
    """Write MIDI, reading malformed repeat structures once in score order."""
    from music21 import repeat

    try:
        score.write("midi", fp=str(midi_path))
    except repeat.ExpanderException:
        _linear_score(score).write("midi", fp=str(midi_path))


def _linear_score(score: Any) -> Any:
    """Copy a score and remove playback repeat controls without changing its notes."""
    import copy

    from music21 import bar, repeat, spanner

    linear = copy.deepcopy(score)
    for measure in linear.recurse().getElementsByClass("Measure"):
        if isinstance(measure.leftBarline, bar.Repeat):
            measure.leftBarline = bar.Barline("regular")
        if isinstance(measure.rightBarline, bar.Repeat):
            measure.rightBarline = bar.Barline("regular")
    controls = list(linear.recurse().getElementsByClass(repeat.RepeatExpression))
    controls.extend(linear.recurse().getElementsByClass(spanner.RepeatBracket))
    for control in controls:
        if control.activeSite is not None:
            control.activeSite.remove(control)
    return linear
