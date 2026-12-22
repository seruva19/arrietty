"""Trainer, constrained sampler and generation for Theme Transformer.

The objective is ordinary next-token cross-entropy with `ignore_index=0`, shifted by
one inside the target window. What this module carries is the *sampler*, which is not
ordinary at all.

**Generation is grammar-constrained, and the grammar is load-bearing.** The REMI dialect
here is strictly ordered - `Note-On` must be followed by `Note-Duration` and
then `Note-Velocity`, all three for the *same track*; a `Position` must differ from the
current one; a note or a tempo may not appear before any `Position` in the bar; and
theme regions may not nest. `REMIID2midi` requires that grammar to produce complete
notes. `GrammarGuard` defines the valid next-token set, which is applied before
temperature and nucleus truncation. This guarantees that the sampler cannot discard
every valid transition and then retry forever from an unchanged decoder state.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.assets.themetransformer import tempo_for
from arrietty.training.themetransformer_data import (
    ThemeTransformerManifestDataset,
    encode_theme,
    nearest_tempo_token,
    theme_label,
)
from arrietty.training.themetransformer_loader import (
    build_model,
    build_vocab,
    gated_layers,
    load_weights,
    upstream_context,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _optimizer_evidence(parameters: list[Any], optimizer: Any, max_grad_norm: float) -> tuple[float, float]:
    """Return pre-clip norm and active learning rate, rejecting invalid evidence before the step."""
    import torch

    norm = float(torch.nn.utils.clip_grad_norm_(
        parameters, max_grad_norm, error_if_nonfinite=True,
    ))
    if not math.isfinite(norm):  # defensive for Torch versions without the error flag
        raise ConfigError("Theme Transformer gradient norm is not finite")
    rates = {float(group["lr"]) for group in optimizer.param_groups}
    if len(rates) != 1:
        raise ConfigError(f"Theme Transformer optimizer has inconsistent learning rates: {sorted(rates)}")
    learning_rate = rates.pop()
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError(f"Theme Transformer learning rate must be finite and positive, got {learning_rate}")
    return norm, learning_rate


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
        raise ConfigError(f"No Theme Transformer PEFT adapter found under {path}")
    return candidates[-1].parent


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "themetransformer",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "a theme melody in, a full piece out",
                "objective": "next-token cross-entropy over a theme-labelled REMI window",
                "notation": "REMI-like, three tracks, sixteenth-note grid",
                "conditioning": (
                    "the first theme region as the encoder's source, plus a per-token "
                    "running count inside each theme region as the decoder's label"
                ),
                "terms": "MIT",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class GrammarGuard:
    """Upstream's decoding rules, as a state machine that can be asked one question.

    `accept(previous, candidate)` returns `None` if the candidate is legal, or a short
    reason if it is not. The guard holds the bar-position anchor and whether generation
    is currently inside a theme region, because both rules depend on history rather than
    on the previous token alone.
    """

    def __init__(self, vocab: Any) -> None:
        self.vocab = vocab
        self.position_anchor = -1
        self.inside_theme = False

    @staticmethod
    def _track(name: str) -> str:
        # "Note-On-MELODY_60" -> "MELODY"
        return name.split("_")[0].split("-")[2]

    def accept(self, previous: str | None, candidate: str) -> str | None:
        if candidate == "padding":
            return "padding"

        if previous in {"Theme_Start", "Theme_End"} and candidate != "Bar":
            return f"{previous} must be followed by Bar"

        previous_is_on = bool(previous and previous.startswith("Note-On"))
        previous_is_duration = bool(previous and previous.startswith("Note-Duration"))
        candidate_is_duration = candidate.startswith("Note-Duration")
        candidate_is_velocity = candidate.startswith("Note-Velocity")

        if previous_is_on and not candidate_is_duration:
            return "Note-On must be followed by Note-Duration"
        if candidate_is_duration and not previous_is_on:
            return "Note-Duration may only follow Note-On"
        if previous_is_on and candidate_is_duration:
            if self._track(previous or "") != self._track(candidate):
                return "Note-On and Note-Duration are on different tracks"
        if previous_is_duration and not candidate_is_velocity:
            return "Note-Duration must be followed by Note-Velocity"
        if candidate_is_velocity and not previous_is_duration:
            return "Note-Velocity may only follow Note-Duration"
        if previous_is_duration and candidate_is_velocity:
            if self._track(previous or "") != self._track(candidate):
                return "Note-Duration and Note-Velocity are on different tracks"

        if (candidate.startswith("Tempo") or candidate.startswith("Note")) and self.position_anchor == -1:
            return "no Position has been set in this bar yet"

        if candidate.startswith("Position"):
            position = int(candidate.split("_")[1])
            if position == self.position_anchor:
                return "Position repeats the current one"

        if candidate == "Theme_Start" and self.inside_theme:
            return "already inside a theme region"
        if candidate == "Theme_End" and not self.inside_theme:
            return "not inside a theme region"
        return None

    def commit(self, candidate: str) -> None:
        """Advance the state after a token has been accepted."""
        if candidate.startswith("Position"):
            self.position_anchor = int(candidate.split("_")[1])
        elif candidate == "Bar":
            self.position_anchor = -1
        elif candidate == "Theme_Start":
            self.inside_theme = True
        elif candidate == "Theme_End":
            self.inside_theme = False


def sample_token(logits: Any, *, temperature: float, top_p: float, generator: Any) -> int:
    """Apply temperature, then nucleus truncation to grammar-masked logits.

    Nucleus truncation differs from the released inference implementation; the
    grammar guard constrains the sampled tokens.
    """
    import torch

    scaled = torch.softmax(logits.double() / temperature, dim=-1)
    ordered, order = torch.sort(scaled, descending=True)
    keep = torch.cumsum(ordered, dim=-1) - ordered < top_p
    keep[0] = True
    ordered = torch.where(keep, ordered, torch.zeros_like(ordered))
    ordered = ordered / ordered.sum()
    picked = torch.multinomial(ordered, 1, generator=generator)
    return int(order[picked].item())


def sample_grammar_token(logits: Any, vocab: Any, guard: GrammarGuard, previous: str | None, *,
                         temperature: float, top_p: float, generator: Any) -> int:
    """Apply the REMI grammar before nucleus truncation, then draw one token.

    Rejection sampling cannot make progress when every grammar-valid token lies
    outside the unmasked nucleus: retrying evaluates the same decoder state and the
    same distribution. Masking first keeps temperature and top-p meaningful over the
    transitions that the MIDI writer can consume.
    """
    import torch

    constrained = logits.clone()
    valid = torch.zeros_like(constrained, dtype=torch.bool)
    for token_id in range(constrained.numel()):
        name = vocab.id2token[token_id]
        if guard.accept(previous, name) is None and torch.isfinite(constrained[token_id]):
            valid[token_id] = True
    if not bool(valid.any()):
        raise ConfigError(
            "Theme Transformer has no finite REMI-grammar-valid next token "
            f"after {previous or '<start>'}"
        )
    constrained[~valid] = -torch.inf
    return sample_token(
        constrained, temperature=temperature, top_p=top_p, generator=generator,
    )


def write_piece(
    model: Any, vocab: Any, source: list[int], section: Any, *,
    tempo: int, device: Any, generator: Any,
) -> tuple[list[int], dict[str, float]]:
    """Generate until `bars` bars exist using grammar-constrained sampling."""
    import torch

    source_tensor = torch.tensor(source, dtype=torch.long, device=device).reshape(-1, 1)
    guard = GrammarGuard(vocab)

    # Upstream primes the decoder with the tempo and an opening Theme_Start, so the
    # piece begins by restating the theme. The tempo token has to come first: every
    # note is rejected until a Position exists, and a Position cannot precede the tempo
    # the piece is written at.
    tempo_token = nearest_tempo_token(vocab, tempo)
    tokens = [tempo_token, vocab.token2id["Theme_Start"]]
    for token in tokens:
        guard.commit(vocab.id2token[token])
    labels = theme_label(vocab, tokens)

    bars = 0
    non_bar_tokens = 0
    while bars < section.bars:
        window = tokens[-section.max_length:]
        window_labels = labels[-section.max_length:]
        with torch.no_grad():
            mask = model.transformer_model.generate_square_subsequent_mask(
                len(window)
            ).to(device)
            logits = model(
                src=source_tensor,
                tgt=torch.tensor(window, dtype=torch.long, device=device).reshape(-1, 1),
                tgt_label=torch.tensor(
                    window_labels, dtype=torch.long, device=device
                ).reshape(-1, 1),
                tgt_mask=mask,
            )
        previous = vocab.id2token[tokens[-1]] if tokens else None
        candidate = sample_grammar_token(
            logits[-1].squeeze(), vocab, guard, previous,
            temperature=section.temperature,
            top_p=section.top_p,
            generator=generator,
        )
        name = vocab.id2token[candidate]
        if name == "Bar":
            non_bar_tokens = 0
        else:
            non_bar_tokens += 1
            if non_bar_tokens >= section.rejection_budget:
                raise ConfigError(
                    f"Theme Transformer sampled {section.rejection_budget} consecutive non-Bar tokens "
                    f"with {bars}/{section.bars} bars reached. Increase "
                    "themetransformer.rejection_budget or adjust sampling settings."
                )
        guard.commit(name)
        tokens.append(candidate)
        labels.append(labels[-1] + 1 if guard.inside_theme else 0)
        if name == "Bar":
            bars += 1

    statistics = {
        "tokens": float(len(tokens)),
        "bars": float(bars),
        "theme_tokens": float(sum(1 for label in labels if label)),
    }
    return tokens, statistics


def _optimization_blocks(model: Any) -> tuple[Any, ...]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        transformer = base.transformer_model
        return (*tuple(transformer.encoder.layers), *tuple(transformer.decoder.layers))
    except (AttributeError, TypeError) as exc:
        raise ConfigError("Theme Transformer encoder/decoder block layout changed") from exc


def train_themetransformer_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        vocab = build_vocab(upstream)
        model = build_model(upstream, vocab)
        base = load_weights(model, config)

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
        with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
            trainable = [p for p in wrapped.parameters() if p.requires_grad]
            if not trainable:
                raise ConfigError(
                    "Theme Transformer LoRA matched nothing. The attention blocks are "
                    "`nn.MultiheadAttention` named self_attn / multihead_attn, and the "
                    "feed-forward is linear1 / linear2 - there are no q_proj or c_attn "
                    "names anywhere in this model."
                )

            dataset = ThemeTransformerManifestDataset(config, vocab)
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=config.trainer.batch_size,
                shuffle=True,
                num_workers=config.trainer.num_workers,
            )
            from arrietty.training.lora_utils import configured_optimizer

            optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
            accumulation = max(1, config.trainer.gradient_accumulation)
            total_steps = max(
                1, math.ceil(len(loader) / accumulation) * config.trainer.epochs
            )
            criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

            log_event(
                "info", "launch", "Launching arrietty-native Theme Transformer.",
                {
                    "windows": len(dataset),
                    "vocab_size": int(vocab.n_tokens),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                    "gated_decoder_layers": gated_layers(model),
                    # If this is near zero the theme never recurs in the corpus, the gate
                    # has nothing to gate, and the loss will fall anyway.
                    "theme_token_fraction": round(dataset.theme_coverage(), 4),
                    "source_length": dataset.max_src,
                    "target_length": dataset.max_tgt,
                },
            )

            step = 0
            wrapped.train()
            for epoch in range(config.trainer.epochs):
                optimizer.zero_grad(set_to_none=True)
                for position, batch in enumerate(loader):
                    batch = {key: value.to(device) for key, value in batch.items()}
                    # (batch, time) -> (time, batch): this model predates
                    # `batch_first` and every module in it is time-major.
                    source = batch["src"].permute(1, 0)
                    target = batch["tgt"].permute(1, 0)
                    labels = batch["tgt_label"].permute(1, 0)

                    inputs, outputs = target[:-1, :], target[1:, :]
                    mask = model.transformer_model.generate_square_subsequent_mask(
                        inputs.shape[0]
                    ).to(device)
                    logits = wrapped(
                        src=source,
                        tgt=inputs,
                        tgt_label=labels[:-1, :],
                        tgt_mask=mask,
                        src_key_padding_mask=batch["src_msk"],
                        tgt_key_padding_mask=batch["tgt_msk"][:, :-1],
                    )
                    loss = criterion(
                        logits.reshape(-1, vocab.n_tokens), outputs.reshape(-1)
                    )
                    (loss / accumulation).backward()

                    if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                        grad_norm, learning_rate = _optimizer_evidence(
                            trainable, optimizer, config.trainer.max_grad_norm,
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        update_metrics(
                            step, total_steps,
                            {
                                "loss": float(loss.detach()), "grad_norm": grad_norm,
                                "learning_rate": learning_rate, "epoch": epoch + 1.0,
                            },
                        )

        adapter = run_dir / "final_adapter"
        wrapped.save_pretrained(str(adapter))
        _adapter_metadata(adapter, base, config)
        log_event(
            "info", "complete", "Theme Transformer LoRA training completed.",
            {"adapter": str(adapter), "base": str(base)},
        )


def resolve_tempo(config: RunConfig, section: Any) -> int:
    """The tempo the piece is written at, and where it came from.

    Upstream has no setting for this: it parses a POP909 id out of the theme file's
    name and subscripts `tempo_dict.json`, so any other filename raises a `KeyError`
    from inside the script. Explicit here, with that table as the fallback and a
    message when the fallback cannot help either.
    """
    if section.tempo:
        return int(section.tempo)
    looked_up = tempo_for(
        config.trainer.checkpoints_dir, config.trainer.model_variant, section.theme_midi
    )
    if looked_up is None:
        raise ConfigError(
            f"No tempo for {Path(section.theme_midi).name}: set "
            f"themetransformer.tempo. The shipped table is keyed by POP909 song id, "
            f"taken from the part of the filename before the first underscore, so it "
            f"only answers for upstream's own theme files."
        )
    return looked_up


def generate_themetransformer(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Develop a theme into a piece, and write it as MIDI."""
    import torch
    from peft import PeftModel

    section = config.themetransformer
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    with upstream_context(config) as upstream:
        vocab = build_vocab(upstream)
        model = build_model(upstream, vocab)
        load_weights(model, config)
        if config.eval.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))).merge_and_unload()
        merged = model.to(device).eval()

        tempo = resolve_tempo(config, section)
        source = encode_theme(vocab, section.theme_midi)
        generator = torch.Generator(device=device).manual_seed(config.eval.seed)
        freeze_loaded_model(merged)
        with optimize_loaded_model(merged, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(merged), mode="generate"):
            tokens, statistics = write_piece(
                merged, vocab, source, section,
                tempo=tempo, device=device, generator=generator,
            )

        configured = config.eval.audio_output or (run_dir / "themetransformer.wav")
        wav = configured if configured.suffix else configured / "themetransformer.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        midi_path = wav.with_suffix(".mid")

        # The priming tempo token is upstream's scaffolding, not part of the piece.
        vocab.REMIID2midi(tokens[1:], str(midi_path))
        notes = _render(midi_path, wav)

        log_event(
            "info", "sample", "Theme Transformer developed the theme into a piece.",
            {
                "midi": str(midi_path), "path": str(wav), "notes": notes,
                "theme": Path(section.theme_midi).name,
                "tempo": tempo,
                "tokens": int(statistics["tokens"]),
                "bars": int(statistics["bars"]),
                # How much of the piece restates the theme. The whole point of the
                # model, and zero would mean the condition was ignored.
                "theme_tokens": int(statistics["theme_tokens"]),
                "gated_decoder_layers": gated_layers(merged),
            },
        )
        update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _render(midi_path: Path, wav_path: Path) -> int:
    """MIDI to audio, with pretty_midi's synthesiser."""
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    if notes == 0:
        raise ConfigError(
            f"{midi_path.name} has no notes. For this model that usually means the "
            f"token stream was ungrammatical - a Note-On whose Note-Duration was "
            f"dropped writes nothing."
        )
    sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
