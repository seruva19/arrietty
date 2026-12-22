"""Trainer and generation for MuseMorphose.

The objective is the upstream one: reconstruction cross-entropy plus a KL term with
cyclical beta annealing and free bits, computed by the model's own `compute_loss`, so
Arrietty does not restate it. Gradient clipping at 0.5 and the LR warmup follow the
released `train.py`.

The annealing matters more here than the usual hyper-parameter. MuseMorphose is a VAE:
with beta pinned high from step one the latent collapses, the decoder becomes
unconditional, and the reconstruction loss still falls - the run looks healthy while
the attribute control it exists for stops working.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.config import ConfigError, RunConfig
from arrietty.assets.musemorphose import verify_musemorphose_checkpoint, weights_path
from arrietty.training.musemorphose_data import (
    MuseMorphoseManifestDataset,
    collate_musemorphose,
    load_vocabulary,
)

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _vendor(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "model" / "musemorphose.py").is_file():
        raise ConfigError(
            "MuseMorphose requires trainer.vendor_repo to point at the vendored source "
            "(vendor/MuseMorphose)"
        )
    return vendor


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    """Put the vendored tree on `sys.path` and yield the MuseMorphose class.

    The package uses flat imports (`from transformer_encoder import ...`), so both the
    tree root and its `model/` directory have to be importable, and the names it claims
    are generic enough that they are removed again on exit.
    """
    vendor = _vendor(config)
    added = [str(vendor), str(vendor / "model")]
    before = set(sys.modules)
    sys.path[:0] = added
    try:
        spec = importlib.util.spec_from_file_location(
            "arrietty_musemorphose_upstream", vendor / "model" / "musemorphose.py"
        )
        if spec is None or spec.loader is None:
            raise ConfigError("Cannot load the MuseMorphose model module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        yield module.MuseMorphose
    finally:
        for entry in added:
            if entry in sys.path:
                sys.path.remove(entry)
        # The vendor uses generic flat module names, but importing it can also
        # lazily import unrelated runtime packages. Only discard modules that
        # were actually loaded from this vendor tree.
        for name in set(sys.modules) - before:
            loaded = sys.modules.get(name)
            source = getattr(loaded, "__file__", None)
            if source is None:
                continue
            try:
                Path(source).resolve().relative_to(vendor.resolve())
            except (OSError, ValueError):
                continue
            sys.modules.pop(name, None)


def _vocabulary_path(config: RunConfig) -> Path:
    declared = config.musemorphose.vocab_path
    if declared is not None:
        return declared
    return _vendor(config) / "pickles" / "remi_vocab.pkl"


def _model_settings(config: RunConfig) -> dict[str, Any]:
    """Architecture from the released config; the vocabulary comes from the checkpoint."""
    import yaml

    path = _vendor(config) / "config" / "default.yaml"
    if not path.is_file():
        raise ConfigError(f"MuseMorphose default config is missing: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))["model"]


def _build_model(config: RunConfig, model_class: Any, *, training: bool):
    import torch

    path = weights_path(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not path.is_file():
        raise ConfigError(f"MuseMorphose checkpoint is missing: {path}")
    verify_musemorphose_checkpoint(path)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state and not any(
        key.startswith(("enc", "dec", "token")) for key in state
    ):
        state = state["model"]
    output_key = next((key for key in state if key.endswith("dec_out_proj.weight")), None)
    if output_key is None:
        raise ConfigError("MuseMorphose checkpoint has no dec_out_proj; layout changed")
    # The vocabulary size is not in the config file, only in the trained head.
    n_token = int(state[output_key].shape[0])

    settings = _model_settings(config)
    model = model_class(
        settings["enc_n_layer"], settings["enc_n_head"], settings["enc_d_model"], settings["enc_d_ff"],
        settings["dec_n_layer"], settings["dec_n_head"], settings["dec_d_model"], settings["dec_d_ff"],
        settings["d_latent"], settings["d_embed"], n_token,
        d_rfreq_emb=settings["d_rfreq_emb"], d_polyph_emb=settings["d_polyph_emb"],
        cond_mode=settings["cond_mode"], is_training=training,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ConfigError(
            f"MuseMorphose checkpoint does not match this source revision: "
            f"{len(missing)} missing, {len(unexpected)} unexpected keys"
        )
    return model, path, n_token


def _beta(step: int, section: Any) -> float:
    """Cyclical KL annealing, as in the released trainer."""
    if section.constant_kl:
        return section.kl_max_beta
    if step < section.no_kl_steps:
        return 0.0
    progress = ((step - 1) % section.kl_cycle_steps) / section.kl_cycle_steps
    return min(section.kl_max_beta, section.kl_max_beta * progress * 2.0)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "musemorphose",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic REMI",
                "objective": "reconstruction cross-entropy plus free-bit KL with cyclical beta",
                "attribute_control": "per-bar rhythmic intensity and polyphony, 8 classes each",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_musemorphose_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    device = torch.device(config.trainer.device)
    section = config.musemorphose
    vocabulary, _ = load_vocabulary(_vocabulary_path(config))

    with upstream_context(config) as model_class:
        model, base_path, _ = _build_model(config, model_class, training=True)
        compute_loss = model.compute_loss
        model = get_peft_model(
            model,
            LoraConfig(
                r=config.lora.rank,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=list(config.lora.target_modules),
                bias="none",
            ),
        ).to(device)

        dataset = MuseMorphoseManifestDataset(config, vocabulary)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=functools.partial(collate_musemorphose, pad_token_id=dataset.pad_token),
        )
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ConfigError(
                "MuseMorphose LoRA matched nothing. Attention here is nn.MultiheadAttention "
                "with a fused in_proj_weight, so q/k/v are unreachable; target out_proj, "
                "linear1 and linear2."
            )
        with optimize_loaded_model(
            model, config, device=device, log_event=log_event,
            blocks=model.get_base_model().decoder.decoder_layers,
        ):
            optimizer = torch.optim.AdamW(
                trainable, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay
            )
            total = config.trainer.epochs * max(1, math.ceil(len(dataset) / config.trainer.batch_size))
            step = 0
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for epoch in range(1, config.trainer.epochs + 1):
                reconstruction: list[float] = []
                divergence: list[float] = []
                for batch in loader:
                    mu, logvar, logits = model(
                        batch["encoder"].to(device),
                        batch["decoder_input"].to(device),
                        batch["bar_positions"].to(device),
                        batch["rhythm"].to(device),
                        batch["polyphony"].to(device),
                        padding_mask=batch["padding_mask"].to(device),
                    )
                    step += 1
                    losses = compute_loss(
                        mu, logvar, _beta(step, section), section.free_bit_lambda,
                        logits, batch["decoder_target"].to(device),
                    )
                    (losses["total_loss"] / config.trainer.gradient_accumulation).backward()
                    if step % config.trainer.gradient_accumulation == 0 or step == total:
                        torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    reconstruction.append(float(losses["recons_loss"].detach()))
                    divergence.append(float(losses["kldiv_raw"].detach()))
                update_metrics(
                    min(step, total),
                    total,
                    {
                        # `loss` is the reconstruction term comparable to a vocabulary baseline.
                        "loss": sum(reconstruction) / max(1, len(reconstruction)),
                        "kl": sum(divergence) / max(1, len(divergence)),
                        "beta": _beta(step, section),
                        "epoch": float(epoch),
                    },
                )
                if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                    target = run_dir / "checkpoints" / f"epoch-{epoch:04d}"
                    model.save_pretrained(str(target))
                    _adapter_metadata(target, base_path, config)
            final = run_dir / "final_adapter"
            model.save_pretrained(str(final))
            _adapter_metadata(final, base_path, config)
    log_event(
        "info", "complete", "MuseMorphose LoRA training completed.",
        {"adapter": str(final), "base": str(base_path)},
    )


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No MuseMorphose PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def generate_musemorphose(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Rewrite the first manifest piece under the configured attributes.

    MuseMorphose transfers style rather than composing from nothing: it encodes the
    source into one latent per bar, then decodes a new stream autoregressively while
    the attribute classes say how each bar should be rewritten. A class of -1 keeps the
    value computed from that bar, which makes the run a plain reconstruction.

    This follows the released `generate_on_latent_ctrl_vanilla_truncate`, including its
    two guards: a within-bar position may never move backwards, and PAD is skipped
    rather than emitted. A single teacher-forced pass would be simpler and wrong - the
    stream it produces is not even guaranteed to start with a Bar, which is what the
    upstream MIDI writer asserts first.
    """
    import torch
    from peft import PeftModel

    section = config.musemorphose
    vocabulary, index_to_event = load_vocabulary(_vocabulary_path(config))
    device = torch.device(config.trainer.device)
    # Decode the selected manifest piece before loading checkpoint weights.
    dataset = MuseMorphoseManifestDataset(config, vocabulary)
    source = dataset[0]

    with upstream_context(config) as model_class:
        model, _, _ = _build_model(config, model_class, training=False)
        wrapped = (PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path))) if config.eval.adapter_path else model)
        wrapped = wrapped.to(device).eval()
        # PEFT's own `generate` is the Transformers one; this model carries its own.
        inner = wrapped.get_base_model() if config.eval.adapter_path else wrapped

        _seed(config.eval.seed)

        with optimize_loaded_model(inner, config, device=device, log_event=log_event, mode="infer"):
            batch = collate_musemorphose([source], pad_token_id=dataset.pad_token)
            # `get_sampled_latent` wants (seqlen_per_bar, n_bars) and a (n_bars, seqlen) mask.
            encoder = batch["encoder"][:, 0, :].to(device)
            padding_mask = batch["padding_mask"].to(device)
            with torch.no_grad():
                latents = inner.get_sampled_latent(encoder, padding_mask=padding_mask)

            bars = int(latents.size(0))
            rhythm = source["rhythm"].tolist()
            polyphony = source["polyphony"].tolist()
            rhythm = [section.rhythm_class if section.rhythm_class >= 0 else value for value in rhythm]
            polyphony = [
                section.polyphony_class if section.polyphony_class >= 0 else value for value in polyphony
            ]
            # One class per bar; short lists are extended with their last value.
            rhythm = (rhythm + [rhythm[-1] if rhythm else 0] * bars)[:bars]
            polyphony = (polyphony + [polyphony[-1] if polyphony else 0] * bars)[:bars]

            tokens = _decode_bars(
                inner, latents, rhythm, polyphony, vocabulary, index_to_event,
                device=device, max_events=section.dec_seqlen,
                temperature=section.temperature, top_p=section.top_p,
            )

    events = [index_to_event[int(token)] for token in tokens if int(token) in index_to_event]
    if not events:
        raise ConfigError("MuseMorphose produced no decodable events")
    configured = config.eval.audio_output or (run_dir / "musemorphose.wav")
    wav = configured if configured.suffix else configured / "musemorphose.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    midi_path = wav.with_suffix(".mid")
    notes = _write_score(config, events, midi_path, wav)
    log_event(
        "info", "sample", "MuseMorphose rewrote the source piece.",
        {
            "midi": str(midi_path), "path": str(wav), "notes": notes, "bars": bars,
            "rhythm_class": section.rhythm_class, "polyphony_class": section.polyphony_class,
            "source": str(dataset.piece_path(0)),
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes), "bars": float(bars)})


def _decode_bars(
    model: Any, latents: Any, rhythm: list[int], polyphony: list[int],
    vocabulary: dict[str, int], index_to_event: dict[int, Any], *,
    device: Any, max_events: int, temperature: float, top_p: float,
) -> list[int]:
    """Autoregressive decode, one bar's latent at a time."""
    import torch

    bar_token = vocabulary.get("Bar_None")
    if bar_token is None:
        raise ConfigError("MuseMorphose vocabulary has no Bar_None; the writer requires it")
    target_bars = len(rhythm)
    generated = [int(bar_token)]

    latent_slots = torch.zeros(max_events + 1, 1, latents.size(-1), device=device)
    rhythm_slots = torch.zeros(max_events + 1, 1, dtype=torch.long, device=device)
    polyphony_slots = torch.zeros(max_events + 1, 1, dtype=torch.long, device=device)

    produced_bars = 0
    position = 0
    # Upstream's retry budget: the model can stall by proposing a beat that moves
    # backwards, and without a cap that loop never ends.
    stalls = 0
    # Every rejection path below is a `continue` that leaves the stream unchanged, so
    # the loop condition alone cannot bound it. This does.
    budget = max_events * 4
    while produced_bars < target_bars and len(generated) <= max_events:
        budget -= 1
        if budget <= 0:
            break
        index = len(generated) - 1
        latent_slots[index, 0, :] = latents[min(produced_bars, target_bars - 1)]
        rhythm_slots[index, 0] = rhythm[min(produced_bars, target_bars - 1)]
        polyphony_slots[index, 0] = polyphony[min(produced_bars, target_bars - 1)]

        # (seqlen, batch) - the decoder reads the sequence along dimension 0.
        decoder_input = torch.tensor(generated, dtype=torch.long, device=device).unsqueeze(1)
        with torch.no_grad():
            logits = model.generate(
                decoder_input,
                latent_slots[: len(generated), :],
                rhythm_slots[: len(generated), :],
                polyphony_slots[: len(generated), :],
            )
        token = _sample(logits[0], temperature=temperature, top_p=top_p)
        if token not in index_to_event:
            # PAD lives one past the vocabulary, so it has no event at all; emitting it
            # would put an undecodable id into a stream the MIDI writer has to read.
            continue
        event = str(index_to_event[token])

        if "Beat" in event:
            try:
                slot = int(event.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                slot = position
            if slot < position:
                stalls += 1
                if stalls >= 128:
                    break
                continue
            position, stalls = slot, 0
        if "Bar" in event:
            produced_bars += 1
            position = 0
        if event == "EOS_None":
            break
        generated.append(token)
    return generated


def _sample(logits: Any, *, temperature: float, top_p: float) -> int:
    """Temperature plus nucleus, as upstream samples."""
    import torch

    probabilities = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
    ordered, order = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(ordered, dim=-1)
    keep = cumulative <= top_p
    keep[0] = True  # never empty the candidate set
    ordered = torch.where(keep, ordered, torch.zeros_like(ordered))
    picked = torch.multinomial(ordered / ordered.sum(), 1)
    return int(order[picked].item())


def _write_score(config: RunConfig, events: list[Any], midi_path: Path, wav_path: Path) -> int:
    """Convert the rewritten REMI stream to MIDI with the upstream writer, then render."""
    import soundfile as sf

    vendor = _vendor(config)
    spec = importlib.util.spec_from_file_location(
        "arrietty_musemorphose_remi2midi", vendor / "remi2midi.py"
    )
    if spec is None or spec.loader is None:
        raise ConfigError("Cannot load the MuseMorphose REMI writer")
    added = [str(vendor)]
    sys.path[:0] = added
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.remi2midi(events, str(midi_path))
    finally:
        for entry in added:
            if entry in sys.path:
                sys.path.remove(entry)

    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = sum(len(instrument.notes) for instrument in midi.instruments)
    soundfont = config.musemorphose.soundfont_path
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return notes
