"""Trainer and counterpoint completion for Coconet.

The objective is upstream's `loss_total`, implemented in `coconet_model.masked_nll`,
and it is not the obvious one: it sums the negative log-likelihood over *every* slot and
rescales each example by `T * I / masked_slots`, rather than restricting the sum to the
masked slots. Upstream computes that restricted version too, as `loss_mask`, but only
optimises it when `optimize_mask_only` is set - and the released config does not set it.
Implementing the obvious version would train a different model with no error anywhere.

Generation is annealed Gibbs sampling, from `lib_sampling.py`: repeatedly hide a
shrinking random subset of the slots that are still free and resample them from a single
model evaluation. The schedule is Yao et al's truncated linear one; each round sees
the voices committed by earlier rounds.

LoRA targets the convolutions. There is no attention in this model at all, which makes
it the only backend here whose adapter sits on `Conv2d`.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.assets.coconet import provenance, variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.training.coconet_data import (
    CoconetManifestDataset,
    collate_coconet,
    pianoroll_from_midi,
    pianoroll_to_midi,
)
from arrietty.training.coconet_model import Coconet, NUM_LAYERS, masked_nll
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]


def _training_state_snapshot(module: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Copy trainable parameters, frozen parameters/buffers, and BatchNorm buffers."""
    trainable = {
        name: value.detach().cpu().clone()
        for name, value in module.named_parameters()
        if value.requires_grad
    }
    frozen = {
        name: value.detach().cpu().clone()
        for name, value in module.named_parameters()
        if not value.requires_grad
    }
    buffers = {name: value.detach().cpu().clone() for name, value in module.named_buffers()}
    frozen.update({f"buffer:{name}": value for name, value in buffers.items()})
    batch_norm = {
        name: value
        for name, value in buffers.items()
        if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }
    return trainable, frozen, batch_norm


def _changed_state(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Return names whose tensor value, dtype, shape, or membership changed."""
    names = set(before) | set(after)
    return sorted(
        name for name in names
        if name not in before or name not in after
        or before[name].dtype != after[name].dtype
        or before[name].shape != after[name].shape
        or not before[name].equal(after[name])
    )


def _base_dir(config: RunConfig) -> Path:
    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "model.safetensors").is_file():
        raise ConfigError(
            f"Coconet needs the PyTorch conversion at {path}. Run "
            f"`arrietty download-checkpoints` for the TensorFlow release, then convert "
            f"it once with scripts/port_coconet.py."
        )
    return path


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No Coconet PEFT adapter found under {path}")
    return candidates[-1].parent


def _seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def random_masks(shape: tuple[int, ...], ratio: float, device: Any) -> Any:
    """Hide a Bernoulli subset of the (time, voice) slots, constant across pitch.

    Upstream's `BernoulliMasker` draws one probability per `(batch, time, voice)` and
    tiles it over pitch, because a slot is one categorical variable - hiding half of a
    voice's pitches at one timestep would leave the model a puzzle the representation
    cannot pose.
    """
    import torch

    batch, voices, steps, pitches = shape
    draw = torch.rand(batch, voices, steps, 1, device=device)
    return (draw < ratio).float().expand(batch, voices, steps, pitches).contiguous()


def outer_mask(shape: tuple[int, ...], section: Any, device: Any) -> Any:
    """What is free to change, for each completion mode."""
    import torch

    batch, voices, steps, pitches = shape
    mask = torch.zeros(shape, device=device)
    if section.completion_mode == "harmonize":
        # Upstream's `HarmonizationMasker`: keep the soprano, rewrite the rest.
        mask[:, 1:, :, :] = 1.0
    elif section.completion_mode == "inpaint":
        start = max(0, min(steps, section.inpaint_start))
        end = max(start + 1, min(steps, section.inpaint_end))
        mask[:, :, start:end, :] = 1.0
    else:
        mask[:] = 1.0
    return mask


def yao_schedule(step: int, total: int, section: Any) -> float:
    """Truncated linear annealing, Yao et al. Starts near `pmax`, decays to `pmin`."""
    if total <= 0:
        return section.schedule_pmin
    travelled = (section.schedule_pmax - section.schedule_pmin) * step / total
    return max(section.schedule_pmin, section.schedule_pmax - travelled / section.schedule_alpha)


def _adapter_metadata(path: Path, base: Path, config: RunConfig) -> None:
    section = config.coconet
    ported = provenance(config.trainer.checkpoints_dir, config.trainer.model_variant)
    (path / "arrietty_adapter.json").write_text(
        json.dumps(
            {
                "backend": "coconet",
                "base_checkpoint": str(base.resolve()),
                "variant": config.trainer.model_variant,
                "modality": "symbolic, four-voice counterpoint",
                "objective": "upstream loss_total: NLL over all slots, rescaled by the masked fraction",
                "completion_mode": section.completion_mode,
                # The base is a conversion, so the adapter records what produced it.
                # Without this, an adapter cannot be traced to the weights it fits.
                "base_is_ported_from": ported.get("ported_from", "TensorFlow"),
                "base_port_sha256": ported.get("sha256", "unknown"),
                "base_source_url": ported.get("source_url", ""),
                "terms": "Apache-2.0",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _optimization_blocks(module: Any) -> tuple[Any, ...]:
    base = module.get_base_model() if hasattr(module, "get_base_model") else module
    layers = getattr(base, "layers", None)
    if layers is None or len(layers) != NUM_LAYERS:
        raise ConfigError("Coconet convolutional block layout changed")
    return tuple(layers)


def train_coconet_lora(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    section = config.coconet
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)
    base = _base_dir(config)
    model = Coconet.load(base, device=device)

    wrapped = get_peft_model(
        model.module,
        LoraConfig(
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias="none",
        ),
    ).to(device)
    model.module = wrapped
    trainable = [parameter for parameter in wrapped.parameters() if parameter.requires_grad]
    if not trainable:
        raise ConfigError(
            "Coconet LoRA matched nothing. There is no attention in this model - it is "
            "64 convolutions - so the target is `conv`, not any q/k/v spelling."
        )
    # Batch norm runs on the checkpoint's population statistics. Left in training mode
    # it would overwrite them from the batch, which changes the base model rather than
    # adapting it.
    wrapped.eval()
    trainable_before, frozen_before, batch_norm_before = _training_state_snapshot(wrapped)

    with optimize_loaded_model(wrapped, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(wrapped)):
        dataset = CoconetManifestDataset(config)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.trainer.batch_size,
            shuffle=True,
            num_workers=config.trainer.num_workers,
            collate_fn=collate_coconet,
        )
        from arrietty.training.lora_utils import configured_optimizer

        optimizer = configured_optimizer(wrapped, config, weight_decay=0.01)
        accumulation = max(1, config.trainer.gradient_accumulation)
        total_steps = max(1, math.ceil(len(loader) / accumulation) * config.trainer.epochs)
        log_event(
            "info", "launch", "Launching arrietty-native Coconet.",
            {
                "pieces": len(dataset), "crop_steps": section.crop_steps,
                "corrupt_ratio": section.corrupt_ratio,
                "base_ported_from": provenance(
                    config.trainer.checkpoints_dir, config.trainer.model_variant
                ).get("ported_from", "TensorFlow"),
                "trainable_parameters": sum(p.numel() for p in trainable),
            },
        )

        step = 0
        for epoch in range(config.trainer.epochs):
            optimizer.zero_grad(set_to_none=True)
            for position, rolls in enumerate(loader):
                rolls = rolls.to(device, dtype=torch.float32)
                masks = random_masks(tuple(rolls.shape), section.corrupt_ratio, device)
                logits = model.forward(rolls, masks)
                loss = masked_nll(logits, rolls, masks, rescale=True)
                (loss / accumulation).backward()

                if (position + 1) % accumulation == 0 or position + 1 == len(loader):
                    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                        trainable, config.trainer.max_grad_norm
                    )
                    grad_norm = float(grad_norm_tensor.detach())
                    if not math.isfinite(grad_norm):
                        raise ConfigError("Coconet LoRA gradient norm is not finite")
                    learning_rate = float(optimizer.param_groups[0]["lr"])
                    if not math.isfinite(learning_rate) or learning_rate <= 0:
                        raise ConfigError("Coconet AdamW learning rate must be finite and positive")
                    optimizer.step()
                    trainable_after, frozen_after, batch_norm_after = _training_state_snapshot(wrapped)
                    trainable_changed = _changed_state(trainable_before, trainable_after)
                    frozen_changed = _changed_state(frozen_before, frozen_after)
                    batch_norm_changed = _changed_state(batch_norm_before, batch_norm_after)
                    if frozen_changed:
                        raise ConfigError(
                            "Coconet training changed frozen model state: "
                            + ", ".join(frozen_changed[:8])
                        )
                    if batch_norm_changed:
                        raise ConfigError(
                            "Coconet training changed BatchNorm population state: "
                            + ", ".join(batch_norm_changed[:8])
                        )
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(
                        step, total_steps,
                        {"loss": float(loss.detach()), "epoch": epoch + 1.0,
                         "masked_fraction": float(masks[:, :, :, 0].mean()),
                         "gradient_norm": grad_norm, "learning_rate": learning_rate,
                         "trainable_tensors_changed": float(len(trainable_changed)),
                         "frozen_tensors_changed": float(len(frozen_changed)),
                         "batch_norm_buffers_changed": float(len(batch_norm_changed))},
                    )

    adapter = run_dir / "final_adapter"
    wrapped.save_pretrained(str(adapter))
    _adapter_metadata(adapter, base, config)
    log_event(
        "info", "complete", "Coconet LoRA training completed.",
        {"adapter": str(adapter), "base": str(base)},
    )


def gibbs_complete(
    model: Coconet, rolls: Any, free: Any, section: Any, *, device: Any, log: Any = None
) -> Any:
    """Annealed Gibbs sampling over the slots marked free.

    Each round conditions on the voices committed by earlier rounds.
    """
    import torch

    current = rolls.clone()
    # Only the free slots start empty; everything else is the given material.
    current = current * (1.0 - free)

    slots = int(free[:, :, :, 0].sum().item())
    total = section.gibbs_steps or max(1, slots)
    for index in range(total):
        fraction = yao_schedule(index, total, section)
        inner = random_masks(tuple(rolls.shape), fraction, device) * free
        if float(inner.sum()) == 0:
            continue
        with torch.no_grad():
            logits = model.forward(current, inner)
        # The distribution is over pitch, one categorical per (voice, step).
        probabilities = torch.softmax(logits / section.temperature, dim=-1)
        batch, voices, steps, pitches = probabilities.shape
        drawn = torch.multinomial(
            probabilities.reshape(-1, pitches), num_samples=1
        ).reshape(batch, voices, steps)
        sampled = torch.zeros_like(current).scatter_(-1, drawn.unsqueeze(-1), 1.0)
        current = torch.where(inner > 0, sampled, current)
        if log is not None and index % max(1, total // 4) == 0:
            log(index, total, fraction, float(inner[:, :, :, 0].sum()))
    return current


def generate_coconet(
    config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn
) -> None:
    """Complete the counterpoint of the first manifest piece."""
    import torch
    from peft import PeftModel

    section = config.coconet
    device = torch.device(config.trainer.device)
    _seed(config.eval.seed)

    # Resolve and parse the selected input before touching checkpoint weights.  This
    # is intentionally only row zero: generation consumes one piece and should not
    # scan a potentially large training manifest.
    source_path = _generation_source_path(config)
    rolls = pianoroll_from_midi(source_path, steps=section.crop_steps)

    base = _base_dir(config)
    model = Coconet.load(base, device=device)
    adapter = _adapter_dir(config.eval.adapter_path).resolve() if config.eval.adapter_path else None
    model.module = (PeftModel.from_pretrained(
        model.module, str(adapter)
    ).merge_and_unload() if adapter else model.module).to(device).eval()

    rolls = rolls.unsqueeze(0).to(device)
    free = outer_mask(tuple(rolls.shape), section, device)

    freeze_loaded_model(model.module)
    with optimize_loaded_model(model.module, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model.module), mode="generate"):
        completed = gibbs_complete(model, rolls, free, section, device=device)

    configured = config.eval.audio_output or (run_dir / "coconet.wav")
    wav = configured if configured.suffix else configured / "coconet.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    midi_path = wav.with_suffix(".mid")
    notes = pianoroll_to_midi(completed[0].cpu(), midi_path)
    _render(config, midi_path, wav)

    given = int((1.0 - free)[:, :, :, 0].sum().item())
    log_event(
        "info", "sample", "Coconet completed the counterpoint.",
        {
            "midi": str(midi_path), "path": str(wav), "notes": notes,
            "mode": section.completion_mode, "source": str(source_path.resolve()),
            "adapter": str(adapter) if adapter else None,
            "slots_given": given,
            "slots_written": int(free[:, :, :, 0].sum().item()),
        },
    )
    update_metrics(1, 1, {"output": str(wav), "notes": float(notes)})


def _generation_source_path(config: RunConfig) -> Path:
    """Resolve the selected source without reading a manifest an override bypasses."""
    explicit = config.coconet.midi_source
    if explicit is not None:
        return Path(explicit)
    return CoconetManifestDataset(config).midi_path(0)


def _render(config: RunConfig, midi_path: Path, wav_path: Path) -> int:
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    soundfont = config.coconet.soundfont_path
    if soundfont is not None and soundfont.is_file():
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(soundfont)).midi_to_audio(str(midi_path), str(wav_path))
    else:
        sf.write(str(wav_path), midi.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    return sum(len(instrument.notes) for instrument in midi.instruments)
