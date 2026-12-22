"""Pinned-source Rule-Guided Music Diffusion LoRA train/inference runtime.

The mixed-license upstream implementation provides DiT, VAE, diffusion loss, symbolic
dataset loader and stochastic control guidance; see vendor/rule-guided-music/UPSTREAM_NOTICE.md. Arrietty supplies strict asset
identity, LoRA optimization, adapter serialization and product I/O.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from arrietty.config_base import ConfigError
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
from arrietty.training.rule_guided_music_engine import sample_scg, save_midi_batch, train_lora_steps
from arrietty.training.rule_guided_music_lora import (
    DIFFUSION_SHA256,
    MODEL_NAME,
    VAE_SHA256,
    checkpoint_sha256,
    inject_lora,
    load_adapter,
    save_adapter,
    validate_source,
)


def validate_dataset(csv_path: Path) -> int:
    """Validate the upstream CSV/NumPy contract without unpickling data."""
    if not csv_path.is_file():
        raise ConfigError(f"Rule-Guided dataset CSV is missing: {csv_path}")
    count = 0
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"midi_filename", "classes"}.issubset(reader.fieldnames or ()):
            raise ConfigError("Rule-Guided CSV requires midi_filename and classes columns")
        for row in reader:
            value = Path(row["midi_filename"])
            if not value.is_absolute():
                raise ConfigError("Rule-Guided CSV piano-roll paths must be absolute for the upstream loader")
            path = value
            if not path.is_file() or path.suffix.lower() != ".npy":
                raise ConfigError(f"Rule-Guided piano-roll .npy is missing: {path}")
            array = np.load(path, allow_pickle=False, mmap_mode="r")
            # Upstream randomly stretches a 2560-frame crop up to ~1.05x and
            # calls randint(length - crop_length); a 2560-frame source fails
            # nondeterministically in the data-loader worker.
            if array.ndim != 3 or array.shape[:2] != (3, 128) or array.shape[2] < 2689:
                raise ConfigError(f"Rule-Guided piano roll must be 3×128×>=2689: {path}")
            if array.dtype != np.dtype("uint8") or np.any(array > 127):
                raise ConfigError(f"Rule-Guided piano roll must contain uint8 values in 0..127: {path}")
            try:
                label = int(row["classes"])
            except ValueError as exc:
                raise ConfigError(f"Rule-Guided class is not an integer: {path}") from exc
            if label not in (0, 1, 2):
                raise ConfigError(f"Rule-Guided class must be 0, 1, or 2: {path}")
            count += 1
    if not count:
        raise ConfigError(f"Rule-Guided dataset CSV is empty: {csv_path}")
    return count


@contextmanager
def _upstream_imports(source_dir: Path) -> Iterator[None]:
    validate_source(source_dir)
    previous_cwd = Path.cwd()
    sys.path.insert(0, str(source_dir))
    os.chdir(source_dir)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path.remove(str(source_dir))


def _checked_checkpoint(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise ConfigError(f"Rule-Guided checkpoint is missing: {path}")
    actual = checkpoint_sha256(path)
    if actual != expected_sha256:
        raise ConfigError(f"Rule-Guided checkpoint SHA-256 mismatch: {path}")


def _load_components(source_dir: Path, vae_checkpoint: Path, diffusion_checkpoint: Path,
                     device: torch.device) -> tuple[Any, Any, Any]:
    _checked_checkpoint(vae_checkpoint, VAE_SHA256)
    _checked_checkpoint(diffusion_checkpoint, DIFFUSION_SHA256)
    with _upstream_imports(source_dir):
        dit = importlib.import_module("guided_diffusion.dit")
        script = importlib.import_module("guided_diffusion.script_util")
        model = dit.DiT_models[MODEL_NAME](input_size=(128, 16), in_channels=4,
                                            num_classes=3, learn_sigma=False)
        state = torch.load(diffusion_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        from omegaconf import OmegaConf

        vae_module = importlib.import_module("taming.models.klvae_pedal")
        vae_config = OmegaConf.load(source_dir / "taming-transformers/configs/pr/kl/f8-all-onset.yaml")
        vae = vae_module.AutoencoderKL(
            ddconfig=vae_config.model.params.ddconfig,
            lossconfig={"target": "torch.nn.Identity"},
            embed_dim=vae_config.model.params.embed_dim,
        )
        # The published Lightning archive also stores inert training metadata.
        # Keep restricted unpickling, with only its four inspected metadata
        # globals allowlisted after the full archive digest has been checked.
        import numpy as np
        from pytorch_lightning.callbacks import ModelCheckpoint
        from taming.lr_scheduler import LambdaWarmUpCosineScheduler

        safe_types: list[Any] = [
            ModelCheckpoint,
            LambdaWarmUpCosineScheduler,
            np.dtype,
            (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.core.multiarray.scalar,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
        if hasattr(np, "_core") and hasattr(np._core, "multiarray"):
            safe_types.append(np._core.multiarray.scalar)
        with torch.serialization.safe_globals(safe_types):
            vae_state = torch.load(vae_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
        expected_vae = vae.state_dict()
        if not set(expected_vae).issubset(vae_state):
            raise ConfigError("Rule-Guided VAE checkpoint is missing encoder/decoder weights")
        vae.load_state_dict({key: vae_state[key] for key in expected_vae}, strict=True)
        vae = vae.to(device).eval()
        vae.requires_grad_(False)
        defaults = script.diffusion_defaults()
        diffusion = script.create_diffusion(**defaults)
    return model, vae, diffusion


def train_rule_guided_lora(
    *, source_dir: Path, vae_checkpoint: Path, diffusion_checkpoint: Path,
    train_csv: Path, test_csv: Path, output_dir: Path,
    rank: int, alpha: int, dropout: float, learning_rate: float,
    steps: int, batch_size: int, device: torch.device,
    scale_factor: float = 1.2465,
    evaluation: dict[str, float] | None = None,
    optimization_config: Any | None = None,
) -> list[float]:
    """Train the released DiT's denoising objective with frozen-base LoRA."""
    validate_dataset(train_csv)
    validate_dataset(test_csv)
    model, vae, diffusion = _load_components(source_dir, vae_checkpoint, diffusion_checkpoint, device)
    inject_lora(model, rank=rank, alpha=alpha, dropout=dropout)
    optimization = (optimize_loaded_model(model, optimization_config, device=device, blocks=lambda: tuple(model.blocks))
                    if optimization_config is not None else nullcontext())
    with _upstream_imports(source_dir), optimization:
        dataset = importlib.import_module("guided_diffusion.pr_datasets_all")
        batches = dataset.load_data(data_dir=str(train_csv), batch_size=batch_size,
                                    class_cond=True, image_size=2560)
        evaluation_batches = dataset.load_data(data_dir=str(test_csv), batch_size=batch_size,
                                               class_cond=True, deterministic=True, image_size=2560)
        def record_evaluation(before: float, after: float) -> None:
            if evaluation is not None:
                evaluation.update({"fixed_loss_before": before, "fixed_loss_after": after})

        losses = train_lora_steps(model=model, vae=vae, diffusion=diffusion,
                                  batches=batches, evaluation_batches=evaluation_batches,
                                  steps=steps, learning_rate=learning_rate, optimization_config=optimization_config,
                                  scale_factor=scale_factor, device=device,
                                  on_evaluation=record_evaluation)
    save_adapter(output_dir, model, rank=rank, alpha=alpha, dropout=dropout,
                 base_sha256=DIFFUSION_SHA256, step=steps)
    return losses


def generate_rule_guided_midi(
    *, source_dir: Path, vae_checkpoint: Path, diffusion_checkpoint: Path,
    adapter_dir: Path | None, output_dir: Path,
    target_rules: dict[str, list[float] | list[int]],
    class_label: int, num_outputs: int, num_candidates: int,
    device: torch.device, scale_factor: float = 1.2465,
    guidance_start: int = 750, guidance_end: int = 0,
    guidance_interval: int = 1, rule_weights: dict[str, float] | None = None,
    optimization_config: Any | None = None,
) -> list[Path]:
    """Run the upstream SCG sampler through the loaded DiT."""
    model, vae, diffusion = _load_components(source_dir, vae_checkpoint, diffusion_checkpoint, device)
    # Metadata is read before injection so rank/alpha/dropout are never guessed.
    if adapter_dir is not None:
        metadata = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        inject_lora(model, rank=int(metadata["rank"]), alpha=int(metadata["alpha"]),
                    dropout=float(metadata["dropout"]))
        load_adapter(adapter_dir, model, base_sha256=DIFFUSION_SHA256)
    freeze_loaded_model(model)
    optimization = (optimize_loaded_model(model, optimization_config, device=device, blocks=lambda: tuple(model.blocks), mode="generate")
                    if optimization_config is not None else nullcontext())
    with _upstream_imports(source_dir), optimization:
        rolls = sample_scg(model=model, vae=vae, diffusion=diffusion,
                           target_rules=target_rules, batch_size=num_outputs,
                           class_label=class_label, num_candidates=num_candidates,
                           scale_factor=scale_factor, device=device,
                           guidance_start=guidance_start, guidance_end=guidance_end,
                           guidance_interval=guidance_interval, rule_weights=rule_weights)
        return save_midi_batch(rolls, output_dir, class_label=class_label)


def train_rule_guided_music(config: Any, *, run_dir: Path, log_event: Any,
                            update_metrics: Any) -> None:
    section = config.rule_guided_music
    evaluation: dict[str, float] = {}
    losses = train_rule_guided_lora(
        source_dir=section.source_dir, vae_checkpoint=section.vae_checkpoint,
        diffusion_checkpoint=section.diffusion_checkpoint,
        train_csv=section.train_csv, test_csv=section.test_csv,
        output_dir=run_dir / "final_adapter", rank=config.lora.rank,
        alpha=config.lora.alpha, dropout=config.lora.dropout,
        learning_rate=config.trainer.learning_rate, steps=section.train_steps,
        batch_size=config.trainer.batch_size, device=torch.device(config.trainer.device),
        scale_factor=section.scale_factor, evaluation=evaluation,
        optimization_config=config,
    )
    (run_dir / "rule_guided_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    update_metrics(len(losses), len(losses), {"loss": losses[-1], **evaluation})
    log_event("info", "train", "Rule-Guided LoRA training completed.",
              {"steps": len(losses), "final_loss": losses[-1], **evaluation})


def generate_rule_guided_music(config: Any, *, run_dir: Path, log_event: Any,
                               update_metrics: Any) -> None:
    section = config.rule_guided_music
    target_rules = json.loads(section.target_rules_json)
    rule_weights = json.loads(section.rule_weights_json)
    adapter_dir = config.eval.adapter_path or section.adapter_path
    output = config.eval.audio_output or (run_dir / "rule-guided.mid")
    output_dir = output.parent / output.stem if output.suffix else output
    midis = generate_rule_guided_midi(
        source_dir=section.source_dir, vae_checkpoint=section.vae_checkpoint,
        diffusion_checkpoint=section.diffusion_checkpoint,
        adapter_dir=adapter_dir, output_dir=output_dir,
        target_rules=target_rules, class_label=section.class_label,
        num_outputs=section.num_outputs, num_candidates=section.num_candidates,
        device=torch.device(config.trainer.device), scale_factor=section.scale_factor,
        guidance_start=section.guidance_start, guidance_end=section.guidance_end,
        guidance_interval=section.guidance_interval, rule_weights=rule_weights,
        optimization_config=config,
    )
    update_metrics(1, 1, {"output": str(midis[0])})
    log_event("info", "sample", f"Rule-Guided SCG wrote {len(midis)} MIDI file(s).",
              {"outputs": [str(path) for path in midis]})
