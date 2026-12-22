"""Pinned MIDI-GPT yellow-family symbolic MIDI contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

SOURCE_REVISION = "89621cc1f4db2a53ffe29c12578e949c730de0ab"
CHECKPOINT_REVISION = "3aa5748ba68e32a43c70ddc66b5e595069484532"
CHECKPOINT_REPO = "Metacreation/MIDI-GPT"
CHECKPOINT_FILENAME = "yellow_small-final.safetensors"
CHECKPOINT_BYTES = 82515744
CHECKPOINT_SHA256 = "4bd7c021bf1bcc14eb8eb94a242f0d6aaa700950e3888c1bac8140275d63e6ee"
MODEL_VARIANT = "midigpt-yellow-small"
MEDIUM_MODEL_VARIANT = "midigpt-yellow-medium"
MEDIUM_CHECKPOINT_FILENAME = "yellow_medium-final.safetensors"
MEDIUM_CHECKPOINT_BYTES = 350508072
MEDIUM_CHECKPOINT_SHA256 = "acd856168e87c640868ac20cf7523e5912e5171506101fbaebd8eea49a7c4f7c"
CHECKPOINTS = {
    MODEL_VARIANT: (CHECKPOINT_FILENAME, CHECKPOINT_BYTES, CHECKPOINT_SHA256),
    MEDIUM_MODEL_VARIANT: (MEDIUM_CHECKPOINT_FILENAME, MEDIUM_CHECKPOINT_BYTES, MEDIUM_CHECKPOINT_SHA256),
}


@dataclass(slots=True)
class MidiGPTConfig:
    source_dir: Path | None = None
    checkpoint_path: Path | None = None
    midi_column: str = "midi_path"
    input_midi: Path | None = None
    output_midi: Path | None = None
    adapter_path: Path | None = None
    rank: int = 8
    alpha: int = 16
    max_steps: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    scheduler: str = "constant"
    warmup_steps: int = 0
    bars_to_generate: int = 1
    temperature: float = 1.0
    top_k: int = 0
    num_outputs: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MidiGPTConfig":
        data = payload or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"Unknown midigpt fields: {', '.join(sorted(unknown))}")
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir)
                 for key in ("source_dir", "checkpoint_path", "input_midi", "output_midi", "adapter_path")}
        return cls(**paths, midi_column=str(data.get("midi_column", "midi_path")),
                   rank=int(data.get("rank", 8)), alpha=int(data.get("alpha", 16)),
                   max_steps=int(data.get("max_steps", 100)),
                   learning_rate=float(data.get("learning_rate", 1e-4)),
                   weight_decay=float(data.get("weight_decay", 0)),
                   optimizer=str(data.get("optimizer", "adamw")),
                   scheduler=str(data.get("scheduler", "constant")),
                   warmup_steps=int(data.get("warmup_steps", 0)),
                   bars_to_generate=int(data.get("bars_to_generate", 1)),
                   temperature=float(data.get("temperature", 1)),
                   top_k=int(data.get("top_k", 0)),
                   num_outputs=int(data.get("num_outputs", 1)))


def validate_midigpt_config(config: Any) -> None:
    section, trainer = config.midigpt, config.trainer
    if trainer.model_variant not in CHECKPOINTS or config.run_mode not in ("train", "generate"):
        raise ConfigError("MIDI-GPT supports only yellow-small/medium train/generate")
    if trainer.auto_download_checkpoints:
        from arrietty.assets.midigpt import canonical_paths

        root = Path(trainer.checkpoints_dir) / trainer.model_variant
        _source, checkpoint, _manifest = canonical_paths(root, trainer.model_variant)
        section.source_dir, section.checkpoint_path = root, checkpoint
    if trainer.quantization_mode != "none" or trainer.phase_offload_mode != "none":
        raise ConfigError("MIDI-GPT does not support quantization or phase offload")
    if config.run_mode == "train" and (
        trainer.optimizer_type != "adamw" or trainer.scheduler_type not in ("constant", "linear")
    ):
        raise ConfigError("MIDI-GPT trainer supports AdamW with constant/linear scheduling")
    if section.source_dir is None or section.checkpoint_path is None:
        raise ConfigError("midigpt.source_dir and checkpoint_path are required")
    if config.run_mode == "train":
        if config.dataset.manifest_csv is None or not section.midi_column:
            raise ConfigError("MIDI-GPT training requires a MIDI CSV manifest")
        if (trainer.batch_size != 1 or trainer.gradient_accumulation != 1 or trainer.precision != "fp32"
                or trainer.resume_from is not None or trainer.num_workers != 0):
            raise ConfigError("MIDI-GPT supports batch/accumulation=1, fp32, no resume/workers")
        if trainer.max_grad_norm <= 0:
            raise ConfigError("max_grad_norm must be positive")
    elif section.input_midi is None:
        raise ConfigError("MIDI-GPT generation requires input_midi")
    if section.rank < 1 or section.alpha < 1 or section.max_steps < 1:
        raise ConfigError("MIDI-GPT rank, alpha and max_steps must be positive")
    if config.run_mode == "train" and (
        section.optimizer != "adamw" or section.scheduler not in ("constant", "linear")
    ):
        raise ConfigError("MIDI-GPT supports AdamW and constant/linear scheduling")
    if config.run_mode == "train" and (
        section.optimizer != trainer.optimizer_type or section.scheduler != trainer.scheduler_type
        or section.warmup_steps != trainer.warmup_steps
        or section.learning_rate != trainer.learning_rate or section.weight_decay != trainer.weight_decay
    ):
        raise ConfigError("MIDI-GPT trainer and backend optimizer settings must match")
    if (section.learning_rate <= 0 or section.weight_decay < 0
            or not 0 <= section.warmup_steps < section.max_steps):
        raise ConfigError("MIDI-GPT optimizer settings are invalid")
    if not 1 <= section.bars_to_generate <= 16 or section.temperature <= 0 or section.top_k < 0 or section.num_outputs < 1:
        raise ConfigError("MIDI-GPT generation settings are invalid")
