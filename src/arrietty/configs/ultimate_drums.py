"""Configuration contract for the pinned Ultimate Drums 4L V4 runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


SOURCE_REVISION = "2827233a3c92657c1b7b12f693c4b88ae2445ce4"
CHECKPOINT_REVISION = "a7e7243b10023b232bcec08a26c1d0c47714ca30"
CHECKPOINT_FILENAME = (
    "Ultimate_Drums_Transformer_Small_Trained_Model_VER4_RST_VEL_4L_"
    "9107_steps_0.5467_loss_0.8231_acc.pth"
)
CHECKPOINT_SHA256 = "83b349da6875ce8973e15276d9f8507ffb7e7ffb468bf98a2db8ffecf3930808"
CHECKPOINT_BYTES = 238291506
MODEL_VARIANT = "ultimate-drums-4l-v4"
VOCAB_SIZE = 394
PAD_TOKEN = 393
MAX_SEQUENCE_LENGTH = 8192
MODEL_DIM = 1024
MODEL_DEPTH = 4
MODEL_HEADS = 16

# These generic controls cannot silently substitute for conditional drum MIDI.
UNSUPPORTED_GENERIC_FIELDS = frozenset({
    "audio_column", "audio_path", "caption_column", "prompt", "negative_prompt",
    "sample_rate", "duration_seconds", "guidance_scale", "text_encoder",
})


@dataclass(slots=True)
class UltimateDrumsConfig:
    source_dir: Path | None = None
    checkpoint_path: Path | None = None
    midi_column: str = "midi_path"
    condition_midi_column: str = "condition_midi_path"
    condition_midi: Path | None = None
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
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_k: int = 0
    num_outputs: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "UltimateDrumsConfig":
        data = payload or {}
        unsupported = UNSUPPORTED_GENERIC_FIELDS.intersection(data)
        if unsupported:
            raise ConfigError(f"ultimate_drums does not support generic fields: {', '.join(sorted(unsupported))}")
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"Unknown ultimate_drums fields: {', '.join(sorted(unknown))}")
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir)
                 for key in ("source_dir", "checkpoint_path", "condition_midi", "output_midi", "adapter_path")}
        return cls(
            **paths,
            midi_column=str(data.get("midi_column", "midi_path")),
            condition_midi_column=str(data.get("condition_midi_column", "condition_midi_path")),
            rank=int(data.get("rank", 8)), alpha=int(data.get("alpha", 16)),
            max_steps=int(data.get("max_steps", 100)),
            learning_rate=float(data.get("learning_rate", 1e-4)),
            weight_decay=float(data.get("weight_decay", 0.0)),
            optimizer=str(data.get("optimizer", "adamw")),
            scheduler=str(data.get("scheduler", "constant")),
            warmup_steps=int(data.get("warmup_steps", 0)),
            max_new_tokens=int(data.get("max_new_tokens", 1024)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 0)),
            num_outputs=int(data.get("num_outputs", 1)),
        )


def validate_ultimate_drums_config(config: Any) -> None:
    """Validate controls; the runtime separately verifies pinned assets."""
    section = config.ultimate_drums
    if config.trainer.model_variant != MODEL_VARIANT:
        raise ConfigError(f"Ultimate Drums supports only {MODEL_VARIANT}")
    trainer = config.trainer
    if trainer.phase_offload_mode != "none":
        raise ConfigError("Ultimate Drums has no verified phase-offload path")
    if config.run_mode == "train":
        if (trainer.batch_size != 1 or trainer.gradient_accumulation != 1
                or trainer.precision != "fp32"
                or trainer.resume_from is not None or trainer.num_workers != 0):
            raise ConfigError("Ultimate Drums training supports batch=1, accumulation=1, fp32, no resume/workers")
        if trainer.max_grad_norm <= 0:
            raise ConfigError("Ultimate Drums max_grad_norm must be positive")
    if config.run_mode not in ("train", "generate"):
        raise ConfigError("Ultimate Drums supports only train and generate modes")
    for key in ("source_dir", "checkpoint_path"):
        if getattr(section, key) is None:
            raise ConfigError(f"ultimate_drums.{key} is required")
    if config.run_mode == "train":
        if config.dataset.manifest_csv is None:
            raise ConfigError("Ultimate Drums training requires dataset.manifest_csv")
        if not section.midi_column or not section.condition_midi_column:
            raise ConfigError("Ultimate Drums requires target and conditional MIDI columns")
    elif section.condition_midi is None:
        raise ConfigError("Ultimate Drums generation requires ultimate_drums.condition_midi")
    if section.rank < 1 or section.alpha < 1 or section.max_steps < 1:
        raise ConfigError("Ultimate Drums rank, alpha, and max_steps must be positive")
    if config.run_mode == "train" and (
        section.optimizer != "adamw" or section.scheduler not in ("constant", "linear")
    ):
        raise ConfigError("Ultimate Drums supports adamw and constant/linear scheduling only")
    if section.learning_rate <= 0 or section.weight_decay < 0 or not 0 <= section.warmup_steps < section.max_steps:
        raise ConfigError("Ultimate Drums optimizer values or warmup_steps are invalid")
    if not 1 <= section.max_new_tokens <= MAX_SEQUENCE_LENGTH or section.temperature <= 0:
        raise ConfigError("Ultimate Drums generation length or temperature is invalid")
    if section.top_k < 0 or section.top_k >= VOCAB_SIZE or section.num_outputs < 1:
        raise ConfigError("Ultimate Drums top_k or num_outputs is invalid")
