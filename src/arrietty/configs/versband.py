from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


MAX_DURATION_SECONDS = 20.0


@dataclass(slots=True)
class VersBandConfig:
    caption_column: str = "caption"
    vocal_audio_column: str = "vocal_audio_path"
    reference_audio_path: Path | None = None
    midi_column: str = "midi_path"
    beats_column: str = "beats_path"
    ae_checkpoint_path: Path | None = None
    base_checkpoint_path: Path | None = None
    vocoder_path: Path | None = None
    text_encoder: str = "google/flan-t5-large"
    duration_seconds: float = 20.0
    ae_warmup_epochs: int = 1
    base_warmup_epochs: int = 1
    inference_steps: int = 25
    guidance_scale: float = 3.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "VersBandConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            vocal_audio_column=str(data.get("vocal_audio_column", "vocal_audio_path") or "vocal_audio_path"),
            reference_audio_path=_coerce_path(data.get("reference_audio_path"), base_dir=base_dir),
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            beats_column=str(data.get("beats_column", "beats_path") or "beats_path"),
            ae_checkpoint_path=_coerce_path(data.get("ae_checkpoint_path"), base_dir=base_dir),
            base_checkpoint_path=_coerce_path(data.get("base_checkpoint_path"), base_dir=base_dir),
            vocoder_path=_coerce_path(data.get("vocoder_path"), base_dir=base_dir),
            text_encoder=str(data.get("text_encoder", "google/flan-t5-large") or "google/flan-t5-large"),
            duration_seconds=float(data.get("duration_seconds", 20.0)),
            ae_warmup_epochs=int(data.get("ae_warmup_epochs", 1)),
            base_warmup_epochs=int(data.get("base_warmup_epochs", 1)),
            inference_steps=int(data.get("inference_steps", 25)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
        )


def effective_versband_reference(config: Any) -> Path | None:
    """Select the scalar prompt reference before the legacy section fallback."""
    reference = getattr(getattr(config, "eval", None), "reference_audio", None)
    return reference if reference is not None else config.versband.reference_audio_path


def validate_versband_config(config: Any) -> None:
    section = config.versband
    if config.trainer.vendor_repo is None:
        raise ConfigError("VersBand requires vendor source")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("VersBand training requires dataset.manifest_csv")
    if config.run_mode == "generate":
        reference = effective_versband_reference(config)
        if reference is None or not reference.is_file():
            raise ConfigError(
                "VersBand generation requires an existing Reference Vocal Audio path "
                f"(eval.reference_audio or versband.reference_audio_path): {reference}"
            )
    if not 0 < section.duration_seconds <= MAX_DURATION_SECONDS:
        raise ConfigError("VersBand duration_seconds must be between 0 and 20")
    if section.ae_warmup_epochs < 0 or section.base_warmup_epochs < 0:
        raise ConfigError("VersBand warm-up epochs must be non-negative")
    if section.ae_checkpoint_path is None and section.ae_warmup_epochs == 0:
        raise ConfigError("VersBand needs ae_checkpoint_path or ae_warmup_epochs > 0")
    if section.base_checkpoint_path is None and section.base_warmup_epochs == 0:
        raise ConfigError("VersBand needs base_checkpoint_path or base_warmup_epochs > 0")
    if section.inference_steps <= 1 or section.guidance_scale <= 0:
        raise ConfigError("VersBand sampling controls are invalid")
