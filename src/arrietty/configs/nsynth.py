"""Configuration for Magenta NSynth's released spectral-autoencoder baseline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.assets.vendor import bundled_auxiliary_source

VARIANTS = ("baseline_nfft_1024",)
MIN_PITCH, MAX_PITCH = 0, 127
EXAMPLE_SOURCE = "vendor/NSynth/example/bass_synthetic_033-022-050.wav"


def _source_path(value: Any, base_dir: Path) -> str | None:
    path = _coerce_path(value, base_dir=base_dir)
    if path is None:
        return None
    if str(value) == EXAMPLE_SOURCE and not path.is_file():
        bundled = bundled_auxiliary_source("NSynth") / "example/bass_synthetic_033-022-050.wav"
        if bundled.is_file():
            return str(bundled)
        checkout = Path(__file__).resolve().parents[3] / EXAMPLE_SOURCE
        if checkout.is_file():
            return str(checkout)
    return str(path)


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


@dataclass(slots=True)
class NSynthConfig:
    audio_column: str = "audio_path"
    pitch_column: str = "pitch"
    # Keep these resolved paths as strings: RunConfig's generic dataclass
    # serializer can then emit inference configs without backend-specific hooks.
    source_audio: str | None = None
    source_audio_end: str | None = None
    target_pitch: int = 60
    interpolation_alpha: float = 0.5
    griffin_lim_iters: int = 64
    restore_optimizer: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "NSynthConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            pitch_column=str(data.get("pitch_column", "pitch") or "pitch"),
            source_audio=_source_path(data.get("source_audio"), base_dir),
            source_audio_end=_source_path(data.get("source_audio_end"), base_dir),
            target_pitch=int(data.get("target_pitch", 60)),
            interpolation_alpha=float(data.get("interpolation_alpha", 0.5)),
            griffin_lim_iters=int(data.get("griffin_lim_iters", 64)),
            restore_optimizer=_flag(data.get("restore_optimizer"), True),
        )


def validate_nsynth_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError("NSynth supports only the released baseline_nfft_1024 spectral autoencoder")
    section = config.nsynth
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("NSynth training requires dataset.manifest_csv")
    if config.run_mode == "generate" and section.source_audio is None:
        raise ConfigError("NSynth reconstruction requires nsynth.source_audio")
    for key in ("source_audio", "source_audio_end"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"nsynth.{key} does not exist: {value}")
    if not MIN_PITCH <= section.target_pitch <= MAX_PITCH:
        raise ConfigError(f"nsynth.target_pitch must be within [{MIN_PITCH}, {MAX_PITCH}]")
    if not 0.0 <= section.interpolation_alpha <= 1.0:
        raise ConfigError("nsynth.interpolation_alpha must be within [0, 1]")
    if not 1 <= section.griffin_lim_iters <= 1000:
        raise ConfigError("nsynth.griffin_lim_iters must be within [1, 1000]")
    if config.trainer.precision != "fp32":
        raise ConfigError("NSynth baseline runs in fp32, as upstream")
