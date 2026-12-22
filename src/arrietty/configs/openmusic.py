from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


@dataclass(slots=True)
class OpenMusicConfig:
    caption_column: str = "caption"
    mos_column: str = "mos"
    default_mos: int = 5
    duration_seconds: float = 10.24
    ddim_steps: int = 100
    guidance_scale: float = 3.5
    candidates: int = 1
    use_plms: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "OpenMusicConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            mos_column=str(data.get("mos_column", "mos") or "mos"),
            default_mos=int(data.get("default_mos", 5)),
            duration_seconds=float(data.get("duration_seconds", 10.24)),
            ddim_steps=int(data.get("ddim_steps", 100)),
            guidance_scale=float(data.get("guidance_scale", 3.5)),
            candidates=int(data.get("candidates", 1)),
            use_plms=bool(data.get("use_plms", False)),
        )


def validate_openmusic_config(config: Any) -> None:
    if config.trainer.model_variant != "qa_mdt":
        raise ConfigError("trainer.model_variant must be qa_mdt for OpenMusic")
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("OpenMusic requires trainer.vendor_repo and dataset.manifest_csv")
    if config.dataset.max_duration > 10.24 or config.openmusic.duration_seconds > 10.24:
        raise ConfigError("OpenMusic clips must be at most 10.24 seconds")
    if not 1 <= config.openmusic.default_mos <= 5:
        raise ConfigError("openmusic.default_mos must be between 1 and 5")
    if config.openmusic.ddim_steps <= 0 or config.openmusic.guidance_scale <= 0:
        raise ConfigError("OpenMusic sampling controls must be positive")
    if not 1 <= config.openmusic.candidates <= 8:
        raise ConfigError("openmusic.candidates must be between 1 and 8")
