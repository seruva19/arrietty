from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arrietty.config_base import ConfigError


JUKEBOX_VARIANTS = ("1b_lyrics",)
JUKEBOX_LEVEL = 2
JUKEBOX_CONTEXT = 6144
JUKEBOX_SAMPLE_RATE = 44_100
JUKEBOX_RAW_TO_TOKENS = 128
JUKEBOX_MIN_DURATION = 17.84


@dataclass(slots=True)
class JukeboxConfig:
    cache_column: str = "jukebox_cache"
    preview_seconds: float = 24.0
    temperature: float = 0.98
    top_k: int = 0
    top_p: float = 0.0
    generation_mode: str = "coarse_preview"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "JukeboxConfig":
        data = payload or {}
        return cls(
            cache_column=str(data.get("cache_column", "jukebox_cache") or "jukebox_cache"),
            preview_seconds=float(data.get("preview_seconds", 24.0)),
            temperature=float(data.get("temperature", 0.98)),
            top_k=int(data.get("top_k", 0)),
            top_p=float(data.get("top_p", 0.0)),
            generation_mode=str(data.get("generation_mode", "coarse_preview")),
        )


def validate_jukebox_config(config: Any) -> None:
    """Validate the supported Jukebox configuration.

    Full hierarchical generation needs both 5B upsamplers, which are not provisioned.
    """
    if config.trainer.model_variant not in JUKEBOX_VARIANTS:
        raise ConfigError("Jukebox supports only the released 1b_lyrics top prior")
    if config.dataset.manifest_csv is None:
        raise ConfigError("Jukebox requires dataset.manifest_csv with cached level-2 VQ codes")
    if config.lora.rank != 8 or config.lora.alpha <= 0:
        raise ConfigError("Jukebox's low-memory adapter contract requires lora.rank: 8 and positive alpha")
    if config.lora.dropout != 0:
        raise ConfigError("Jukebox Conv1D.w parametrizations require lora.dropout: 0")
    if config.jukebox.generation_mode == "hierarchical_extended":
        raise ConfigError(
            "Jukebox hierarchical_extended is unsupported because both 5B upsamplers are not provisioned; "
            "use coarse_preview"
        )
    if config.jukebox.generation_mode != "coarse_preview":
        raise ConfigError("jukebox.generation_mode must be coarse_preview")
    if not JUKEBOX_MIN_DURATION <= config.jukebox.preview_seconds <= 600:
        raise ConfigError("jukebox.preview_seconds must be between 17.84 and 600")
    if config.jukebox.temperature <= 0:
        raise ConfigError("jukebox.temperature must be positive")
    if config.jukebox.top_k < 0 or not 0 <= config.jukebox.top_p <= 1:
        raise ConfigError("Jukebox top_k must be non-negative and top_p must be in [0, 1]")
