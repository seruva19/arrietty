from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


@dataclass(slots=True)
class NotaGenConfig:
    abc_column: str = "abc_path"
    period_column: str = "period"
    composer_column: str = "composer"
    instrumentation_column: str = "instrumentation"
    soundfont_path: Path | None = None
    patch_size: int = 16
    max_generated_patches: int = 512
    top_k: int = 9
    top_p: float = 0.9
    temperature: float = 1.2

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "NotaGenConfig":
        data = payload or {}
        return cls(
            abc_column=str(data.get("abc_column", "abc_path") or "abc_path"),
            period_column=str(data.get("period_column", "period") or "period"),
            composer_column=str(data.get("composer_column", "composer") or "composer"),
            instrumentation_column=str(data.get("instrumentation_column", "instrumentation") or "instrumentation"),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
            patch_size=int(data.get("patch_size", 16)),
            max_generated_patches=int(data.get("max_generated_patches", 512)),
            top_k=int(data.get("top_k", 9)), top_p=float(data.get("top_p", 0.9)),
            temperature=float(data.get("temperature", 1.2)),
        )


def validate_notagen_config(config: Any) -> None:
    if config.trainer.vendor_repo is None or config.dataset.manifest_csv is None:
        raise ConfigError("NotaGen requires vendor source and dataset.manifest_csv")
    if config.trainer.model_variant not in {"notagen-small", "notagen-medium", "notagen-large", "notagen-x"}:
        raise ConfigError("Unsupported NotaGen model variant")
    section = config.notagen
    if section.patch_size != 16 or section.max_generated_patches <= 0:
        raise ConfigError("NotaGen requires patch_size=16 and a positive generation limit")
    if section.top_k < 0 or not 0 < section.top_p <= 1 or section.temperature <= 0:
        raise ConfigError("NotaGen sampling controls are invalid")
