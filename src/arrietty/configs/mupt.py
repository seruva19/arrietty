from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("mupt-190m", "mupt-550m", "mupt-1.97b")


@dataclass(slots=True)
class MuptConfig:
    abc_column: str = "abc_path"
    context_length: int = 2048
    max_new_tokens: int = 1024
    top_k: int = 0
    top_p: float = 0.95
    temperature: float = 1.0
    # Rejects a run whose corpus does not fit the released vocabulary, instead of
    # training on sequences that are mostly unknown tokens.
    max_unknown_ratio: float = 0.02
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MuptConfig":
        data = payload or {}
        return cls(
            abc_column=str(data.get("abc_column", "abc_path") or "abc_path"),
            context_length=int(data.get("context_length", 2048)),
            max_new_tokens=int(data.get("max_new_tokens", 1024)),
            top_k=int(data.get("top_k", 0)),
            top_p=float(data.get("top_p", 0.95)),
            temperature=float(data.get("temperature", 1.0)),
            max_unknown_ratio=float(data.get("max_unknown_ratio", 0.02)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_mupt_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MuPT training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MuPT model variant; expected one of {', '.join(VARIANTS)}")
    section = config.mupt
    if section.context_length < 64:
        raise ConfigError("mupt.context_length must leave room for a score")
    if section.max_new_tokens <= 0:
        raise ConfigError("mupt.max_new_tokens must be positive")
    if not 0 < section.top_p <= 1 or section.temperature <= 0 or section.top_k < 0:
        raise ConfigError("MuPT sampling controls are invalid")
    if not 0 <= section.max_unknown_ratio <= 1:
        raise ConfigError("mupt.max_unknown_ratio must be a fraction between 0 and 1")
    if not section.abc_column:
        raise ConfigError("MuPT requires an ABC column name")
