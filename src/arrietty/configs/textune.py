"""Configuration for Textune.

Textune generates notated music from a free-text description.

The prompt has two halves, and the second is easy to miss. Upstream's own input is prose
*plus* structured control lines:

    This is a traditional Irish dance music.
    Note Length-1/8
    Meter-6/8
    Key-D

The optional fields condition the generated ABC; output headers are not guaranteed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("textune-base",)

# The released BART's position limit, on both sides.
MAX_LENGTH = 1024

# The control fields upstream's prompts use, in the order they appear.
CONTROL_FIELDS = ("Note Length", "Meter", "Key")


@dataclass(slots=True)
class TextuneConfig:
    text_column: str = "caption"
    abc_column: str = "abc"

    # --- generation ---
    prompt: str = ""
    # The structured control lines. Empty means "let the model choose".
    note_length: str = ""
    meter: str = ""
    key: str = ""

    max_length: int = 512
    top_p: float = 0.9
    temperature: float = 1.0
    tunes: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "TextuneConfig":
        data = payload or {}
        return cls(
            text_column=str(data.get("text_column", "caption")),
            abc_column=str(data.get("abc_column", "abc")),
            prompt=str(data.get("prompt", "")),
            note_length=str(data.get("note_length", "")),
            meter=str(data.get("meter", "")),
            key=str(data.get("key", "")),
            max_length=int(data.get("max_length", 512)),
            top_p=float(data.get("top_p", 0.9)),
            temperature=float(data.get("temperature", 1.0)),
            tunes=int(data.get("tunes", 1)),
        )

    def build_prompt(self) -> str:
        """Prose followed by whichever control lines are set, as upstream formats them."""
        lines = [self.prompt.strip()] if self.prompt.strip() else []
        for field, value in (
            ("Note Length", self.note_length), ("Meter", self.meter), ("Key", self.key)
        ):
            if value.strip():
                lines.append(f"{field}-{value.strip()}")
        return "\n".join(lines)


def validate_textune_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Textune training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Textune variant; expected one of {', '.join(VARIANTS)}")
    section = getattr(config, "textune")

    if not 0 < section.max_length <= MAX_LENGTH:
        raise ConfigError(
            f"textune.max_length must be in (0, {MAX_LENGTH}]; the released BART has "
            f"{MAX_LENGTH} positions"
        )
    if not 0 < section.top_p <= 1:
        raise ConfigError("textune.top_p must be in (0, 1]")
    if section.temperature <= 0:
        raise ConfigError("textune.temperature must be positive")
    if section.tunes <= 0:
        raise ConfigError("textune.tunes must be positive")
    if config.run_mode != "train" and not section.build_prompt():
        raise ConfigError(
            "Textune needs something to write from: set textune.prompt, or at least one "
            "of note_length / meter / key"
        )
