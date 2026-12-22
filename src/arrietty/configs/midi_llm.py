from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

# The system prefix the released checkpoint was trained with. Generation quality
# degrades noticeably without it, so it is a default rather than an example.
DEFAULT_SYSTEM_PROMPT = (
    "You are a world-class composer. Please compose some music according to the "
    "following description: "
)


@dataclass(slots=True)
class MidiLlmConfig:
    caption_column: str = "caption"
    midi_path_column: str = "midi_path"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    context_length: int = 2048
    loss_on_text: bool = False
    max_new_tokens: int = 2046
    top_p: float = 0.98
    temperature: float = 1.0
    max_notes_per_time: int = 64
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MidiLlmConfig":
        data = payload or {}
        prompt = data.get("system_prompt")
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            midi_path_column=str(data.get("midi_path_column", "midi_path") or "midi_path"),
            system_prompt=DEFAULT_SYSTEM_PROMPT if prompt is None else str(prompt),
            context_length=int(data.get("context_length", 2048)),
            loss_on_text=bool(data.get("loss_on_text", False)),
            max_new_tokens=int(data.get("max_new_tokens", 2046)),
            top_p=float(data.get("top_p", 0.98)),
            temperature=float(data.get("temperature", 1.0)),
            max_notes_per_time=int(data.get("max_notes_per_time", 64)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_midi_llm_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MIDI-LLM training requires dataset.manifest_csv")
    if config.trainer.model_variant != "midi-llm-1b":
        raise ConfigError("Unsupported MIDI-LLM model variant")
    section = config.midi_llm
    if section.context_length < 64:
        raise ConfigError("midi_llm.context_length must leave room for a caption and its MIDI")
    if section.max_new_tokens <= 0:
        raise ConfigError("midi_llm.max_new_tokens must be positive")
    if not 0 < section.top_p <= 1 or section.temperature <= 0:
        raise ConfigError("MIDI-LLM sampling controls are invalid")
    if section.max_notes_per_time <= 0:
        raise ConfigError("midi_llm.max_notes_per_time must be positive")
    if not section.caption_column or not section.midi_path_column:
        raise ConfigError("MIDI-LLM requires caption and MIDI path column names")
