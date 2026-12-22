"""Configuration for the Moonbeam compound-event MIDI foundation model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("moonbeam-309m", "moonbeam-839m")
GENERATION_MODES = ("continuation", "infill", "conditional")


@dataclass(slots=True)
class MoonbeamConfig:
    midi_column: str = "midi_path"
    max_seq_len: int = 1024
    prompt_midi: Path | None = None
    prompt_events: int = 64
    max_new_events: int = 256
    temperature: float = 0.9
    top_p: float = 0.95
    num_outputs: int = 1
    generation_mode: str = "continuation"
    infill_start_seconds: float | None = None
    infill_end_seconds: float | None = None
    conditional_adapter_path: Path | None = None
    indexed_tokens_path: Path | None = None
    metadata_json: str = ""
    chord_midi: Path | None = None
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MoonbeamConfig":
        data = payload or {}
        start = data.get("infill_start_seconds")
        end = data.get("infill_end_seconds")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            max_seq_len=int(data.get("max_seq_len", 1024)),
            prompt_midi=_coerce_path(data.get("prompt_midi"), base_dir=base_dir),
            prompt_events=int(data.get("prompt_events", 64)),
            max_new_events=int(data.get("max_new_events", 256)),
            temperature=float(data.get("temperature", 0.9)),
            top_p=float(data.get("top_p", 0.95)),
            num_outputs=int(data.get("num_outputs", 1)),
            generation_mode=str(data.get("generation_mode", "continuation") or "continuation"),
            infill_start_seconds=None if start in (None, "") else float(start),
            infill_end_seconds=None if end in (None, "") else float(end),
            conditional_adapter_path=_coerce_path(data.get("conditional_adapter_path"), base_dir=base_dir),
            indexed_tokens_path=_coerce_path(data.get("indexed_tokens_path"), base_dir=base_dir),
            metadata_json=str(data.get("metadata_json", "") or ""),
            chord_midi=_coerce_path(data.get("chord_midi"), base_dir=base_dir),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_moonbeam_config(config: Any) -> None:
    section = config.moonbeam
    variant = config.trainer.model_variant
    if variant not in VARIANTS:
        raise ConfigError(f"moonbeam supports only {', '.join(VARIANTS)}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Moonbeam training requires dataset.manifest_csv with MIDI paths")
    maximum = 1024
    if not 2 <= section.max_seq_len <= maximum:
        raise ConfigError(f"moonbeam.max_seq_len must be between 2 and {maximum}")
    if section.prompt_events < 1 or section.max_new_events < 1:
        raise ConfigError("Moonbeam prompt and generation event counts must be positive")
    if section.prompt_events + section.max_new_events > maximum:
        raise ConfigError("moonbeam.prompt_events + max_new_events must not exceed 1024")
    if not 0 < section.temperature <= 2:
        raise ConfigError("moonbeam.temperature must be in (0, 2]")
    if not 0 < section.top_p <= 1:
        raise ConfigError("moonbeam.top_p must be in (0, 1]")
    if not 1 <= section.num_outputs <= 16:
        raise ConfigError("moonbeam.num_outputs must be between 1 and 16")
    if section.generation_mode not in GENERATION_MODES:
        raise ConfigError(f"moonbeam.generation_mode must be one of {', '.join(GENERATION_MODES)}")
    if section.generation_mode == "infill":
        if section.infill_start_seconds is None or section.infill_end_seconds is None:
            raise ConfigError("Moonbeam infill requires infill_start_seconds and infill_end_seconds")
        if not 0 <= section.infill_start_seconds < section.infill_end_seconds:
            raise ConfigError("Moonbeam infill interval must have 0 <= start < end")
    if section.generation_mode in {"infill", "conditional"}:
        if section.conditional_adapter_path is None or section.indexed_tokens_path is None:
            raise ConfigError(
                "Moonbeam conditional/infill mode requires a user-supplied conditional_adapter_path "
                "and indexed_tokens_path; the published ComMU adapter is incomplete"
            )
    if section.metadata_json:
        try:
            value = json.loads(section.metadata_json)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"moonbeam.metadata_json is not valid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ConfigError("moonbeam.metadata_json must encode an object")
    for key in (
        "prompt_midi",
        "conditional_adapter_path",
        "indexed_tokens_path",
        "chord_midi",
        "soundfont_path",
    ):
        value = getattr(section, key)
        if value is not None and not Path(value).exists():
            raise ConfigError(f"moonbeam.{key} does not exist: {value}")
