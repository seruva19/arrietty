"""Configuration for Composer's Assistant: multitrack MIDI infilling (plugin releases 2.1 and 1.1.3).

A T5 encoder-decoder reads a MIDI song measure by measure, with some (track, measure) cells replaced by
`<extra_id_N>` masks, and writes the notes for each mask. The released models are the 2.1 plugin's default infill model
and its optional small model, and the 1.1.3 plugin's infill model; all use the vocabulary `UnjoinedTokenizer` builds in
code, and that code is byte-identical in both releases.

Implementation details (see vendor/ComposersAssistant/UPSTREAM_NOTICE.md and vendor/ComposersAssistant/v1/):

* Training examples use the pipeline of the checkpoint's release. The two builders differ: 2.x appends per-cell
  instructions after a separator and permutes the extra ids; 1.1.3 does neither. Each variant selects its matching
  pipeline.
* The objective is the model's cross-entropy on the label string (each mask's notes after its `<extra_id_N>`), inputs
  padded with the pad token and labels with -100, at most 1,650 tokens.
* Generation follows the plugin's server, the same in both releases: top-p 0.85, temperature 1.0, decoding starting from
  the pad token, and each generated span written back to the cell its extra id was assigned to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("composers-assistant-2.1-infill", "composers-assistant-2.1-infill-small", "composers-assistant-1.1.3-infill")
# The vendored pipeline each checkpoint was trained with: a subdirectory of vendor/ComposersAssistant ("" = its root)
# and the module holding that release's write-back function, which tells the two pipelines apart.
PIPELINES = {
    "composers-assistant-2.1-infill": ("", "rpr_ca_functions"),
    "composers-assistant-2.1-infill-small": ("", "rpr_ca_functions"),
    "composers-assistant-1.1.3-infill": ("v1", "rpr_composer_assistant_functions"),
}
MAX_LEN = 1650
TOP_P = 0.85


@dataclass(slots=True)
class ComposersAssistantConfig:
    midi_column: str = "midi_path"
    examples_per_epoch_scale: float = 1.0

    # --- generation ---
    midi_path: Path | None = None
    # measures to rewrite, [start, end) counted from 0; tracks to rewrite (empty = every track)
    start_measure: int = 0
    end_measure: int = 4
    tracks: list[int] = field(default_factory=list)
    temperature: float = 1.0
    # playback: rendered with this SoundFont through FluidSynth, or with pretty_midi's synthesiser when absent
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ComposersAssistantConfig":
        data = payload or {}
        raw_tracks = data.get("tracks", [])
        if isinstance(raw_tracks, str):
            raw_tracks = [part for part in raw_tracks.split(",") if part.strip()]
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            examples_per_epoch_scale=float(data.get("examples_per_epoch_scale", 1.0)),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            start_measure=int(data.get("start_measure", 0)),
            end_measure=int(data.get("end_measure", 4)),
            tracks=[int(t) for t in raw_tracks],
            temperature=float(data.get("temperature", 1.0)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_composers_assistant_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Composer's Assistant variant; expected one of {', '.join(VARIANTS)}")
    section = config.composers_assistant
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Composer's Assistant training requires dataset.manifest_csv (a column of MIDI files)")
    if not 0 <= section.start_measure < section.end_measure:
        raise ConfigError("composers_assistant.start_measure must be >= 0 and below end_measure")
    if section.end_measure - section.start_measure > 32:
        raise ConfigError("composers_assistant can rewrite at most 32 measures at once; upstream trains on 4-20")
    if any(t < 0 for t in section.tracks):
        raise ConfigError("composers_assistant.tracks are 0-based track indices")
    if section.temperature <= 0 or section.examples_per_epoch_scale <= 0:
        raise ConfigError("composers_assistant.temperature and examples_per_epoch_scale must be positive")
    if section.midi_path is not None and not Path(section.midi_path).is_file():
        raise ConfigError(f"composers_assistant.midi_path does not exist: {section.midi_path}")
