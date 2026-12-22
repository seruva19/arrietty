"""Configuration for StyleSinger: zero-shot style transfer for singing voice synthesis.

A FastSpeech 2 acoustic model with a residual-quantised style adaptor sings a score - phones, and for each phone its note,
note duration and note type - in the timbre and style of a reference recording. Pitch comes from a Gaussian-multinomial
diffusion over f0 and voicing, the mel from a DiffSinger shallow diffusion, and audio from a 48 kHz NSF-HiFiGAN. The
released checkpoint sings Chinese only; its phone set is `ZH_checkpoint_phone_set.json`.

Implementation details (see vendor/StyleSinger/UPSTREAM_NOTICE.md):

* Each training clip needs phone durations, notes, note durations and note types per phone - GTSinger's annotations.
  GTSinger's Chinese phones (`l_zh`, `<AP>`, `<SP>`) are the checkpoint's phones after dropping `_zh` and mapping `<AP>`
  to `breathe` and `<SP>` to `_NONE`, as upstream's README says; all 7,139 Chinese clips then use only known phones.
* The speaker encoder receives the 48 kHz waveform. The emotion encoder uses its original-rate output.
* Upstream's default pitch tracker is parselmouth (GPL-3.0); this configuration uses Harvest (pyworld).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("stylesinger-zh",)
F0_EXTRACTORS = ("harvest",)

SAMPLE_RATE = 48_000
HOP_SIZE = 256
MAX_FRAMES = 3000
F0_MIN, F0_MAX = 80.0, 800.0
# the checkpoint's step: every loss term upstream schedules (diffusion, style quantiser, attention guide) is active past it
GLOBAL_STEP = 320_000
NOTE_VOCAB = 100
NOTE_TYPES = (1, 2, 3)  # rest, lyric, slur


@dataclass(slots=True)
class StyleSingerConfig:
    audio_column: str = "audio_path"
    phones_column: str = "phones"
    phone_durations_column: str = "phone_durations"
    notes_column: str = "notes"
    note_durations_column: str = "note_durations"
    note_types_column: str = "note_types"
    f0_extractor: str = "harvest"

    # --- generation: a reference recording and a score, each list space-separated with one entry per phone ---
    reference_path: Path | None = None
    phones: str = ""
    notes: str = ""
    note_durations: str = ""
    note_types: str = ""
    pitch_shift: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "StyleSingerConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            phones_column=str(data.get("phones_column", "phones") or "phones"),
            phone_durations_column=str(data.get("phone_durations_column", "phone_durations") or "phone_durations"),
            notes_column=str(data.get("notes_column", "notes") or "notes"),
            note_durations_column=str(data.get("note_durations_column", "note_durations") or "note_durations"),
            note_types_column=str(data.get("note_types_column", "note_types") or "note_types"),
            f0_extractor=str(data.get("f0_extractor", "harvest")),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            phones=str(data.get("phones", "") or ""),
            notes=str(data.get("notes", "") or ""),
            note_durations=str(data.get("note_durations", "") or ""),
            note_types=str(data.get("note_types", "") or ""),
            pitch_shift=int(data.get("pitch_shift", 0)),
        )


def validate_stylesinger_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported StyleSinger variant; expected one of {', '.join(VARIANTS)}")
    section = config.stylesinger
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError("stylesinger.f0_extractor must be harvest: upstream's parselmouth is GPL-3.0 and is not a dependency")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("StyleSinger training requires dataset.manifest_csv with audio, phone, duration and note columns")
    if not -24 <= section.pitch_shift <= 24:
        raise ConfigError("stylesinger.pitch_shift is in semitones and must be within [-24, 24]")
    lengths = {name: len(value.split()) for name, value in
               (("phones", section.phones), ("notes", section.notes), ("note_durations", section.note_durations), ("note_types", section.note_types))}
    if any(lengths.values()) and len(set(lengths.values())) != 1:
        raise ConfigError(f"stylesinger score lists need one entry per phone; got {lengths}")
    if section.reference_path is not None and not Path(section.reference_path).is_file():
        raise ConfigError(f"stylesinger.reference_path does not exist: {section.reference_path}")
