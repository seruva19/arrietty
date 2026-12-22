"""Configuration for ESPnet-Muskits singing voice synthesis: VISinger 2 on ACE-Opencpop, 40-singer pretrain.

One released checkpoint, `espnet/aceopencpop_svs_visinger2_40singer_pretrain`: an end-to-end VITS-style model that reads a
Chinese phone-level score (pinyin initials and finals, a MIDI note and a syllable duration per phone, slurs) and renders
44.1 kHz audio through its own DDSP-conditioned HiFi-GAN decoder, so no separate vocoder is involved. It knows the 30
ACE-Opencpop singers its speaker table names (`1` ... `30`); fine-tuning adapts one of them to new recordings.

A score is written note by note: the note's MIDI number (0 for a rest), its duration in seconds, the phones it carries
joined by `_` (`z_ou`, or `ou` for a slurred continuation, `SP` / `AP` for silence and breath), and optionally whether it
is a slur. Phone durations are optional at generation: with them the rendering follows those timings, as ESPnet's
dataset inference does; without them the model predicts every phone's length from the score.

Implementation details (vendor/ESPnetSVS/UPSTREAM_NOTICE.md):

* The vendored ESPnet files are the `espnet==202511` wheel's (97 byte-identical) plus `vits/generator.py` and `vits/vits.py`
  from ESPnet's later fix that makes inference honour given phone durations (at the tag they are ignored). The phone
  arrays restated from `SVSPreprocessor` equal ESPnet's own on the probe clips.
* ACE-Opencpop's published segments are 48 kHz; clips are resampled to 44.1 kHz on load, as the recipe dumps them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("visinger2-ace-opencpop-40singer",)
SAMPLE_RATE = 44_100
HOP_LENGTH = 512
SINGERS = tuple(str(i) for i in range(1, 31))
NOTE_VOCAB = 128
SLUR_LYRIC = "—"  # ESPnet marks a slurred note by this lyric (U+2014)

_COLUMNS = ("audio_column", "phones_column", "phone_durations_column", "notes_column", "note_durations_column",
            "note_phones_column", "note_slurs_column", "singer_column")
_COLUMN_DEFAULTS = {name: name[: -len("_column")] for name in _COLUMNS}
_COLUMN_DEFAULTS["audio_column"] = "audio_path"
_SCORE = ("phones", "phone_durations", "notes", "note_durations", "note_phones", "note_slurs")


@dataclass(slots=True)
class ESPnetSVSConfig:
    audio_column: str = "audio_path"
    phones_column: str = "phones"
    phone_durations_column: str = "phone_durations"
    notes_column: str = "notes"
    note_durations_column: str = "note_durations"
    note_phones_column: str = "note_phones"
    note_slurs_column: str = "note_slurs"
    singer_column: str = "singer"

    # --- generation ---
    singer: str = "9"
    phones: str = ""
    phone_durations: str = ""
    notes: str = ""
    note_durations: str = ""
    note_phones: str = ""
    note_slurs: str = ""
    pitch_shift: int = 0
    noise_scale: float = 0.667
    noise_scale_dur: float = 0.8

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ESPnetSVSConfig":
        data = payload or {}
        values: dict[str, Any] = {name: str(data.get(name, default) or default) for name, default in _COLUMN_DEFAULTS.items()}
        values.update({name: str(data.get(name, "") or "") for name in _SCORE})
        return cls(
            **values,
            singer=str(data.get("singer", "9") or "9"),
            pitch_shift=int(data.get("pitch_shift", 0)),
            noise_scale=float(data.get("noise_scale", 0.667)),
            noise_scale_dur=float(data.get("noise_scale_dur", 0.8)),
        )


def validate_espnet_svs_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported ESPnet SVS variant; expected one of {', '.join(VARIANTS)}")
    section = config.espnet_svs
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("ESPnet SVS training requires dataset.manifest_csv with audio, phone and note columns")
    if section.singer not in SINGERS:
        raise ConfigError(f"espnet_svs.singer must be one of the checkpoint's singers 1-30; got {section.singer!r}")
    if not -24 <= section.pitch_shift <= 24:
        raise ConfigError("espnet_svs.pitch_shift is in semitones and must be within [-24, 24]")
    if section.noise_scale < 0 or section.noise_scale_dur < 0:
        raise ConfigError("espnet_svs.noise_scale and noise_scale_dur cannot be negative")
    notes = {name: len(getattr(section, name).split()) for name in ("notes", "note_durations", "note_phones")}
    if section.note_slurs:
        notes["note_slurs"] = len(section.note_slurs.split())
    if any(notes.values()) and len(set(notes.values())) != 1:
        raise ConfigError(f"espnet_svs note lists need one entry per note; got {notes}")
    carried = sum(len(entry.split("_")) for entry in section.note_phones.split())
    if section.phones and len(section.phones.split()) != carried:
        raise ConfigError(f"espnet_svs.phones has {len(section.phones.split())} phones; note_phones carry {carried}")
    if section.phone_durations and len(section.phone_durations.split()) != carried:
        raise ConfigError(f"espnet_svs.phone_durations has {len(section.phone_durations.split())} entries; note_phones carry {carried}")
