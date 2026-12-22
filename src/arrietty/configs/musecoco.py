"""Configuration for MuseCoco: text to multitrack symbolic music through musical attributes (Microsoft Muzic, 2023).

Two models run in sequence. A BERT-large classifier reads an English description and predicts 60 attribute heads -
28 instruments and 22 genres (each yes / no / not given), rhythm danceability and intensity, artist, bar count, time
signature, major or minor, tempo, pitch range, emotion and duration. Those labels become attribute tokens, and a 1.2 B
linear-attention transformer writes REMIGEN2 tokens (bar, position, tempo, instrument, pitch, duration, velocity) after
them, decoded to MIDI.

Implementation details (see vendor/MuseCoco/UPSTREAM_NOTICE.md):

* The attribute prefix has 64 tokens in `CommandDataset.key_order`, then `<sep>`. The checkpoint was trained with 15
  attributes (`v3`), three of which (texture I4, chords C1, structure ST1) inference always leaves "not given".
* Training draws, per piece and per epoch, a random subset of attributes to give (`--command_mask_prob -1`); the rest
  are "not given". Pieces are up to 16 bars of pitch-normalised MIDI (C major / A minor) of at most 2,560 tokens.
* The objective is the LM's cross-entropy on the music tokens and the final `</s>`, the prefix positions padded out.
* Generation follows `interactive_1billion.sh`: top-k 15, temperature 1.0, at least 512 tokens, at most 2,560.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("musecoco-1billion",)
# the attribute classes of `att_key.json` / `UnitI1s2` and `UnitS4`, in head order
INSTRUMENTS = ("piano", "keyboard", "percussion", "organ", "guitar", "bass", "violin", "viola", "cello", "harp", "strings", "voice",
               "trumpet", "trombone", "tuba", "horn", "brass", "sax", "oboe", "bassoon", "clarinet", "piccolo", "flute", "pipe",
               "synthesizer", "ethnic_instruments", "sound_effects", "drum")
GENRES = ("new_age", "electronic", "rap", "religious", "international", "easy_listening", "avant_garde", "rnb", "latin", "children",
          "jazz", "classical", "comedy_spoken", "pop_rock", "reggae", "stage", "folk", "blues", "vocal", "holiday", "country", "symphony")
TEMPOS = ("slow", "moderate", "fast")  # UnitT1s1: <= 76, between, >= 120 BPM
TIME_SIGNATURES = ("4/4", "2/4", "3/4", "1/4", "6/8", "3/8")  # UnitTS1s1 order
KEYS = ("major", "minor")
BARS = ("1-4", "5-8", "9-12", "13-16")  # UnitB1s1
RHYTHM_INTENSITIES = ("low", "medium", "high")  # UnitR3: note density
POSITION_CONVENTIONS = ("upstream_inference", "training")
TOP_K = 15
MIN_LENGTH = 512
MAX_LENGTH = 2560


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").split(",")]
    return [str(part).strip().lower().replace(" ", "_") for part in (value or []) if str(part).strip()]


@dataclass(slots=True)
class MuseCocoConfig:
    midi_column: str = "midi_path"

    # --- generation: a description, and/or attributes that override what the classifier reads from it ---
    prompt: str = ""
    instruments: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    tempo: str = ""
    time_signature: str = ""
    key: str = ""
    bars: str = ""
    rhythm_intensity: str = ""
    num_samples: int = 1
    top_k: int = TOP_K
    temperature: float = 1.0
    min_length: int = MIN_LENGTH
    max_length: int = MAX_LENGTH
    # where sinusoidal positions start: `upstream_inference` (one token before <sep>, as upstream's generation script passes it)
    # or `training` (at <sep>, matching the training sequence layout).
    positions: str = "upstream_inference"
    # playback: rendered with this SoundFont through FluidSynth, or with pretty_midi's synthesiser when absent
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MuseCocoConfig":
        data = payload or {}
        text = lambda name: str(data.get(name, "") or "").strip()  # noqa: E731
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            prompt=text("prompt"),
            instruments=_names(data.get("instruments")),
            genres=_names(data.get("genres")),
            tempo=text("tempo").lower(),
            time_signature=text("time_signature"),
            key=text("key").lower(),
            bars=text("bars"),
            rhythm_intensity=text("rhythm_intensity").lower(),
            num_samples=int(data.get("num_samples", 1)),
            top_k=int(data.get("top_k", TOP_K)),
            temperature=float(data.get("temperature", 1.0)),
            min_length=int(data.get("min_length", MIN_LENGTH)),
            max_length=int(data.get("max_length", MAX_LENGTH)),
            positions=text("positions") or "upstream_inference",
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )

    def has_attributes(self) -> bool:
        return bool(self.instruments or self.genres or self.tempo or self.time_signature or self.key or self.bars or self.rhythm_intensity)


def validate_musecoco_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MuseCoco variant; expected one of {', '.join(VARIANTS)}")
    section = config.musecoco
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MuseCoco training requires dataset.manifest_csv (a column of MIDI files)")
    for label, values, allowed in (("instruments", section.instruments, INSTRUMENTS), ("genres", section.genres, GENRES)):
        unknown = [v for v in values if v not in allowed]
        if unknown:
            raise ConfigError(f"musecoco.{label} has unknown names {unknown}; allowed: {', '.join(allowed)}")
    for label, value, allowed in (("tempo", section.tempo, TEMPOS), ("time_signature", section.time_signature, TIME_SIGNATURES),
                                  ("key", section.key, KEYS), ("bars", section.bars, BARS),
                                  ("rhythm_intensity", section.rhythm_intensity, RHYTHM_INTENSITIES),
                                  ("positions", section.positions, POSITION_CONVENTIONS)):
        if value and value not in allowed:
            raise ConfigError(f"musecoco.{label} must be one of {', '.join(allowed)} (or empty)")
    if not 1 <= section.num_samples <= 8:
        raise ConfigError("musecoco.num_samples must be within [1, 8]")
    if section.top_k < 0 or not 0.05 <= section.temperature <= 2.0:
        raise ConfigError("musecoco.top_k cannot be negative (0 disables it) and temperature must be within [0.05, 2]")
    if not 1 <= section.min_length <= section.max_length <= MAX_LENGTH:
        raise ConfigError(f"musecoco needs 1 <= min_length <= max_length <= {MAX_LENGTH} (upstream: 512 and 2560)")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"musecoco.soundfont_path does not exist: {section.soundfont_path}")
    if config.run_mode == "generate" and not section.prompt and not section.has_attributes():
        raise ConfigError("MuseCoco generation needs musecoco.prompt, or at least one attribute (instruments, tempo, ...)")
