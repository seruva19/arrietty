"""Configuration for TCSinger: zero-shot singing voice synthesis with style transfer and multi-level style control.

Three stages, all from one released checkpoint: an acoustic model (content, a clustering style encoder with a
vector-quantised phone-level style code, a Gaussian-multinomial pitch diffusion and a mel decoder); the style adaptive
decoder (SAD), a diffusion that refines the mel; and the style-and-duration language model (S&D-LM), which predicts every
phone's style code and duration either from a reference performance (transfer) or from labels (control). A 48 kHz
NSF-HiFiGAN renders audio. The released checkpoint sings Chinese and English; its phone set is
`ZHEN_checkpoint_phone_set.json`.

Implementation details (see vendor/TCSinger/UPSTREAM_NOTICE.md):

* The SDLM checkpoint carries the whole cascade: its acoustic weights are the ones upstream's inference uses (they differ
  from the separately released acoustic checkpoint by up to 0.79), and its SAD copy is identical to the released SAD.
* Training clips need phone durations and notes per phone (GTSinger's annotations; `_zh` / `_en` suffixes dropped). Style
  labels - emotion, singing method, pace, range and per-phone techniques - are optional; without them a clip trains as
  upstream trains unlabelled data ("no" labels, technique flags 2).
* Upstream's pitch tracker is parselmouth (GPL-3.0). Harvest is used instead: 2.3 cents median apart on GTSinger clips, and
  the release's acoustic loss 0.551 with it against 0.542.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("tcsinger-zh-en",)
F0_EXTRACTORS = ("harvest",)
MODES = ("transfer", "control")

SAMPLE_RATE = 48_000
HOP_SIZE = 256
MAX_FRAMES = 3000
MAX_PROMPT_FRAMES = 1875
F0_MIN, F0_MAX = 50.0, 1000.0
NOTE_VOCAB = 100
NOTE_TYPES = (1, 2, 3)  # rest, lyric, slur
EMOTIONS = ("happy", "sad")
SINGING_METHODS = ("bel canto", "pop")
PACES = ("moderate", "fast", "slow")
RANGES = ("low", "medium", "high")
# GTSinger's technique numbers, as upstream's style-control script reads them
TECHNIQUES = {"1": "mix", "2": "falsetto", "3": "breathy", "4": "pharyngeal", "5": "vibrato", "6": "glissando"}

_COLUMNS = ("audio_column", "phones_column", "phone_durations_column", "notes_column", "note_durations_column", "note_types_column",
            "singer_column", "emotion_column", "singing_method_column", "pace_column", "range_column", "techniques_column")
_COLUMN_DEFAULTS = {name: name[: -len("_column")] for name in _COLUMNS}
_COLUMN_DEFAULTS["audio_column"] = "audio_path"
_TEXT = ("reference_phones", "reference_phone_durations", "reference_notes", "reference_note_durations", "reference_note_types",
         "phones", "notes", "note_durations", "note_types", "emotion", "singing_method", "pace", "range", "techniques")


@dataclass(slots=True)
class TCSingerConfig:
    audio_column: str = "audio_path"
    phones_column: str = "phones"
    phone_durations_column: str = "phone_durations"
    notes_column: str = "notes"
    note_durations_column: str = "note_durations"
    note_types_column: str = "note_types"
    singer_column: str = "singer"
    emotion_column: str = "emotion"
    singing_method_column: str = "singing_method"
    pace_column: str = "pace"
    range_column: str = "range"
    techniques_column: str = "techniques"
    f0_extractor: str = "harvest"

    # --- generation ---
    mode: str = "transfer"
    reference_path: Path | None = None
    # transfer: the reference recording's own annotation (one entry per phone, space-separated)
    reference_phones: str = ""
    reference_phone_durations: str = ""
    reference_notes: str = ""
    reference_note_durations: str = ""
    reference_note_types: str = ""
    # the score to sing
    phones: str = ""
    notes: str = ""
    note_durations: str = ""
    note_types: str = ""
    # control: global labels, and per phone a comma-separated list of technique numbers (0 or empty for none)
    emotion: str = ""
    singing_method: str = ""
    pace: str = ""
    range: str = ""
    techniques: str = ""
    pitch_shift: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "TCSingerConfig":
        data = payload or {}
        values: dict[str, Any] = {name: str(data.get(name, default) or default) for name, default in _COLUMN_DEFAULTS.items()}
        values.update({name: str(data.get(name, "") or "") for name in _TEXT})
        return cls(
            **values,
            f0_extractor=str(data.get("f0_extractor", "harvest")),
            mode=str(data.get("mode", "transfer") or "transfer"),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            pitch_shift=int(data.get("pitch_shift", 0)),
        )


def validate_tcsinger_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported TCSinger variant; expected one of {', '.join(VARIANTS)}")
    section = config.tcsinger
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError("tcsinger.f0_extractor must be harvest: upstream's parselmouth is GPL-3.0 and is not a dependency")
    if section.mode not in MODES:
        raise ConfigError(f"tcsinger.mode must be one of {', '.join(MODES)}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("TCSinger training requires dataset.manifest_csv with audio, phone, duration and note columns")
    if not -24 <= section.pitch_shift <= 24:
        raise ConfigError("tcsinger.pitch_shift is in semitones and must be within [-24, 24]")
    for label, value, allowed in (("emotion", section.emotion, EMOTIONS), ("singing_method", section.singing_method, SINGING_METHODS),
                                  ("pace", section.pace, PACES), ("range", section.range, RANGES)):
        if value and value not in allowed:
            raise ConfigError(f"tcsinger.{label} must be one of {', '.join(allowed)} (or empty)")
    score = {name: len(getattr(section, name).split()) for name in ("phones", "notes", "note_durations", "note_types")}
    if section.mode == "control" and section.techniques:
        score["techniques"] = len(section.techniques.split())
    if any(score.values()) and len(set(score.values())) != 1:
        raise ConfigError(f"tcsinger score lists need one entry per phone; got {score}")
    reference = {name: len(getattr(section, name).split()) for name in
                 ("reference_phones", "reference_phone_durations", "reference_notes", "reference_note_durations", "reference_note_types")}
    if any(reference.values()) and len(set(reference.values())) != 1:
        raise ConfigError(f"tcsinger reference annotation lists need one entry per phone; got {reference}")
    if section.reference_path is not None and not Path(section.reference_path).is_file():
        raise ConfigError(f"tcsinger.reference_path does not exist: {section.reference_path}")
