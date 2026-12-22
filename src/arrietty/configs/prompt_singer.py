"""Configuration for Prompt-Singer: singing voice synthesis controlled by a natural-language prompt (NAACL 2024).

A decoder-only transformer (a 20-layer, 1152-wide global model over 3-token patches and a 6-layer local model inside each
patch) reads a frame-level sequence - a FLAN-T5-large encoding of the prompt, a relative pitch contour, the phones repeated
per frame - samples the singer's average pitch as one token, then writes three codebooks of a 16 kHz SoundStream codec at
50 frames a second. A BigVGAN unit vocoder renders the codes at 24 kHz. The prompt controls the singer's gender, volume
and vocal range; the phone set is Mandarin pinyin initials and finals with AP (breath) and SP (silence).

Implementation details (see vendor/PromptSinger/UPSTREAM_NOTICE.md):

* The released checkpoint was trained on Chinese singing only; its dictionary holds pinyin phones, 807 pitch tokens and
  3,072 codec tokens. GTSinger's Chinese phones (`_zh` suffix, `<AP>`, `<SP>`) all belong to it.
* The pitch contour is relative: harvest f0 at 20 ms, rounded, clipped to 850 Hz, rescaled so its voiced mean is 222.
  Transposing a score leaves the contour unchanged; absolute pitch is the average-f0 token the model samples from the
  prompt. `pitch_from: score` writes that token from the score instead of sampling it, which is what makes a transposed
  score sing higher.
* Upstream's AcademiCodec SoundStream wrapper carries no licence. Its encoder and quantiser are Meta's EnCodec modules,
  identical to the MIT `encodec` package's in every line that runs, so the codec is rebuilt from that package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("prompt-singer-flant5-large",)
F0_EXTRACTORS = ("harvest",)
PITCH_SOURCES = ("prompt", "score")
GENDERS = ("male", "female")
PITCHES = ("high", "low")
VOLUMES = ("low", "medium", "high")

CODEC_RATE = 16_000
FRAME_RATE = 50  # codec frames, phone frames and f0 frames per second
VOCODER_RATE = 24_000
MAX_FRAMES = 650  # upstream's batch_max_frames: 13 s
F0_MAX = 850
F0_RESCALED_MEAN = 222
VOLUME_RMS = {"low": (0.02, 0.04), "medium": (0.07, 0.10), "high": (0.16, 0.20)}
ATTRIBUTE_DROP = 0.05  # upstream's p1 = p2 when a row carries no volume label

_COLUMNS = ("audio_column", "phones_column", "phone_durations_column", "gender_column", "pitch_column", "volume_column", "prompt_column")
_COLUMN_DEFAULTS = {name: name[: -len("_column")] for name in _COLUMNS}
_COLUMN_DEFAULTS["audio_column"] = "audio_path"
_TEXT = ("phones", "phone_durations", "notes", "prompt", "gender", "pitch", "volume")


@dataclass(slots=True)
class PromptSingerConfig:
    audio_column: str = "audio_path"
    phones_column: str = "phones"
    phone_durations_column: str = "phone_durations"
    gender_column: str = "gender"
    pitch_column: str = "pitch"
    volume_column: str = "volume"
    prompt_column: str = "prompt"
    f0_extractor: str = "harvest"
    attribute_drop: float = ATTRIBUTE_DROP

    # --- generation: the score, and the prompt (written out, or composed from labels with upstream's templates) ---
    phones: str = ""
    phone_durations: str = ""
    notes: str = ""  # MIDI per phone, 0 unvoiced; or leave empty and give melody_path
    melody_path: Path | None = None  # a sung recording whose pitch contour to follow instead of notes
    prompt: str = ""
    gender: str = ""
    pitch: str = ""
    volume: str = ""
    pitch_from: str = "prompt"
    pitch_shift: int = 0
    temperature: float = 0.8
    top_k: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "PromptSingerConfig":
        data = payload or {}
        values: dict[str, Any] = {name: str(data.get(name, default) or default) for name, default in _COLUMN_DEFAULTS.items()}
        values.update({name: str(data.get(name, "") or "").strip() for name in _TEXT})
        return cls(
            **values,
            f0_extractor=str(data.get("f0_extractor", "harvest") or "harvest"),
            attribute_drop=float(data.get("attribute_drop", ATTRIBUTE_DROP)),
            melody_path=_coerce_path(data.get("melody_path"), base_dir=base_dir),
            pitch_from=str(data.get("pitch_from", "prompt") or "prompt"),
            pitch_shift=int(data.get("pitch_shift", 0)),
            temperature=float(data.get("temperature", 0.8)),
            top_k=int(data.get("top_k", 0) or 0),
        )


def validate_prompt_singer_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Prompt-Singer variant; expected one of {', '.join(VARIANTS)}")
    section = config.prompt_singer
    if section.f0_extractor not in F0_EXTRACTORS:
        raise ConfigError("prompt_singer.f0_extractor must be harvest, the tracker upstream's data scripts use")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Prompt-Singer training requires dataset.manifest_csv with audio, phone, duration and gender columns")
    if not 0.0 <= section.attribute_drop <= 0.5:
        raise ConfigError("prompt_singer.attribute_drop is a probability within [0, 0.5] (upstream: 0.05; its README suggests 0)")
    if section.pitch_from not in PITCH_SOURCES:
        raise ConfigError(f"prompt_singer.pitch_from must be one of {', '.join(PITCH_SOURCES)}")
    if not -24 <= section.pitch_shift <= 24:
        raise ConfigError("prompt_singer.pitch_shift is in semitones and must be within [-24, 24]")
    if section.pitch_shift and section.pitch_from != "score":
        raise ConfigError("prompt_singer.pitch_shift needs pitch_from: score - with prompt, the model picks the register itself")
    if not 0.05 <= section.temperature <= 2.0:
        raise ConfigError("prompt_singer.temperature must be within [0.05, 2]")
    if section.top_k < 0:
        raise ConfigError("prompt_singer.top_k cannot be negative (0 disables it)")
    for label, value, allowed in (("gender", section.gender, GENDERS), ("pitch", section.pitch, PITCHES), ("volume", section.volume, VOLUMES)):
        if value and value not in allowed:
            raise ConfigError(f"prompt_singer.{label} must be one of {', '.join(allowed)} (or empty)")
    if (section.pitch or section.volume) and not section.gender and not section.prompt:
        raise ConfigError("prompt_singer.gender is required to compose a prompt from labels: upstream's templates always name it")
    counts = {name: len(getattr(section, name).split()) for name in ("phones", "phone_durations", "notes")}
    if not section.notes:
        counts.pop("notes")
    if any(counts.values()) and len(set(counts.values())) != 1:
        raise ConfigError(f"prompt_singer score lists need one entry per phone; got {counts}")
    if section.melody_path is not None and not Path(section.melody_path).is_file():
        raise ConfigError(f"prompt_singer.melody_path does not exist: {section.melody_path}")
    if section.notes and section.melody_path is not None:
        raise ConfigError("prompt_singer takes its pitch from notes or from melody_path, not both")
    if config.run_mode == "generate":
        if not section.phones:
            raise ConfigError("Prompt-Singer generation needs prompt_singer.phones and phone_durations")
        if not section.notes and section.melody_path is None:
            raise ConfigError("Prompt-Singer generation needs prompt_singer.notes (MIDI per phone) or melody_path")
        if not section.prompt and not section.gender:
            raise ConfigError("Prompt-Singer generation needs prompt_singer.prompt, or gender (with optional pitch and volume) to compose one")
