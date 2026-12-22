"""Configuration for YingMusic-Singer (V1): lyrics sung to a melody - a sung recording or a MIDI file - in a reference singer's timbre.

GiantAILab's V1 release, the predecessor of YingMusic-Singer-Plus and a different model: a 24-layer Wan-style DiT (1024 wide,
adaLN modulation, RoPE, a learned singing/speech task tag) trained with conditional flow matching on the latents of a 48 kHz
stereo VAE (1920x down, 25 Hz, 64 channels, the VAE released with SongBloom). Each frame of its input carries the noisy latent,
the unmasked prompt latent, the lyric phones - IPA tokens of the whole text laid from the first frame and padded, as F5-TTS
lays them, with no timestamps - and a MIDI note number: openvpi's SOME decodes notes from an 80-bin mel and RMVPE marks the
unvoiced frames (pyworld's harvest here, in place of RMVPE, whose weights publish no licence), and the DiT embeds the
rounded note. At inference the reference recording is the prompt, its own notes lead
the melody, and the target notes follow; `pitch_shift` adds semitones to the target notes.

Implementation details are summarized in `docs/backends/yingmusic_singer_v1/README.md` and `THIRD_PARTY_NOTICES.md`:

* No training code is released. The objective is F5-TTS's conditional flow matching - a 70-100 % target span, velocity MSE
  on the span - with the tech report's independent 20 % dropouts of lyrics, audio prompt and melody.
* The released checkpoint is post-trained with Flow-GRPO. The conditional flow-matching objective implemented here
  differs from that released post-training objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("yingmusic-singer-v1",)

SAMPLE_RATE = 48_000
LATENT_RATE = SAMPLE_RATE / 1920
MIN_CLIP_SECONDS, MAX_CLIP_SECONDS = 2.0, 30.0  # the tech report segments its training songs into about 30 s clips
MAX_LATENT_FRAMES = 4096  # the sampler clamps the whole sequence, prompt included, to this, and RoPE is precomputed for it
MASK_FRACTION = (0.7, 1.0)
AUDIO_DROP_PROB = TEXT_DROP_PROB = MELODY_DROP_PROB = 0.2
MELODY_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mid", ".midi")


@dataclass(slots=True)
class YingMusicSingerV1Config:
    audio_column: str = "audio_path"
    lyrics_column: str = "lyrics"
    condition_dropout: bool = True

    # --- generation: a melody (recording or MIDI), the lyrics to sing to it, and the singer whose timbre to use ---
    melody_path: Path | None = None
    target_text: str = ""
    reference_path: Path | None = None
    reference_text: str = ""
    pitch_shift: int = 0
    nfe_steps: int = 32
    cfg_strength: float = 3.0
    sde_strength: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "YingMusicSingerV1Config":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            condition_dropout=bool(data.get("condition_dropout", True)),
            melody_path=_coerce_path(data.get("melody_path"), base_dir=base_dir),
            target_text=str(data.get("target_text", "") or ""),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            reference_text=str(data.get("reference_text", "") or ""),
            pitch_shift=int(data.get("pitch_shift", 0)),
            nfe_steps=int(data.get("nfe_steps", 32)),
            cfg_strength=float(data.get("cfg_strength", 3.0)),
            sde_strength=float(data.get("sde_strength", 0.0)),
        )


def validate_yingmusic_singer_v1_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported YingMusic-Singer variant; expected one of {', '.join(VARIANTS)}")
    section = config.yingmusic_singer_v1
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("YingMusic-Singer training requires dataset.manifest_csv with audio and lyrics columns")
    if section.nfe_steps <= 0:
        raise ConfigError("yingmusic_singer_v1.nfe_steps must be positive")
    if section.cfg_strength < 0:
        raise ConfigError("yingmusic_singer_v1.cfg_strength cannot be negative")
    if not 0 <= section.sde_strength <= 1:
        raise ConfigError("yingmusic_singer_v1.sde_strength must be within [0, 1]")
    if not -12 <= section.pitch_shift <= 12:
        raise ConfigError("yingmusic_singer_v1.pitch_shift is in semitones and must be within [-12, 12]")
    for name in ("melody_path", "reference_path"):
        value = getattr(section, name)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"yingmusic_singer_v1.{name} does not exist: {value}")
    if section.melody_path is not None and Path(section.melody_path).suffix.lower() not in MELODY_SUFFIXES:
        raise ConfigError(f"yingmusic_singer_v1.melody_path must be a recording or a MIDI file ({', '.join(MELODY_SUFFIXES)})")
    if config.run_mode == "generate":
        if section.melody_path is None or not section.target_text.strip():
            raise ConfigError("YingMusic-Singer generation needs yingmusic_singer_v1.melody_path and target_text")
        if section.reference_path is None or not section.reference_text.strip():
            raise ConfigError("YingMusic-Singer generation needs yingmusic_singer_v1.reference_path and reference_text: the timbre prompt and its lyrics")
