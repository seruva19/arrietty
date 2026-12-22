"""Configuration for YingMusic-Singer-Plus: lyrics sung to the melody of a sung recording, in a reference singer's timbre.

A 22-layer DiT (F5-TTS lineage) is trained with conditional flow matching on Stable Audio 2 VAE latents (44.1 kHz stereo,
2048x down, 64 channels). Each frame of its input carries the noisy latent, the unmasked prompt latent, the lyrics - IPA
tokens placed at each line's onset frame - and a melody latent: the encoder output of the SOME MIDI extractor on an 80-bin
mel of the recording, interpolated to the latent rate and thinned by a fixed temporal dropout. At inference the reference
recording is the prompt, the melody recording gives the melody and the length, and the new lyrics start where the prompt
ends. No note or phone annotation is needed: training rows are recordings with their lyric lines and each line's onset.

Implementation details (see vendor/YingMusicSinger/UPSTREAM_NOTICE.md):

* Upstream's `Singer` has no training forward; the objective is restated from F5-TTS as the model's own constructor
  parameters describe it (70-100 % span masked, loss on the span, audio-prompt dropout 0.3, all-condition dropout 0.2),
  with the paper's CKA term between predicted velocity and melody at its post-decay weight 0.01.
* The conditioning includes lyrics, melody and an audio prompt. The reconstructed
  training objective uses upstream's inference convention: zeroed prompt melody and one VAE posterior sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("yingmusic-singer-plus",)
LRC_ALIGN_MODES = ("sentence_level", "put_to_front")

SAMPLE_RATE = 44_100
LATENT_RATE = SAMPLE_RATE / 2048
MIN_CLIP_SECONDS, MAX_CLIP_SECONDS = 2.0, 30.0  # the paper keeps training clips between 2 and 30 s
MAX_LATENT_FRAMES = 4096  # upstream's sampler clamps the whole sequence, prompt included, to this
MASK_FRACTION = (0.7, 1.0)
AUDIO_DROP_PROB, CONDITION_DROP_PROB = 0.3, 0.2
CKA_WEIGHT = 0.01


@dataclass(slots=True)
class YingMusicSingerConfig:
    audio_column: str = "audio_path"
    lyrics_column: str = "lyrics"
    line_starts_column: str = "line_starts"
    cka_weight: float = CKA_WEIGHT
    condition_dropout: bool = True
    engine: str = "native"

    # --- generation: a melody recording, the lyrics to sing to it, and the singer whose timbre to use ---
    melody_path: Path | None = None
    target_text: str = ""
    reference_path: Path | None = None
    reference_text: str = ""
    melody_pitch_shift: int = 0
    nfe_steps: int = 32
    cfg_strength: float = 3.0
    t_shift: float = 0.5
    reference_silence: float = 0.5
    lrc_align_mode: str = "sentence_level"

    @property
    def can_sample(self) -> bool:
        return self.melody_path is not None and bool(self.target_text.strip()) and bool(self.reference_text.strip())

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "YingMusicSingerConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or "lyrics"),
            line_starts_column=str(data.get("line_starts_column", "line_starts") or "line_starts"),
            cka_weight=float(data.get("cka_weight", CKA_WEIGHT)),
            condition_dropout=bool(data.get("condition_dropout", True)),
            engine=str(data.get("engine", "native")),
            melody_path=_coerce_path(data.get("melody_path"), base_dir=base_dir),
            target_text=str(data.get("target_text", "") or ""),
            reference_path=_coerce_path(data.get("reference_path"), base_dir=base_dir),
            reference_text=str(data.get("reference_text", "") or ""),
            melody_pitch_shift=int(data.get("melody_pitch_shift", 0)),
            nfe_steps=int(data.get("nfe_steps", 32)),
            cfg_strength=float(data.get("cfg_strength", 3.0)),
            t_shift=float(data.get("t_shift", 0.5)),
            reference_silence=float(data.get("reference_silence", 0.5)),
            lrc_align_mode=str(data.get("lrc_align_mode", "sentence_level")),
        )


def validate_yingmusic_singer_optimization(config: Any) -> None:
    section = config.yingmusic_singer
    from arrietty.configs.model_optimization import validate_native_model_engine

    validate_native_model_engine(config, section.engine)
    if section.engine == "cpu" and config.run_mode == "train" and getattr(config.trainer, "gradient_checkpointing", False):
        message = "YingMusic-Singer CPU engine does not support gradient checkpointing"
        if getattr(config.trainer, "gradient_checkpointing_fail_if_unsupported", True):
            raise ConfigError(message)
        import warnings

        warnings.warn(message + "; skipping it", UserWarning, stacklevel=2)
        config.trainer.gradient_checkpointing = False


def validate_yingmusic_singer_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported YingMusic-Singer variant; expected one of {', '.join(VARIANTS)}")
    section = config.yingmusic_singer
    if section.engine not in {"native", "cpu"}:
        raise ConfigError("yingmusic_singer.engine must be native or cpu")
    validate_yingmusic_singer_optimization(config)
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("YingMusic-Singer training requires dataset.manifest_csv with audio, lyrics and line-onset columns")
    if section.lrc_align_mode not in LRC_ALIGN_MODES:
        raise ConfigError(f"yingmusic_singer.lrc_align_mode must be one of {', '.join(LRC_ALIGN_MODES)}")
    if section.cka_weight < 0:
        raise ConfigError("yingmusic_singer.cka_weight cannot be negative")
    if section.nfe_steps <= 0:
        raise ConfigError("yingmusic_singer.nfe_steps must be positive")
    if section.cfg_strength < 0:
        raise ConfigError("yingmusic_singer.cfg_strength cannot be negative")
    if not 0 < section.t_shift <= 1:
        raise ConfigError("yingmusic_singer.t_shift must be in (0, 1]")
    if not 0 <= section.reference_silence <= 5:
        raise ConfigError("yingmusic_singer.reference_silence is seconds of silence after the reference, within [0, 5]")
    if not -12 <= section.melody_pitch_shift <= 12:
        raise ConfigError("yingmusic_singer.melody_pitch_shift is in semitones and must be within [-12, 12]")
    for name in ("melody_path", "reference_path"):
        value = getattr(section, name)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"yingmusic_singer.{name} does not exist: {value}")
    if config.run_mode == "generate":
        if section.melody_path is None or not section.target_text.strip():
            raise ConfigError("YingMusic-Singer generation needs yingmusic_singer.melody_path and target_text")
        if not section.reference_text.strip():
            raise ConfigError("yingmusic_singer.reference_text is required: the lyrics sung in the reference (the melody recording when no reference is given)")
