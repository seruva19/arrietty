"""Configuration for the Piano Transformer (Magenta score2perf Music Transformer checkpoints; Huang et al., ICLR 2019).

Two released checkpoints of one tensor2tensor `transformer` (16 layers, 512 wide, absolute positions) are provisioned
as variants of one backend:

* `piano-transformer-unconditional` (`unconditional_model_16`): a piano performance language model. Generates from
  scratch or continues a primer MIDI file.
* `piano-transformer-melody` (`melody_conditioned_model_16`): an encoder-decoder that writes a piano performance
  accompaniment around a given melody, which is retained as a separate track; the melody comes from a MIDI file (inferred as the colab does, or
  taken as-is when `melody_is_monophonic`).

Both were trained by Magenta on over 10,000 hours of transcribed YouTube piano recordings (colab), and emit Performance
RNN events at 100 steps per second with 32 velocity bins.

Implementation details (vendor/MusicTransformer/UPSTREAM_NOTICE.md):

* The network and its decoding follow tensor2tensor's `transformer` with `transformer_tpu` hparams; the encoders follow
  score2perf's event representations using note_seq.
* The objective is t2t's `padded_cross_entropy` (label smoothing `label_smoothing`; the score2perf README trains with 0.0);
  the optimiser is Adafactor at rsqrt(max(step, warmup)) x `trainer.learning_rate` (upstream's constant is 1.0), resumed
  from the checkpoint's own global step and Adafactor slots when `schedule_start_step` is -1.
* `onset_grid_fps` (not upstream, off by default) optionally snaps training performances and the primer to a frame
  grid. The released checkpoints use Onsets and Frames transcriptions at 31.25 frames/s.
* Training examples follow score2perf's datagen: sustain applied, stretch x transposition augmentation, random crops
  (unconditional) or random 5..30 s segments with an inferred melody (melody model), lengths capped at
  `max_target_length` / `max_input_length` (the README's recipe uses 2048 targets).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("piano-transformer-unconditional", "piano-transformer-melody")
MAX_OUTPUTS = 16
MAX_DECODE = 8192


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


@dataclass(slots=True)
class MusicTransformerConfig:
    midi_column: str = "midi_path"
    augmentation: bool = True
    melody_replications: int = 10
    max_target_length: int = 2048
    max_input_length: int = 1024
    label_smoothing: float = 0.0
    schedule_start_step: int = -1  # -1: the released checkpoint's own global_step (and its Adafactor slots)
    onset_grid_fps: float = 0.0  # 0: timing untouched (upstream); 31.25: the Onsets and Frames grid the release was trained on

    # --- generation ---
    primer_midi: Path | None = None
    primer_seconds: float = 20.0
    melody_midi: Path | None = None
    melody_is_monophonic: bool = False
    decode_length: int = 1024
    num_outputs: int = 1
    temperature: float = 1.0
    top_k: int = -1
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MusicTransformerConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            augmentation=_flag(data.get("augmentation"), True),
            melody_replications=int(data.get("melody_replications", 10)),
            max_target_length=int(data.get("max_target_length", 2048)),
            max_input_length=int(data.get("max_input_length", 1024)),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            schedule_start_step=int(data.get("schedule_start_step", -1)),
            onset_grid_fps=float(data.get("onset_grid_fps", 0.0) or 0.0),
            primer_midi=_coerce_path(data.get("primer_midi"), base_dir=base_dir),
            primer_seconds=float(data.get("primer_seconds", 20.0)),
            melody_midi=_coerce_path(data.get("melody_midi"), base_dir=base_dir),
            melody_is_monophonic=_flag(data.get("melody_is_monophonic"), False),
            decode_length=int(data.get("decode_length", 1024)),
            num_outputs=int(data.get("num_outputs", 1)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", -1)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_music_transformer_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Music Transformer variant; expected one of {', '.join(VARIANTS)}")
    section = config.music_transformer
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Music Transformer training requires dataset.manifest_csv (a column of piano MIDI files)")
    if not 16 <= section.max_target_length <= 8192:
        raise ConfigError("music_transformer.max_target_length must be within [16, 8192]")
    if not 8 <= section.max_input_length <= 8192:
        raise ConfigError("music_transformer.max_input_length must be within [8, 8192]")
    if not 1 <= section.melody_replications <= 100:
        raise ConfigError("music_transformer.melody_replications must be within [1, 100]")
    if not 0.0 <= section.label_smoothing < 1.0:
        raise ConfigError("music_transformer.label_smoothing must be within [0, 1)")
    if section.onset_grid_fps and not 1.0 <= section.onset_grid_fps <= 1000.0:
        raise ConfigError("music_transformer.onset_grid_fps must be 0 (off) or within [1, 1000]")
    if section.schedule_start_step < -1:
        raise ConfigError("music_transformer.schedule_start_step must be >= 0, or -1 to continue from the checkpoint")
    if not 1 <= section.decode_length <= MAX_DECODE:
        raise ConfigError(f"music_transformer.decode_length must be within [1, {MAX_DECODE}]")
    if not 1 <= section.num_outputs <= MAX_OUTPUTS:
        raise ConfigError(f"music_transformer.num_outputs must be within [1, {MAX_OUTPUTS}]")
    if not 0.0 <= section.temperature <= 10.0:
        raise ConfigError("music_transformer.temperature must be within [0, 10]; 0 decodes greedily")
    if section.top_k == 0 or section.top_k < -1:
        raise ConfigError("music_transformer.top_k must be -1 (off) or positive")
    if section.primer_seconds <= 0:
        raise ConfigError("music_transformer.primer_seconds must be positive")
    for key in ("primer_midi", "melody_midi", "soundfont_path"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"music_transformer.{key} does not exist: {value}")
    if config.run_mode == "generate" and config.trainer.model_variant == "piano-transformer-melody" and section.melody_midi is None:
        raise ConfigError("the melody-conditioned Piano Transformer needs music_transformer.melody_midi")
