"""Configuration for MusicVAE and GrooVAE (Magenta; Roberts et al., ICML 2018; Gillick et al., ICML 2019).

A MusicVAE encodes a 2-bar phrase into a latent vector and decodes latent vectors back into phrases, so it samples new
phrases, reconstructs (re-voices) a given one, and interpolates between two. Two released checkpoints are provisioned:

* `musicvae-cat-mel-2bar-big` (`cat-mel_2bar_big`): monophonic 2-bar melodies, 16th-note grid, MIDI pitches 21..108.
* `groovae-2bar-humanize` (`groovae_2bar_humanize`): 2-bar drum grooves; reads a quantised, constant-velocity pattern
  and writes it back with performed velocities and micro-timing (trained on the Groove MIDI Dataset).

Implementation details (vendor/MusicVAE/UPSTREAM_NOTICE.md):

* The network is `lstm_models.BidirectionalLstmEncoder` + `CategoricalLstmDecoder` / `GrooveLstmDecoder` restated in
  PyTorch and checked against TensorFlow running the unmodified upstream files on the released checkpoints.
* The objective is `base_model._compute_model_loss`: reconstruction summed over steps, mean over the batch, plus
  beta * mean(max(KL - free_bits * ln 2, 0)), beta = (1 - beta_rate^step) * max_beta; scheduled sampling (melody),
  input dropout (groove), TF1 Adam with lr = (lr0 - 1e-5) * 0.9999^step + 1e-5, global-norm clipping to 1.0 with
  gradients zeroed at norm >= 10000 (`music_vae_train.py`).
* `schedule_start_step` sets the step those schedules start from. -1 (default) continues from the released
  checkpoint's own `global_step` (200,000 for the melody model, 3,061 for GrooVAE; recorded in PROVENANCE.json), which
  is what resuming `music_vae_train.py` from the checkpoint does: full KL weight, the melody decoder reading its own
  samples, and the decayed learning rate (about 1e-5 for the melody model). 0 restarts the schedules as a fresh run
  would: KL weight 0 and almost pure teacher forcing at first, learning rate `trainer.learning_rate`.
* `dropout_placement`: `release` (default) trains with the dropout the released checkpoint was trained with (GrooVAE:
  between its decoder layers, the cuDNN code of 2019); `code` uses the pinned code's `DropoutWrapper` on every cell input,
  which is incompatible with stable fine-tuning of the released GrooVAE. The melody model has no dropout either way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("musicvae-cat-mel-2bar-big", "groovae-2bar-humanize")
KINDS = {"musicvae-cat-mel-2bar-big": "melody", "groovae-2bar-humanize": "groove"}
MODES = ("sample", "reconstruct", "interpolate")
DROPOUT_PLACEMENTS = ("release", "code")
MAX_OUTPUTS = 64


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


@dataclass(slots=True)
class MusicVAEConfig:
    midi_column: str = "midi_path"
    transpose_augmentation: bool = True
    schedule_start_step: int = -1  # -1: the released checkpoint's own global_step
    dropout_placement: str = "release"

    # --- generation ---
    mode: str = "sample"
    input_midi: Path | None = None
    input_midi_end: Path | None = None
    num_outputs: int = 4
    interpolation_steps: int = 5
    temperature: float = 0.5
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MusicVAEConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            transpose_augmentation=_flag(data.get("transpose_augmentation"), True),
            schedule_start_step=int(data.get("schedule_start_step", -1)),
            dropout_placement=str(data.get("dropout_placement", "release") or "release").strip().lower(),
            mode=str(data.get("mode", "sample") or "sample").strip().lower(),
            input_midi=_coerce_path(data.get("input_midi"), base_dir=base_dir),
            input_midi_end=_coerce_path(data.get("input_midi_end"), base_dir=base_dir),
            num_outputs=int(data.get("num_outputs", 4)),
            interpolation_steps=int(data.get("interpolation_steps", 5)),
            temperature=float(data.get("temperature", 0.5)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_musicvae_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MusicVAE variant; expected one of {', '.join(VARIANTS)}")
    section = config.musicvae
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MusicVAE training requires dataset.manifest_csv (a column of MIDI files)")
    if section.schedule_start_step < -1:
        raise ConfigError("musicvae.schedule_start_step must be >= 0, or -1 to continue from the checkpoint's global step")
    if section.dropout_placement not in DROPOUT_PLACEMENTS:
        raise ConfigError(f"musicvae.dropout_placement must be one of {', '.join(DROPOUT_PLACEMENTS)}")
    if section.mode not in MODES:
        raise ConfigError(f"musicvae.mode must be one of {', '.join(MODES)}")
    if not 1 <= section.num_outputs <= MAX_OUTPUTS:
        raise ConfigError(f"musicvae.num_outputs must be within [1, {MAX_OUTPUTS}]")
    if not 2 <= section.interpolation_steps <= MAX_OUTPUTS:
        raise ConfigError(f"musicvae.interpolation_steps must be within [2, {MAX_OUTPUTS}] (both endpoints included)")
    if not 0.0 <= section.temperature <= 10.0:
        raise ConfigError("musicvae.temperature must be within [0, 10]; 0 decodes greedily")
    for key in ("input_midi", "input_midi_end", "soundfont_path"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"musicvae.{key} does not exist: {value}")
    if config.run_mode == "generate":
        if section.mode in ("reconstruct", "interpolate") and section.input_midi is None:
            raise ConfigError(f"musicvae.mode {section.mode} needs musicvae.input_midi")
        if section.mode == "interpolate" and section.input_midi_end is None:
            raise ConfigError("musicvae.mode interpolate needs musicvae.input_midi_end")
