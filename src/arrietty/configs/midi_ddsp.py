"""Configuration for MIDI-DDSP (magenta/midi-ddsp): MIDI notes -> note expression controls -> DDSP synthesis -> audio.

"MIDI-DDSP: Detailed Control of Musical Performance via Hierarchical Modeling" (ICLR 2022). Three trained levels over
Magenta's DDSP synthesiser, all in the release trained on URMP's 13 orchestral instruments at 16 kHz:

* Expression Generator: per note (pitch, duration, instrument) -> six note expression controls (volume, volume
  fluctuation, vibrato, brightness, attack, volume peak position), autoregressive over notes.
* Synthesis Generator: controls + notes -> frame-level f0 (sampled autoregressively as deviation from the note),
  amplitude, harmonic distribution and filtered-noise magnitudes, with a per-instrument reverb.
* DDSP Inference: recording + f0 + loudness -> synthesis parameters; it supplies the targets the controls are computed
  from while training.

Implementation details (see vendor/MIDIDDSP/UPSTREAM_NOTICE.md):

* Upstream is TensorFlow. This backend preserves its released tensor and signal contracts in PyTorch and shares DDSP
  signal processing with the `ddsp_timbre` backend.
* Training is `train_midi_ddsp.sh`: `train_synthesis_generator.py` first trains DDSP Inference alone with the
  multi-scale spectral loss (`synth_coder_steps`), then freezes it (and the reverbs) and trains the Synthesis Generator
  with f0 cross-entropy + spectral loss on its audio + a multi-scale GAN (least squares, feature matching x 10); Adam
  3e-4 decayed 0.99 every 1000 steps, gradients clipped to global norm 2.5, batch 16 of 4 s windows. Then
  `train_expression_generator.py` fits the Expression Generator to the controls the fine-tuned model extracts from the
  training pieces (MSE, Adam 1e-4 with the same decay, clip 1.0, transposition and time-stretch augmentation). A
  fine-tune restores the release's weights (`--restore_path`); the checkpoints carry no optimizer or discriminator state,
  so both start fresh, as upstream's do.
* Training data upstream is URMP's preprocessed records; here recordings of one monophonic instrument with aligned MIDI
  are turned into the required arrays (CREPE f0, URMP-compatible loudness, and notes at 250 frames/s).
* ``trainer.resume_from`` accepts an Arrietty MIDI-DDSP training checkpoint. It strictly restores the Synthesis,
  Expression and Discriminator models, all optimizer slots and iterations, RNG state, and main/expression phase
  progress. Resume uses the same device type and requires byte-identical converted release files, provenance, resolved
  manifest content, ordered audio/MIDI inputs, plus matching seed and phase configuration. The transient per-run
  ``dataset.resolved.csv`` pathname is excluded; its bytes and every resolved row remain bound. Checkpoints are
  JSON-bound safetensors only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("urmp",)
INSTRUMENTS = ("violin", "viola", "cello", "double bass", "flute", "oboe", "clarinet", "saxophone", "bassoon", "trumpet",
               "horn", "trombone", "tuba")
SAMPLE_RATE, FRAME_RATE = 16_000, 250
LEARNING_RATE, BATCH_SIZE, GRAD_CLIP_NORM = 3e-4, 16, 2.5
LR_DECAY_STEPS, LR_DECAY_RATE = 1000, 0.99
DISC_LEARNING_RATE = 1e-4
EXPRESSION_LEARNING_RATE, EXPRESSION_BATCH, EXPRESSION_CLIP = 1e-4, 256, 1.0
SAMPLING = ("top_p", "argmax")


@dataclass(slots=True)
class MidiDDSPConfig:
    audio_column: str = "audio_path"
    midi_column: str = "midi_path"
    instrument_column: str = "instrument"
    instrument: str = "violin"
    hop_seconds: float = 1.0
    synth_coder_steps: int = 5000
    use_gan: bool = True
    expression_steps: int = 5000
    expression_batch_size: int = EXPRESSION_BATCH

    # --- generation ---
    midi_path: Path | None = None
    track: int = -1
    render_instrument: str = "violin"
    pitch_offset: int = 0
    speed_rate: float = 1.0
    sampling: str = "top_p"

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MidiDDSPConfig":
        data = payload or {}
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            instrument_column=str(data.get("instrument_column", "instrument") or "instrument"),
            instrument=str(data.get("instrument", "violin") or "violin"),
            hop_seconds=float(data.get("hop_seconds", 1.0)),
            synth_coder_steps=int(data.get("synth_coder_steps", 5000)),
            use_gan=bool(data.get("use_gan", True)),
            expression_steps=int(data.get("expression_steps", 5000)),
            expression_batch_size=int(data.get("expression_batch_size", EXPRESSION_BATCH)),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            track=int(data.get("track", -1)),
            render_instrument=str(data.get("render_instrument", "violin") or "violin"),
            pitch_offset=int(data.get("pitch_offset", 0)),
            speed_rate=float(data.get("speed_rate", 1.0)),
            sampling=str(data.get("sampling", "top_p") or "top_p"),
        )


def validate_midi_ddsp_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MIDI-DDSP variant; expected one of {', '.join(VARIANTS)}")
    section = config.midi_ddsp
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("MIDI-DDSP training requires dataset.manifest_csv (recordings with aligned MIDI)")
    if section.instrument not in INSTRUMENTS:
        raise ConfigError(f"midi_ddsp.instrument must be one of the 13 URMP instruments: {', '.join(INSTRUMENTS)}")
    if section.render_instrument not in INSTRUMENTS:
        raise ConfigError(f"midi_ddsp.render_instrument must be one of the 13 URMP instruments: {', '.join(INSTRUMENTS)}")
    if not (0.004 <= section.hop_seconds <= 4.0 and abs(section.hop_seconds * FRAME_RATE - round(section.hop_seconds * FRAME_RATE)) < 1e-9):
        raise ConfigError("midi_ddsp.hop_seconds must be whole 4 ms frames between 0.004 and 4 s")
    if section.synth_coder_steps < 0 or section.expression_steps < 0 or section.expression_batch_size < 1:
        raise ConfigError("midi_ddsp.synth_coder_steps and expression_steps must be >= 0, expression_batch_size >= 1")
    if not -24 <= section.pitch_offset <= 24:
        raise ConfigError("midi_ddsp.pitch_offset is in semitones and must be within [-24, 24]")
    if not 0.25 <= section.speed_rate <= 4.0:
        raise ConfigError("midi_ddsp.speed_rate must be within [0.25, 4]")
    if section.sampling not in SAMPLING:
        raise ConfigError(f"midi_ddsp.sampling must be one of {', '.join(SAMPLING)}")
    if config.trainer.precision not in ("fp32", "no"):
        raise ConfigError("MIDI-DDSP trains in float32, as upstream does: set trainer.precision to fp32")
    if section.midi_path is not None and not Path(section.midi_path).is_file():
        raise ConfigError(f"midi_ddsp.midi_path does not exist: {section.midi_path}")
