"""Configuration for DDSP-Piano (lrenault/ddsp-piano): polyphonic piano synthesis from MIDI with differentiable DSP.

DDSP-Piano ("DDSP-Piano: A Neural Sound Synthesizer Informed by Instrument Knowledge", JAES 2023) renders a piano
performance from MIDI. The MIDI becomes a 16-voice conditioning signal (active pitch and onset velocity per voice, the
four pedal controllers, a piano model id out of the ten MAESTRO years); a context network and a per-voice network set a
128-partial inharmonic additive synthesiser (partial frequencies from a fixed parametric tuning model), a 96-band
filtered-noise synthesiser and a feedback-delay-network reverb per piano model, at 24 kHz. Fine-tuning on aligned
recordings and MIDI of another piano teaches it that instrument and room; generation renders any piano MIDI file.

Implementation details (see vendor/DDSPPiano/UPSTREAM_NOTICE.md):

* Upstream is TensorFlow (built on magenta/ddsp 3.7.0). The model is restated in PyTorch, reusing the DDSP signal
  processing of the `ddsp_timbre` backend while preserving the released tensor and signal contracts.
* The release is `ddsp_piano/model_weights/v2/ckpt-225000` with `configs/maestro-v2.gin`, the inference script's
  defaults. Its checkpoint carries the legacy Keras Adam slots of the 96 variables upstream's first training phase trains
  (context network, per-voice network, reverb embeddings; the tuning model and note release are frozen).
* Objective and optimiser are `train_single_phase.py`'s: multi-scale spectral loss (L1 of magnitudes and log magnitudes,
  FFT sizes 2048 ... 64) between each 3 s segment and the synthesiser output; Adam at 1e-3 decayed by 0.98 every 10k
  steps of the restored iteration count, gradients clipped to global norm 3, batch 6, float32.
* Data follow upstream's pipeline: note_seq's MIDI reading with sustain applied, a 250 frames/s pianoroll reduced to 16
  voices by `MIDIRoll2Conditioning`, pedals CC64-67, audio through pydub's mono mix and resampler, 3 s segments every
  1.5 s, segments with more than 16 simultaneous notes dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("v2",)

SAMPLE_RATE = 24_000
FRAME_RATE = 250
N_SYNTHS = 16
N_PIANO_MODELS = 10
# `dataset_from_csv(split='train')`: the sorted MAESTRO v3 years are the piano model ids 0-9.
MAESTRO_YEARS = (2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018)
SEGMENT_SECONDS, SEGMENT_OVERLAP = 3.0, 0.5
LEARNING_RATE, BATCH_SIZE, GRAD_CLIP_NORM = 1e-3, 6, 3.0
LR_DECAY_STEPS, LR_DECAY_RATE = 10_000, 0.98
WARM_UP_SECONDS = 0.5
DEFAULT_PIANO_MODEL = 9  # synthesize_midi_file.py --piano_type default (MAESTRO 2018)


@dataclass(slots=True)
class DDSPPianoConfig:
    audio_column: str = "audio_path"
    midi_column: str = "midi_path"
    piano_model: int = DEFAULT_PIANO_MODEL
    segment_seconds: float = SEGMENT_SECONDS
    segment_overlap: float = SEGMENT_OVERLAP
    resume_optimizer: bool = True

    # --- generation ---
    midi_path: Path | None = None
    warm_up_seconds: float = WARM_UP_SECONDS
    max_seconds: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DDSPPianoConfig":
        data = payload or {}
        max_seconds = data.get("max_seconds")
        return cls(
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            piano_model=int(data.get("piano_model", DEFAULT_PIANO_MODEL)),
            segment_seconds=float(data.get("segment_seconds", SEGMENT_SECONDS)),
            segment_overlap=float(data.get("segment_overlap", SEGMENT_OVERLAP)),
            resume_optimizer=bool(data.get("resume_optimizer", True)),
            midi_path=_coerce_path(data.get("midi_path"), base_dir=base_dir),
            warm_up_seconds=float(data.get("warm_up_seconds", WARM_UP_SECONDS)),
            max_seconds=None if max_seconds in (None, "", 0) else float(max_seconds),
        )


def _whole_frames(seconds: float) -> bool:
    return abs(seconds * FRAME_RATE - round(seconds * FRAME_RATE)) < 1e-9


def validate_ddsp_piano_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported DDSP-Piano variant; expected one of {', '.join(VARIANTS)}")
    section = config.ddsp_piano
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("DDSP-Piano training requires dataset.manifest_csv (aligned audio_path and midi_path)")
    if not 0 <= section.piano_model < N_PIANO_MODELS:
        raise ConfigError(f"ddsp_piano.piano_model is a MAESTRO year index and must be 0-{N_PIANO_MODELS - 1}")
    if not (1.0 <= section.segment_seconds <= 30.0 and _whole_frames(section.segment_seconds)):
        raise ConfigError("ddsp_piano.segment_seconds must be 1-30 s in whole 4 ms frames (upstream trains on 3 s)")
    if not 0.0 <= section.segment_overlap < 1.0:
        raise ConfigError("ddsp_piano.segment_overlap must be in [0, 1) (upstream uses 0.5)")
    if not (0.0 <= section.warm_up_seconds <= 5.0 and _whole_frames(section.warm_up_seconds)):
        raise ConfigError("ddsp_piano.warm_up_seconds must be 0-5 s in whole 4 ms frames")
    if section.max_seconds is not None and not section.max_seconds > 0:
        raise ConfigError("ddsp_piano.max_seconds must be positive when set")
    if config.trainer.precision not in ("fp32", "no"):
        raise ConfigError("DDSP-Piano trains in float32, as upstream does: set trainer.precision to fp32")
    if section.midi_path is not None and not Path(section.midi_path).is_file():
        raise ConfigError(f"ddsp_piano.midi_path does not exist: {section.midi_path}")
