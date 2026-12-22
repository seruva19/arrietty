"""Configuration for the Magenta RNN bundles (Performance RNN and Melody RNN; magenta/magenta, archived).

Four released bundles share one network - a stack of LSTM layers over encoded events with a linear output layer, no
attention (`magenta/models/shared/events_rnn_graph.py`) - and differ in the event encoding:

* `performance-rnn-dynamics` (`performance_with_dynamics.mag`): expressive piano performance, 388 events (note-on and
  note-off for 128 pitches, 100 time shifts of 10 ms, 32 velocity bins), 3 x 512 LSTM. Simon & Oore 2017.
* `performance-rnn` (`performance.mag`): the same without velocity events (356), 3 x 512.
* `melody-rnn-basic` (`basic_rnn.mag`): monophonic melodies on a 16th-note grid, one-hot over 36 pitches (MIDI 48-83)
  plus note-off and no-event, 2 x 512.
* `melody-rnn-lookback` (`lookback_rnn.mag`): the same melodies with the lookback encoding (the events one and two bars
  back, a 5-bit metric counter, repeat flags; 121 inputs, 40 classes including "repeat 1/2 bars ago"), 2 x 512.

Polyphony RNN uses the same network but its encoder lives in magenta rather than note_seq; Attention RNN, Drums RNN
and Improv RNN add an attention wrapper; Pianoroll RNN-NADE is a different model. None of them is provisioned here.

Implementation details (vendor/MagentaRNN/UPSTREAM_NOTICE.md):

* The network matches TensorFlow running each bundle's own metagraph on its own checkpoint.
* The objective is `events_rnn_graph`'s: softmax cross-entropy averaged over every unpadded position of the batch;
  `tf.train.AdamOptimizer` at the configured rate (upstream 1e-3), global-norm clipping to the config's `clip_norm`
  (3 for Performance RNN, 5 for Melody RNN; `trainer.max_grad_norm` > 0 replaces it), dropout
  (`output_keep_prob` 1.0 for Performance RNN, 0.5 for Melody RNN) after every layer. Fine-tuning from a bundle is
  upstream's own `--warm_start_bundle_file` path.
* Data follow upstream's dataset pipelines (see `training/magenta_rnn_data.py`); `augmentation` switches Performance
  RNN's stretch (x5) and transposition (x7) copies, which upstream builds for its training split only.
* Generation is `PerformanceRnnSequenceGenerator` / `MelodyRnnSequenceGenerator`: the primer MIDI's first
  `primer_seconds` extended by `generate_seconds`, sampling at `temperature` (beam size 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("performance-rnn-dynamics", "performance-rnn", "melody-rnn-basic", "melody-rnn-lookback")
FAMILIES = {"performance-rnn-dynamics": "performance", "performance-rnn": "performance",
            "melody-rnn-basic": "melody", "melody-rnn-lookback": "melody"}
MAX_OUTPUTS = 16
MAX_SECONDS = 600.0


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


@dataclass(slots=True)
class MagentaRNNConfig:
    midi_column: str = "midi_path"
    augmentation: bool = True

    # --- generation ---
    primer_midi: Path | None = None
    primer_seconds: float = 4.0
    generate_seconds: float = 10.0
    num_outputs: int = 1
    temperature: float = 1.0
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MagentaRNNConfig":
        data = payload or {}
        return cls(
            midi_column=str(data.get("midi_column", "midi_path") or "midi_path"),
            augmentation=_flag(data.get("augmentation"), True),
            primer_midi=_coerce_path(data.get("primer_midi"), base_dir=base_dir),
            primer_seconds=float(data.get("primer_seconds", 4.0)),
            generate_seconds=float(data.get("generate_seconds", 10.0)),
            num_outputs=int(data.get("num_outputs", 1)),
            temperature=float(data.get("temperature", 1.0)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_magenta_rnn_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Magenta RNN variant; expected one of {', '.join(VARIANTS)}")
    section = config.magenta_rnn
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Magenta RNN training requires dataset.manifest_csv (a column of MIDI files)")
    if not 0.0 <= section.primer_seconds <= MAX_SECONDS:
        raise ConfigError(f"magenta_rnn.primer_seconds must be within [0, {MAX_SECONDS:g}]")
    if not 0.0 < section.generate_seconds <= MAX_SECONDS:
        raise ConfigError(f"magenta_rnn.generate_seconds must be within (0, {MAX_SECONDS:g}]")
    if not 1 <= section.num_outputs <= MAX_OUTPUTS:
        raise ConfigError(f"magenta_rnn.num_outputs must be within [1, {MAX_OUTPUTS}]")
    if not 0.0 < section.temperature <= 10.0:
        raise ConfigError("magenta_rnn.temperature must be within (0, 10]")
    for key in ("primer_midi", "soundfont_path"):
        value = getattr(section, key)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"magenta_rnn.{key} does not exist: {value}")
