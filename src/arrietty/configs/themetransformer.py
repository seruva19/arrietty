"""Configuration for Theme Transformer.

The model is given a **theme** - a short MIDI melody - and writes a full piece that
brings that theme back, transformed, in some bars and not in others. No other backend
here is conditioned on a fragment of music that is meant to *recur*: the Anticipatory
Music Transformer infills around what it is given, VampNet resamples masked codes, and
both treat the input as context rather than as material to restate.

Three parts of the contract are pinned here because nothing upstream records them
anywhere except as literals inside scripts.

**The architecture is a positional argument.** The released checkpoint is
`d_model=256, num_encoder_layers=6, xorpattern=[0,0,0,1,1,1]`, while `myLM`'s own
defaults are `d_model=512, xorpattern=[0,1]*3`. The width is caught by a shape error.
The xor pattern is not: every decoder layer is built from the same class, and the
pattern only decides which of them run their attention gate in mutually-exclusive mode,
at forward time. A wrong pattern loads, trains and generates - it just gates the wrong
three layers. See `vendor/ThemeTransformer/UPSTREAM_NOTICE.md`.

**The theme label is a running count, not a flag.** The theme-aligned positional
encoding is driven by `tgt_label`, which is 0 outside a theme region and *increments*
for every token inside one. A boolean mask has the right shape, passes every assertion,
and destroys the alignment the paper is about.

**A training MIDI and an inference theme are different files.** Training needs POP909
structure - tracks named `MELODY`, `BRIDGE`, `PIANO`, plus a `theme info track` whose
notes mark the theme regions, and `midi2REMI` asserts there is exactly one of those. An
inference theme is encoded with `theme_annotations=False` and needs none of it. The same
function, two contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("themetransformer-ep2311",)

# The released shape. See the module docstring for why this is a constant rather than a
# setting: only `d_model` would fail loudly if it were wrong.
D_MODEL = 256
NUM_ENCODER_LAYERS = 6
XOR_PATTERN = (0, 0, 0, 1, 1, 1)

# Upstream's `--max_len`: the decoder's attention window during generation, and the
# sequence length the committed training tensors were cut to.
MAX_LENGTH = 512

# `Vocab` quantises to sixteenth notes (`q_beat = 4`, four subbeats per beat), and the
# tempo tokens cover 17..197 in steps of 3 - the range POP909 actually contains.
SUBBEATS_PER_BAR = 16
TEMPO_RANGE = (17, 196)

# The legacy setting name is retained. Grammar masking precedes sampling, so this
# limits consecutive accepted non-Bar tokens and stops a stalled generation explicitly.
DEFAULT_REJECTION_BUDGET = 1024


@dataclass(slots=True)
class ThemeTransformerConfig:
    midi_column: str = "midi_path"

    # --- generation ---
    # The theme to develop: a MIDI file whose melody track carries the motif.
    theme_midi: Path | None = None
    # The tempo the piece is written at. Upstream reads this from `tempo_dict.json`
    # keyed by the POP909 id parsed out of the theme file's NAME, which means a theme
    # called anything else raises a KeyError. Set it explicitly; 0 means "look the
    # theme's own filename up in the shipped table, and fail with a readable message".
    tempo: int = 0

    bars: int = 32
    temperature: float = 1.2
    top_p: float = 0.9
    rejection_budget: int = DEFAULT_REJECTION_BUDGET

    max_length: int = MAX_LENGTH

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "ThemeTransformerConfig":
        data = payload or {}
        theme = data.get("theme_midi")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            theme_midi=(base_dir / str(theme)).resolve() if theme else None,
            tempo=int(data.get("tempo", 0)),
            bars=int(data.get("bars", 32)),
            temperature=float(data.get("temperature", 1.2)),
            top_p=float(data.get("top_p", 0.9)),
            rejection_budget=int(data.get("rejection_budget", DEFAULT_REJECTION_BUDGET)),
            max_length=int(data.get("max_length", MAX_LENGTH)),
        )


def validate_themetransformer_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Theme Transformer training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported Theme Transformer variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "themetransformer")

    if not 0 < section.max_length <= MAX_LENGTH:
        raise ConfigError(
            f"themetransformer.max_length must be in (0, {MAX_LENGTH}] - the released "
            f"model was trained with a {MAX_LENGTH}-token window"
        )
    if section.bars <= 0:
        raise ConfigError("themetransformer.bars must be positive")
    if section.temperature <= 0:
        raise ConfigError("themetransformer.temperature must be positive")
    if not 0 < section.top_p <= 1:
        raise ConfigError("themetransformer.top_p must be in (0, 1]")
    if section.rejection_budget <= 0:
        raise ConfigError(
            "themetransformer.rejection_budget must be positive: it limits consecutive "
            "non-Bar tokens so generation cannot continue forever without a new bar"
        )
    low, high = TEMPO_RANGE
    if section.tempo and not low <= section.tempo <= high:
        raise ConfigError(
            f"themetransformer.tempo must be 0 (look it up) or in [{low}, {high}] - the "
            f"tempo tokens cover the range POP909 contains, in steps of 3"
        )
    if config.run_mode != "train" and section.theme_midi is None:
        raise ConfigError(
            "Theme Transformer needs a theme to develop: set themetransformer.theme_midi "
            "to a MIDI file whose melody is the motif"
        )
    if section.theme_midi is not None and not Path(section.theme_midi).is_file():
        raise ConfigError(f"Theme MIDI does not exist: {section.theme_midi}")
