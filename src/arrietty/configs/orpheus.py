"""Configuration for the Orpheus Music Transformer.

Long-form, multi-instrumental MIDI: a 479M (medium) or 748M (large) decoder over an
8192-token window, trained on 2.31M MIDIs. It writes multi-instrument arrangements,
up to sixteen channels plus drums, as raw performance events.

Four parts of the contract are pinned here, all read out of upstream's own dataset and
training notebooks rather than its model card.

**Every training sequence starts with the start token 18816.** The dataset maker writes
`[18816]` before the first chord of every piece. This backend follows that training format
and primes unconditioned generation with token 18816.

**Time is a 16-millisecond grid, and gaps longer than about four seconds do not exist.**
`augment_enhanced_score_notes` divides every onset and duration by 16 and *truncates*;
`delta_score_notes` then clips deltas and durations at 255 grid units - 4.08 seconds. A
rest of ten seconds is encoded as 4.08 seconds, silently, and a held chord is cut at the
same length.

**Velocity has eight levels.** `round(velocity / 15) - 1`, decoded as `(level + 1) * 15`.

**Only the opening of a long piece is ever trained on.** Upstream's batcher takes the
first `SEQ_LEN + 1` tokens of each piece and pads the rest - there is no random crop - and
the dataset maker appends the end token 18818 even when it cut the piece at 8192 tokens,
so a long piece teaches "the music ends here" at an arbitrary bar. The outro token 18817 is
placed 64 chords before the true end, and only for pieces longer than 191 chords.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

VARIANTS = ("orpheus-medium", "orpheus-large")

# The released shapes, from upstream's Gradio app and training notebook.
DIM = 2048
ARCHITECTURES = {
    "orpheus-medium": {"depth": 8, "heads": 32},
    "orpheus-large": {"depth": 16, "heads": 16},
}
SEQ_LEN = 8192

# The token map. Ranges are half-open.
DELTA_RANGE = (0, 256)          # onset delta, in 16 ms units
PATCH_PITCH_RANGE = (256, 16768)  # 128 * patch + pitch, patch 128 is drums
DURATION_VELOCITY_RANGE = (16768, 18816)  # 8 * duration + velocity level
START_TOKEN = 18816
OUTRO_TOKEN = 18817
END_TOKEN = 18818
PAD_TOKEN = 18819
VOCAB_SIZE = PAD_TOKEN + 1

# Upstream truncates a prime to its last 6656 tokens so there is room left to generate.
MAX_PRIME_TOKENS = 6656


@dataclass(slots=True)
class OrpheusConfig:
    midi_column: str = "midi_path"
    # Tokens per training example; each window starts at the opening of the piece.
    train_window: int = 1024

    # --- generation ---
    # A MIDI file to continue. Empty starts from the start token alone.
    prime_midi: Path | None = None
    prime_tokens: int = 512
    generate_tokens: int = 1024
    temperature: float = 0.9
    top_p: float = 0.96
    # Append the outro token before generating, so the model writes an ending.
    add_outro: bool = False

    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "OrpheusConfig":
        data = payload or {}
        prime = data.get("prime_midi")
        soundfont = data.get("soundfont_path")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            train_window=int(data.get("train_window", 1024)),
            prime_midi=(base_dir / str(prime)).resolve() if prime else None,
            prime_tokens=int(data.get("prime_tokens", 512)),
            generate_tokens=int(data.get("generate_tokens", 1024)),
            temperature=float(data.get("temperature", 0.9)),
            top_p=float(data.get("top_p", 0.96)),
            add_outro=bool(data.get("add_outro", False)),
            soundfont_path=(base_dir / str(soundfont)).resolve() if soundfont else None,
        )


def validate_orpheus_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Orpheus training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported Orpheus variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "orpheus")

    if not 0 < section.prime_tokens <= MAX_PRIME_TOKENS:
        raise ConfigError(
            f"orpheus.prime_tokens must be in (0, {MAX_PRIME_TOKENS}] - upstream keeps "
            f"the last {MAX_PRIME_TOKENS} so the window has room left to generate"
        )
    if not 0 < section.generate_tokens <= SEQ_LEN:
        raise ConfigError(f"orpheus.generate_tokens must be in (0, {SEQ_LEN}]")
    if section.temperature <= 0:
        raise ConfigError("orpheus.temperature must be positive")
    if not 0 < section.top_p <= 1:
        raise ConfigError("orpheus.top_p must be in (0, 1]")
    if section.prime_midi is not None and not Path(section.prime_midi).is_file():
        raise ConfigError(f"Prime MIDI does not exist: {section.prime_midi}")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"Soundfont does not exist: {section.soundfont_path}")
