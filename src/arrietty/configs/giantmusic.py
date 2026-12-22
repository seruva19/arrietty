"""Configuration for the Giant Music Transformer.

A 482M multi-instrument MIDI decoder from the same author as Orpheus. Its token stream
is incompatible with Orpheus's in three ways that can still load under the other tokenizer:

* **three tokens per note, not per chord.** Every note carries its own onset delta:
  `[delta, 8*duration+velocity+256, 129*patch+pitch+2304]`. Orpheus shares one delta
  across a chord and multiplies the patch by 128.
* **an intro sequence instead of a start token.** A piece opens
  `[19461, 19330 or 19331, 19332 + first patch]` - start, "are there drums", and the
  first instrument.
* **two checkpoints with the same shape and the opposite note order.** `medium` writes
  duration-and-velocity before patch-and-pitch; `medium-swapped` writes them the other way
  round. Both are 2048 wide, 8 layers, 32 heads, so each loads perfectly under the other's
  tokeniser. The selected variant fixes the token order expected by its weights.

Time is the same 16 ms grid as Orpheus, truncating, with deltas and durations clipped at
255 units (4.08 s).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError

# variant -> whether patch-and-pitch comes before duration-and-velocity
TOKEN_ORDER_SWAPPED = {
    "giantmusic-medium": False,
    "giantmusic-medium-swapped": True,
}
VARIANTS = tuple(TOKEN_ORDER_SWAPPED)

DIM = 2048
DEPTH = 8
HEADS = 32
SEQ_LEN = 8192

# The token map. Ranges are half-open.
DELTA_RANGE = (0, 256)
DURATION_VELOCITY_RANGE = (256, 2304)
PATCH_PITCH_RANGE = (2304, 18945)
OUTRO_TOKEN = 18945
# Upstream's app strips (18944, 19330) from a generation unless an outro was asked for.
AUX_RANGE = (18945, 19330)
DRUMS_ABSENT = 19330
DRUMS_PRESENT = 19331
FIRST_PATCH_BASE = 19332
INTRO_TOKEN = 19461
END_TOKEN = 19462
PAD_TOKEN = 19463
VOCAB_SIZE = PAD_TOKEN + 1

MAX_PRIME_TOKENS = 8190


@dataclass(slots=True)
class GiantMusicConfig:
    midi_column: str = "midi_path"
    train_window: int = 1024

    # --- generation ---
    prime_midi: Path | None = None
    prime_tokens: int = 1024
    generate_tokens: int = 600
    temperature: float = 0.9
    top_p: float = 0.96
    add_outro: bool = False

    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "GiantMusicConfig":
        data = payload or {}
        prime = data.get("prime_midi")
        soundfont = data.get("soundfont_path")
        return cls(
            midi_column=str(data.get("midi_column", "midi_path")),
            train_window=int(data.get("train_window", 1024)),
            prime_midi=(base_dir / str(prime)).resolve() if prime else None,
            prime_tokens=int(data.get("prime_tokens", 1024)),
            generate_tokens=int(data.get("generate_tokens", 600)),
            temperature=float(data.get("temperature", 0.9)),
            top_p=float(data.get("top_p", 0.96)),
            add_outro=bool(data.get("add_outro", False)),
            soundfont_path=(base_dir / str(soundfont)).resolve() if soundfont else None,
        )


def validate_giantmusic_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Giant Music Transformer training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(
            f"Unsupported Giant Music Transformer variant; expected one of {', '.join(VARIANTS)}"
        )
    section = getattr(config, "giantmusic")
    if not 16 <= section.train_window <= SEQ_LEN:
        raise ConfigError(f"giantmusic.train_window must be in [16, {SEQ_LEN}]")
    if not 0 < section.prime_tokens <= MAX_PRIME_TOKENS:
        raise ConfigError(f"giantmusic.prime_tokens must be in (0, {MAX_PRIME_TOKENS}]")
    if not 0 < section.generate_tokens <= SEQ_LEN:
        raise ConfigError(f"giantmusic.generate_tokens must be in (0, {SEQ_LEN}]")
    if section.temperature <= 0:
        raise ConfigError("giantmusic.temperature must be positive")
    if not 0 < section.top_p <= 1:
        raise ConfigError("giantmusic.top_p must be in (0, 1]")
    if section.prime_midi is not None and not Path(section.prime_midi).is_file():
        raise ConfigError(f"Prime MIDI does not exist: {section.prime_midi}")
    if section.soundfont_path is not None and not Path(section.soundfont_path).is_file():
        raise ConfigError(f"Soundfont does not exist: {section.soundfont_path}")
