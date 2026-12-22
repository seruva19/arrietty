from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("musemorphose-base",)

# Attribute classes are bar-level bins, computed from the score itself by the
# thresholds the released model was trained against. Both scales are 0-7.
ATTRIBUTE_CLASSES = 8


@dataclass(slots=True)
class MuseMorphoseConfig:
    # Each manifest row points at one REMI piece: a pickle holding (bar_positions,
    # events), the format the published REMI-pop-1.7K dataset ships.
    remi_column: str = "remi_path"
    vocab_path: Path | None = None
    max_bars: int = 16
    enc_seqlen: int = 128
    dec_seqlen: int = 1280

    # Beta-VAE schedule. MuseMorphose is a VAE, not a plain LM: without KL annealing
    # the latent collapses and the model degenerates into an unconditional decoder,
    # which looks like a healthy falling loss.
    kl_max_beta: float = 0.01
    kl_cycle_steps: int = 8000
    no_kl_steps: int = 2000
    free_bit_lambda: float = 0.25
    constant_kl: bool = False

    # Generation. Both attributes are bar-level classes in 0..7; -1 keeps the value
    # derived from the source piece, which is what plain reconstruction does.
    rhythm_class: int = -1
    polyphony_class: int = -1
    temperature: float = 1.2
    top_p: float = 0.9
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MuseMorphoseConfig":
        data = payload or {}
        return cls(
            remi_column=str(data.get("remi_column", "remi_path") or "remi_path"),
            vocab_path=_coerce_path(data.get("vocab_path"), base_dir=base_dir),
            max_bars=int(data.get("max_bars", 16)),
            enc_seqlen=int(data.get("enc_seqlen", 128)),
            dec_seqlen=int(data.get("dec_seqlen", 1280)),
            kl_max_beta=float(data.get("kl_max_beta", 0.01)),
            kl_cycle_steps=int(data.get("kl_cycle_steps", 8000)),
            no_kl_steps=int(data.get("no_kl_steps", 2000)),
            free_bit_lambda=float(data.get("free_bit_lambda", 0.25)),
            constant_kl=bool(data.get("constant_kl", False)),
            rhythm_class=int(data.get("rhythm_class", -1)),
            polyphony_class=int(data.get("polyphony_class", -1)),
            temperature=float(data.get("temperature", 1.2)),
            top_p=float(data.get("top_p", 0.9)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_musemorphose_config(config: Any) -> None:
    if config.dataset.manifest_csv is None:
        raise ConfigError("MuseMorphose requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported MuseMorphose model variant; expected one of {', '.join(VARIANTS)}")
    section = config.musemorphose
    if not section.remi_column:
        raise ConfigError("MuseMorphose requires a REMI path column name")
    if section.max_bars < 1 or section.enc_seqlen < 16 or section.dec_seqlen < 64:
        raise ConfigError("MuseMorphose sequence limits are too small to hold a bar")
    if section.kl_max_beta < 0 or section.free_bit_lambda < 0:
        raise ConfigError("MuseMorphose KL controls must be non-negative")
    if section.kl_cycle_steps <= 0 or section.no_kl_steps < 0:
        raise ConfigError("MuseMorphose KL schedule steps are invalid")
    for name, value in (("rhythm_class", section.rhythm_class), ("polyphony_class", section.polyphony_class)):
        if value != -1 and not 0 <= value < ATTRIBUTE_CLASSES:
            raise ConfigError(
                f"musemorphose.{name} must be -1 (keep the source value) or 0..{ATTRIBUTE_CLASSES - 1}"
            )
    if not 0 < section.top_p <= 1 or section.temperature <= 0:
        raise ConfigError("MuseMorphose sampling controls are invalid")
