"""User-supplied PhraseLDM assets and phrase-latent training controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("uncond", "lencond")


@dataclass(slots=True)
class PhraseLDMConfig:
    source_dir: Path | None = None
    model_dir: Path | None = None
    vae_dir: Path | None = None
    tokenizer_dir: Path | None = None
    latent_column: str = "latent_path"
    midi_column: str = "midi_path"
    midi_key_normalized: bool = False
    bars: int = 64
    section_string: str = ""
    inference_steps: int = 1000
    num_outputs: int = 1
    latent_scale: float = 0.7590118646621704
    soundfont_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "PhraseLDMConfig":
        data = payload or {}
        return cls(
            source_dir=_coerce_path(data.get("source_dir"), base_dir=base_dir),
            model_dir=_coerce_path(data.get("model_dir"), base_dir=base_dir),
            vae_dir=_coerce_path(data.get("vae_dir"), base_dir=base_dir),
            tokenizer_dir=_coerce_path(data.get("tokenizer_dir"), base_dir=base_dir),
            latent_column=str(data.get("latent_column", "latent_path")),
            midi_column=str(data.get("midi_column", "midi_path")),
            midi_key_normalized=bool(data.get("midi_key_normalized", False)),
            bars=int(data.get("bars", 64)),
            section_string=str(data.get("section_string", "") or ""),
            inference_steps=int(data.get("inference_steps", 1000)),
            num_outputs=int(data.get("num_outputs", 1)),
            latent_scale=float(data.get("latent_scale", 0.7590118646621704)),
            soundfont_path=_coerce_path(data.get("soundfont_path"), base_dir=base_dir),
        )


def validate_phraseldm_config(config: Any) -> None:
    section = config.phraseldm
    variant = config.trainer.model_variant
    if variant == "seccond":
        raise ConfigError("PhraseLDM seccond is disabled: upstream section token IDs are not reproducible")
    if variant not in VARIANTS:
        raise ConfigError(f"phraseldm supports only {', '.join(VARIANTS)}")
    for key in ("source_dir", "model_dir"):
        value = getattr(section, key)
        if value is None:
            raise ConfigError(f"phraseldm.{key} requires a user-supplied directory")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("PhraseLDM training requires a phrase-latent manifest CSV")
    if config.run_mode != "train":
        for key in ("vae_dir", "tokenizer_dir"):
            value = getattr(section, key)
            if value is None:
                raise ConfigError(f"phraseldm.{key} requires a user-supplied directory")
    if not section.latent_column:
        raise ConfigError("phraseldm.latent_column must not be empty")
    if not section.midi_column or section.midi_column == section.latent_column:
        raise ConfigError("phraseldm.midi_column must differ from latent_column")
    if not 1 <= section.bars <= 128:
        raise ConfigError("phraseldm.bars must be between 1 and 128")
    if not 1 <= section.inference_steps <= 1000:
        raise ConfigError("phraseldm.inference_steps must be between 1 and 1000")
    if not 1 <= section.num_outputs <= 8:
        raise ConfigError("phraseldm.num_outputs must be between 1 and 8")
    if section.latent_scale <= 0:
        raise ConfigError("phraseldm.latent_scale must be positive")
    if section.section_string and variant != "seccond":
        raise ConfigError("phraseldm.section_string is unsupported without a reproducible seccond checkpoint")
    if section.section_string:
        tokens = section.section_string.split()
        allowed_types = set("obAiBxEcXDC")
        if len(tokens) > 30 or any(
            token.count("-") != 1 or token.split("-")[0] not in allowed_types
            or not token.split("-")[1].isdigit() or not 1 <= int(token.split("-")[1]) <= 32
            for token in tokens
        ):
            raise ConfigError("phraseldm.section_string needs at most 30 type-length tokens (e.g. A-8)")
    if section.soundfont_path is not None and not section.soundfont_path.is_file():
        raise ConfigError("phraseldm.soundfont_path does not exist")
