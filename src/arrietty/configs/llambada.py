"""Configuration for Llambada: vocal track + text prompt -> accompaniment.

A MusicLM-style two-stage language model. The semantic stage writes accompaniment MERT
tokens conditioned on the vocal's MERT tokens and a CLAP embedding quantised to 12 codes;
the coarse stage writes EnCodec tokens (3 quantizers at 75 Hz) conditioned on those semantic
tokens and the vocal's EnCodec tokens. Upstream trains the stages separately, so a run
adapts one stage.

Runtime contracts (see vendor/Llambada/UPSTREAM_NOTICE.md):

* MERT-v0 at 16 kHz uses a 320-sample hop, so the semantic rate is 50 tokens per second;
  generation uses that rate rather than the stale 75 Hz value in the shipped config.
* Upstream feeds MERT zero-mean unit-variance audio through an int16 round trip that clamps
  to [-1, 1] in both training and inference. The backend reproduces this clamp.
* The CLAP conditioning used in training is not recorded upstream: its trainer is inherited
  from open-musiclm and does not match the stage signatures. `clap_source` selects either
  caption text or the accompaniment's own audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("llambada-v0.1",)
STAGES = ("semantic", "coarse")
CLAP_SOURCES = ("text", "accompaniment_audio")

WINDOW_SECONDS = 10.0
SEMANTIC_HZ = 50
COARSE_HZ = 75
MERT_SAMPLE_RATE = 16_000
ENCODEC_SAMPLE_RATE = 24_000
CLAP_SAMPLE_RATE = 48_000
CODEBOOK_SIZE = 1024
NUM_COARSE_QUANTIZERS = 3
NUM_CLAP_QUANTIZERS = 12
MERT_EMBED_LAYER = 7
MERT_HOP = 320

# (dim, depth, heads) as builder.py constructs them from the shipped configs.
SEMANTIC_ARCHITECTURE = (768, 16, 16)
COARSE_ARCHITECTURE = (1024, 6, 8)


@dataclass(slots=True)
class LlambadaConfig:
    vocal_column: str = "vocal_path"
    accompaniment_column: str = "audio_path"
    caption_column: str = "caption"
    stage: str = "semantic"
    clap_source: str = "text"
    window_seconds: float = WINDOW_SECONDS

    # --- generation ---
    vocal_path: Path | None = None
    caption: str = "This song is playing with drum and guitar"
    seconds: float = 10.0
    semantic_temperature: float = 0.95
    semantic_filter_thres: float = 0.9
    coarse_temperature: float = 0.95
    coarse_filter_thres: float = 0.9
    mix_vocal: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "LlambadaConfig":
        data = payload or {}
        return cls(
            vocal_column=str(data.get("vocal_column", "vocal_path") or "vocal_path"),
            accompaniment_column=str(data.get("accompaniment_column", "audio_path") or "audio_path"),
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            stage=str(data.get("stage", "semantic")),
            clap_source=str(data.get("clap_source", "text")),
            window_seconds=float(data.get("window_seconds", WINDOW_SECONDS)),
            vocal_path=_coerce_path(data.get("vocal_path"), base_dir=base_dir),
            caption=str(data.get("caption", "This song is playing with drum and guitar")),
            seconds=float(data.get("seconds", 10.0)),
            semantic_temperature=float(data.get("semantic_temperature", 0.95)),
            semantic_filter_thres=float(data.get("semantic_filter_thres", 0.9)),
            coarse_temperature=float(data.get("coarse_temperature", 0.95)),
            coarse_filter_thres=float(data.get("coarse_filter_thres", 0.9)),
            mix_vocal=bool(data.get("mix_vocal", True)),
        )


def validate_llambada_config(config: Any) -> None:
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("Llambada training requires dataset.manifest_csv")
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported Llambada variant; expected one of {', '.join(VARIANTS)}")
    section = config.llambada
    if section.stage not in STAGES:
        raise ConfigError(f"llambada.stage must be one of {', '.join(STAGES)}")
    if section.clap_source not in CLAP_SOURCES:
        raise ConfigError(f"llambada.clap_source must be one of {', '.join(CLAP_SOURCES)}")
    if not 1.0 <= section.window_seconds <= WINDOW_SECONDS:
        raise ConfigError(f"llambada.window_seconds must be in [1, {WINDOW_SECONDS:g}]: the model was trained on 10 s windows")
    if not 1.0 <= section.seconds <= WINDOW_SECONDS:
        raise ConfigError(f"llambada.seconds must be in [1, {WINDOW_SECONDS:g}]")
    for name in ("semantic_filter_thres", "coarse_filter_thres"):
        if not 0.0 <= getattr(section, name) < 1.0:
            raise ConfigError(f"llambada.{name} is the fraction of logits discarded and must be in [0, 1)")
    if section.semantic_temperature <= 0 or section.coarse_temperature <= 0:
        raise ConfigError("Llambada temperatures must be positive")
    if section.vocal_path is not None and not Path(section.vocal_path).is_file():
        raise ConfigError(f"Vocal track does not exist: {section.vocal_path}")
