"""Configuration for SongEcho: a text prompt plus a melody reference -> a cover on Stable Audio Open.

SongEcho conditions a frozen Stable Audio Open 1.0 on the melody of a reference recording through
"instance-adaptive element-wise linear modulation": every cross-attention layer gains four bias-free
projections that turn the melody embedding and the layer's own hidden states into a FiLM scale and
shift. A small melody encoder embeds the top-4 constant-Q bins per stereo channel. Both are trained;
the diffusion transformer, the VAE and the T5 encoder stay frozen.

Implementation details are summarized in `docs/backends/songecho/README.md` and `THIRD_PARTY_NOTICES.md`:

* The processors read `hidden_states_original`, which stock diffusers never passes. Upstream's
  diffusers fork passes the block's un-normalised hidden states after self-attention; Arrietty's
  transformer compat passes the same, to processors that accept it.
* The training step - timestep sampling, v-target, the condition-dropout recipe, the 47.55 s window -
  is line for line MuseControlLite's stereo-melody trainer, which is vendored under MIT. SongEcho's
  own trainer carries no licence and is not vendored; this backend restates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("songecho-base", "songecho-large")
RELEASE_DIRS = {"songecho-base": "SongEcho_base", "songecho-large": "SongEcho_large"}
INITS = ("release", "zero")

SAMPLE_RATE = 44_100
WINDOW_SAMPLES = 2_097_152
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE
LATENT_FRAMES = 1024
MELODY_HOP = 512
MELODY_BINS = 128
MELODY_ROWS = 8

# processor projections as (con_proj in, FiLM width) per variant, read from the released headers
CONDITION_WIDTH = {"songecho-base": 384, "songecho-large": 768}
FILM_WIDTH = {"songecho-base": 256, "songecho-large": 1536}
_DEFAULT_PROMPT = "A vibrant MIDI electronic composition with a hopeful and optimistic vibe."


@dataclass(slots=True)
class SongEchoConfig:
    caption_column: str = "caption"
    audio_column: str = "audio_path"
    init: str = "release"
    condition_dropout: bool = True

    # --- generation ---
    melody_path: Path | None = None
    prompt: str = _DEFAULT_PROMPT
    negative_prompt: str = ""
    guidance_text: float = 7.0
    guidance_control: float = 1.0
    denoise_steps: int = 50
    seconds: float = WINDOW_SECONDS

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "SongEchoConfig":
        data = payload or {}
        return cls(
            caption_column=str(data.get("caption_column", "caption") or "caption"),
            audio_column=str(data.get("audio_column", "audio_path") or "audio_path"),
            init=str(data.get("init", "release")),
            condition_dropout=bool(data.get("condition_dropout", True)),
            melody_path=_coerce_path(data.get("melody_path"), base_dir=base_dir),
            prompt=str(data.get("prompt", _DEFAULT_PROMPT)),
            negative_prompt=str(data.get("negative_prompt", "")),
            guidance_text=float(data.get("guidance_text", 7.0)),
            guidance_control=float(data.get("guidance_control", 1.0)),
            denoise_steps=int(data.get("denoise_steps", 50)),
            seconds=float(data.get("seconds", WINDOW_SECONDS)),
        )


def validate_songecho_config(config: Any) -> None:
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported SongEcho variant; expected one of {', '.join(VARIANTS)}")
    section = config.songecho
    if section.init not in INITS:
        raise ConfigError(f"songecho.init must be one of {', '.join(INITS)}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("SongEcho training requires dataset.manifest_csv")
    if section.melody_path is not None and not Path(section.melody_path).is_file():
        raise ConfigError(f"Melody reference does not exist: {section.melody_path}")
    if section.denoise_steps <= 0:
        raise ConfigError("songecho.denoise_steps must be positive")
    if section.guidance_text < 0 or section.guidance_control < 0:
        raise ConfigError("SongEcho guidance scales must be non-negative")
    if not 1.0 <= section.seconds <= WINDOW_SECONDS + 1e-6:
        raise ConfigError(f"songecho.seconds must be in [1, {WINDOW_SECONDS:.2f}]: the model writes one fixed window")
