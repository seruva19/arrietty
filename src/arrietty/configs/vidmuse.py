"""Configuration for the official VidMuse video-to-music release."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("vidmuse",)
RELEASE_TOKEN_RATE = 50.0


@dataclass(slots=True)
class VidMuseConfig:
    video_column: str = "video_path"
    video_path: Path | None = None
    audiocraft_vendor: Path | None = None
    fps: int = 2
    window_seconds: float = 30.0
    # The released demo/inference path uses 32; upstream training config used 64.
    global_frames: int = 32
    adaptation_scope: str = "decoder_lstm"
    extend_stride_seconds: float = 29.5
    duration_seconds: float = 30.0
    temperature: float = 1.0
    top_k: int = 250
    top_p: float = 0.0
    guidance_scale: float = 3.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path | None = None) -> "VidMuseConfig":
        data = payload or {}
        root = base_dir or Path.cwd()
        return cls(
            video_column=str(data.get("video_column", "video_path") or "video_path"),
            video_path=_coerce_path(data.get("video_path"), base_dir=root),
            audiocraft_vendor=_coerce_path(data.get("audiocraft_vendor"), base_dir=root),
            fps=int(data.get("fps", 2)),
            window_seconds=float(data.get("window_seconds", 30.0)),
            global_frames=int(data.get("global_frames", 32)),
            adaptation_scope=str(data.get("adaptation_scope", "decoder_lstm")),
            extend_stride_seconds=float(data.get("extend_stride_seconds", 29.5)),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            temperature=float(data.get("temperature", 1.0)),
            top_k=int(data.get("top_k", 250)),
            top_p=float(data.get("top_p", 0.0)),
            guidance_scale=float(data.get("guidance_scale", 3.0)),
        )


def validate_vidmuse_config(config: Any) -> None:
    section = config.vidmuse
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError("VidMuse model_variant must be vidmuse")
    if config.trainer.vendor_repo is None or section.audiocraft_vendor is None:
        raise ConfigError("VidMuse requires its reviewed source subset and the bundled AudioCraft source")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("VidMuse training requires dataset.manifest_csv with audio_path and video_path")
    if config.run_mode == "generate" and section.video_path is None:
        raise ConfigError("VidMuse generation requires vidmuse.video_path")
    if config.run_mode == "generate" and not section.video_path.is_file():
        raise ConfigError(f"VidMuse video_path does not exist: {section.video_path}")
    if section.fps != 2 or section.window_seconds != 30.0:
        raise ConfigError("The released VidMuse model requires 30-second local windows sampled at 2 fps")
    if not 1 <= section.global_frames <= 256:
        raise ConfigError("vidmuse.global_frames must be within [1, 256]")
    if section.adaptation_scope not in {"decoder", "decoder_lstm"}:
        raise ConfigError("vidmuse.adaptation_scope must be decoder or decoder_lstm")
    if config.trainer.precompute_conditioning_embeddings and section.adaptation_scope != "decoder":
        raise ConfigError("VidMuse can precompute visual embeddings only for decoder-only LoRA; LST/fusion must remain trainable")
    if not math.isfinite(section.extend_stride_seconds) or not 1 / RELEASE_TOKEN_RATE <= section.extend_stride_seconds < section.window_seconds:
        raise ConfigError("vidmuse.extend_stride_seconds must be at least 0.02 seconds and shorter than the 30-second window")
    if not math.isfinite(section.duration_seconds) or section.duration_seconds <= 0 or section.temperature <= 0 or section.top_k < 0:
        raise ConfigError("VidMuse duration and temperature must be positive and top_k non-negative")
    if not 0 <= section.top_p <= 1 or section.guidance_scale <= 0:
        raise ConfigError("VidMuse top_p must be within [0, 1] and guidance_scale positive")
