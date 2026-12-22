"""Configuration contract for MuLaCover generation and LoRA training.

Targets are exact token files or are produced by the official HeartCodec encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


MODEL_VARIANT = "mulacover-4b"
AUDIO_VOCAB_SIZE = 8197
FRAME_MS = 80
DEFAULT_MAX_AUDIO_LENGTH_MS = 300_000
SOURCE_REVISION = "315d653bc9a4383859525f7c9187ece669cf6fe8"
HEARTCODEC_SOURCE_REVISION = "ba0a7869a8cc44b58514289f34c8403c06e68ab8"
ADAPTER_FORMAT = "arrietty-mulacover-lora-v1"
ADAPTER_TARGETS = ("q_proj", "k_proj", "v_proj", "output_proj")
TOKEN_SOURCES = ("exact", "heartcodec_encoder")
CONDITIONING_SOURCES = ("midi", "reference_audio")


def _text_or_path(value: Any, *, base_dir: Path) -> str:
    """Resolve an existing relative text file without reinterpreting literal text."""

    text = str(value)
    try:
        path = Path(text)
        candidate = path if path.is_absolute() else base_dir / path
        return str(candidate.resolve()) if candidate.is_file() else text
    except OSError:
        return text


@dataclass(slots=True)
class MuLaCoverConfig:
    source_dir: Path | None = None
    checkpoint_root: Path | None = None
    heartcodec_source_dir: Path | None = None
    heartcodec_encoder_dir: Path | None = None
    token_source: str = "exact"
    audio_column: str = "audio_path"
    audio_tokens_column: str = "audio_tokens_path"
    lyrics_column: str = "lyrics"
    tags_column: str = "tags"
    conditioning_source: str = "midi"
    melody_midi_column: str = "melody_midi"
    chord_midi_column: str = "chord_midi"
    drum_midi_column: str = ""
    reference_audio_column: str = "reference_audio"
    max_training_frames: int = 512
    conditioning_mode: str = "reference_audio"
    ref_audio: Path | None = None
    melody_midi: Path | None = None
    chord_midi: Path | None = None
    drum_midi: Path | None = None
    bpm: float | None = None
    lyrics: str = "[Instrumental]"
    tags: str = "topic:[Instrumental]; genre:[ambient]; instrument:[synthesizer]; mood:[calm]"
    symbolic_save_dir: Path | None = None
    output_audio: Path | None = None
    model_device: str | None = None
    codec_device: str | None = None
    qwen_device: str | None = None
    transcriptor_device: str | None = None
    max_audio_length_ms: int = DEFAULT_MAX_AUDIO_LENGTH_MS
    temperature: float = 1.0
    topk: int = 250
    cfg_scale: float = 1.5
    seed: int = 42
    lazy_load: bool = True
    verify_checksums: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "MuLaCoverConfig":
        data = payload or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"Unknown mulacover fields: {', '.join(sorted(unknown))}")
        path_keys = (
            "source_dir", "checkpoint_root", "heartcodec_source_dir", "heartcodec_encoder_dir",
            "ref_audio", "melody_midi",
            "chord_midi", "drum_midi", "symbolic_save_dir", "output_audio",
        )
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir) for key in path_keys}
        bpm = data.get("bpm")
        return cls(
            **paths,
            token_source=str(data.get("token_source", "exact") or ""),
            audio_column=str(data.get("audio_column", "audio_path") or ""),
            audio_tokens_column=str(data.get("audio_tokens_column", "audio_tokens_path") or ""),
            lyrics_column=str(data.get("lyrics_column", "lyrics") or ""),
            tags_column=str(data.get("tags_column", "tags") or ""),
            conditioning_source=str(data.get("conditioning_source", "midi") or ""),
            melody_midi_column=str(data.get("melody_midi_column", "melody_midi") or ""),
            chord_midi_column=str(data.get("chord_midi_column", "chord_midi") or ""),
            drum_midi_column=str(data.get("drum_midi_column", "") or ""),
            reference_audio_column=str(data.get("reference_audio_column", "reference_audio") or ""),
            max_training_frames=int(data.get("max_training_frames", 512)),
            conditioning_mode=str(data.get("conditioning_mode", "reference_audio")),
            bpm=float(bpm) if bpm is not None else None,
            lyrics=_text_or_path(data.get("lyrics", "[Instrumental]"), base_dir=base_dir),
            tags=_text_or_path(data.get(
                "tags",
                "topic:[Instrumental]; genre:[ambient]; instrument:[synthesizer]; mood:[calm]",
            ), base_dir=base_dir),
            model_device=(str(data["model_device"]) if data.get("model_device") else None),
            codec_device=(str(data["codec_device"]) if data.get("codec_device") else None),
            qwen_device=(str(data["qwen_device"]) if data.get("qwen_device") else None),
            transcriptor_device=(str(data["transcriptor_device"]) if data.get("transcriptor_device") else None),
            max_audio_length_ms=int(data.get("max_audio_length_ms", DEFAULT_MAX_AUDIO_LENGTH_MS)),
            temperature=float(data.get("temperature", 1.0)),
            topk=int(data.get("topk", 250)),
            cfg_scale=float(data.get("cfg_scale", 1.5)),
            seed=int(data.get("seed", 42)),
            lazy_load=bool(data.get("lazy_load", True)),
            verify_checksums=bool(data.get("verify_checksums", True)),
        )


def _validate_training(config: Any) -> None:
    section, trainer = config.mulacover, config.trainer
    if config.dataset.manifest_csv is None:
        raise ConfigError("MuLaCover training requires dataset.manifest_csv")
    if section.token_source not in TOKEN_SOURCES:
        raise ConfigError("mulacover.token_source must be exact or heartcodec_encoder")
    if section.conditioning_source not in CONDITIONING_SOURCES:
        raise ConfigError("mulacover.conditioning_source must be midi or reference_audio")
    required = {section.lyrics_column, section.tags_column}
    if section.token_source == "exact":
        required.add(section.audio_tokens_column)
    else:
        required.add(section.audio_column)
        if section.heartcodec_source_dir is None or section.heartcodec_encoder_dir is None:
            raise ConfigError(
                "heartcodec_encoder token source requires mulacover.heartcodec_source_dir and heartcodec_encoder_dir"
            )
    if section.conditioning_source == "midi":
        required.update({section.melody_midi_column, section.chord_midi_column})
        if section.drum_midi_column:
            required.add(section.drum_midi_column)
    else:
        required.add(section.reference_audio_column)
    if any(not column.strip() for column in required):
        raise ConfigError("MuLaCover training manifest column names must not be empty")
    if section.max_training_frames < 2:
        raise ConfigError("mulacover.max_training_frames must be at least 2")
    if trainer.optimizer_type not in {"adamw", "adafactor", "adamw8bit", "muon", "came"}:
        raise ConfigError("Unsupported MuLaCover trainer.optimizer_type")
    if trainer.num_workers != 0:
        raise ConfigError("MuLaCover training currently requires trainer.num_workers=0")
    if trainer.offload_encoder and trainer.offload_encoder_fail_if_unsupported:
        raise ConfigError("MuLaCover training does not implement generic encoder offload")
    if trainer.quantization_mode not in {"none", "int8", "nf4", "convrot8"}:
        raise ConfigError("MuLaCover supports none, int8, nf4, or convrot8 frozen-weight quantization")
    if (trainer.phase_offload_mode != "none" or trainer.precompute_vae_latents):
        raise ConfigError(
            "MuLaCover training does not implement phase offload or VAE-latent precomputation"
        )
    targets = list(config.lora.target_modules)
    if not targets or any(target not in ADAPTER_TARGETS for target in targets):
        raise ConfigError("MuLaCover LoRA targets must be q_proj, k_proj, v_proj, or output_proj")
    if config.lora.bias != "none":
        raise ConfigError(f"{ADAPTER_FORMAT} adapters require lora.bias=none")


def validate_mulacover_config(config: Any) -> None:
    """Validate the pinned generation and reconstructed training contracts."""

    section = config.mulacover
    if config.trainer.model_variant != MODEL_VARIANT:
        raise ConfigError(f"MuLaCover supports only model_variant={MODEL_VARIANT}")
    if section.source_dir is None:
        raise ConfigError("mulacover.source_dir is required")
    if section.checkpoint_root is None:
        raise ConfigError("mulacover.checkpoint_root is required")
    trainer = config.trainer
    if trainer.auto_download_checkpoints:
        raise ConfigError(
            "MuLaCover uses caller-provisioned assets; disable auto_download_checkpoints "
            "and verify the official release checksums"
        )
    if config.run_mode == "train":
        _validate_training(config)
        return
    if section.conditioning_mode not in {"reference_audio", "midi"}:
        raise ConfigError("mulacover.conditioning_mode must be reference_audio or midi")
    if not section.lyrics.strip():
        raise ConfigError("mulacover.lyrics must not be empty")
    if section.conditioning_mode == "reference_audio":
        if section.ref_audio is None:
            raise ConfigError("MuLaCover reference_audio mode requires mulacover.ref_audio")
        if any(value is not None for value in (section.melody_midi, section.chord_midi, section.drum_midi)):
            raise ConfigError("MuLaCover ref_audio and MIDI inputs are mutually exclusive")
    else:
        if section.ref_audio is not None:
            raise ConfigError("MuLaCover MIDI mode must not set mulacover.ref_audio")
        if section.melody_midi is None or section.chord_midi is None:
            raise ConfigError("MuLaCover MIDI mode requires melody_midi and chord_midi")
        if section.bpm is not None:
            raise ConfigError("mulacover.bpm is only used with reference_audio conditioning")
    if section.bpm is not None and (not math.isfinite(section.bpm) or section.bpm <= 0):
        raise ConfigError("mulacover.bpm must be a positive finite number")
    if section.max_audio_length_ms < FRAME_MS:
        raise ConfigError(f"mulacover.max_audio_length_ms must be at least {FRAME_MS}")
    if not math.isfinite(section.temperature) or section.temperature <= 0:
        raise ConfigError("mulacover.temperature must be a positive finite number")
    if not 1 <= section.topk <= AUDIO_VOCAB_SIZE:
        raise ConfigError(f"mulacover.topk must be between 1 and {AUDIO_VOCAB_SIZE}")
    if not math.isfinite(section.cfg_scale) or section.cfg_scale <= 0:
        raise ConfigError("mulacover.cfg_scale must be a positive finite number")
    if trainer.phase_offload_mode != "none":
        raise ConfigError(
            "MuLaCover supports upstream lazy phase loading only; generic phase offload is not implemented"
        )
