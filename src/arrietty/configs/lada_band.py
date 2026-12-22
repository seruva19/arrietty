"""Configuration for the released LaDA-Band 1B vocal-to-accompaniment model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANTS = ("lada-band-1b",)
SAMPLE_RATE = 48_000
TOKEN_RATE = 25.0
VOCAB_SIZE = 16_384
VOC_PAD = 16_384
ACC_MASK = 16_384
ACC_PAD = 16_385


@dataclass(slots=True)
class LadaBandConfig:
    adapter_kind: str = "legacy_lora"
    moa_rank: int = 4
    moa_num_experts: int = 2
    moa_alpha: float = 8.0
    moa_dropout: float = 0.05
    moa_router_temperature: float = 1.0
    moa_target_modules: str = "q_proj,v_proj,o_proj"
    moa_last_n_layers: int = 0
    moa_layers: tuple[int, ...] = ()
    objective_preset: str = "legacy"
    vocal_column: str = "vocal_path"
    accompaniment_column: str = "accompaniment_path"
    vocal_tokens_column: str = "vocal_tokens_path"
    accompaniment_tokens_column: str = "accompaniment_tokens_path"
    text_embedding_column: str = "text_embedding_path"
    reference_embedding_column: str = "reference_embedding_path"
    vocal_path: Path | None = None
    vocal_tokens_path: Path | None = None
    text_embedding_path: Path | None = None
    reference_embedding_path: Path | None = None
    duration_seconds: float = 30.0
    sampling_steps: int = 60
    top_k: int = 100
    top_p: float = 0.9
    temperature: float = 1.0
    mask_temperature: float = 10.5
    rtd_weight: float = 0.2
    condition_dropout: float = 0.5
    prefix_order: str = "release"
    write_tokens: bool = True
    codec_component_root: Path | None = None
    output_mode: str = "audio"
    preprocess_preset: str = "none"
    preprocess_seed: int = 0
    decoder_seed: int = 0
    decoder_steps: int = 25

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "LadaBandConfig":
        data = payload or {}
        raw_moa_layers = data.get("moa_layers", ())
        if isinstance(raw_moa_layers, str):
            raw_moa_layers = [item.strip() for item in raw_moa_layers.split(",") if item.strip()]
        return cls(
            adapter_kind=str(data.get("adapter_kind", "legacy_lora") or "legacy_lora").lower(),
            moa_rank=int(data.get("moa_rank", 4)),
            moa_num_experts=int(data.get("moa_num_experts", 2)),
            moa_alpha=float(data.get("moa_alpha", 8.0)),
            moa_dropout=float(data.get("moa_dropout", 0.05)),
            moa_router_temperature=float(data.get("moa_router_temperature", 1.0)),
            moa_target_modules=str(data.get("moa_target_modules", "q_proj,v_proj,o_proj") or ""),
            moa_last_n_layers=int(data.get("moa_last_n_layers", 0)),
            moa_layers=tuple(int(item) for item in (raw_moa_layers or ())),
            objective_preset=str(
                data.get("objective_preset", data.get("recipe", data.get("preset", "legacy"))) or "legacy"
            ).lower(),
            vocal_column=str(data.get("vocal_column", "vocal_path") or "vocal_path"),
            accompaniment_column=str(data.get("accompaniment_column", "accompaniment_path") or "accompaniment_path"),
            vocal_tokens_column=str(data.get("vocal_tokens_column", "vocal_tokens_path") or "vocal_tokens_path"),
            accompaniment_tokens_column=str(data.get("accompaniment_tokens_column", "accompaniment_tokens_path") or "accompaniment_tokens_path"),
            text_embedding_column=str(data.get("text_embedding_column", "text_embedding_path") or ""),
            reference_embedding_column=str(data.get("reference_embedding_column", "reference_embedding_path") or ""),
            vocal_path=_coerce_path(data.get("vocal_path"), base_dir=base_dir),
            vocal_tokens_path=_coerce_path(data.get("vocal_tokens_path"), base_dir=base_dir),
            text_embedding_path=_coerce_path(data.get("text_embedding_path"), base_dir=base_dir),
            reference_embedding_path=_coerce_path(data.get("reference_embedding_path"), base_dir=base_dir),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            sampling_steps=int(data.get("sampling_steps", 60)),
            top_k=int(data.get("top_k", 100)),
            top_p=float(data.get("top_p", 0.9)),
            temperature=float(data.get("temperature", 1.0)),
            mask_temperature=float(data.get("mask_temperature", 10.5)),
            rtd_weight=float(data.get("rtd_weight", 0.2)),
            condition_dropout=float(data.get("condition_dropout", 0.5)),
            prefix_order=str(data.get("prefix_order", "release") or "release"),
            write_tokens=bool(data.get("write_tokens", True)),
            codec_component_root=_coerce_path(data.get("codec_component_root"), base_dir=base_dir),
            output_mode=str(data.get("output_mode", "audio")).lower(),
            preprocess_preset=str(data.get("preprocess_preset", "none")).lower(),
            preprocess_seed=int(data.get("preprocess_seed", 0)),
            decoder_seed=int(data.get("decoder_seed", 0)),
            decoder_steps=int(data.get("decoder_steps", 25)),
        )


def validate_lada_band_config(config: Any) -> None:
    section = config.lada_band
    if config.trainer.model_variant not in VARIANTS:
        raise ConfigError(f"Unsupported LaDA-Band variant; expected one of {', '.join(VARIANTS)}")
    if config.run_mode == "train" and config.dataset.manifest_csv is None:
        raise ConfigError("LaDA-Band training requires dataset.manifest_csv with paired vocal and accompaniment tokens or audio")
    if not 1.0 <= section.duration_seconds <= 184.32:
        raise ConfigError("lada_band.duration_seconds must be within [1, 184.32]")
    if not 1 <= section.sampling_steps <= 1000:
        raise ConfigError("lada_band.sampling_steps must be within [1, 1000]")
    if section.top_k < 0 or not 0 < section.top_p <= 1 or section.temperature <= 0 or section.mask_temperature < 0:
        raise ConfigError("LaDA-Band sampling requires top_k >= 0, top_p in (0, 1], temperature > 0 and mask_temperature >= 0")
    if section.rtd_weight < 0:
        raise ConfigError("lada_band.rtd_weight must be non-negative")
    if section.objective_preset not in {"legacy", "official"}:
        raise ConfigError("lada_band.objective_preset must be legacy or official")
    if section.adapter_kind not in {"legacy_lora", "moa"}:
        raise ConfigError("lada_band.adapter_kind must be legacy_lora or moa")
    if section.adapter_kind == "moa" and section.objective_preset != "official":
        raise ConfigError("lada_band.adapter_kind=moa requires objective_preset=official")
    if not 1 <= section.moa_rank <= 1024:
        raise ConfigError("lada_band.moa_rank must be within [1, 1024]")
    if not 1 <= section.moa_num_experts <= 64:
        raise ConfigError("lada_band.moa_num_experts must be within [1, 64]")
    if section.moa_alpha <= 0 or not 0 <= section.moa_dropout < 1 or section.moa_router_temperature <= 0:
        raise ConfigError("LaDA-Band MoA requires alpha > 0, dropout in [0, 1), and router_temperature > 0")
    targets = [item.strip() for item in section.moa_target_modules.split(",") if item.strip()]
    allowed_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if not targets or len(set(targets)) != len(targets) or set(targets) - allowed_targets:
        raise ConfigError("lada_band.moa_target_modules must list unique supported projections")
    if not 0 <= section.moa_last_n_layers <= 16:
        raise ConfigError("lada_band.moa_last_n_layers must be in [0, 16] (0 selects all layers)")
    if any(not 0 <= layer < 16 for layer in section.moa_layers) or len(set(section.moa_layers)) != len(section.moa_layers):
        raise ConfigError("lada_band.moa_layers must contain unique layer indices in [0, 15]")
    if section.moa_last_n_layers and section.moa_layers:
        raise ConfigError("Set only one of lada_band.moa_last_n_layers and lada_band.moa_layers")
    if not 0 <= section.condition_dropout <= 1:
        raise ConfigError("lada_band.condition_dropout must be within [0, 1]")
    if section.prefix_order not in {"release", "training"}:
        raise ConfigError("lada_band.prefix_order must be release or training")
    for name in ("vocal_path", "vocal_tokens_path", "text_embedding_path", "reference_embedding_path"):
        value = getattr(section, name)
        if value is not None and not Path(value).is_file():
            raise ConfigError(f"lada_band.{name} does not exist: {value}")
    if section.output_mode not in {"audio", "tokens"}:
        raise ConfigError("lada_band.output_mode must be audio or tokens")
    if section.preprocess_preset not in {"none", "s1", "s2"}:
        raise ConfigError("lada_band.preprocess_preset must be none, s1 or s2")
    if section.decoder_steps < 1:
        raise ConfigError("lada_band.decoder_steps must be positive")
    if any(not 0 <= seed <= 2**63 - 1 for seed in (section.preprocess_seed, section.decoder_seed)):
        raise ConfigError("LaDA-Band preprocessing and decoder seeds must be within [0, 2**63-1]")
    if config.run_mode == "train" and getattr(config.trainer, "sample_every_n_epochs", 0) > 0 and section.output_mode == "audio":
        require_lada_codec(section)
    if config.run_mode == "generate":
        if (section.vocal_path is None) == (section.vocal_tokens_path is None):
            raise ConfigError("LaDA-Band generation requires exactly one of vocal_path and vocal_tokens_path")
        if (config.eval.style_prompt.strip() or config.eval.lyrics.strip()) and section.text_embedding_path is None:
            raise ConfigError("LaDA-Band text requires an actual precomputed CLaMP3 text_embedding_path; a raw text encoder is not installed")
        if section.vocal_path is not None or section.output_mode == "audio":
            require_lada_codec(section)


def require_lada_codec(section: Any) -> None:
    """Metadata readiness only; real codec compatibility remains a runtime gate."""
    from arrietty.lada_band_codec_component import codec_component_status

    if section.codec_component_root is None:
        raise ConfigError("Raw LaDA-Band audio or WAV output requires lada_band.codec_component_root")
    status = codec_component_status(section.codec_component_root)
    if not status["metadata_ready"]:
        raise ConfigError(f"LaDA-Band codec component unavailable: {status.get('reason')}")
