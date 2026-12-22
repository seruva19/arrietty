"""Local DeepAFx-ST Jamendo autodiff effect-transfer configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

VARIANT = "jamendo-autodiff"
SOURCE_COMMIT = "d27f7a9fc0601b1247606e9018a7ca3f7bf37f6b"
CHECKPOINT_NAME = "epoch=362-step=1210241-val-jamendo-autodiff.ckpt"


@dataclass(slots=True)
class DeepAFxSTConfig:
    source_path: Path | None = None
    checkpoint_path: Path | None = None
    asset_manifest: Path | None = None
    paired_manifest_csv: Path | None = None
    source_wav_path: Path | None = None
    reference_wav_path: Path | None = None
    adapter_path: Path | None = None
    output_path: Path | None = None
    max_steps: int = 100

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path) -> "DeepAFxSTConfig":
        data = payload or {}
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir) for key in (
            "source_path", "checkpoint_path", "asset_manifest", "paired_manifest_csv",
            "source_wav_path", "reference_wav_path", "adapter_path", "output_path",
        )}
        return cls(**paths, max_steps=int(data.get("max_steps", 100)))


def validate_deepafx_st_config(config: Any) -> None:
    section = config.deepafx_st
    if config.trainer.model_variant != VARIANT:
        raise ConfigError(f"DeepAFx-ST supports only trainer.model_variant={VARIANT}")
    if config.trainer.auto_download_checkpoints:
        root = Path(config.trainer.checkpoints_dir)
        if section.source_path is None:
            section.source_path = root / "source"
        if section.checkpoint_path is None:
            section.checkpoint_path = root / CHECKPOINT_NAME
        if section.asset_manifest is None:
            section.asset_manifest = root / "asset-manifest.json"
    for key in ("source_path", "asset_manifest", "checkpoint_path"):
        if getattr(section, key) is None:
            raise ConfigError(f"deepafx_st.{key} is required as a local pinned asset")
    if section.checkpoint_path.name != CHECKPOINT_NAME:
        raise ConfigError(f"deepafx_st.checkpoint_path must select {CHECKPOINT_NAME}")
    if section.max_steps <= 0:
        raise ConfigError("deepafx_st.max_steps must be positive")
    if config.run_mode == "train" and section.paired_manifest_csv is None:
        raise ConfigError("deepafx_st.paired_manifest_csv is required for paired training audio")
    if config.run_mode == "generate":
        for key in ("source_wav_path", "reference_wav_path"):
            if getattr(section, key) is None:
                raise ConfigError(f"deepafx_st.{key} is required for two-WAV effect transfer")
