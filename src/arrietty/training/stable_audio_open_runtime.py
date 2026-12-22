from __future__ import annotations

import importlib.util
import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig

SOURCE_REVISION = "3241adba4fc2a85cf5b29d9eb68d42f40a28e820"


def _ensure_torchaudio_prototype_compat() -> None:
    """Provide a minimal shim for removed torchaudio.prototype on torchaudio >= 2.9."""
    if "torchaudio.prototype" in sys.modules:
        return
    try:
        if importlib.util.find_spec("torchaudio.prototype") is not None:
            return
    except (ModuleNotFoundError, ValueError):
        pass
    proto = types.ModuleType("torchaudio.prototype")
    transforms = types.ModuleType("torchaudio.prototype.transforms")
    transforms.ChromaSpectrogram = None  # type: ignore[attr-defined]
    transforms.ChromaScale = None  # type: ignore[attr-defined]
    proto.transforms = transforms  # type: ignore[attr-defined]
    sys.modules["torchaudio.prototype"] = proto
    sys.modules["torchaudio.prototype.transforms"] = transforms


@contextmanager
def source_context(vendor: Path) -> Iterator[None]:
    _ensure_torchaudio_prototype_compat()
    value = str(vendor.resolve())
    sys.path.insert(0, value)
    try:
        yield
    finally:
        if value in sys.path:
            sys.path.remove(value)


def ensure_assets(config: RunConfig) -> tuple[Path, Path]:
    from arrietty.assets.stable_audio_open import (
        download_stable_audio_open_checkpoints,
        verify_stable_audio_open_checkpoint,
    )

    root = config.trainer.checkpoints_dir / "stable-audio-open-1.0"
    root.mkdir(parents=True, exist_ok=True)
    model_config = root / "model_config.json"
    weights = root / "model.safetensors"
    if not model_config.is_file() or not weights.is_file():
        download_stable_audio_open_checkpoints(config.trainer.checkpoints_dir)
    verify_stable_audio_open_checkpoint(config.trainer.checkpoints_dir)
    return model_config, weights


def load_base_model(config: RunConfig) -> tuple[Any, dict[str, Any]]:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "stable_audio_tools" / "__init__.py").is_file():
        raise ConfigError("Stable Audio Open requires the pinned stable-audio-tools source")
    model_path, weights = ensure_assets(config)
    with source_context(vendor):
        from stable_audio_tools.models import create_model_from_config
        from stable_audio_tools.models.utils import copy_state_dict, load_ckpt_state_dict
        model_config = json.loads(model_path.read_text(encoding="utf-8"))
        model = create_model_from_config(model_config)
        copy_state_dict(model, load_ckpt_state_dict(str(weights)))
    return model, model_config


def training_config(config: RunConfig, base: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(json.dumps(base))
    payload["training"] = {
        **payload.get("training", {}),
        "learning_rate": config.trainer.learning_rate,
        "use_ema": False,
        "cfg_dropout_prob": 0.1,
        "timestep_sampler": "logit_normal",
        "base_precision": config.stable_audio_open.base_precision,
        "lora_config": {
            "rank": config.lora.rank,
            "alpha": config.lora.alpha,
            "dropout": config.lora.dropout,
            "adapter_type": "lora",
            "include": list(config.lora.target_modules),
            "exclude": ["pretransform"],
        },
    }
    optimizer_configs = payload["training"].get("optimizer_configs")
    if optimizer_configs is not None:
        optimizer_config = optimizer_configs["diffusion"]["optimizer"]["config"]
        optimizer_config["lr"] = config.trainer.learning_rate
    return payload
