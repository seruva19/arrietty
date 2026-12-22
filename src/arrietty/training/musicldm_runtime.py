from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.assets.musicldm import missing_musicldm_checkpoints, model_dir


def load_pipeline(config: RunConfig, *, dtype: Any | None = None):
    from diffusers import MusicLDMPipeline

    root = model_dir(config.trainer.checkpoints_dir)
    missing = missing_musicldm_checkpoints(config.trainer.checkpoints_dir)
    if missing:
        raise ConfigError("MusicLDM checkpoint is incomplete: " + ", ".join(missing))
    kwargs = {"torch_dtype": dtype} if dtype is not None else {}
    pipeline = MusicLDMPipeline.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, **kwargs,
    )
    _patch_clap_text_features(pipeline.text_encoder)
    return pipeline


def _patch_clap_text_features(text_encoder: Any) -> None:
    """Adapt Transformers 5 CLAP outputs to deprecated Diffusers MusicLDM."""
    if getattr(text_encoder, "_arrietty_tensor_features", False):
        return
    original = text_encoder.get_text_features

    def tensor_features(self: Any, *args: Any, **kwargs: Any) -> Any:
        output = original(*args, **kwargs)
        return output if hasattr(output, "to") else output.pooler_output

    text_encoder.get_text_features = MethodType(tensor_features, text_encoder)
    text_encoder._arrietty_tensor_features = True


def adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file(): return path
    matches = sorted(path.glob("**/adapter_config.json"))
    if not matches: raise ConfigError(f"No MusicLDM PEFT adapter found under {path}")
    return matches[-1].parent
