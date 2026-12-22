"""Importing the vendored TangoFlux and assembling it from local files.

`tangoflux/model.py` is imported under a private module name, so nothing it defines can shadow another
backend's `model` in the same process. It is imported unmodified.

Upstream loads its checkpoint with `strict=False`, which would hide a naming drift behind a model that still
runs. Here the load is permissive and then checked: the only tensor allowed to be absent is the T5 input
embedding, which the checkpoint does not store because it is tied to `text_encoder.shared`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError
from arrietty.configs.tangoflux import MODEL_CONFIG
from arrietty.assets.tangoflux import CHECKPOINT, VAE, text_encoder_dir, variant_dir

ALLOWED_MISSING = {"text_encoder.encoder.embed_tokens.weight"}
_MODULE = "_arrietty_tangoflux_model"


def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / "tangoflux" / "model.py").is_file():
        raise ConfigError("TangoFlux's vendored source is missing: vendor/TangoFlux/tangoflux/model.py")
    return Path(vendor)


def load_vendor(vendor: Path) -> Any:
    if _MODULE in sys.modules:
        return sys.modules[_MODULE]
    spec = importlib.util.spec_from_file_location(_MODULE, Path(vendor) / "tangoflux" / "model.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = module
    spec.loader.exec_module(module)
    return module


def build_model(config: Any) -> Any:
    encoder = text_encoder_dir(config.trainer.checkpoints_dir)
    if not (encoder / "config.json").is_file():
        raise ConfigError(f"FLAN-T5-large is missing: {encoder}. Without it upstream would fetch it from the hub on every build.")
    upstream = load_vendor(vendor_root(config))
    return upstream.TangoFlux(config=dict(MODEL_CONFIG), text_encoder_dir=str(encoder))


def load_weights(model: Any, config: Any) -> dict[str, int]:
    from safetensors.torch import load_file

    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant) / CHECKPOINT
    if not path.is_file():
        raise ConfigError(f"TangoFlux checkpoint is missing: {path}")
    state = load_file(str(path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexplained = sorted(set(missing) - ALLOWED_MISSING)
    if unexplained or unexpected:
        raise ConfigError(f"TangoFlux checkpoint does not match the model: missing {unexplained[:6]}, unexpected {sorted(unexpected)[:6]}")
    return {"tensors": len(state), "missing_tied": len(missing)}


def load_vae(config: Any, device: Any) -> Any:
    from diffusers import AutoencoderOobleck
    from safetensors.torch import load_file

    path = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant) / VAE
    if not path.is_file():
        raise ConfigError(f"TangoFlux VAE is missing: {path}")
    vae = AutoencoderOobleck()
    vae.load_state_dict(load_file(str(path)), strict=True)
    return vae.to(device).eval().requires_grad_(False)
