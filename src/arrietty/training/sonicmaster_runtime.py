"""Importing the vendored SonicMaster and assembling its three pieces.

The vendored tree is unmodified. `model.py` does `from utils import
sample_linear_plus_uniform` - a flat, top-level import - so the tree root goes on
`sys.path` for the duration and the names it introduced are removed afterwards: `utils`
and `model` are generic enough that leaving them in `sys.modules` would shadow something
later in the same process.

`TangoFlux.__init__` takes a `text_encoder_dir`. Passing it is not an optimisation: with
the default the constructor calls `T5EncoderModel.from_pretrained("google/flan-t5-large")`
and reaches for the hub every time a model is built, including inside a training run.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.sonicmaster import (
    ATTENTION_HEAD_DIM,
    AUDIO_SEQ_LEN,
    IN_CHANNELS,
    JOINT_ATTENTION_DIM,
    MAX_DURATION,
    NUM_ATTENTION_HEADS,
    NUM_LAYERS,
    NUM_SINGLE_LAYERS,
    TEXT_ENCODER,
)
from arrietty.assets.sonicmaster import (
    CHECKPOINT,
    text_encoder_dir,
    vae_dir,
    variant_dir,
)

_INTRODUCED = {"model", "utils"}

# `configs/tangoflux_config.yaml`, restated so the shape is a constant in this tree
# rather than a file read at run time. A mismatch is caught by the strict load.
MODEL_CONFIG = {
    "num_layers": NUM_LAYERS,
    "num_single_layers": NUM_SINGLE_LAYERS,
    "in_channels": IN_CHANNELS,
    "attention_head_dim": ATTENTION_HEAD_DIM,
    "joint_attention_dim": JOINT_ATTENTION_DIM,
    "num_attention_heads": NUM_ATTENTION_HEADS,
    "audio_seq_len": AUDIO_SEQ_LEN,
    "max_duration": MAX_DURATION,
    "uncondition": False,
    "text_encoder_name": TEXT_ENCODER,
}


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "model.py").is_file():
        raise ConfigError(
            "SonicMaster requires trainer.vendor_repo to point at the vendored source "
            "(vendor/SonicMaster)"
        )
    return vendor


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    """Put the vendored tree on `sys.path` and yield the `TangoFlux` class."""
    import types

    vendor = vendor_root(config)
    entry = str(vendor)
    sys.path.insert(0, entry)
    try:
        from model import TangoFlux

        yield types.SimpleNamespace(TangoFlux=TangoFlux, root=vendor)
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
        for name in list(sys.modules):
            if name.split(".")[0] in _INTRODUCED:
                sys.modules.pop(name, None)


def build_model(upstream: Any, config: RunConfig) -> Any:
    """The released shape, with the text encoder read from disk."""
    encoder = text_encoder_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (encoder / "config.json").is_file():
        raise ConfigError(
            f"The text encoder is missing: {encoder}. It is part of the model - the "
            f"instruction is what selects the enhancement."
        )
    return upstream.TangoFlux(config=dict(MODEL_CONFIG), text_encoder_dir=str(encoder))


def load_weights(model: Any, config: RunConfig) -> Path:
    """Load the released checkpoint, and say what did not match.

    Upstream loads with `strict=False`, which would hide a shape or naming drift behind
    a model that still runs. This loads permissively and then *checks*: the text encoder
    and tokenizer are constructed from their own files rather than the checkpoint, so
    their names are legitimately absent, and nothing else may be.
    """
    import torch
    from safetensors.torch import load_file

    base = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    path = base / CHECKPOINT
    if not path.is_file():
        raise ConfigError(f"SonicMaster checkpoint is missing: {path}")

    state = load_file(str(path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexplained_missing = [
        name for name in missing if not name.startswith("text_encoder.")
    ]
    if unexplained_missing or unexpected:
        raise ConfigError(
            f"SonicMaster checkpoint does not match the constructed model. Missing "
            f"(beyond the separately loaded text encoder): "
            f"{sorted(unexplained_missing)[:6]}; unexpected: {sorted(unexpected)[:6]}"
        )
    del torch
    return base


def load_vae(config: RunConfig, device: Any) -> Any:
    """The Oobleck VAE, from the locally provisioned copy.

    Never `from_pretrained("stabilityai/stable-audio-open-1.0")`: that repository is
    gated, and the local copy is a mirror verified by digest at download time. See
    `sonicmaster_assets`.
    """
    from diffusers import AutoencoderOobleck

    path = vae_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not (path / "diffusion_pytorch_model.safetensors").is_file():
        raise ConfigError(f"The SonicMaster VAE is missing: {path}")
    return AutoencoderOobleck.from_pretrained(str(path)).to(device).eval()
