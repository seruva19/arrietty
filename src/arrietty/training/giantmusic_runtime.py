"""Importing the vendored Giant Music Transformer code and building the released shape.

Its own `TMIDIX` and `x_transformer_1_23_2` are vendored separately from Orpheus's rather
than shared, because they are older snapshots: this `TMIDIX` predates `apply_sustain`, and
the tokeniser has to be the code the weights were trained against.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.giantmusic import DEPTH, DIM, HEADS, PAD_TOKEN, SEQ_LEN, VOCAB_SIZE
from arrietty.assets.giantmusic import checkpoint_path

_INTRODUCED = {"TMIDIX", "x_transformer_1_23_2"}


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "x_transformer_1_23_2.py").is_file():
        raise ConfigError(
            "Giant Music Transformer requires trainer.vendor_repo to point at the vendored "
            "source (vendor/GiantMusicTransformer)"
        )
    return vendor


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    import types

    vendor = vendor_root(config)
    entry = str(vendor)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, entry)
    try:
        import TMIDIX
        from x_transformer_1_23_2 import AutoregressiveWrapper, Decoder, TransformerWrapper, top_p

        yield types.SimpleNamespace(
            TMIDIX=TMIDIX, TransformerWrapper=TransformerWrapper,
            AutoregressiveWrapper=AutoregressiveWrapper, Decoder=Decoder, top_p=top_p, root=vendor,
        )
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
        for name in list(sys.modules):
            if name.split(".")[0] in _INTRODUCED:
                sys.modules.pop(name, None)


def build_model(upstream: Any) -> Any:
    net = upstream.TransformerWrapper(
        num_tokens=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        attn_layers=upstream.Decoder(dim=DIM, depth=DEPTH, heads=HEADS, rotary_pos_emb=True, attn_flash=True),
    )
    return upstream.AutoregressiveWrapper(net, ignore_index=PAD_TOKEN, pad_value=PAD_TOKEN)


def load_weights(model: Any, config: RunConfig) -> Path:
    import torch

    path = checkpoint_path(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if not path.is_file():
        raise ConfigError(f"Giant Music Transformer checkpoint is missing: {path}")
    model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    return path
