"""Importing the vendored Orpheus code and building the released shape.

Two vendored modules, both flat top-level imports: `TMIDIX` (Apache-2.0, MIDI to score
and back) and `x_transformer_2_3_1` (MIT, a trimmed x-transformers). The tree root goes on
`sys.path` for the duration and the introduced names are removed afterwards.

`TMIDIX` prints a banner and imports `matplotlib.pyplot` at module scope. The backend is
set to `Agg` before that import for headless plotting.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.orpheus import ARCHITECTURES, DIM, PAD_TOKEN, SEQ_LEN, VOCAB_SIZE
from arrietty.assets.orpheus import verify_orpheus_checkpoint

_INTRODUCED = {"TMIDIX", "x_transformer_2_3_1"}


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "TMIDIX.py").is_file():
        raise ConfigError(
            "Orpheus requires trainer.vendor_repo to point at the vendored source "
            "(vendor/Orpheus)"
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
        from x_transformer_2_3_1 import AutoregressiveWrapper, Decoder, TransformerWrapper, top_p

        yield types.SimpleNamespace(
            TMIDIX=TMIDIX,
            TransformerWrapper=TransformerWrapper,
            AutoregressiveWrapper=AutoregressiveWrapper,
            Decoder=Decoder,
            top_p=top_p,
            root=vendor,
        )
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
        for name in list(sys.modules):
            if name.split(".")[0] in _INTRODUCED:
                sys.modules.pop(name, None)


def build_model(upstream: Any, variant: str) -> Any:
    """The released shape. `rotary_pos_emb` and `attn_flash` are part of it."""
    shape = ARCHITECTURES[variant]
    net = upstream.TransformerWrapper(
        num_tokens=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        attn_layers=upstream.Decoder(
            dim=DIM,
            depth=shape["depth"],
            heads=shape["heads"],
            rotary_pos_emb=True,
            attn_flash=True,
        ),
    )
    return upstream.AutoregressiveWrapper(net, ignore_index=PAD_TOKEN, pad_value=PAD_TOKEN)


def load_weights(model: Any, config: RunConfig) -> Path:
    """Load strictly. A bare state dict is the only evidence the shape is right."""
    import torch

    try:
        path = verify_orpheus_checkpoint(
            config.trainer.checkpoints_dir, config.trainer.model_variant
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"Orpheus checkpoint verification failed: {exc}") from exc
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return path
