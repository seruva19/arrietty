"""Importing the vendored Theme Transformer and building the released shape.

This module loads the unmodified vendored source with an isolated import context.

`mymodel.py` does `import myTransformer` - a flat, top-level import - and `vocab.py` is
`preprocess/vocab.py` upstream but sits at the tree root here, because the package
layout upstream is not importable without also importing `preprocess/__init__.py`,
which does not exist. So the tree root goes on `sys.path` for the duration and the
module names it introduced are removed afterwards: `vocab`, `mymodel`,
`myTransformer` and `randomness` are generic enough that leaving them in `sys.modules`
would shadow something later in the same process.

**The vocabulary is constructed, not stored.** `Vocab.build()` assigns ids in the order
its loops run - padding, then Note-On for each of MELODY/BRIDGE/PIANO, then durations,
then velocities, then tempo, position, bar, phrase, theme. There is no vocabulary file
anywhere, so every id in the checkpoint's output layer is defined by that code.
The loader uses this vocabulary construction to preserve the checkpoint's token-id
ordering.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.themetransformer import (
    D_MODEL,
    NUM_ENCODER_LAYERS,
    XOR_PATTERN,
)
from arrietty.assets.themetransformer import CHECKPOINT, variant_dir

_INTRODUCED = {"vocab", "mymodel", "myTransformer", "randomness"}


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "myTransformer.py").is_file():
        raise ConfigError(
            "Theme Transformer requires trainer.vendor_repo to point at the vendored "
            "source (vendor/ThemeTransformer)"
        )
    return vendor


@contextmanager
def upstream_context(config: RunConfig) -> Iterator[Any]:
    """Put the vendored tree on `sys.path` and yield the classes Arrietty needs."""
    import types

    vendor = vendor_root(config)
    entry = str(vendor)
    sys.path.insert(0, entry)
    try:
        from mymodel import myLM
        from vocab import Vocab

        yield types.SimpleNamespace(myLM=myLM, Vocab=Vocab, root=vendor)
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
        for name in list(sys.modules):
            if name.split(".")[0] in _INTRODUCED:
                sys.modules.pop(name, None)


def build_vocab(upstream: Any) -> Any:
    """The token table. Built, not loaded - see the module docstring."""
    return upstream.Vocab()


def build_model(upstream: Any, vocab: Any) -> Any:
    """The released architecture.

    The arguments are constants rather than settings because only one of them fails
    loudly if it is wrong. `d_model` mismatches produce a shape error on load. The xor
    pattern does not: `TransformerDecoder_Hybrid` builds every layer from the same class
    and uses the pattern only to decide which layers run their gate in
    mutually-exclusive mode at forward time, so a wrong pattern loads perfectly and
    gates the wrong three layers.
    """
    return upstream.myLM(
        vocab.n_tokens,
        d_model=D_MODEL,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        xorpattern=list(XOR_PATTERN),
    )


def load_weights(model: Any, config: RunConfig) -> Path:
    """Load the committed checkpoint strictly.

    It is a bare state dict - no epoch, no optimiser, no config - so `strict=True` is
    the only check that the architecture above is the one that was trained.
    """
    import torch

    base = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    path = base / CHECKPOINT
    if not path.is_file():
        raise ConfigError(f"Theme Transformer checkpoint is missing: {path}")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return base


def gated_layers(model: Any) -> list[int]:
    """Which decoder layers run with the exclusive gate, read off the built model.

    Reported rather than assumed: this is the one architectural choice that cannot fail
    loudly, so callers should report it and compare it with `XOR_PATTERN`.
    """
    pattern = model.transformer_model.decoder.xor_pattern
    return [index for index, flag in enumerate(pattern) if flag]
