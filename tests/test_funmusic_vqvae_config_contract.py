from __future__ import annotations

from pathlib import Path

import pytest
import torch


def _validator():
    path = Path(__file__).parents[1] / "vendor/FunMusic/inspiremusic/music_tokenizer/vqvae.py"
    source = path.read_text(encoding="utf-8")
    start = source.index("def validate_checkpoint_architecture")
    end = source.index("\n\nclass VQVAE", start)
    namespace: dict[str, object] = {}
    exec(source[start:end], namespace)
    return namespace["validate_checkpoint_architecture"]


def test_tokenizer_checkpoint_architecture_accepts_matching_shapes() -> None:
    module = torch.nn.Linear(3, 2)
    _validator()(module, module.state_dict(), component="encoder")


def test_tokenizer_checkpoint_architecture_reports_wrong_config_shapes() -> None:
    module = torch.nn.Linear(3, 2)
    checkpoint = {"weight": torch.zeros(8, 3), "bias": torch.zeros(8)}

    with pytest.raises(ValueError, match=r"generator.*checkpoint \(8, 3\).*config \(2, 3\)"):
        _validator()(module, checkpoint, component="generator")
