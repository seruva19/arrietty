from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.diffsinger import (
    OPENCPOP_PHONES, _align_pitch_frames, _checkpoint, _inject, _load_adapter, _save_adapter,
)


class _TinyDiffSinger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.denoise_fn = nn.Sequential(nn.Linear(4, 4))
        self.fs2 = nn.Sequential(nn.Linear(4, 4))
        self.other = nn.Linear(4, 4)


def _config() -> SimpleNamespace:
    return SimpleNamespace(lora=SimpleNamespace(rank=2, alpha=4, dropout=0.0))


def test_lora_targets_and_strict_adapter_identity(tmp_path: Path) -> None:
    first, second = _TinyDiffSinger(), _TinyDiffSinger()
    second.load_state_dict(first.state_dict())
    config = _config()
    assert _inject(first, config) == ["denoise_fn.0", "fs2.0"]
    assert _inject(second, config) == ["denoise_fn.0", "fs2.0"]
    assert not first.other.weight.requires_grad
    assert {name for name, p in first.named_parameters() if p.requires_grad} == {
        "denoise_fn.0.lora_A", "denoise_fn.0.lora_B", "fs2.0.lora_A", "fs2.0.lora_B",
    }
    with torch.no_grad():
        first.denoise_fn[0].lora_B.fill_(0.25)
    _save_adapter(tmp_path, first, config, "base-digest", 3)
    _load_adapter(tmp_path, second, config, "base-digest")
    for key in ("denoise_fn", "fs2"):
        assert torch.equal(getattr(first, key)[0].lora_B, getattr(second, key)[0].lora_B)
    with pytest.raises(ConfigError, match="base mismatch"):
        _load_adapter(tmp_path, second, config, "different-base")


def test_tensor_only_checkpoint_prefix(tmp_path: Path) -> None:
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": {"model.weight": torch.ones(2, 2)}}, path)
    assert torch.equal(_checkpoint(path, "model")["weight"], torch.ones(2, 2))
    torch.save({"state_dict": {"model.weight": "not a tensor"}}, path)
    with pytest.raises(ConfigError, match="non-tensor"):
        _checkpoint(path, "model")


def test_nested_hifigan_checkpoint_and_release_phone_inventory(tmp_path: Path) -> None:
    path = tmp_path / "vocoder.ckpt"
    torch.save({"state_dict": {"model_gen": {"conv.weight": torch.ones(1)}}}, path)
    assert torch.equal(_checkpoint(path, "model_gen")["conv.weight"], torch.ones(1))
    assert len(OPENCPOP_PHONES) == len(set(OPENCPOP_PHONES))
    assert OPENCPOP_PHONES[:2] == ["AP", "SP"]


def test_pitch_alignment_preserves_origin_and_bounds_tail_discrepancy() -> None:
    f0 = np.arange(1, 11, dtype=np.float64)
    assert np.array_equal(_align_pitch_frames(f0, 15, 2), np.r_[0, 0, f0, 0, 0, 0])
    assert np.array_equal(_align_pitch_frames(f0, 11, 2), np.r_[0, 0, f0[:9]])
    assert np.array_equal(_align_pitch_frames(f0, 4, 2), np.r_[0, 0, f0[:2]])
    with pytest.raises(ConfigError, match="exceeds eight frames"):
        _align_pitch_frames(f0, 2, 2)
