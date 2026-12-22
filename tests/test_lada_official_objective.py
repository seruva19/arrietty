from __future__ import annotations

import torch
import pytest
from torch import nn

from arrietty.config import ConfigError
from arrietty.config_lada_band import LadaBandConfig
from arrietty.training.lada_band import _batch_loss
from arrietty.training.lada_band_runtime import official_masked_ce_loss, sample_official_training_mask


def test_official_preset_is_opt_in_and_accepts_recipe_alias() -> None:
    assert LadaBandConfig().objective_preset == "legacy"
    assert LadaBandConfig.from_dict({"recipe": "official"}, base_dir=None).objective_preset == "official"


def test_official_mask_is_exact_bounded_and_preserves_first_token() -> None:
    valid = torch.tensor([[True] * 11, [True] * 6 + [False] * 5])
    progress = torch.tensor([0.0, 1.0])
    first = sample_official_training_mask(valid, progress, generator=torch.Generator().manual_seed(19))
    second = sample_official_training_mask(valid, progress, generator=torch.Generator().manual_seed(19))
    assert torch.equal(first, second)
    assert first[:, 0].tolist() == [False, False]
    assert first.sum(dim=1).tolist() == [5, 1]
    assert not first[1, 6:].any()


def test_official_loss_is_smoothed_ce_without_rtd_and_backpropagates() -> None:
    logits = torch.tensor([[[3.0, -1.0], [-0.5, 1.5]]], requires_grad=True)
    targets = torch.tensor([[0, 0]])
    supervised = torch.tensor([[True, True]])
    loss, ce, rtd = official_masked_ce_loss(logits, targets, supervised)
    expected = torch.nn.functional.cross_entropy(logits[supervised], targets[supervised], label_smoothing=0.1)
    assert torch.allclose(loss, expected)
    assert torch.equal(loss, ce)
    assert rtd.item() == 0.0
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


class _TinyPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, vocal, corrupted, valid, prefix, prefix_mask, *, return_hidden=False):
        del vocal, valid, prefix, prefix_mask, return_hidden
        values = corrupted.float().clamp_max(1) * self.scale
        return torch.stack((values, -values), dim=-1)

    def compute_rtd_logits(self, hidden):
        raise AssertionError("official preset must not execute RTD")


def test_batch_loss_routes_official_preset_away_from_rtd() -> None:
    model = _TinyPredictor()
    batch = {
        "vocal_ids": torch.zeros((1, 8), dtype=torch.long),
        "accompaniment_ids": torch.arange(8).remainder(2).unsqueeze(0),
        "valid": torch.ones((1, 8), dtype=torch.bool),
        "prefix": None,
        "prefix_mask": None,
    }
    torch.manual_seed(4)
    loss, _, rtd = _batch_loss(model, batch, 0.2, torch.tensor([0.5]), objective_preset="official")
    loss.backward()
    assert rtd.item() == 0.0
    assert model.scale.grad is not None


def test_official_mask_never_unmasks_preserved_only_token() -> None:
    model = _TinyPredictor()
    batch = {
        "vocal_ids": torch.zeros((1, 1), dtype=torch.long),
        "accompaniment_ids": torch.zeros((1, 1), dtype=torch.long),
        "valid": torch.ones((1, 1), dtype=torch.bool),
        "prefix": None,
        "prefix_mask": None,
    }
    with pytest.raises(ConfigError, match="after the preserved first token"):
        _batch_loss(model, batch, 0.2, torch.tensor([0.5]), objective_preset="official")
