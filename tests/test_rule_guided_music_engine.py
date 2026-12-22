from __future__ import annotations

import sys
import types

import pytest
import torch
from torch import nn

from arrietty.config_base import ConfigError
from arrietty.training.lora_utils import LoRALinear
from arrietty.training.rule_guided_music_engine import (
    encode_latent_windows, prepare_rule_targets, sample_scg, train_lora_steps,
)


class FakeVAE(nn.Module):
    def encode_save(self, x: torch.Tensor, *, range_fix: bool) -> torch.Tensor:
        assert not range_fix
        return torch.zeros(x.shape[0], 8, 16, 16, device=x.device)


def test_fixed_evaluation_uses_holdout_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "arrietty.training.rule_guided_music_engine.encode_latent_windows",
        lambda roll, vae, scale_factor: roll,
    )
    base = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(base.weight)
    model = nn.Sequential(LoRALinear(base, rank=1, alpha=1, dropout=0, bias_mode="none"))

    class Diffusion:
        num_timesteps = 10

        def training_losses(self, module, latent, t, *, model_kwargs, noise=None):
            del t, model_kwargs, noise
            prediction = module(latent.reshape(-1, 1))
            return {"loss": (prediction.square() + latent.reshape(-1, 1)).flatten()}

    train = (torch.tensor([[[[1.]]]]), {"y": torch.tensor([0])})
    holdout = (torch.tensor([[[[10.]]]]), {"y": torch.tensor([0])})
    evaluations: list[tuple[float, float]] = []
    losses = train_lora_steps(
        model=model, vae=nn.Identity(), diffusion=Diffusion(), batches=iter([train]),
        evaluation_batches=iter([holdout]), steps=1, learning_rate=1e-4,
        scale_factor=1, device=torch.device("cpu"),
        on_evaluation=lambda before, after: evaluations.append((before, after)),
    )
    assert len(losses) == 1 and losses[0] == pytest.approx(1)
    assert evaluations[0][0] == pytest.approx(10)


def test_latent_windows_match_upstream_recombination(monkeypatch: pytest.MonkeyPatch) -> None:
    class Posterior:
        def __init__(self, value: torch.Tensor) -> None:
            self.value = value

        def mode(self) -> torch.Tensor:
            return self.value[:, :4]

    taming = types.ModuleType("taming")
    modules = types.ModuleType("taming.modules")
    distributions = types.ModuleType("taming.modules.distributions")
    leaf = types.ModuleType("taming.modules.distributions.distributions")
    leaf.DiagonalGaussianDistribution = Posterior
    for name, module in zip(
        ("taming", "taming.modules", "taming.modules.distributions",
         "taming.modules.distributions.distributions"),
        (taming, modules, distributions, leaf),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    roll = torch.zeros(2, 3, 128, 2560)
    latents = encode_latent_windows(roll, FakeVAE(), scale_factor=1.2465)
    assert latents.shape == (8, 4, 128, 16)
    assert not latents.requires_grad


def test_rule_targets_upstream_density_transform(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = types.ModuleType("music_rule_guidance.rule_maps")
    rules.LOSS_DICT = {"note_density": object(), "pitch_hist": object()}
    monkeypatch.setitem(sys.modules, "music_rule_guidance", types.ModuleType("music_rule_guidance"))
    monkeypatch.setitem(sys.modules, "music_rule_guidance.rule_maps", rules)
    result = prepare_rule_targets({"vertical_nd": [1, 2], "horizontal_nd": [5, 10],
                                   "pitch_hist": [1, 1]}, batch_size=2, device=torch.device("cpu"))
    torch.testing.assert_close(result["note_density"], torch.tensor([[1., 2., 1., 2.]] * 2))
    torch.testing.assert_close(result["pitch_hist"], torch.tensor([[0.5, 0.5]] * 2))
    with pytest.raises(ConfigError, match="both vertical and horizontal"):
        prepare_rule_targets({"vertical_nd": [1]}, batch_size=1, device=torch.device("cpu"))


def test_scg_routes_upstream_schedule_and_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    package = types.ModuleType("guided_diffusion")
    condition = types.ModuleType("guided_diffusion.condition_functions")
    midi = types.ModuleType("guided_diffusion.midi_util")
    condition.model_fn = lambda *args, **kwargs: None
    midi.decode_sample_for_midi = lambda latent, **kwargs: latent
    monkeypatch.setitem(sys.modules, "guided_diffusion", package)
    monkeypatch.setitem(sys.modules, "guided_diffusion.condition_functions", condition)
    monkeypatch.setitem(sys.modules, "guided_diffusion.midi_util", midi)
    rules = types.ModuleType("music_rule_guidance.rule_maps")
    rules.LOSS_DICT = {"pitch_hist": object()}
    monkeypatch.setitem(sys.modules, "music_rule_guidance", types.ModuleType("music_rule_guidance"))
    monkeypatch.setitem(sys.modules, "music_rule_guidance.rule_maps", rules)

    class FakeDiffusion:
        num_timesteps = 1000

        def p_sample_loop(self, model, shape, **kwargs):
            assert shape == (1, 4, 128, 16)
            assert kwargs["scg_kwargs"] == {"num_samples": 8, "pitch_hist": 40.0}
            assert kwargs["guidance_kwargs"].t_start == 750
            torch.testing.assert_close(kwargs["model_kwargs"]["rule"]["pitch_hist"],
                                       torch.tensor([[0.5, 0.5]]))
            return torch.zeros(shape)

    result = sample_scg(model=nn.Linear(1, 1), vae=nn.Linear(1, 1),
                        diffusion=FakeDiffusion(), target_rules={"pitch_hist": [1, 1]},
                        batch_size=1, class_label=1, num_candidates=8,
                        scale_factor=1.2465, device=torch.device("cpu"),
                        rule_weights={"pitch_hist": 40.0})
    assert result.shape == (1, 4, 128, 16)
