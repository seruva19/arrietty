from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from arrietty.config import ConfigError
from arrietty.training.audio_diffusion import _validate_dpo_adapter
from arrietty.training.audio_diffusion_tango import tango_dpo_loss


class _AdapterLayer(torch.nn.Module):
    def __init__(self, value: float = 0.0):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(value))
        self._disable_adapters = False

    @property
    def disable_adapters(self):
        return self._disable_adapters

    def enable_adapters(self, enabled: bool):
        self._disable_adapters = not enabled

    def forward(self, value):
        return value if self.disable_adapters else value + self.scale * value


class _UNet(torch.nn.Module):
    def __init__(self, adapter_value: float = 0.0):
        super().__init__()
        self.adapter = _AdapterLayer(adapter_value)
        self.calls = []

    def forward(self, noisy, timesteps, embeds, encoder_attention_mask=None):
        self.calls.append({
            "grad": torch.is_grad_enabled(),
            "disabled": self.adapter.disable_adapters,
            "training": self.training,
            "timesteps": timesteps.detach().clone(),
        })
        return SimpleNamespace(sample=self.adapter(noisy) + embeds[:, :1, :1, :1])


class _Scheduler:
    num_train_timesteps = 20
    config = SimpleNamespace(prediction_type="epsilon")

    def __init__(self):
        self.noise = None
        self.timesteps = None

    def set_timesteps(self, count, device=None):
        assert count == self.num_train_timesteps

    def add_noise(self, latents, noise, timesteps):
        self.noise = noise.detach().clone()
        self.timesteps = timesteps.detach().clone()
        return latents + noise


def _model(adapter_value=0.0):
    return SimpleNamespace(
        unet=_UNet(adapter_value), noise_scheduler=_Scheduler(),
        uncondition=False, set_from="random",
    )


def _inputs():
    chosen = torch.tensor([[[[1.0, 2.0]]], [[[3.0, 5.0]]]])
    rejected = torch.tensor([[[[2.0, 4.0]]], [[[7.0, 11.0]]]])
    embeds = torch.zeros(2, 1, 1, 1)
    mask = torch.ones(2, 1, dtype=torch.long)
    return chosen, rejected, embeds, mask


def test_zero_adapter_has_log_two_dpo_loss():
    model = _model(0.0)
    loss = tango_dpo_loss(model, *_inputs(), beta=0.4)
    assert loss.item() == pytest.approx(math.log(2.0))


def test_reference_disables_adapters_and_grad_then_restores_state():
    model = _model(0.25)
    model.unet.train()
    loss = tango_dpo_loss(model, *_inputs(), beta=1.0)
    loss.backward()

    policy, reference = model.unet.calls
    assert policy["grad"] and not policy["disabled"] and policy["training"]
    assert not reference["grad"] and reference["disabled"] and not reference["training"]
    assert model.unet.training
    assert not model.unet.adapter.disable_adapters
    assert model.unet.adapter.scale.grad is not None


def test_dpo_pairs_noise_and_timesteps_and_reduces_per_example(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", lambda value: torch.arange(value.numel()).reshape(value.shape).to(value))
    monkeypatch.setattr(
        torch, "randint",
        lambda low, high, shape, device=None: torch.tensor([2, 9], device=device),
    )
    model = _model(0.5)
    chosen, rejected, embeds, mask = _inputs()
    loss = tango_dpo_loss(model, chosen, rejected, embeds, mask, beta=0.7)

    noise_chosen, noise_rejected = model.noise_scheduler.noise.chunk(2)
    time_chosen, time_rejected = model.noise_scheduler.timesteps.chunk(2)
    assert torch.equal(noise_chosen, noise_rejected)
    assert torch.equal(time_chosen, time_rejected)

    # Reproduce the official per-example preference reduction independently.
    noise = noise_chosen
    policy_chosen = ((1.5 * (chosen + noise) - noise) ** 2).flatten(1).mean(1)
    policy_rejected = ((1.5 * (rejected + noise) - noise) ** 2).flatten(1).mean(1)
    ref_chosen = chosen.square().flatten(1).mean(1)
    ref_rejected = rejected.square().flatten(1).mean(1)
    inside = -0.5 * 0.7 * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected))
    expected = -torch.nn.functional.logsigmoid(inside).mean()
    assert loss.item() == pytest.approx(expected.item())


def test_dpo_rejects_unpaired_latent_shapes():
    chosen, rejected, embeds, mask = _inputs()
    with pytest.raises(ValueError, match="identical shapes"):
        tango_dpo_loss(_model(), chosen, rejected[..., :1], embeds, mask, beta=0.1)


@pytest.mark.parametrize("bias", ["all", "lora_only"])
def test_dpo_rejects_trainable_lora_bias(bias):
    config = SimpleNamespace(
        audio_diffusion=SimpleNamespace(objective="dpo"),
        lora=SimpleNamespace(bias=bias),
    )
    with pytest.raises(ConfigError, match="lora.bias=none"):
        _validate_dpo_adapter(config)


def test_dpo_requires_discoverable_peft_adapter_layers():
    from arrietty.training.audio_diffusion_tango import _adapter_free_reference

    with pytest.raises(RuntimeError, match="none were found"):
        with _adapter_free_reference(torch.nn.Identity()):
            pass


@pytest.mark.parametrize("key,value", [
    ("dop_enabled", True), ("anchor_alpha", 0.1), ("timestep_sampling", "mode"),
    ("flow_shift", 1.2), ("dispersive_weight", 0.1), ("contrastive_fm_weight", 0.1),
])
def test_legacy_dpo_rejects_unused_policies(tmp_path, key, value):
    from arrietty.config import RunConfig
    from arrietty.config_audio_diffusion import validate_audio_diffusion_config

    config = RunConfig("dpo", tmp_path)
    config.trainer.backend = config.trainer.model_variant = "tango2"
    config.trainer.vendor_repo = tmp_path
    config.dataset.manifest_csv = tmp_path / "pairs.csv"
    config.dataset.max_duration = 10
    config.audio_diffusion.objective = "dpo"
    validate_audio_diffusion_config(config)
    setattr(config.lora if key in {"dop_enabled", "anchor_alpha"} else config.audio_diffusion, key, value)
    with pytest.raises(ConfigError, match=key):
        validate_audio_diffusion_config(config)
