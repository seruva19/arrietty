from types import SimpleNamespace

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training import flow_losses as flow


def test_sampling_modes_and_bucket_order():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        state = torch.random.get_rng_state()
        expected = torch.rand(1)
        torch.random.set_rng_state(state)
        assert torch.equal(flow.sample_timestep(), expected)
        assert flow.flow_shift(0.5, 3) == 0.75
        for sampling in ("uniform", "mode", "logit_normal"):
            t = flow.sample_timestep(timestep_sampling=sampling, flow_shift=2)
            assert 0 < t < 1
        section = SimpleNamespace(num_timestep_buckets=4, timestep_mode="discrete")
        assert 0.75 <= flow.sample_timestep(section, "cpu", 3) < 1
        order = flow.duration_bucket_order([4, 1, 2, 3, 5], 2)
        assert sorted(order) == list(range(5)) and order[-1] == 4
        assert set(order[:2]) in ({1, 2}, {0, 3})


def test_mask_metrics_and_auxiliary_gradients():
    x = torch.tensor([[1., 0.], [1., 2.], [0., 4.]], requires_grad=True)
    mask = torch.tensor([True, True, False])
    loss = flow.masked_velocity_loss(x, torch.zeros_like(x), mask)
    assert loss.item() == 1.5
    with pytest.raises(ConfigError):
        flow.masked_velocity_loss(x, x, ~torch.ones_like(mask))
    metrics = flow.TimestepMetrics()
    metrics.add(torch.tensor(0.7), loss)
    assert metrics.values()["dit_loss_t_bin_2"] == 1.5
    contrast = flow.contrastive_fm_loss([x, x[:2]], [x.detach().flip(0), x.detach()[:2]])
    assert 0 < contrast < 1
    (loss + contrast + flow.dispersive_loss(x)).backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0


def test_stereo_spectral_gradient_and_time_gate():
    wave = torch.arange(256).float().sin().repeat(2, 1).requires_grad_()
    target = wave.detach() * 0.75
    assert flow.stereo_mrstft_loss(wave, target, 0.5) == 0
    loss = flow.stereo_mrstft_loss(wave, target, 0.1)
    loss.backward()
    assert loss > 0 and wave.grad.isfinite().all() and wave.grad.norm() > 0


def test_power_ema_recovery():
    from arrietty.training.peft_native import LoRALinear

    model = torch.nn.Sequential(LoRALinear(torch.nn.Linear(3, 3), rank=2, alpha=2))
    ema = flow.PowerEMA(model, 0.1)
    ema.update()
    saved = ema.state_dict()
    clone = flow.PowerEMA(model, 0.1)
    clone.load_state_dict(saved)
    with torch.no_grad():
        model[0].lora_B.fill_(1)
    clone.update()
    assert 0 < clone.shadow["0.lora_B"].mean() < 1
    assert ema.shadow["0.lora_B"].sum() == 0
