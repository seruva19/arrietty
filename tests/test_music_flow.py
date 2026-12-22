"""CPU exercises for native music denoisers and their shared training lifecycle."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace as NS

import test_review_pairs as reviews
import pytest
import torch
from torch import nn

from arrietty.config import ConfigError, RunConfig
from arrietty.config_music_policies import (
    DIFFUSION_BACKENDS, FLOW_BACKENDS, FlowOptions, MultiLoraSlot, MultiLoraStack, PreferencePolicy,
)
from arrietty.config_training import LoraConfig
from arrietty.training import music_flow
from arrietty.training.music_guidance import Guidance, projected_sampler
from arrietty.training.preference_io import PreferencePair, write_preference_pairs


paired_environment = reviews.paired_environment


def _config(root, backend):
    torch.manual_seed(19)
    config = RunConfig("music", root)
    config.trainer.backend = config.trainer.model_variant = backend
    config.trainer.device = "cpu"
    config.trainer.precision = "fp32"
    config.trainer.epochs = config.trainer.batch_size = config.trainer.gradient_accumulation = 1
    config.lora = LoraConfig(rank=2, alpha=2, dropout=0, target_modules=["q"], ema_mode="power",
                             anchor_alpha=0.1, dop_enabled=True, use_rslora=True, loraplus_lr_ratio=2)
    section = getattr(config, backend) if backend in FLOW_BACKENDS else config.audio_diffusion
    section.timestep_sampling = "logit_normal"
    section.flow_shift = 2
    section.timestep_metrics = True
    section.dispersive_weight = 0.02
    section.contrastive_fm_weight = 0.01
    return config, section


def _preference(config, root):
    paths = [root / "chosen.wav", root / "rejected.wav"]
    for path in paths:
        path.touch()
    dataset = root / "pairs.jsonl"
    write_preference_pairs([PreferencePair("piano", "", *paths)], dataset)
    config.preference_rl = PreferencePolicy(True, "reviews", dataset, crpo_beta=2, crpo_sft_weight=0.4)
    return music_flow.pairs_for(config)


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4)

    def forward(self, x):
        return self.q(x)


@pytest.mark.parametrize("backend", sorted(FLOW_BACKENDS | DIFFUSION_BACKENDS))
def test_paired_native_training_and_stack_export(tmp_path, backend):
    config, section = _config(tmp_path, backend)
    pair, = _preference(config, tmp_path)
    assert pair.prompt == "piano"
    model = Projection()
    fresh = copy.deepcopy(model)
    checkpoint = music_flow.inject_native(config, model)
    flow = music_flow.FlowTraining(config, model, section)
    optimizer = music_flow.optimizer(model, config)
    data = torch.randn(2, 6, 4)
    t, noise = flow.draw(data)
    torch.testing.assert_close(t[0], t[1])
    torch.testing.assert_close(noise[0], noise[1])
    if backend.startswith("diffrhythm"):
        rows = [{"target": data[:1]}, {"target": data[1:, :4]}]
        loss = music_flow.rhythm_loss(flow, rows, lambda row, x, t: model(x), weights=[pair.weight])
    else:
        loss = flow.loss(lambda: model(data), data - noise, t, weights=[pair.weight])
    loss.backward()
    assert loss.isfinite() and any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    optimizer.step()
    assert len(flow.step()) == 4 and sum(flow.metrics.counts) == 2
    assert flow.ema.shadow and flow.ema.step == 1
    flow.finalize()
    path = checkpoint.save(model, tmp_path / "adapter")
    loaded = copy.deepcopy(fresh)
    assert music_flow.load_native(loaded, path, backend, backend)
    torch.testing.assert_close(loaded(data), model(data))
    export = tmp_path / "merged.safetensors"
    config.multilora_stack = MultiLoraStack((MultiLoraSlot(path),), multilora_export_path=export)
    original = fresh(data)
    with music_flow.stack(fresh, config):
        torch.testing.assert_close(fresh(data), model(data))
        assert export.is_file()
    torch.testing.assert_close(fresh(data), original)


@pytest.mark.parametrize("kind", ["dora", "loha", "lokr", "oft", "lora_xs", "lora"])
@pytest.mark.parametrize("optimizer", ["muon", "came"])
def test_adapter_kinds_and_optimizers(tmp_path, kind, optimizer):
    config, section = _config(tmp_path, "diffrhythm")
    config.lora = LoraConfig(rank=2, alpha=2, dropout=0, target_modules=["q"], adapter_kind=kind,
                             init_mode="pissa" if kind == "lora" else "default")
    config.trainer.optimizer_type = optimizer
    assert music_flow.native_requested(config)
    model = Projection()
    music_flow.inject_native(config, model)
    opt = music_flow.optimizer(model, config)
    loss = model(torch.randn(4, 4)).square().mean()
    loss.backward()
    opt.step()
    assert all(p.isfinite().all() for p in model.parameters())


def test_diffrhythm2_guard_and_external_encoder(tmp_path):
    from arrietty.training.diffrhythm2 import train_diffrhythm2_lora
    from arrietty.training.diffrhythm2_helpers import music_vae_target

    config, _ = _config(tmp_path, "diffrhythm2")
    with pytest.raises(ConfigError, match="allow_experimental_logmel_targets"):
        train_diffrhythm2_lora(config, run_dir=tmp_path, log_event=None, update_metrics=None)
    config.diffrhythm2.music_vae_encoder_path = tmp_path / "encoder.pt"
    with pytest.raises(ConfigError, match="music_vae_encoder_path"):
        train_diffrhythm2_lora(config, run_dir=tmp_path, log_event=None, update_metrics=None)
    waveform = torch.arange(24, dtype=torch.float).view(1, -1)
    encoder = torch.jit.trace(nn.Unflatten(1, (6, 4)), waveform)
    encoder.save(str(config.diffrhythm2.music_vae_encoder_path))
    encode = music_vae_target(config.diffrhythm2.music_vae_encoder_path, "cpu")
    torch.testing.assert_close(encode(waveform, sample_rate=24000, mel_dim=4), waveform.view(1, 6, 4))
    with pytest.raises(ConfigError, match="finite"):
        encode(waveform * float("inf"), sample_rate=24000, mel_dim=4)


def test_diffrhythm2_uniform_clamp_and_shift(tmp_path):
    config = RunConfig("music", tmp_path)
    section = config.diffrhythm2
    assert not music_flow.native_requested(config)
    assert section.timestep_sampling == "uniform" and section.flow_shift == 1
    clean = torch.zeros(200, 1)
    flow = music_flow.FlowTraining(config, Projection(), section)
    t, _ = flow.draw(clean, clamp=True)
    assert t.min() >= 0.05 and t.max() <= 0.95
    for mode in ("mode", "logit_normal"):
        a = music_flow.FlowTraining(config, Projection(), FlowOptions(timestep_sampling=mode))
        b = music_flow.FlowTraining(config, Projection(), FlowOptions(timestep_sampling=mode, flow_shift=3))
        torch.manual_seed(1)
        low, _ = a.draw(clean)
        torch.manual_seed(1)
        high, _ = b.draw(clean)
        assert torch.all(high > low)


@pytest.mark.parametrize("layout", sorted(FLOW_BACKENDS))
def test_projected_guidance_and_hook_cleanup(layout):
    class Module(nn.Module):
        def forward(self, *, x, value):
            return value, None

        def _forward(self, x):
            return x

    module = Module()
    options = NS(apg_enabled=True, cfg_scale=2)
    positive = torch.tensor([[[1., 1., 1.]]])
    negative = torch.tensor([[[0., 0., 1.]]])
    expected = Guidance(options).mix(positive, negative, 2)
    with projected_sampler(module, options, layout):
        if layout == "audiox":
            p, n = module._forward(torch.cat([positive, negative])).chunk(2)
        elif layout == "tangoflux":
            n, p = module(x=None, value=torch.cat([negative, positive]))[0].chunk(2)
        elif layout.startswith("diffrhythm"):
            p = module(x=positive, value=positive)[0]
            n = module(x=positive, value=negative)[0]
        else:
            assert not torch.equal(expected, 2 * positive - negative)
            return
        torch.testing.assert_close(2 * p - n, expected)
    assert not module._forward_hooks and "_forward" not in vars(module)


@pytest.mark.parametrize("backend", ["audioldm", "audioldm2"])
def test_diffusers_pair_predictions(tmp_path, backend):
    from arrietty.training.audio_diffusion import _diffusers_loss

    class UNet(Projection):
        def forward(self, x, t, **kwargs):
            assert t[0] == t[1]
            assert ("encoder_hidden_states_1" in kwargs) == (backend == "audioldm2")
            return NS(sample=self.q(x))

    config, section = _config(tmp_path, backend)
    _preference(config, tmp_path)
    unet = UNet()
    music_flow.inject_native(config, unet)
    scheduler = NS(config=NS(num_train_timesteps=50, prediction_type="epsilon"), add_noise=lambda x, n, t: x + n)
    pipe = NS(unet=unet, scheduler=scheduler)
    flow = music_flow.FlowTraining(config, unet, section)
    loss = _diffusers_loss(config, pipe, torch.randn(2, 3, 4), None, None, None, "cpu", flow=flow, weights=[1])
    loss.backward()
    assert loss.isfinite() and sum(flow.metrics.counts) == 2


def test_tangoflux_crpo_training_from_revealed_review(tmp_path, monkeypatch, paired_environment):
    from starlette.testclient import TestClient
    from arrietty.training import tangoflux, preference_losses

    app, refs, _, _, _ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assignment = reviews._create(client, [refs["a"], refs["b"]]).json()
        route = f"/api/reviews/blind/{assignment['assignment_id']}/"
        choice = assignment["labels"][0]["label"]
        assert client.post(route + "decision", json=dict(label=choice, expected_version=1)).status_code == 200
        assert client.post(route + "reveal", json=dict(expected_version=2)).status_code == 200
    config, _ = _config(tmp_path, "tangoflux")
    config.preference_rl = PreferencePolicy(True, "reviews", reviews_dir=tmp_path, crpo_beta=2, crpo_sft_weight=0.3)

    class Transformer(Projection):
        def forward(self, hidden_states, **kwargs):
            return (self.q(hidden_states),)

    model = nn.Module()
    model.transformer = Transformer()
    model.fc = nn.Identity()
    model.encode_text = lambda texts: (torch.ones(len(texts), 2, 4), torch.ones(len(texts), 2))
    model.encode_duration = lambda seconds: torch.ones(len(seconds), 1, 4)
    vae = NS(encode=lambda x: NS(latent_dist=NS(sample=lambda: x)))
    monkeypatch.setattr(tangoflux, "load_vae", lambda *args: vae)
    monkeypatch.setattr(tangoflux, "read_clip", lambda path: (torch.randn(4, 8), 1))
    monkeypatch.setattr(tangoflux, "build_model", lambda c: model)
    monkeypatch.setattr(tangoflux, "load_weights", lambda *a: {"tensors": 2})
    monkeypatch.setattr(tangoflux, "optimize_loaded_model", lambda *a, **k: nullcontext())
    calls = []
    objective = preference_losses.crpo_flow_dpo_loss

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return objective(*args, **kwargs)

    monkeypatch.setattr(preference_losses, "crpo_flow_dpo_loss", capture)
    metrics = []
    tangoflux.train_tangoflux_lora(config, run_dir=tmp_path, log_event=lambda *a: None,
                                  update_metrics=lambda *a: metrics.append(a))
    assert calls == [dict(beta=2, sft_weight=0.3, anchor_alpha=0.1)]
    assert metrics[0][:2] == (1, 1) and (tmp_path / "final_adapter/lora.pt").is_file()
