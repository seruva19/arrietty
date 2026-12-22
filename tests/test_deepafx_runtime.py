"""Fail-closed DeepAFx-ST boundary and controller-adaptation tests (no large assets)."""

import math
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.training import deepafx_st as runtime


def test_rejects_missing_pinned_assets(tmp_path):
    section = SimpleNamespace(source_path=str(tmp_path), checkpoint_path=None, asset_manifest=None)
    with pytest.raises(ConfigError, match="pinned upstream"):
        runtime.verify_assets(section)


def test_rejects_arbitrary_triples_manifest(tmp_path):
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("source_wav_path,reference_wav_path,target_wav_path\na.wav,b.wav,c.wav\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="recording_wav_path"):
        runtime._pairs(manifest)


def test_paired_halves_share_target_style(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    # Identical clean halves make the common target effect observable directly.
    half = torch.sin(torch.arange(4096) * 0.07).unsqueeze(0)
    monkeypatch.setattr(runtime, "_read_wav", lambda path, max_samples: torch.cat((half, half), dim=-1))
    torch.manual_seed(27)
    source, reference, target = runtime._paired_example(tmp_path / "dummy.wav", samples=4096)
    assert source.shape == reference.shape == target.shape == (1, 1, 4096)
    torch.testing.assert_close(reference, target)
    assert not torch.allclose(source, target)


def test_controller_lora_freezes_base_and_roundtrips():
    torch = pytest.importorskip("torch")
    from torch import nn

    class Controller(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8),
                                     nn.ReLU(), nn.Linear(8, 3), nn.Sigmoid())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.controller = Controller()

    model = Model()
    base_state = {key: value.clone() for key, value in model.state_dict().items()}
    targets = runtime._attach_lora(model, rank=2, alpha=4)
    assert targets == ("mlp.0", "mlp.2", "mlp.4")
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(not p.requires_grad for p in model.controller.mlp[0].base.parameters())
    x = torch.ones(2, 4)
    before = model.controller.mlp(x).detach().clone()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        loss = (model.controller.mlp(x) - 0.9).square().mean()
        loss.backward()
        optimizer.step()
    assert not torch.equal(before, model.controller.mlp(x))
    state = runtime._lora_state(model)
    assert len(state) == 6
    reloaded = Model()
    reloaded.load_state_dict(base_state)
    runtime._attach_lora(reloaded, rank=2, alpha=4)
    reloaded.load_state_dict(state, strict=False)
    torch.testing.assert_close(model.controller.mlp(x), reloaded.controller.mlp(x), atol=1e-6, rtol=1e-6)


def test_training_audit_observes_real_optimizer_boundary():
    torch = pytest.importorskip("torch")
    from torch import nn

    class Controller(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8),
                                     nn.ReLU(), nn.Linear(8, 3), nn.Sigmoid())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.controller = Controller()

    model = Model()
    runtime._attach_lora(model, rank=2, alpha=4)
    trainable = [value for value in model.parameters() if value.requires_grad]
    before = runtime._training_state_audit(model)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    loss = (model.controller.mlp(torch.ones(2, 4)) - 0.9).square().mean()
    loss.backward()
    grad_norm, learning_rate = runtime._optimizer_step(optimizer, trainable, 1.0)
    after = runtime._training_state_audit(model)

    assert math.isfinite(grad_norm) and grad_norm > 0
    assert learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    assert any(
        ".up.weight" in name and before["trainable"][name] != item
        for name, item in after["trainable"].items()
    )


def test_optimizer_rejects_zero_gradient_before_update():
    torch = pytest.importorskip("torch")
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()
    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        runtime._optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


def test_unsupported_generic_training_switches_fail_closed():
    config = SimpleNamespace(trainer=SimpleNamespace(batch_size=2),
                             lora=SimpleNamespace(target_modules=["controller"]))
    with pytest.raises(ConfigError, match="trainer.batch_size"):
        runtime._validate_training_options(config)
    config.trainer.batch_size = 1
    config.trainer.gradient_checkpointing = True
    with pytest.raises(ConfigError, match="trainer.gradient_checkpointing"):
        runtime._validate_training_options(config)


def test_training_calls_shared_callbacks_after_real_update(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.controller = nn.Module()
            self.controller.mlp = nn.Sequential(
                nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8),
                nn.ReLU(), nn.Linear(8, 4), nn.Sigmoid(),
            )
            self.hparams = SimpleNamespace(recon_losses=["mse"], recon_loss_weights=[1])
            self.recon_losses = {"mse": nn.MSELoss()}

        def forward(self, source, reference):
            return self.controller.mlp(source), None, None

    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("Test license", encoding="utf-8")
    monkeypatch.setattr(runtime, "verify_assets", lambda section: (source, tmp_path / "checkpoint", "a" * 64))
    monkeypatch.setattr(runtime, "_load_system", lambda *args: Model())
    monkeypatch.setattr(runtime, "_pairs", lambda path: [tmp_path / "recording.wav"])
    monkeypatch.setattr(runtime, "_paired_example", lambda path: (
        torch.ones(2, 4), torch.ones(2, 4), torch.full((2, 4), 0.9),
    ))
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", learning_rate=0.05, weight_decay=0.0),
        lora=SimpleNamespace(rank=2, alpha=4),
        deepafx_st=SimpleNamespace(paired_manifest_csv="unused.csv", max_steps=1),
    )
    metrics, events = [], []

    def update_metrics(current_step, total_steps, values):
        metrics.append((current_step, total_steps, values))

    def log_event(level, kind, message, payload):
        events.append((level, kind, message, payload))

    runtime.train_deepafx_st(
        config, run_dir=tmp_path / "run", log_event=log_event, update_metrics=update_metrics,
    )
    assert metrics[0][:2] == (1, 1)
    assert metrics[0][2]["grad_norm"] > 0
    assert metrics[0][2]["optimizer_steps"] == 1
    assert events[0][0:2] == ("info", "deepafx_st_train_complete")
    assert events[0][3]["frozen_equal"] is True
    assert (tmp_path / "run/final_adapter/training_audit.json").is_file()
