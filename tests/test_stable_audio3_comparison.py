"""Regression coverage for true upstream DoRA base comparison; CPU-only tests."""
import ast
import math
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.config_generation import StableAudio3Config, validate_generation_backend
from arrietty.training import runtime_execute
from arrietty.training.stable_audio3 import build_stable_audio3_generate_commands


def _config(tmp_path):
    config = RunConfig(project_name="sa3-comparison", output_dir=tmp_path / "run")
    config.trainer.backend = "stable_audio3"
    config.trainer.model_variant = "small-music-base"
    config.trainer.vendor_repo = tmp_path / "vendor"
    config.trainer.checkpoints_dir = tmp_path / "checkpoints"
    config.trainer.asset_offline_mode = True
    config.eval.adapter_path = tmp_path / "actual-saved.ckpt"
    config.eval.compare_base = True
    config.eval.seed = 17
    return config


@pytest.mark.parametrize("strength", [1.0, 0.7, -0.25, 0.0])
def test_comparison_uses_real_saved_adapter_and_exact_strength(tmp_path, monkeypatch, strength):
    config = _config(tmp_path)
    config.stable_audio3.lora_strength = strength
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=config.output_dir, sample_dir=config.output_dir / "samples"), stop_event=Event())
    generated, events = [], []
    monkeypatch.setattr(runtime_execute, "_execute_generate", lambda managed, variant: generated.append(variant))
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda managed, **event: events.append(event))
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("SA3 comparison must not create a zeroed adapter")
    monkeypatch.setattr(runtime_execute, "TemporaryDirectory", forbidden)
    from arrietty.training import adapter_baseline
    monkeypatch.setattr(adapter_baseline, "materialize_zero_adapter", forbidden)

    runtime_execute._execute_comparison(managed, config)

    assert len(generated) == 2
    assert [c.stable_audio3.lora_strength for c in generated] == [0.0, strength]
    assert all(c.eval.adapter_path == config.eval.adapter_path and not c.eval.compare_base and c.eval.seed == 17 for c in generated)
    assert [c.eval.audio_output for c in generated] == [config.output_dir / "comparison/base", config.output_dir / "comparison/lora"]
    assert [e["payload"]["variant"] for e in events] == ["base", "lora"]
    assert config.eval.compare_base and config.stable_audio3.lora_strength == strength
    for variant in generated:
        command, = build_stable_audio3_generate_commands(variant, run_dir=config.output_dir)
        assert command[command.index("--lora-ckpt-path") + 1] == str(config.eval.adapter_path)
        assert float(command[command.index("--lora-strength") + 1]) == variant.stable_audio3.lora_strength


def test_comparison_keeps_original_sample_scope_and_stop_behavior(tmp_path, monkeypatch):
    config = _config(tmp_path)
    samples = config.output_dir / "samples"
    config.eval.audio_output = samples / "checkpoint-review"
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=config.output_dir, sample_dir=samples), stop_event=Event())
    generated = []
    def execute(managed, variant):
        generated.append(variant)
        managed.stop_event.set()
    monkeypatch.setattr(runtime_execute, "_execute_generate", execute)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    runtime_execute._execute_comparison(managed, config)
    assert len(generated) == 1
    assert generated[0].eval.audio_output == config.eval.audio_output / "comparison/base"


@pytest.mark.parametrize("strength", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_strength_is_rejected(tmp_path, strength):
    config = _config(tmp_path)
    config.stable_audio3.lora_strength = strength
    with pytest.raises(ConfigError, match="lora_strength must be finite"):
        validate_generation_backend(config)


def test_strength_default_and_explicit_zero_roundtrip(tmp_path):
    assert StableAudio3Config.from_dict({}, base_dir=tmp_path).lora_strength == 1.0
    assert StableAudio3Config.from_dict({"lora_strength": 0}, base_dir=tmp_path).lora_strength == 0.0


def test_actual_vendor_dora_strength_zero_returns_original_weight():
    import torch
    # Execute the actual vendor class in a CPU namespace, without importing its
    # model-loading package or constructing any released model/weights.
    source = Path(__file__).resolve().parents[1] / "vendor/stable-audio-3/stable_audio_3/models/lora/model.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    actual = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LoRAParametrization")
    namespace = {"torch": torch, "nn": torch.nn, "math": math}
    exec(compile(ast.Module(body=[actual], type_ignores=[]), str(source), "exec"), namespace)
    weight = torch.arange(1, 25, dtype=torch.float32).reshape(4, 6)
    layer = namespace["LoRAParametrization"](6, 4, rank=2, lora_alpha=4, adapter_type="dora-rows", W0=weight)
    with torch.no_grad():
        layer.lora_A.fill_(0.7)
        layer.lora_B.fill_(-0.3)
        layer.magnitude.fill_(2.0)
        layer.lora_strength.fill_(1.0)
    assert not torch.equal(layer(weight), weight)
    with torch.no_grad():
        layer.lora_strength.fill_(0.0)
    assert torch.equal(layer(weight), weight)
