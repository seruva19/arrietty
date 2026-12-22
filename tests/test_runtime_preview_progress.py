import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from arrietty.training.runtime_execute import _execute_native_trainer
from arrietty.training.runtime_io import update_run_metrics
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _managed(tmp_path: Path, mode: str) -> ManagedRun:
    return ManagedRun(
        record=RunRecord(
            run_id="preview-progress",
            project_name="test",
            model_variant="model",
            config_path=tmp_path / "config.yaml",
            output_dir=tmp_path,
            sample_dir=tmp_path / "samples",
            dataset_json=tmp_path / "dataset.json",
            tensor_dir=tmp_path / "tensors",
            run_mode=mode,
            status="running",
        ),
        capture_system_stats=False,
    )


def _install_trainer(monkeypatch, trainer) -> str:
    name = "_arrietty_preview_progress_test_backend"
    module = ModuleType(name)
    module.execute = trainer
    monkeypatch.setitem(sys.modules, name, module)
    return name


def test_checkpoint_previews_preserve_outer_optimizer_progress(tmp_path, monkeypatch):
    managed = _managed(tmp_path, "train")
    update_run_metrics(managed, current_step=8, total_steps=8, metrics={"loss": 1.95, "epoch": 8})
    training_metrics = dict(managed.record.latest_metrics)

    def generate(config, *, run_dir, log_event, update_metrics):
        assert managed.record.stage == "generate"
        log_event("info", "done", "Preview written", {"output": "preview.wav"})
        update_metrics(1, 1, {"output": "preview.wav"})

    module = _install_trainer(monkeypatch, generate)
    config = SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(backend="test"))
    for _ in range(9):
        _execute_native_trainer(managed, config, "preview", module, "execute")
        assert (managed.record.current_step, managed.record.total_steps) == (8, 8)
        assert managed.record.latest_metrics == training_metrics
        assert managed.last_metric_step == 8

    assert managed.record.stage == "generate"
    assert len([event for event in managed.events if event.kind == "done"]) == 9
    progress = [event for event in managed.events if event.kind == "generate"]
    assert len(progress) == 9  # Each preview retains its own completion progress.
    assert progress[-1].payload == {"output": "preview.wav", "current_step": 1, "total_steps": 1}
    # The backend-worker reducer only treats metric events as outer run counters.
    assert [event.message for event in managed.events if event.kind == "metric"] == ["Step 8/8"]


@pytest.mark.parametrize("mode,stage", [("generate", "generate"), ("train", "train")])
def test_top_level_native_operations_keep_run_metrics(tmp_path, monkeypatch, mode, stage):
    managed = _managed(tmp_path, mode)

    def execute(config, *, run_dir, log_event, update_metrics):
        assert managed.record.stage == stage
        update_metrics(1, 3, {"loss": 0.5})

    module = _install_trainer(monkeypatch, execute)
    config = SimpleNamespace(run_mode=mode, trainer=SimpleNamespace(backend="test"))
    _execute_native_trainer(managed, config, "test", module, "execute")

    assert (managed.record.current_step, managed.record.total_steps) == (1, 3)
    assert managed.record.latest_metrics["loss"] == 0.5
    assert managed.record.latest_metrics["ema_loss"] == 0.5
    assert managed.record.latest_metrics["ma5_loss"] == 0.5
    assert managed.events[-1].kind == "metric"
    assert managed.events[-1].message == "Step 1/3"
