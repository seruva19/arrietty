from __future__ import annotations

import threading
from pathlib import Path

from arrietty.training.runtime_io import consume_log_line
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _managed(tmp_path: Path, *, total_steps: int) -> ManagedRun:
    record = RunRecord(
        run_id="telemetry-test",
        project_name="ACE-Step Training",
        model_variant="xl_base",
        config_path=tmp_path / "config.yaml",
        output_dir=tmp_path,
        sample_dir=tmp_path / "samples",
        dataset_json=tmp_path / "dataset.json",
        tensor_dir=tmp_path / "tensors",
        status="running",
        stage="train",
        total_steps=total_steps,
    )
    return ManagedRun(record=record, stop_event=threading.Event())


def test_consume_log_line_preserves_step_total_steps_across_epoch_lines(tmp_path: Path) -> None:
    managed = _managed(tmp_path, total_steps=120)
    managed.record.latest_metrics["steps_per_epoch"] = 12
    consume_log_line(managed, "[OK] Epoch 1/10 in 15.5s")
    assert managed.record.latest_metrics["epoch"] == 1
    assert managed.record.latest_metrics["max_epochs"] == 10
    assert managed.record.total_steps == 120

    consume_log_line(managed, "Epoch 2, Step 20, Loss: 0.9123")
    assert managed.record.current_step == 20
    assert managed.record.total_steps == 120
    assert managed.record.latest_metrics["loss"] == 0.9123

    consume_log_line(managed, "[OK] Epoch 2/10 in 5.2s")
    assert managed.record.total_steps == 120


def test_consume_log_line_expands_epoch_initialized_total_steps(tmp_path: Path) -> None:
    managed = _managed(tmp_path, total_steps=10)
    consume_log_line(managed, "[OK] Epoch 1/10 in 15.5s")
    consume_log_line(managed, "Epoch 2, Step 20, Loss: 0.9500")
    assert managed.record.current_step == 20
    assert managed.record.total_steps >= 20

    consume_log_line(managed, "[OK] Epoch 2/10 in 5.2s")
    assert managed.record.total_steps == 100
    assert managed.record.latest_metrics["epoch"] == 2
    assert managed.record.latest_metrics["max_epochs"] == 10


def test_acestep_default_adapter_name_sanitizes_dots() -> None:
    import importlib.util

    lifecycle_path = Path(__file__).resolve().parents[1] / "vendor" / "ACE-Step-1.5" / "acestep" / "core" / "generation" / "handler" / "lora" / "lifecycle.py"
    source = lifecycle_path.read_text(encoding="utf-8")
    assert '.replace(".", "_")' in source
    spec = importlib.util.spec_from_file_location("_test_acestep_lifecycle", lifecycle_path)
    assert spec is not None
    # Verify helper logic directly without importing heavy vendor deps
    import os

    ns: dict[str, object] = {"os": os}
    start = source.index("def _default_adapter_name_from_path")
    end = source.index("\ndef add_lora", start)
    exec(source[start:end], ns)
    fn = ns["_default_adapter_name_from_path"]
    assert callable(fn)
    assert fn("/tmp/checkpoints/epoch_10_loss_0.8389") == "epoch_10_loss_0_8389"
    assert fn("/tmp/final/") == "final"
