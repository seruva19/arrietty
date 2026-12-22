from pathlib import Path

from arrietty.training.runtime_io import classify_log_line, emit_run_event, is_fatal_log_line, update_run_metrics
from arrietty.training.runtime_state import ManagedRun, RunRecord


def test_detects_vendor_failure_with_zero_exit_code() -> None:
    assert is_fatal_log_line("TRAINING FAILED -- 0 steps executed")
    assert is_fatal_log_line("[FAIL] Training failed: invalid dataset")
    assert not is_fatal_log_line("Training complete")


def test_zero_failure_summary_is_not_an_error() -> None:
    assert classify_log_line("INFO Preprocessing complete: 1/1 processed, 0 failed") == "log"
    assert classify_log_line("0 failures, 0 errors") == "log"
    assert classify_log_line("Preprocessing complete: 0/1 processed, 1 failed") == "error"
    assert classify_log_line("0 failed, 1 error") == "error"
    assert classify_log_line("ERROR: 0 failed") == "error"
    assert classify_log_line("100 failed") == "error"


def _managed_run(tmp_path: Path, **kwargs: object) -> ManagedRun:
    record = RunRecord(
        run_id="test-run",
        project_name="test",
        model_variant="model",
        config_path=tmp_path / "config.yaml",
        output_dir=tmp_path,
        sample_dir=tmp_path / "samples",
        dataset_json=tmp_path / "dataset.json",
        tensor_dir=tmp_path / "tensors",
    )
    return ManagedRun(record=record, **kwargs)


def test_warning_log_level_filters_info_but_preserves_lifecycle(tmp_path: Path) -> None:
    managed = _managed_run(tmp_path, log_level="warning")

    emit_run_event(managed, level="info", kind="log", message="hidden")
    emit_run_event(managed, level="info", kind="lifecycle", message="started")
    emit_run_event(managed, level="warning", kind="log", message="visible")

    assert [event.message for event in managed.events] == ["started", "visible"]


def test_disabled_system_stats_removes_system_metric_keys(tmp_path: Path) -> None:
    managed = _managed_run(tmp_path, capture_system_stats=False)

    update_run_metrics(
        managed,
        current_step=2,
        total_steps=10,
        metrics={"loss": 0.25, "peak_vram_gb": 12.5, "throughput": 3.0},
    )

    assert managed.record.latest_metrics["loss"] == 0.25
    assert "peak_vram_gb" not in managed.record.latest_metrics
    assert "throughput" not in managed.record.latest_metrics


def test_metrics_are_emitted_as_realtime_monitor_events(tmp_path: Path) -> None:
    managed = _managed_run(tmp_path)

    update_run_metrics(managed, current_step=1, total_steps=10, metrics={"loss": 0.5})

    event = managed.events[-1]
    assert event.kind == "metric"
    assert event.payload["loss"] == 0.5
    assert event.payload["steps_per_second"] > 0
