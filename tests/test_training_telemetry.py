from __future__ import annotations

from types import SimpleNamespace

from arrietty.training import runtime_io, runtime_metrics


def test_telemetry_smoothing_and_vram_alert(monkeypatch):
    record = SimpleNamespace(current_step=0, total_steps=10, latest_metrics={})
    managed = SimpleNamespace(
        record=record,
        started_monotonic=0.0,
        process=None,
        capture_system_stats=True,
        last_metric_step=-1,
        metric_emit_every=1,
        classified_log_events={},
        events=[],
        log_level="info",
    )
    losses = [2.0, 1.8, 1.6, 1.4, 1.2, 1.0]
    snap = {}
    for i, val in enumerate(losses, 1):
        snap = runtime_metrics.apply_telemetry_smoothing(
            managed,
            {"loss": val, "vram_allocated_mb": 23000.0 if i == 6 else 8000.0},
        )
    assert snap["ma5_loss"] == 1.4
    assert snap["ema_loss"] < 1.8
    assert snap["vram_alert"] == 1

    # Verify log parsing extracts epoch, max_epochs, and grad_norm
    captured = []
    monkeypatch.setattr(runtime_io, "emit_run_event", lambda *a, **kw: captured.append(kw))
    runtime_io.consume_log_line(managed, "Epoch 2/5 Step 4, Loss: 0.75 grad_norm=1.25")
    assert managed.record.latest_metrics["epoch"] == 2
    assert managed.record.latest_metrics["max_epochs"] == 5
    assert managed.record.latest_metrics["grad_norm"] == 1.25
    assert "ma5_loss" in managed.record.latest_metrics
    assert "ema_loss" in managed.record.latest_metrics


def test_telemetry_smoothing_persists_on_slotted_managed_run(tmp_path):
    from arrietty.training.runtime_state import ManagedRun, RunRecord

    rec = RunRecord(
        run_id="r-slot",
        project_name="p",
        model_variant="v",
        config_path=tmp_path / "cfg.toml",
        output_dir=tmp_path / "out",
        sample_dir=tmp_path / "samples",
        dataset_json=tmp_path / "dataset.json",
        tensor_dir=tmp_path / "tensors",
        workflow_name="w",
        backend="b",
        run_mode="train",
        status="running",
        started_at="2026-01-01T00:00:00Z",
        finished_at=None,
        stage="train",
        current_step=0,
        total_steps=2,
        latest_metrics={},
        error=None,
        scheduling={},
    )
    managed = ManagedRun(record=rec)
    s1 = runtime_metrics.apply_telemetry_smoothing(managed, {"loss": 1.0})
    s2 = runtime_metrics.apply_telemetry_smoothing(managed, {"loss": 3.0})
    assert s1["ma5_loss"] == 1.0
    assert s2["ma5_loss"] == 2.0
    assert s2["ema_loss"] == 1.4
