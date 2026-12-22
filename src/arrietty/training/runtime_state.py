from __future__ import annotations

import copy
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.artifact_contracts import RunRef, run_ref_from_record
from arrietty.training.events import RunEvent


@dataclass(slots=True)
class RunRecord:
    run_id: str
    project_name: str
    model_variant: str
    config_path: Path
    output_dir: Path
    sample_dir: Path
    dataset_json: Path
    tensor_dir: Path
    workflow_name: str | None = None
    graph_path: Path | None = None
    backend: str = ""
    run_mode: str = "train"
    status: str = "queued"
    started_at: str | None = None
    finished_at: str | None = None
    stage: str = "queued"
    current_step: int = 0
    total_steps: int = 0
    latest_metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    scheduling: dict[str, Any] = field(default_factory=dict)
    sink_node_id: str | None = None
    workflow_id: str | None = None
    passport: dict[str, Any] = field(default_factory=dict)

    @property
    def run_ref(self) -> RunRef:
        return run_ref_from_record(
            {
                'run_id': self.run_id,
                'project_name': self.project_name,
                'model_variant': self.model_variant,
                'backend': self.backend,
                'output_dir': str(self.output_dir),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "project_name": self.project_name,
            "model_variant": self.model_variant,
            "config_path": str(self.config_path),
            "output_dir": str(self.output_dir),
            "sample_dir": str(self.sample_dir),
            "dataset_json": str(self.dataset_json),
            "tensor_dir": str(self.tensor_dir),
            "workflow_name": self.workflow_name,
            "graph_path": str(self.graph_path) if self.graph_path else None,
            "sink_node_id": self.sink_node_id,
            "workflow_id": self.workflow_id,
            "passport": copy.deepcopy(self.passport),
            "backend": self.backend,
            "run_mode": self.run_mode,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stage": self.stage,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "latest_metrics": self.latest_metrics,
            "error": self.error,
            "scheduling": copy.deepcopy(self.scheduling),
            "run_ref": self.run_ref.to_dict(),
        }


@dataclass(slots=True)
class ManagedRun:
    record: RunRecord
    log_level: str = "info"
    capture_system_stats: bool = True
    condition: threading.Condition = field(default_factory=threading.Condition)
    thread: threading.Thread | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    process: subprocess.Popen[str] | None = None
    events: list[RunEvent] = field(default_factory=list)
    metric_emit_every: int = 1
    started_monotonic: float = field(default_factory=time.monotonic)
    started_wall_ns: int = field(default_factory=time.time_ns)
    last_metric_step: int = -1
    run_guard: Any | None = None
    gpu_lease: Any | None = None
    resources_reserved: bool = False
    inherited_ownership: bool = False
    queue_observable: bool = False
    worker_active: bool = False
    finalization_config: Any | None = None
    completion_ready: bool = False
    active_child_run_id: str | None = None
    validation_only: bool = False
    finalized: bool = False
    log_notice_times: dict[str, float] = field(default_factory=dict)
    log_notice_counts: dict[str, int] = field(default_factory=dict)
    classified_log_events: dict[str, int] = field(default_factory=dict)
    _loss_window: list[float] = field(default_factory=list)
    _ema_loss: float | None = None
