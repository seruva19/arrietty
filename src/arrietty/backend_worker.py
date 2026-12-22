from __future__ import annotations

import json
import os
import sys
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arrietty.backend_environments import WORKER_MARKER

if TYPE_CHECKING:
    from arrietty.training.runtime_state import RunRecord

MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def _configure_backend_process_environment(request: dict[str, Any]) -> None:
    """Apply backend-specific process policy before importing trainer modules."""
    record = request.get("record")
    if isinstance(record, dict) and record.get("backend") == "midi_ddsp":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = MIDI_DDSP_CUBLAS_WORKSPACE_CONFIG


def _record_from_dict(payload: dict[str, Any]) -> RunRecord:
    from arrietty.training.runtime_state import RunRecord

    values = dict(payload)
    values.pop("run_ref", None)  # Reconstructed from the unchanged record identity.
    for key in ("config_path", "output_dir", "sample_dir", "dataset_json", "tensor_dir"):
        values[key] = Path(values[key])
    values["graph_path"] = Path(values["graph_path"]) if values.get("graph_path") else None
    return RunRecord(**values)


def _write_message(payload: dict[str, Any], stream=None) -> None:
    destination = stream if stream is not None else sys.__stdout__
    destination.write(json.dumps(payload, ensure_ascii=False) + "\n")
    destination.flush()


def run_request(request: dict[str, Any]) -> int:
    _configure_backend_process_environment(request)
    from arrietty.training.runtime import TrainerManager
    from arrietty.training.runtime_state import ManagedRun

    os.environ[WORKER_MARKER] = "1"
    record = _record_from_dict(request["record"])
    managed = ManagedRun(
        record=record,
        log_level=request.get("log_level", "info"),
        capture_system_stats=bool(request.get("capture_system_stats", True)),
        metric_emit_every=max(int(request.get("metric_emit_every", 1)), 1),
    )
    manager = TrainerManager(Path(request["project_root"]))
    run_delegation = request.get("run_liveness_delegation")
    gpu_delegation = request.get("gpu_lease_delegation")
    if run_delegation is not None or gpu_delegation is not None:
        # Verify before starting a thread or writing into the claimed run.
        manager._queue.inherit(managed, run_delegation, gpu_delegation)
    from arrietty.training.events import RunEvent

    prior_events = request.get("prior_events", [])
    if not isinstance(prior_events, list):
        raise ValueError("prior_events must be a list")
    managed.events = [RunEvent(**event) for event in prior_events]
    if any(event.index != index for index, event in enumerate(managed.events)):
        raise ValueError("prior event indexes are not contiguous")
    thread = threading.Thread(target=manager._execute_run, args=(managed,), daemon=False)
    cursor = len(managed.events)
    from arrietty.training.worker_output import WorkerOutputCapture

    with WorkerOutputCapture(managed) as capture:
        def send_events() -> None:
            nonlocal cursor
            with managed.condition:
                events = managed.events[cursor:]
                cursor += len(events)
            for event in events:
                _write_message({"type": "event", "event": event.to_dict()}, capture.protocol)

        with redirect_stdout(capture.writer(1)), redirect_stderr(capture.writer(2)):
            thread.start()
            while thread.is_alive():
                with managed.condition:
                    if cursor >= len(managed.events) and thread.is_alive():
                        managed.condition.wait(timeout=0.25)
                send_events()
            thread.join()
            capture.drain()
            send_events()
        _write_message({"type": "result", "record": managed.record.to_dict()}, capture.protocol)
    return 0 if managed.record.status == "completed" else 1


def main() -> None:
    try:
        line = sys.stdin.readline()
        if not line:
            raise ValueError("backend worker expected one JSON request on stdin")
        request = json.loads(line)
        exit_code = run_request(request)
    except Exception as exc:
        _write_message({"type": "worker_error", "error": f"{type(exc).__name__}: {exc}"})
        exit_code = 1
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
