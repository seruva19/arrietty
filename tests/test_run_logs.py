from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient

from arrietty.acestep_runner import build_subprocess_env
from arrietty.config import load_run_config
from arrietty.training.run_logs import LOG_HEADER_SIZE, LOG_LIMIT, append_run_log, read_run_logs
from arrietty.training.runtime import TrainerManager
from arrietty.training.runtime_io import run_subprocess
from arrietty.training.runtime_state import ManagedRun, RunRecord


def _managed(root: Path) -> ManagedRun:
    output = root / "output" / "r1"
    return ManagedRun(record=RunRecord(
        run_id="r1", project_name="Test", model_variant="base", config_path=root / "config.yaml",
        output_dir=output, sample_dir=output / "samples", dataset_json=output / "dataset.json",
        tensor_dir=output / "tensors", workflow_name="Saved workflow", sink_node_id="saved-sink",
        passport={"workflow": "Saved workflow", "variant": "base", "dataset": {"manifest_csv": "data.csv"},
                  "sink": "saved-sink", "output": str(output)},
    ))


def test_live_subprocess_streams_and_reloaded_api(tmp_path, monkeypatch):
    import arrietty.api as api
    import arrietty.contracts as contracts

    managed = _managed(tmp_path)
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div></div>", encoding="utf-8")
    monkeypatch.setattr(contracts.sysconfig, "get_path", lambda _: str(tmp_path / "missing-prefix"))
    monkeypatch.setattr(api, "get_trainer_manager", lambda _: SimpleNamespace(
        get_run=lambda run_id: managed.record.to_dict() if run_id == "r1" else None,
    ))
    live_app = api.create_app(tmp_path, trusted_test_client=True)
    release = tmp_path / "release"
    script = (
        "import pathlib,sys,time\n"
        "print('out-before', flush=True)\n"
        "print('err-before', file=sys.stderr, flush=True)\n"
        "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(.01)\n"
        "print('out-after', flush=True)\n"
        "print('err-after', file=sys.stderr, flush=True)\n"
    )
    errors = []

    def execute():
        try:
            run_subprocess(managed, [sys.executable, "-u", "-c", script, str(release)], cwd=tmp_path)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=execute)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        with managed.condition:
            while time.monotonic() < deadline:
                live = read_run_logs(managed.record.output_dir)
                if "out-before" in live["stdout"]["text"] and "err-before" in live["stderr"]["text"]:
                    break
                managed.condition.wait(timeout=0.1)
        assert "out-before" in live["stdout"]["text"]
        assert "err-before" in live["stderr"]["text"]
        assert "err-before" not in live["stdout"]["text"]
        assert "out-before" not in live["stderr"]["text"]
        assert managed.process is not None and managed.process.poll() is None
        with TestClient(live_app, base_url="http://127.0.0.1") as client:
            response = client.get("/api/runs/r1/logs")
            assert response.status_code == 200
            assert "out-before" in response.json()["stdout"]["text"]
            assert "err-before" in response.json()["stderr"]["text"]
    finally:
        release.write_text("go", encoding="utf-8")
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert not errors

    manager = TrainerManager(tmp_path)
    manager._store.upsert(managed.record.to_dict())
    reopened = TrainerManager(tmp_path)
    assert reopened.get_run("r1")["passport"] == managed.record.passport
    assert {event["payload"]["stream"] for event in reopened.get_events("r1", limit=20)
            if event["kind"] == "raw_log"} == {"stdout", "stderr"}
    monkeypatch.setattr(api, "get_trainer_manager", lambda _: reopened)
    with TestClient(api.create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        assert client.get("/api/runs/missing/logs").status_code == 404
        response = client.get("/api/runs/r1/logs")
        assert response.status_code == 200
        logs = response.json()
    assert logs["stdout"]["text"].splitlines() == ["out-before", "out-after"]
    assert logs["stderr"]["text"].splitlines() == ["err-before", "err-after"]


def test_bounded_streams_keep_recent_output_and_drain_both_pipes(tmp_path):
    managed = _managed(tmp_path)
    script = (
        "import sys,threading\n"
        "def write(stream, char):\n"
        " stream.write(char * 300000 + char + '-END\\n'); stream.flush()\n"
        "a=threading.Thread(target=write,args=(sys.stdout,'O')); a.start()\n"
        "write(sys.stderr,'E'); a.join()\n"
    )
    run_subprocess(managed, [sys.executable, "-u", "-c", script], cwd=tmp_path)
    logs = read_run_logs(managed.record.output_dir)
    for stream, marker in (("stdout", "O-END"), ("stderr", "E-END")):
        assert logs[stream]["truncated"] is True
        assert len(logs[stream]["text"].encode()) <= LOG_LIMIT
        assert logs[stream]["text"].splitlines()[-1].endswith(marker)
        assert (managed.record.output_dir / f".run-{stream}.log").stat().st_size <= LOG_LIMIT + LOG_HEADER_SIZE
    assert all(count <= 1024 for count in managed.classified_log_events.values())


def test_worker_stdout_remains_a_structured_protocol(tmp_path):
    managed = _managed(tmp_path)
    release = tmp_path / "worker-release"
    script = """
import json, os, subprocess, sys, time
from pathlib import Path
from arrietty.training.runtime import TrainerManager
from arrietty.training.runtime_io import emit_run_event
from arrietty.backend_worker import run_request
def execute(self, managed):
    print('worker stdout', flush=True)
    print('worker stderr', file=sys.stderr, flush=True)
    os.write(1, b'fd stdout\\n')
    os.write(2, b'fd stderr\\n')
    os.write(1, bytes([208]))
    os.write(1, bytes([159, 10]))
    subprocess.run([sys.executable, '-c', "import os; os.write(1,b'child stdout\\\\n'); os.write(2,b'child stderr\\\\n')"], check=True)
    emit_run_event(managed, level='info', kind='lifecycle', message='finished')
    while not Path(sys.argv[1]).exists(): time.sleep(.01)
    managed.record.status = 'completed'
TrainerManager._execute_run = execute
run_request(json.load(sys.stdin))
"""
    request = {"record": managed.record.to_dict(), "project_root": str(tmp_path), "prior_events": []}
    process = subprocess.Popen([sys.executable, "-u", "-c", script, str(release)], text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=build_subprocess_env(Path(__file__).resolve().parents[1]))
    assert process.stdin is not None
    process.stdin.write(json.dumps(request))
    process.stdin.close()
    process.stdin = None
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            logs = read_run_logs(managed.record.output_dir)
            if "child stdout" in logs["stdout"]["text"] and "child stderr" in logs["stderr"]["text"]:
                break
            if process.poll() is not None:
                break
            time.sleep(.02)
        assert process.poll() is None
        assert logs["stdout"]["text"].splitlines() == ["worker stdout", "fd stdout", "П", "child stdout"]
        assert logs["stderr"]["text"].splitlines() == ["worker stderr", "fd stderr", "child stderr"]
    finally:
        release.write_text("go", encoding="utf-8")
        output, error = process.communicate(timeout=30)
    assert process.returncode == 0, error
    messages = [json.loads(line) for line in output.splitlines()]
    assert any(item.get("event", {}).get("message") == "finished" for item in messages)
    assert messages[-1]["type"] == "result"
    logs = read_run_logs(managed.record.output_dir)
    assert logs["stdout"]["text"].splitlines() == ["worker stdout", "fd stdout", "П", "child stdout"]
    assert logs["stderr"]["text"].splitlines() == ["worker stderr", "fd stderr", "child stderr"]


def test_tail_storage_wrap_and_independent_streams(tmp_path):
    managed = _managed(tmp_path)
    append_run_log(managed, "stdout", "old-" + "x" * LOG_LIMIT)
    append_run_log(managed, "stdout", "-new")
    append_run_log(managed, "stderr", "error")
    logs = read_run_logs(managed.record.output_dir)
    assert logs["stdout"]["truncated"] and logs["stdout"]["text"].endswith("-new")
    assert logs["stderr"] == {"text": "error", "truncated": False}


def test_passport_is_captured_at_launch_and_survives_reload(tmp_path, monkeypatch):
    from arrietty.training.runtime import _update_record

    config = load_run_config(Path(__file__).resolve().parents[1] / "configs" / "rave" / "example.yaml")
    config.output_dir = tmp_path / "output"
    config.dataset.manifest_csv = tmp_path / "original.csv"
    manager = TrainerManager(tmp_path)
    monkeypatch.setattr(manager._queue, "register", lambda *_: None)
    monkeypatch.setattr(manager, "_execute_run", lambda _: None)
    record = manager.start_run(config, workflow_name="Original workflow", sink_node_id="sink-a", workflow_id="flow-a")
    manager.wait_for_run(record.run_id)
    passport = record.to_dict()["passport"]
    config.dataset.manifest_csv = tmp_path / "changed.csv"
    config.trainer.model_variant = "changed"
    exported = record.to_dict()
    exported["passport"]["dataset"]["manifest_csv"] = "changed"
    _update_record(record, {"passport": {"workflow": "changed"}})
    assert record.passport == passport
    assert passport["workflow"] == "Original workflow"
    assert passport["dataset"]["manifest_csv"] == str(tmp_path / "original.csv")
    assert passport["sink"] == "sink-a"
    assert passport["output"] == str(record.output_dir)
    assert TrainerManager(tmp_path).get_run(record.run_id)["passport"] == passport


def test_in_process_development_reports_per_run_log_scope(tmp_path, monkeypatch):
    from arrietty.training import runtime

    managed = _managed(tmp_path)
    managed.log_level = "error"
    manager = TrainerManager(tmp_path)
    config = load_run_config(Path(__file__).resolve().parents[1] / "configs" / "rave" / "example.yaml")
    calls = 0

    def load(_path):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("finish test")
        return config

    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", load)
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: False)
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda _: None)
    monkeypatch.setattr(manager, "_reserve", lambda *_: None)
    manager._execute_run_body(managed)
    scope = [event for event in managed.events if event.kind == "log_scope"]
    assert len(scope) == 1
    assert "shared stdout and stderr" in scope[0].message
    assert "subprocess output" in scope[0].message
