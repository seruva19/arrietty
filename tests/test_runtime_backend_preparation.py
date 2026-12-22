from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.backend_environments import BackendEnvironment
from arrietty.backend_preparation import PreparedEnvironmentIdentityError
from arrietty.training import runtime
from arrietty.training.runtime import TrainerManager
from arrietty.training.runtime_state import ManagedRun, RunRecord
from arrietty.owned_process import OwnedProcessCancelled


def _managed(tmp_path: Path, backend: str = "acestep") -> ManagedRun:
    output = tmp_path / "runs" / "one"
    return ManagedRun(record=RunRecord(
        run_id="one", project_name="test", model_variant="base",
        config_path=tmp_path / "config.yaml", output_dir=output,
        sample_dir=output / "samples", dataset_json=output / "dataset.json",
        tensor_dir=output / "tensors", backend=backend,
    ))


def _config(backend: str = "acestep", *, offline: bool = False):
    return SimpleNamespace(trainer=SimpleNamespace(
        backend=backend, asset_offline_mode=offline,
    ))


@pytest.mark.parametrize("worker_started", [True, False])
def test_failed_backend_worker_preserves_reported_start_time(
    tmp_path, monkeypatch, worker_started,
):
    managed = _managed(tmp_path)
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    (tmp_path / ".acestep.use.lock").write_text("lease", encoding="utf-8")
    started_at = "2026-10-15T12:34:56.123456+00:00"
    messages = []
    if worker_started:
        messages.append({
            "type": "event",
            "event": {
                "index": 0,
                "timestamp": started_at,
                "level": "info",
                "kind": "lifecycle",
                "message": "Run started.",
                "payload": {},
            },
        })
    class FakeInput(io.StringIO):
        def close(self):
            self.closed_by_runtime = True

    class FakeProcess:
        def __init__(self):
            self.stdin = FakeInput()
            self.stdout = iter(json.dumps(message) + "\n" for message in messages)
            self.returncode = -11

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    if sys.platform == "win32":
        from arrietty import owned_process

        class FakeJob:
            def terminate(self):
                pass

            def close(self):
                pass

        monkeypatch.setattr(owned_process, "WindowsProcessJob", FakeJob)
        monkeypatch.setattr(owned_process, "WindowsJobPopen", lambda *args, **kwargs: FakeProcess())
    else:
        monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    manager = TrainerManager(tmp_path)

    with pytest.raises(RuntimeError, match="Backend worker exited with code -11") as caught:
        manager._execute_in_backend_environment(managed, python)
    manager._finish_dispatch_failure(managed, caught.value)

    persisted = json.loads((managed.record.output_dir / "run.json").read_text(encoding="utf-8"))
    assert persisted["started_at"] == (started_at if worker_started else None)
    assert persisted["status"] == "failed"
    assert persisted["stage"] == "failed"
    assert persisted["finished_at"] is not None
    assert persisted["error"] == "Backend worker exited with code -11: no diagnostic output"


def test_installed_release_prepares_absent_environment_before_dispatch(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    python = tmp_path / "env" / "bin" / "python"
    environment = BackendEnvironment("acestep", "acestep", python.parent.parent, python, "1", True)
    progress = []
    available = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config())
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: environment if kwargs.get("root") or available else None,
    )

    def ensure(backend, **kwargs):
        progress.append(backend)
        available.append(True)
        assert not kwargs["cancel_requested"]()
        kwargs["progress"]("Installing dependencies for acestep.")
        return environment

    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment", ensure)
    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment",
        lambda backend, **kwargs: environment,
    )
    dispatched = []
    monkeypatch.setattr(TrainerManager, "_execute_in_backend_environment",
                        lambda self, run, executable: dispatched.append(executable))
    TrainerManager(tmp_path)._execute_run(managed)

    assert progress == ["acestep"] and dispatched == [python]
    assert [event.kind for event in managed.events] == ["environment", "environment"]
    assert managed.events[0].message.startswith("Preparing dependencies")


def test_installer_cancellation_is_recorded_as_cancelled(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config())
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment", lambda backend, **kwargs: None,
    )

    def cancel(backend, **kwargs):
        assert not kwargs["cancel_requested"]()
        raise OwnedProcessCancelled("Backend dependency installation was cancelled.")

    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment", cancel)
    TrainerManager(tmp_path)._execute_run(managed)
    assert managed.record.status == "cancelled"
    assert any(event.kind == "control" and "cancel" in event.message.lower()
               for event in managed.events)


def test_dispatch_holds_environment_use_lease_until_worker_exit(tmp_path, monkeypatch):
    from arrietty.backend_preparation import _environment_replacement_lock

    managed = _managed(tmp_path, backend="rave")
    python = tmp_path / "envs" / "rave" / "bin" / "python"
    environment = BackendEnvironment("rave", "rave", python.parent.parent, python, "1", True)
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config("rave"))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: environment,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment",
        lambda backend, **kwargs: environment,
    )

    def dispatch(self, run, executable):
        assert executable == python
        with pytest.raises(TimeoutError, match="in use"):
            with _environment_replacement_lock(environment.root.parent, "rave", timeout=0):
                pytest.fail("repair overlapped a backend worker")

    monkeypatch.setattr(TrainerManager, "_execute_in_backend_environment", dispatch)
    TrainerManager(tmp_path)._execute_run(managed)


def test_installed_release_repairs_invalid_environment_before_dispatch(tmp_path, monkeypatch):
    managed = _managed(tmp_path, backend="rave")
    python = tmp_path / "envs" / "rave" / "bin" / "python"
    invalid = BackendEnvironment("rave", "rave", python.parent.parent, python, "0", False, "stale")
    valid = BackendEnvironment("rave", "rave", python.parent.parent, python, "1", True)
    states = iter((invalid, valid, valid))
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config("rave"))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: next(states),
    )
    prepared = []
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda backend, **kwargs: prepared.append(backend) or valid,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment",
        lambda backend, **kwargs: valid,
    )
    dispatched = []
    monkeypatch.setattr(
        TrainerManager, "_execute_in_backend_environment",
        lambda self, run, executable: dispatched.append(executable),
    )
    TrainerManager(tmp_path)._execute_run(managed)
    assert prepared == ["rave"] and dispatched == [python]


def test_offline_installed_release_fails_before_preparation(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    called = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config(offline=True))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda backend: None)
    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment",
                        lambda *args, **kwargs: called.append(True))
    TrainerManager(tmp_path)._execute_run(managed)

    assert called == []
    assert managed.record.status == "failed"
    assert "offline mode forbids automatic dependency preparation" in managed.record.error


def test_exact_offline_environment_dispatches_without_preparation(tmp_path, monkeypatch):
    managed = _managed(tmp_path, backend="rave")
    python = tmp_path / "envs" / "rave" / "bin" / "python"
    environment = BackendEnvironment("rave", "rave", python.parent.parent, python, "1", True)
    prepared = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config("rave", offline=True))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: environment,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment",
        lambda backend, **kwargs: environment,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda *args, **kwargs: prepared.append(True),
    )
    dispatched = []
    monkeypatch.setattr(
        TrainerManager,
        "_execute_in_backend_environment",
        lambda self, run, executable: dispatched.append(executable),
    )

    TrainerManager(tmp_path)._execute_run(managed)

    assert prepared == []
    assert dispatched == [python]


def test_stale_identity_repairs_once_then_revalidates_under_lease(tmp_path, monkeypatch):
    managed = _managed(tmp_path, backend="rave")
    python = tmp_path / "envs" / "rave" / "bin" / "python"
    environment = BackendEnvironment("rave", "rave", python.parent.parent, python, "1", True)
    validations = []
    prepared = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config("rave"))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: environment,
    )

    def validate(backend, **kwargs):
        validations.append(backend)
        if len(validations) == 1:
            raise PreparedEnvironmentIdentityError("stale policy")
        return environment

    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment", validate
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda backend, **kwargs: prepared.append(backend) or environment,
    )
    dispatched = []
    monkeypatch.setattr(
        TrainerManager,
        "_execute_in_backend_environment",
        lambda self, run, executable: dispatched.append(executable),
    )

    TrainerManager(tmp_path)._execute_run(managed)

    assert prepared == ["rave"]
    assert validations == ["rave", "rave"]
    assert dispatched == [python]


def test_stale_offline_identity_fails_without_preparation(tmp_path, monkeypatch):
    managed = _managed(tmp_path, backend="rave")
    python = tmp_path / "envs" / "rave" / "bin" / "python"
    environment = BackendEnvironment("rave", "rave", python.parent.parent, python, "1", True)
    prepared = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config("rave", offline=True))
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr(
        "arrietty.backend_environments.backend_environment",
        lambda backend, **kwargs: environment,
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.validate_prepared_backend_environment",
        lambda backend, **kwargs: (_ for _ in ()).throw(
            PreparedEnvironmentIdentityError("stale policy")
        ),
    )
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda *args, **kwargs: prepared.append(True),
    )

    TrainerManager(tmp_path)._execute_run(managed)

    assert prepared == []
    assert managed.record.status == "failed"
    assert "stale policy" in managed.record.error


def test_source_runtime_keeps_explicit_local_execution_path(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    loads = iter((_config(),))
    called = []
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)

    def load(path):
        try:
            return next(loads)
        except StopIteration:
            raise RuntimeError("local execution reached") from None

    monkeypatch.setattr(runtime, "load_run_config", load)
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: False)
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda backend: None)
    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment",
                        lambda *args, **kwargs: called.append(True))
    TrainerManager(tmp_path)._execute_run(managed)

    assert called == []
    assert managed.record.status == "failed"
    assert managed.record.error == "local execution reached"


def test_worker_marker_skips_preparation(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    called = []
    monkeypatch.setenv("ARRIETTY_BACKEND_WORKER", "1")
    monkeypatch.setattr(runtime, "load_run_config",
                        lambda path: (_ for _ in ()).throw(RuntimeError("worker execution reached")))
    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment",
                        lambda *args, **kwargs: called.append(True))
    TrainerManager(tmp_path)._execute_run(managed)
    assert called == [] and managed.record.error == "worker execution reached"


def test_cancel_during_preparation_finishes_cancelled(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config())
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda backend: None)

    def ensure(backend, **kwargs):
        managed.stop_event.set()
        kwargs["progress"]("Installing dependencies for acestep.")

    monkeypatch.setattr("arrietty.backend_preparation.ensure_backend_environment", ensure)
    TrainerManager(tmp_path)._execute_run(managed)
    assert managed.record.status == managed.record.stage == "cancelled"
    assert managed.record.error is None
    assert managed.events[-1].kind == "control"


def test_pre_cancel_avoids_distribution_inspection(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    managed.stop_event.set()
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config())
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda backend: None)
    monkeypatch.setattr(runtime, "_installed_release_runtime",
                        lambda: (_ for _ in ()).throw(AssertionError("distribution inspected")))
    TrainerManager(tmp_path)._execute_run(managed)
    assert managed.record.status == "cancelled"


def test_preparation_failure_uses_dispatch_failure_record(tmp_path, monkeypatch):
    managed = _managed(tmp_path)
    monkeypatch.delenv("ARRIETTY_BACKEND_WORKER", raising=False)
    monkeypatch.setattr(runtime, "load_run_config", lambda path: _config())
    monkeypatch.setattr(runtime, "_installed_release_runtime", lambda: True)
    monkeypatch.setattr("arrietty.backend_environments.backend_environment", lambda backend: None)
    monkeypatch.setattr(
        "arrietty.backend_preparation.ensure_backend_environment",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("install failed")),
    )
    TrainerManager(tmp_path)._execute_run(managed)
    assert managed.record.status == managed.record.stage == "failed"
    assert managed.record.error == "install failed"
    assert managed.events[-1].kind == "failure"


def test_distribution_provenance_rejects_editable_and_mismatched_import(tmp_path, monkeypatch):
    imported = Path(runtime.__file__).resolve().parents[1] / "__init__.py"

    class Distribution:
        files = (Path("arrietty/__init__.py"),)

        def locate_file(self, item):
            return imported

        def read_text(self, name):
            return '{"url":"file:///checkout","dir_info":{"editable":true}}'

    monkeypatch.setattr(runtime.metadata, "distribution", lambda name: Distribution())
    assert runtime._installed_release_runtime() is False
    Distribution.locate_file = lambda self, item: tmp_path / "other" / "arrietty" / "__init__.py"
    Distribution.read_text = lambda self, name: None
    assert runtime._installed_release_runtime() is False


def test_distribution_provenance_accepts_wheel_and_sdist_but_rejects_malformed(monkeypatch):
    imported = Path(runtime.__file__).resolve().parents[1] / "__init__.py"

    class Distribution:
        files = (Path("arrietty/__init__.py"),)
        direct = '{"url":"file:///release.whl","archive_info":{"hashes":{"sha256":"00"}}}'

        def locate_file(self, item):
            return imported

        def read_text(self, name):
            return self.direct

    distribution = Distribution()
    monkeypatch.setattr(runtime.metadata, "distribution", lambda name: distribution)
    assert runtime._installed_release_runtime() is True
    distribution.direct = '{"url":"https://index.example/arrietty.tar.gz","archive_info":{}}'
    assert runtime._installed_release_runtime() is True
    distribution.direct = "not-json"
    with pytest.raises(ConfigError, match="direct_url.json is invalid"):
        runtime._installed_release_runtime()
