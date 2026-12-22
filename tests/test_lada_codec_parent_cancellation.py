"""Mock-only regressions; no real child processes or model imports."""
from __future__ import annotations

import io
import json
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from arrietty import lada_band_codec_component as component


def _posix(monkeypatch, parents=(42, 42)):
    parent = Mock(side_effect=parents)
    operating_system = SimpleNamespace(name="posix", getpid=lambda: 100,
                                      getpgrp=lambda: 100, getppid=parent, killpg=Mock())
    monkeypatch.setattr(component, "os", operating_system)
    monkeypatch.setattr(component, "_require_capture_proc", Mock())
    monkeypatch.setattr(component, "sys", SimpleNamespace(platform="linux"))
    handlers = Mock(return_value="previous")
    monkeypatch.setattr(component, "signal", SimpleNamespace(
        SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, SIGKILL=signal.SIGKILL, signal=handlers))
    prctl = Mock(return_value=0)
    monkeypatch.setattr(component.ctypes, "CDLL", Mock(return_value=SimpleNamespace(prctl=prctl)))
    return operating_system, handlers, prctl


@pytest.mark.parametrize("parents,registered", [((1,), False), ((42, 1), True)])
def test_parent_exit_on_either_side_of_registration_rejects_startup(monkeypatch, parents, registered):
    _, handlers, prctl = _posix(monkeypatch, parents)
    with pytest.raises(component.CodecComponentError, match="parent exited"):
        component._arm_capture_parent(42, [False])
    assert prctl.called is registered
    assert handlers.call_count == 4  # Both handlers restored after rejection.


def test_parent_notification_is_registered_after_handlers(monkeypatch):
    _, handlers, prctl = _posix(monkeypatch)
    def register(*args):
        assert handlers.call_count == 2
        assert args == (1, int(signal.SIGTERM), 0, 0, 0)
        return 0
    prctl.side_effect = register
    stopped = [False]
    previous = component._arm_capture_parent(42, stopped)
    assert len(previous) == 2
    handlers.call_args_list[0].args[1](signal.SIGTERM, None)
    assert stopped[0]


def test_failed_parent_binding_is_fail_closed(monkeypatch):
    _, handlers, prctl = _posix(monkeypatch)
    prctl.return_value = -1
    with pytest.raises(OSError, match="bind capture parent"):
        component._arm_capture_parent(42, [False])
    assert handlers.call_count == 4


def test_nonleader_cannot_arm_or_signal_a_foreign_group(monkeypatch):
    operating_system, handlers, _ = _posix(monkeypatch)
    operating_system.getpgrp = lambda: 99
    with pytest.raises(component.CodecComponentError, match="lead"):
        component._arm_capture_parent(42, [False])
    with pytest.raises(component.CodecComponentError, match="group"):
        component._stop_capture_group()
    handlers.assert_not_called()
    operating_system.killpg.assert_not_called()


def test_group_cleanup_includes_descendants_after_direct_child_exit(monkeypatch):
    operating_system, _, _ = _posix(monkeypatch)
    members = Mock(side_effect=[True, True, False])
    monkeypatch.setattr(component, "_posix_group_has_live_members", members)
    monkeypatch.setattr(component.time, "sleep", Mock())
    assert component._stop_capture_group()
    operating_system.killpg.assert_called_once_with(100, signal.SIGTERM)
    assert all(call.kwargs == {"exclude": 100} for call in members.call_args_list)


def test_unresponsive_descendants_escalate_to_complete_group_kill(monkeypatch):
    operating_system, _, _ = _posix(monkeypatch)
    monkeypatch.setattr(component, "_posix_group_has_live_members", lambda *a, **kw: True)
    with pytest.raises(component.CodecComponentError, match="survived SIGKILL"):
        component._stop_capture_group(seconds=0)
    assert [call.args for call in operating_system.killpg.call_args_list] == [
        (100, signal.SIGTERM), (100, signal.SIGKILL)]


@pytest.mark.parametrize("cancel_at", ["wait", "drain"])
def test_capture_parent_cancellation_cannot_publish_success(tmp_path, monkeypatch, cancel_at):
    stopped = None
    def arm(parent_pid, event):
        nonlocal stopped
        stopped = event
        return {}
    monkeypatch.setattr(component, "_arm_capture_parent", arm)
    cleanup = Mock(return_value=False)
    monkeypatch.setattr(component, "_stop_capture_group", cleanup)
    # Preserve the host pathlib flavour while mocking the POSIX liveness checks.
    monkeypatch.setattr(component, "os", SimpleNamespace(name="posix", getppid=lambda: 42))
    child = SimpleNamespace(stdout=io.BytesIO(b"partial"), stderr=io.BytesIO(),
                            wait=Mock(return_value=0))
    def poll():
        if cancel_at == "wait":
            stopped[0] = True
            return None
        return 0
    child.poll = poll
    class Reader:
        def __init__(self, target, args, daemon):
            self.target, self.args, self.alive = target, args, True
            assert daemon is True
        def start(self):
            self.target(*self.args)
        def is_alive(self):
            return self.alive
        def join(self, timeout):
            assert timeout == 0.05
            stopped[0] = True
            self.alive = False
    monkeypatch.setattr(component.threading, "Thread", Reader)
    popen = Mock(return_value=child)
    monkeypatch.setattr(component.subprocess, "Popen", popen)
    status = tmp_path / "process.json"
    assert component._capture(tmp_path / "stdout", tmp_path / "stderr", status,
                              ["unused-codec"], parent_pid=42) == 1
    receipt = json.loads(status.read_text())
    assert receipt["returncode"] == 0
    assert "capture cancelled or parent exited" in receipt["capture_errors"]
    assert (tmp_path / "stdout").read_bytes() == b"partial"
    assert cleanup.call_count == 2
    assert "preexec_fn" not in popen.call_args.kwargs


def test_signal_before_child_startup_does_not_launch_a_child(tmp_path, monkeypatch):
    def arm(parent_pid, event):
        event[0] = True
        return {}
    monkeypatch.setattr(component, "_arm_capture_parent", arm)
    monkeypatch.setattr(component, "_stop_capture_group", Mock(return_value=False))
    popen = Mock()
    monkeypatch.setattr(component.subprocess, "Popen", popen)
    with pytest.raises(component.CodecComponentError, match="before child startup"):
        component._capture(tmp_path / "stdout", tmp_path / "stderr", tmp_path / "status",
                           ["unused-codec"], parent_pid=42)
    popen.assert_not_called()
    assert not (tmp_path / "status").exists()


def test_windows_retains_job_ownership_without_posix_signals(monkeypatch):
    monkeypatch.setattr(component, "os", SimpleNamespace(name="nt"))
    require_proc = Mock(side_effect=AssertionError("Windows must not inspect /proc"))
    monkeypatch.setattr(component, "_require_capture_proc", require_proc)
    assert component._arm_capture_parent(42, [False]) == {}
    assert component._stop_capture_group() is False
    require_proc.assert_not_called()


@pytest.mark.parametrize("failure", ["other_posix", "missing_proc", "unreadable_stat", "wrong_identity"])
def test_unsupported_posix_capture_fails_before_codec_spawn(tmp_path, monkeypatch, failure):
    operating_system = SimpleNamespace(name="posix", getpid=lambda: 100,
                                      getpgrp=lambda: 100, listdir=Mock(return_value=["100"]))
    monkeypatch.setattr(component, "os", operating_system)
    monkeypatch.setattr(component, "sys", SimpleNamespace(
        platform="darwin" if failure == "other_posix" else "linux"))
    if failure == "missing_proc":
        operating_system.listdir.side_effect = FileNotFoundError("/proc")
    proc_stat = Mock(side_effect=lambda *a, **kw: io.StringIO(
        "100 (capture) S 42 99" if failure == "wrong_identity" else "100 (capture) S 42 100"))
    if failure == "unreadable_stat":
        proc_stat.side_effect = PermissionError("/proc/self/stat")
    monkeypatch.setattr(component, "open", proc_stat, raising=False)
    popen = Mock()
    monkeypatch.setattr(component.subprocess, "Popen", popen)
    with pytest.raises(component.CodecComponentError, match="Linux with readable /proc"):
        component._capture(tmp_path / "stdout", tmp_path / "stderr", tmp_path / "status",
                           ["unused-codec"], parent_pid=42)
    popen.assert_not_called()
    assert not (tmp_path / "status").exists()


def test_capture_command_binds_the_actual_launching_parent(tmp_path, monkeypatch):
    launch = Mock()
    monkeypatch.setattr(component, "run_owned_process", launch)
    component._capture_command(tmp_path / "python", ["codec"], tmp_path, "codec", None)
    argv = launch.call_args.args[0]
    assert argv[argv.index("--parent-pid") + 1] == str(component.os.getpid())
