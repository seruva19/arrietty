from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from arrietty.owned_process import OwnedProcessCancelled, run_owned_process
from arrietty import owned_process


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group regression")
def test_cancellation_waits_for_term_ignoring_grandchild(tmp_path: Path) -> None:
    identities = tmp_path / "identities.json"
    script = tmp_path / "tree.py"
    script.write_text(
        """
import json, os, signal, subprocess, sys, time
child = subprocess.Popen([
    sys.executable, "-c",
    "import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "p=os.environ['GRANDCHILD']; t=p+'.tmp'; "
    "f=open(t, 'w'); f.write(str(os.getpid())); f.close(); os.replace(t, p); time.sleep(120)",
], env={**os.environ, "GRANDCHILD": sys.argv[2]})
temporary = sys.argv[1] + ".tmp"
with open(temporary, "w") as stream:
    json.dump({"parent": os.getpid(), "child": child.pid}, stream)
os.replace(temporary, sys.argv[1])
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
time.sleep(120)
""".strip(),
        encoding="utf-8",
    )
    grandchild = tmp_path / "grandchild.pid"

    def cancel_when_started() -> bool:
        return identities.is_file() and grandchild.is_file()

    with pytest.raises(OwnedProcessCancelled):
        run_owned_process(
            [sys.executable, str(script), str(identities), str(grandchild)],
            cancel_requested=cancel_when_started,
            poll_seconds=0.01,
            terminate_seconds=0.1,
        )

    pids = list(json.loads(identities.read_text()).values()) + [int(grandchild.read_text())]
    for pid in pids:
        status = Path(f"/proc/{pid}/stat")
        if status.exists():
            assert status.read_text().split()[2] == "Z"


def test_pre_spawn_cancellation_does_not_start_command(tmp_path: Path) -> None:
    marker = tmp_path / "started"
    with pytest.raises(OwnedProcessCancelled):
        run_owned_process(
            [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('bad')"],
            cancel_requested=lambda: True,
        )
    assert not marker.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group regression")
def test_callback_exception_terminates_owned_child_tree(tmp_path: Path) -> None:
    identities = tmp_path / "identities.json"
    script = tmp_path / "tree.py"
    script.write_text(
        """
import json, os, signal, subprocess, sys, time
child = subprocess.Popen([
    sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
])
temporary = sys.argv[1] + ".tmp"
with open(temporary, "w") as stream:
    json.dump({"parent": os.getpid(), "child": child.pid}, stream)
os.replace(temporary, sys.argv[1])
time.sleep(120)
""".strip(),
        encoding="utf-8",
    )

    def callback() -> bool:
        if identities.exists():
            raise KeyboardInterrupt
        return False

    with pytest.raises(KeyboardInterrupt):
        run_owned_process(
            [sys.executable, str(script), str(identities)],
            cancel_requested=callback, poll_seconds=0.01, terminate_seconds=0.1,
        )
    for pid in json.loads(identities.read_text()).values():
        status = Path(f"/proc/{pid}/stat")
        if status.exists():
            assert status.read_text().split()[2] == "Z"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group regression")
def test_successful_leader_exit_waits_for_inherited_grandchild_cleanup(
    tmp_path: Path,
) -> None:
    identity = tmp_path / "grandchild.pid"
    script = tmp_path / "exit_with_child.py"
    script.write_text(
        """
import os, signal, subprocess, sys, time
child = subprocess.Popen([
    sys.executable, "-c",
    "import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "p=os.environ['IDENTITY']; t=p+'.tmp'; "
    "f=open(t, 'w'); f.write(str(os.getpid())); f.close(); os.replace(t, p); time.sleep(120)",
], env={**os.environ, "IDENTITY": sys.argv[1]})
while not os.path.exists(sys.argv[1]):
    time.sleep(0.001)
""".strip(),
        encoding="utf-8",
    )

    run_owned_process(
        [sys.executable, str(script), str(identity)],
        poll_seconds=0.01, terminate_seconds=0.1,
    )

    pid = int(identity.read_text())
    status = Path(f"/proc/{pid}/stat")
    if status.exists():
        assert status.read_text().split()[2] == "Z"


def test_finalized_cancellation_does_not_cleanup_group_twice(monkeypatch) -> None:
    process = type("Process", (), {"pid": 123})()
    calls: list[int] = []
    monkeypatch.setattr(owned_process.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(owned_process, "_peek_posix_returncode", lambda _p: None)
    monkeypatch.setattr(
        owned_process, "_terminate_posix_group",
        lambda current, _timeout: calls.append(current.pid),
    )
    with pytest.raises(OwnedProcessCancelled):
        owned_process._run_posix(["ignored"], lambda: True, 0.01, 0.01)
    assert calls == [123]


def test_finalized_nonzero_exit_does_not_cleanup_group_twice(monkeypatch) -> None:
    process = type("Process", (), {"pid": 321})()
    calls: list[int] = []
    monkeypatch.setattr(owned_process.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(owned_process, "_peek_posix_returncode", lambda _p: 7)
    monkeypatch.setattr(
        owned_process, "_posix_group_has_live_members", lambda *a, **k: True,
    )
    monkeypatch.setattr(
        owned_process, "_terminate_posix_group",
        lambda current, _timeout: calls.append(current.pid),
    )
    with pytest.raises(owned_process.subprocess.CalledProcessError) as raised:
        owned_process._run_posix(["ignored"], lambda: False, 0.01, 0.01)
    assert raised.value.returncode == 7
    assert calls == [321]


def test_callback_error_is_preserved_after_cleanup(monkeypatch) -> None:
    class CallbackFailure(RuntimeError):
        pass

    process = type("Process", (), {"pid": 456})()
    monkeypatch.setattr(owned_process.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(owned_process, "_peek_posix_returncode", lambda _p: None)

    def callback() -> bool:
        raise CallbackFailure("callback failed")

    cleaned: list[int] = []

    def cleanup(current, _timeout) -> None:
        cleaned.append(current.pid)

    monkeypatch.setattr(owned_process, "_terminate_posix_group", cleanup)
    with pytest.raises(CallbackFailure, match="callback failed"):
        owned_process._run_posix(["ignored"], callback, 0.01, 0.01)
    assert cleaned == [456]
