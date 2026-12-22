from __future__ import annotations

import hashlib
import io
import json
import signal
import subprocess
import sys
import tarfile
import textwrap
import time
from pathlib import Path

import pytest

from arrietty import diffsinger_source as source


class _Response(io.BytesIO):
    def __enter__(self):
        return self
    def __exit__(self, *_args):
        self.close()


def _archive(prefix: str, files: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
        root = tarfile.TarInfo(prefix); root.type = tarfile.DIRTYPE; bundle.addfile(root)
        for name, body in files.items():
            info = tarfile.TarInfo(f"{prefix}/{name}"); info.size = len(body)
            bundle.addfile(info, io.BytesIO(body))
    return stream.getvalue()


def test_production_source_pin_and_runtime_inventory_are_measured() -> None:
    assert source.REVISION == "4662c53a27a5ac662821eae23a7d71cfcff7356d"
    assert source.ARCHIVE_BYTES == 2_837_544
    assert source.ARCHIVE_SHA256 == "ebf3284e4bed4f25ac76ed9662878b1bbf16c28bdac6c51cc1f6367d8547b412"
    assert source.ARCHIVE_MEMBERS == 175
    names = {row[0] for row in source.SOURCE_FILES}
    assert {"LICENSE", "inference/svs/ds_e2e.py", "usr/diffsinger_task.py",
            "data_gen/singing/binarize.py", "usr/configs/midi/e2e/opencpop/ds100_adj_rel.yaml"} <= names
    assert all(not name.startswith(".git/") for name in names)


def test_offline_source_publish_verify_and_archive_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {"LICENSE": b"MIT", "pkg/main.py": b"print('ok')"}
    body = _archive(source.PREFIX, files)
    pins = tuple((name, len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items())
    monkeypatch.setattr(source, "SOURCE_FILES", pins)
    monkeypatch.setattr(source, "ARCHIVE_BYTES", len(body))
    monkeypatch.setattr(source, "ARCHIVE_SHA256", hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(source, "ARCHIVE_MEMBERS", 3)
    parent = tmp_path / "managed"; parent.mkdir(mode=0o700); parent.chmod(0o700)
    root = parent / "source"
    result = source.publish_diffsinger_source(root, opener=lambda *_a, **_k: _Response(body))
    assert result["revision"] == source.REVISION
    assert source.verify_diffsinger_source(root)["root"] == str(root)
    assert not list(parent.glob("*.tar.gz"))
    assert not (root / ".git").exists()


def test_source_tar_path_escape_is_rejected() -> None:
    info = tarfile.TarInfo(f"{source.PREFIX}/../escape.py")
    with pytest.raises(RuntimeError, match="Unsafe"):
        source._safe_member(info)


_TERMINATION_SCRIPT = textwrap.dedent(r"""
    import ctypes, os, signal, sys, time
    from pathlib import Path
    from arrietty import diffsinger_source as source
    root, ready = Path(sys.argv[1]), Path(sys.argv[2])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl')
    if os.getppid() == 1:
        raise RuntimeError('parent exited before setup')
    class Blocking:
        def __enter__(self): return self
        def __exit__(self, *_args): return None
        def read(self, _size):
            ready.write_text('ready')
            time.sleep(60)
            return b''
    source.ARCHIVE_BYTES = 1
    source.ARCHIVE_SHA256 = '0' * 64
    source.SOURCE_FILES = ()
    source.publish_diffsinger_source(root, opener=lambda *_a, **_k: Blocking())
""")


def _wait_for(path: Path, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert path.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="SIGTERM cleanup is Linux-only")
def test_subprocess_sigterm_removes_owned_stage_and_writes_receipt(tmp_path: Path) -> None:
    parent = tmp_path / "managed"; parent.mkdir(mode=0o700); parent.chmod(0o700)
    root, ready = parent / "source", tmp_path / "ready"
    child = subprocess.Popen([sys.executable, "-c", _TERMINATION_SCRIPT, str(root), str(ready)])
    _wait_for(ready)
    root.mkdir()
    (root / "foreign.txt").write_text("preserve")
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=10) != 0
    assert not list(parent.glob(".source.source-*"))
    assert (root / "foreign.txt").read_text() == "preserve"
    receipts = list(parent.glob(".diffsinger-source-receipt-*.json"))
    assert len(receipts) == 1
    payload = json.loads(receipts[0].read_text())
    assert payload["state"] == "failed" and payload["owned_stage_removed"] is True
    assert "SourcePublicationTerminated" in payload["detail"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent-death SIGTERM is Linux-only")
def test_parent_loss_delivers_sigterm_and_cleans_owned_stage(tmp_path: Path) -> None:
    parent = tmp_path / "managed"; parent.mkdir(mode=0o700); parent.chmod(0o700)
    root, ready, pid_file = parent / "source", tmp_path / "ready", tmp_path / "pid"
    wrapper = textwrap.dedent("""
        import subprocess, sys, time
        from pathlib import Path
        script, root, ready, pid_file = sys.argv[1:]
        child = subprocess.Popen([sys.executable, '-c', script, root, ready])
        Path(pid_file).write_text(str(child.pid))
        deadline = time.monotonic() + 10
        while not Path(ready).exists() and time.monotonic() < deadline: time.sleep(.02)
    """)
    subprocess.run([sys.executable, "-c", wrapper, _TERMINATION_SCRIPT, str(root), str(ready), str(pid_file)], check=True)
    _wait_for(pid_file); _wait_for(ready)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not list(parent.glob(".diffsinger-source-receipt-*.json")):
        time.sleep(0.02)
    assert not list(parent.glob(".source.source-*"))
    receipt = next(parent.glob(".diffsinger-source-receipt-*.json"))
    assert json.loads(receipt.read_text())["owned_stage_removed"] is True
