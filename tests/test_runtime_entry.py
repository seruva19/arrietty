from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_file_dispatch_uses_its_own_package_from_an_unrelated_cwd(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "arrietty" / "runtime_entry.py"
    roots = {"current": tmp_path / "current", "stale": tmp_path / "stale"}
    for label, root in roots.items():
        package = root / "arrietty"
        training = package / "training"
        training.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (training / "__init__.py").write_text("")
        (training / "songgen_preprocess_entry.py").write_text(
            f"def main():\n    print({label!r})\n    return 0\n"
        )
    dispatcher = roots["current"] / "arrietty" / "runtime_entry.py"
    shutil.copyfile(source, dispatcher)
    cwd = tmp_path / "vendor"
    cwd.mkdir()
    result = subprocess.run(
        [sys.executable, str(dispatcher), "songgen-preprocess"], cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(roots["stale"])},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "current"
