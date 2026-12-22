from __future__ import annotations

import os
import sys
from pathlib import Path

from arrietty.acestep_runner import build_subprocess_env
from arrietty.runtime_python import python_executable


def test_python_executable_falls_back_when_process_title_hides_interpreter(monkeypatch) -> None:
    monkeypatch.setattr(sys, "executable", "")
    monkeypatch.setattr("arrietty.runtime_python.os.readlink", lambda path: "/env/bin/python3.11")

    assert python_executable() == "/env/bin/python3.11"


def test_python_executable_uses_path_without_procfs(monkeypatch) -> None:
    monkeypatch.setattr(sys, "executable", "")
    monkeypatch.setattr("arrietty.runtime_python.os.readlink", lambda path: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr("arrietty.runtime_python.shutil.which", lambda name: "/env/bin/python" if name == "python" else None)

    assert python_executable() == "/env/bin/python"


def test_subprocess_env_prioritizes_active_arrietty_package(tmp_path: Path) -> None:
    vendor = tmp_path / "vendor" / "backend"
    vendor.mkdir(parents=True)

    env = build_subprocess_env(vendor)
    entries = env["PYTHONPATH"].split(os.pathsep)

    import arrietty
    assert Path(entries[0]) == Path(arrietty.__file__).resolve().parent.parent
    assert entries[0] != str(tmp_path / "src")
    assert env["OLLAMA_VULKAN"] == "0"


def test_subprocess_env_disables_ollama_vulkan_even_when_enabled_globally(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OLLAMA_VULKAN", "1")
    vendor = tmp_path / "vendor" / "backend"
    vendor.mkdir(parents=True)
    assert build_subprocess_env(vendor)["OLLAMA_VULKAN"] == "0"


def test_subprocess_env_includes_funmusic_matcha_submodule(tmp_path: Path) -> None:
    vendor = tmp_path / "vendor" / "FunMusic"
    matcha = vendor / "third_party" / "Matcha-TTS"
    matcha.mkdir(parents=True)

    env = build_subprocess_env(vendor)
    entries = env["PYTHONPATH"].split(os.pathsep)

    assert str(matcha) in entries
    assert env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
