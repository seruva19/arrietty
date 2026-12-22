"""Shared pytest fixtures and path setup for the arrietty test-suite.

The project uses a src-layout (`src/arrietty`). Rather than depend on the package
being installed or on the caller exporting PYTHONPATH, insert `src/` onto sys.path
here so `pytest tests/` works from a bare checkout.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if os.environ.get("ARRIETTY_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Synthetic CPU stand-in engines are disabled in production/Studio; enable only for automated tests.
os.environ.setdefault("ARRIETTY_ALLOW_SYNTHETIC_CPU_ENGINE", "1")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def bind_lada_codec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Bind one test-only component while keeping other paths on real checks."""
    from arrietty import lada_band_codec_component

    root = tmp_path / "codec-component"
    real_status = lada_band_codec_component.codec_component_status

    def status(path):
        if Path(path) == root:
            return {"metadata_ready": True}
        return real_status(path)

    monkeypatch.setattr(lada_band_codec_component, "codec_component_status", status)

    def bind(graph):
        model = next(node for node in graph["nodes"] if node["id"] == "model")
        model["params"]["codec_component_root"] = str(root)

    return bind
