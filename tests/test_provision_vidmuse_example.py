from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

from arrietty.graph_compile import compile_graph_spec


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("provision_vidmuse_example", ROOT / "scripts/provision_vidmuse_example.py")
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_verified_local_source_creates_bound_workflow_without_touching_release_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"sample video bytes"
    monkeypatch.setattr(module, "EXPECTED_BYTES", len(payload))
    monkeypatch.setattr(module, "EXPECTED_SHA256", hashlib.sha256(payload).hexdigest())
    source = tmp_path / "source.mp4"
    source.write_bytes(payload)
    video = module.provision(tmp_path / "local/example.mp4", source_file=source)
    workflow = module.write_local_workflow(video, tmp_path / "local/workflow.json")

    graph = json.loads(workflow.read_text(encoding="utf-8"))
    assert next(node for node in graph["nodes"] if node["type"] == "vidmuse_video")["params"]["video_path"] == str(video)
    assert compile_graph_spec(graph, project_root=ROOT).config.vidmuse.video_path == video
    release = json.loads((ROOT / "configs/vidmuse/workflow-inference.json").read_text(encoding="utf-8"))
    assert next(node for node in release["nodes"] if node["type"] == "vidmuse_video")["params"]["video_path"] == ""
    assert module.provision(video, source_file=source) == video


def test_bad_video_never_replaces_existing_file_or_leaves_partial_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "EXPECTED_BYTES", 4)
    monkeypatch.setattr(module, "EXPECTED_SHA256", hashlib.sha256(b"good").hexdigest())
    source = tmp_path / "bad.mp4"
    source.write_bytes(b"bad!")
    destination = tmp_path / "example.mp4"

    with pytest.raises(ValueError, match="mismatch"):
        module.provision(destination, source_file=source)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))

    destination.write_bytes(b"user content")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module.provision(destination, source_file=source)
    assert destination.read_bytes() == b"user content"


def test_oversized_source_is_rejected_before_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "EXPECTED_BYTES", 4)
    source = tmp_path / "oversized.mp4"
    source.write_bytes(b"too many bytes")
    destination = tmp_path / "example.mp4"

    with pytest.raises(ValueError, match="exceeds"):
        module.provision(destination, source_file=source)
    assert not destination.exists()


def test_network_provision_uses_only_pinned_url_and_rejects_bad_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "EXPECTED_BYTES", 4)
    monkeypatch.setattr(module, "EXPECTED_SHA256", hashlib.sha256(b"good").hexdigest())
    requested: list[tuple[str, int]] = []

    def fetch(url: str, *, timeout: int) -> io.BytesIO:
        requested.append((url, timeout))
        return io.BytesIO(b"bad!")

    monkeypatch.setattr(module, "urlopen", fetch)
    with pytest.raises(ValueError, match="mismatch"):
        module.provision(tmp_path / "example.mp4")
    assert requested == [(module.SOURCE_URL, 30)]
    assert not (tmp_path / "example.mp4").exists()
