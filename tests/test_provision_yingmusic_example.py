from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from arrietty.graph_compile import compile_graph_spec


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".tmp/ying-input-gate"
SPEC = importlib.util.spec_from_file_location("provision_yingmusic_example", ROOT / "scripts/provision_yingmusic_example.py")
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(module)


@pytest.fixture
def tiny_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    payloads = {"0001.wav": b"wav", "0001.json": b"json", "0001.TextGrid": b"grid"}
    monkeypatch.setattr(
        module, "FILES",
        {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()},
    )
    monkeypatch.setattr(
        module, "_inspect",
        lambda acquired: (
            module.REFERENCE_LYRICS,
            [0.0, 3.101, 6.252],
            {"channels": 1, "sample_rate": 48_000, "sample_width_bytes": 3,
             "frames": 517_632, "duration_seconds": 10.784},
        ),
    )
    for name, data in payloads.items():
        (source / name).write_bytes(data)
    return source


@pytest.fixture(scope="module")
def pinned_source() -> Path:
    path = SOURCE / module.SOURCE_RELATIVE
    if not all((path / name).is_file() for name in module.FILES):
        pytest.skip("locally acquired pinned GTSinger fixture is absent")
    return SOURCE


def test_provisions_manifests_timing_and_compilable_bound_workflows(tmp_path: Path, pinned_source: Path) -> None:
    paths = module.provision(tmp_path / "fixture", source_directory=pinned_source)
    with paths["plus_manifest"].open(newline="", encoding="utf-8") as handle:
        plus = list(csv.DictReader(handle))
    with paths["v1_manifest"].open(newline="", encoding="utf-8") as handle:
        v1 = list(csv.DictReader(handle))
    assert plus == [{"audio_path": "0001.wav", "lyrics": module.REFERENCE_LYRICS,
                     "line_starts": "0.0 3.101 6.252"}]
    assert v1 == [{"audio_path": "0001.wav", "lyrics": module.REFERENCE_LYRICS}]
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert provenance["line_starts_seconds"] == [0.0, 3.101, 6.252]
    assert provenance["audio"]["duration_seconds"] == 10.784
    for key in ("plus_workflow", "v1_workflow"):
        compiled = compile_graph_spec(json.loads(paths[key].read_text(encoding="utf-8")), project_root=ROOT)
        assert compiled.config.run_mode == "generate"


def test_download_urls_pin_revision_and_exact_encoded_path() -> None:
    url = module._source_url("0001.TextGrid")
    assert f"/resolve/{module.REVISION}/" in url
    assert "GTSinger/GTSinger" in url
    assert "all%20is%20found/Control_Group/0001.TextGrid" in url


def test_tiny_fixture_binds_workflows_that_compile(tmp_path: Path, tiny_source: Path) -> None:
    paths = module.provision(tmp_path / "fixture", source_directory=tiny_source)
    for key in ("plus_workflow", "v1_workflow"):
        graph = json.loads(paths[key].read_text(encoding="utf-8"))
        song = next(node for node in graph["nodes"] if node["id"] == "song")["params"]
        assert song["target_text"] == module.TARGET_LYRICS
        assert song["reference_text"] == module.REFERENCE_LYRICS
        assert Path(song["melody_path"]) == paths["audio"]
        assert compile_graph_spec(graph, project_root=ROOT).config.run_mode == "generate"


def test_refuses_tampered_destination_without_touching_other_files(tmp_path: Path, tiny_source: Path) -> None:
    output = tmp_path / "fixture"; output.mkdir()
    tampered = output / "0001.wav"; tampered.write_bytes(b"mine")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module.provision(output, source_directory=tiny_source)
    assert tampered.read_bytes() == b"mine"
    assert list(output.iterdir()) == [tampered]


def test_bad_source_leaves_no_partial_output(tmp_path: Path, tiny_source: Path) -> None:
    source = tmp_path / "broken-source"; source.mkdir()
    for name in module.FILES:
        (source / name).write_bytes((tiny_source / name).read_bytes())
    (source / "0001.json").write_bytes(b"tampered")
    output = tmp_path / "fixture"
    with pytest.raises(ValueError, match="SHA-256"):
        module.provision(output, source_directory=source)
    assert not output.exists()
