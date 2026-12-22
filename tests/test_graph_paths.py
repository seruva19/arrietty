from __future__ import annotations

from pathlib import Path

from arrietty.graph_paths import _default_dataset_manifest, _default_paths


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,audio_path\n", encoding="utf-8")
    return path.resolve()


def test_default_dataset_is_the_checked_in_example(tmp_path: Path) -> None:
    example = _touch(tmp_path / "datasets" / "example-manifest.csv")

    assert _default_dataset_manifest(tmp_path) == example


def test_default_dataset_is_stable_when_no_manifest_exists(tmp_path: Path) -> None:
    expected = (tmp_path / "datasets" / "example-manifest.csv").resolve()

    assert _default_dataset_manifest(tmp_path) == expected


def test_default_paths_uses_the_example_manifest(tmp_path: Path) -> None:
    paths = _default_paths(tmp_path)

    assert Path(paths["dataset_manifest"]) == (tmp_path / "datasets" / "example-manifest.csv").resolve()
