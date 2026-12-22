from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.data.dataset_validation import validate_canonical_dataset


CONFIGURED_SYMBOLIC_MIDI_BACKENDS = [
    "moonbeam", "midigpt", "magenta_rnn", "midi_llm", "anticipatory", "coconet",
    "themetransformer", "orpheus", "giantmusic", "composers_assistant", "musecoco",
    "notochord", "aria", "music_transformer", "arranger", "musicvae",
]


def _write_manifest(path: Path, fields: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _config(backend: str, **values: str) -> SimpleNamespace:
    return SimpleNamespace(**{backend: SimpleNamespace(**values)})


def _symbolic_midi_config(backend: str, column: str) -> SimpleNamespace:
    attribute = "midi_path_column" if backend == "midi_llm" else "midi_column"
    return _config(backend, **{attribute: column})


@pytest.mark.parametrize("backend", CONFIGURED_SYMBOLIC_MIDI_BACKENDS)
def test_single_midi_gate_uses_configured_column_and_relative_file(
    tmp_path: Path, backend: str,
) -> None:
    score = tmp_path / "scores" / "example.mid"
    score.parent.mkdir()
    score.touch()
    manifest = _write_manifest(
        tmp_path / "manifest.csv", ["score"], [{"score": "scores/example.mid"}],
    )

    report = validate_canonical_dataset(
        manifest, target_backend=backend, config=_symbolic_midi_config(backend, "score"),
    )

    assert report["compatible"] is True
    assert report["backends"][0]["issues"] == []


@pytest.mark.parametrize("backend", CONFIGURED_SYMBOLIC_MIDI_BACKENDS)
def test_single_midi_gate_checks_columns_values_and_optional_files(
    tmp_path: Path, backend: str,
) -> None:
    config = _symbolic_midi_config(backend, "score")
    missing_column = _write_manifest(tmp_path / "missing-column.csv", ["other"], [{"other": "x"}])
    empty_value = _write_manifest(tmp_path / "empty.csv", ["score"], [{"score": "  "}])
    missing_file = _write_manifest(tmp_path / "missing-file.csv", ["score"], [{"score": "absent.mid"}])

    assert validate_canonical_dataset(
        missing_column, target_backend=backend, config=config,
    )["backends"][0]["issues"][0]["code"] == "missing_column"
    assert validate_canonical_dataset(
        empty_value, target_backend=backend, config=config,
    )["backends"][0]["issues"][0]["code"] == "missing_value"
    assert validate_canonical_dataset(
        missing_file, target_backend=backend, config=config,
    )["backends"][0]["issues"][0]["code"] == "missing_file"
    assert validate_canonical_dataset(
        missing_file, target_backend=backend, config=config, check_files=False,
    )["compatible"] is True


def test_ultimate_drums_requires_configured_target_and_condition_paths(tmp_path: Path) -> None:
    (tmp_path / "target.mid").touch()
    (tmp_path / "condition.mid").touch()
    manifest = _write_manifest(
        tmp_path / "manifest.csv",
        ["target", "condition"],
        [{"target": "target.mid", "condition": "condition.mid"}],
    )
    config = _config(
        "ultimate_drums", midi_column="target", condition_midi_column="condition",
    )

    report = validate_canonical_dataset(
        manifest, target_backend="ultimate_drums", config=config,
    )

    assert report["compatible"] is True
    assert report["backends"][0]["issues"] == []


def test_ultimate_drums_reports_each_missing_value(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.csv",
        ["target", "condition"],
        [{"target": "", "condition": " "}],
    )
    config = _config(
        "ultimate_drums", midi_column="target", condition_midi_column="condition",
    )

    issues = validate_canonical_dataset(
        manifest, target_backend="ultimate_drums", config=config,
    )["backends"][0]["issues"]

    assert [(issue["code"], issue["field"]) for issue in issues] == [
        ("missing_value", "target"), ("missing_value", "condition"),
    ]


@pytest.mark.parametrize("backend", ["moonbeam", "midigpt", "ultimate_drums"])
def test_symbolic_gate_rejects_empty_manifest(tmp_path: Path, backend: str) -> None:
    fields = ["midi_path"]
    if backend == "ultimate_drums":
        fields.append("condition_midi_path")
    manifest = _write_manifest(tmp_path / f"{backend}.csv", fields, [])

    report = validate_canonical_dataset(manifest, target_backend=backend)

    assert report["compatible"] is False
    assert report["global_issues"][0]["code"] == "empty_dataset"
