from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.data.pipeline import materialize_dataset_pipeline


def _config(tmp_path: Path, manifest: Path, steps: list[dict[str, object]]) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "filter-semantics-test",
            "output_dir": str(tmp_path / "output"),
            "dataset": {"manifest_csv": str(manifest), "preprocess_steps": steps},
            "trainer": {
                "backend": "diffrhythm2",
                "checkpoints_dir": str(tmp_path / "checkpoints"),
                "vendor_repo": str(tmp_path / "vendor"),
                "model_variant": "diffrhythm2",
            },
            "diffrhythm2": {"allow_experimental_logmel_targets": True},
        }
    )


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_dataset_filter_contains_exact_and_preview_counts(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,genre,caption\n"
        "keep-a,library/Alpha Song.wav,Ambient Night,first\n"
        "drop-b,library/Beta.wav,Drone Demo,second\n"
        "keep-c,library/Gamma.wav,Synthwave,third\n",
        encoding="utf-8",
    )
    config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "contains",
                    "match_column": "GENRE",
                    "include_pattern": "ambient\nwave",
                    "exclude_pattern": "demo;scratch",
                    "min_examples": 2,
                },
            }
        ],
    )

    report = materialize_dataset_pipeline(config, tmp_path / "run")
    rows = _read_manifest(config.dataset.manifest_csv)

    assert [row["id"] for row in rows] == ["keep-a", "keep-c"]
    assert report["filter_previews"] == [
        {
            "step": 1,
            "match_mode": "contains",
            "match_column": "GENRE",
            "include_patterns": ["ambient", "wave"],
            "exclude_patterns": ["demo", "scratch"],
            "min_examples": 2,
            "input_examples": 3,
            "included_examples": 2,
            "excluded_examples": 0,
            "output_examples": 2,
            "removed_examples": 1,
        }
    ]


def test_dataset_filter_audio_path_column_matches_basename_for_contains_and_exact(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption\n"
        "keep,clips/subdir/My Song.WAV,first\n"
        "drop,clips/other/Else.wav,second\n",
        encoding="utf-8",
    )

    contains_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "contains",
                    "match_column": "audio_path",
                    "include_pattern": "my song",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(contains_config, tmp_path / "run-contains")
    assert [row["id"] for row in _read_manifest(contains_config.dataset.manifest_csv)] == ["keep"]

    exact_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "exact",
                    "match_column": "audio_path",
                    "include_pattern": "my song.wav",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(exact_config, tmp_path / "run-exact")
    assert [row["id"] for row in _read_manifest(exact_config.dataset.manifest_csv)] == ["keep"]


def test_dataset_filter_legacy_glob_whole_row_behavior_preserved(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption\n"
        "keep,sounds/first.wav,ambient rock\n"
        "drop,sounds/second.wav,ambient\n",
        encoding="utf-8",
    )

    literal_config = _config(
        tmp_path,
        manifest,
        [{"type": "dataset_filter", "params": {"include_pattern": "ambient rock", "min_examples": 0}}],
    )
    literal_report = materialize_dataset_pipeline(literal_config, tmp_path / "run-literal")
    assert [row["id"] for row in _read_manifest(literal_config.dataset.manifest_csv)] == []
    assert literal_report["filter_previews"] == [
        {
            "step": 1,
            "match_mode": "glob",
            "match_column": "",
            "include_patterns": ["ambient rock"],
            "exclude_patterns": [],
            "min_examples": 0,
            "input_examples": 2,
            "included_examples": 0,
            "excluded_examples": 0,
            "output_examples": 0,
            "removed_examples": 2,
        }
    ]

    wildcard_config = _config(
        tmp_path,
        manifest,
        [{"type": "dataset_filter", "params": {"include_pattern": "*ambient rock*", "min_examples": 1}}],
    )
    wildcard_report = materialize_dataset_pipeline(wildcard_config, tmp_path / "run-wildcard")
    assert [row["id"] for row in _read_manifest(wildcard_config.dataset.manifest_csv)] == ["keep"]
    assert wildcard_report["filter_previews"] == [
        {
            "step": 1,
            "match_mode": "glob",
            "match_column": "",
            "include_patterns": ["*ambient rock*"],
            "exclude_patterns": [],
            "min_examples": 1,
            "input_examples": 2,
            "included_examples": 1,
            "excluded_examples": 0,
            "output_examples": 1,
            "removed_examples": 1,
        }
    ]

    contains_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "contains",
                    "match_column": "caption",
                    "include_pattern": "ambient rock",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(contains_config, tmp_path / "run-contains")
    assert [row["id"] for row in _read_manifest(contains_config.dataset.manifest_csv)] == ["keep"]

    exact_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "exact",
                    "match_column": "caption",
                    "include_pattern": "ambient rock",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(exact_config, tmp_path / "run-exact")
    assert [row["id"] for row in _read_manifest(exact_config.dataset.manifest_csv)] == ["keep"]


def test_dataset_filter_contains_and_exact_treat_literal_wildcards_as_text(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption\n"
        "keep,sounds/first.wav,literal * star\n"
        "drop,sounds/second.wav,literal star\n",
        encoding="utf-8",
    )

    contains_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "contains",
                    "match_column": "caption",
                    "include_pattern": "* star",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(contains_config, tmp_path / "run-contains-wildcard-literal")
    assert [row["id"] for row in _read_manifest(contains_config.dataset.manifest_csv)] == ["keep"]

    exact_config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "exact",
                    "match_column": "caption",
                    "include_pattern": "literal * star",
                    "min_examples": 1,
                },
            }
        ],
    )
    materialize_dataset_pipeline(exact_config, tmp_path / "run-exact-wildcard-literal")
    assert [row["id"] for row in _read_manifest(exact_config.dataset.manifest_csv)] == ["keep"]


def test_dataset_filter_missing_selected_column_raises(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption\n"
        "keep,clip.wav,hello\n",
        encoding="utf-8",
    )
    config = _config(
        tmp_path,
        manifest,
        [
            {
                "type": "dataset_filter",
                "params": {
                    "match_mode": "contains",
                    "match_column": "genre",
                    "include_pattern": "ambient",
                },
            }
        ],
    )

    with pytest.raises(ConfigError, match="column 'genre' is not present"):
        materialize_dataset_pipeline(config, tmp_path / "run")


def test_dataset_filter_empty_manifest_preview_and_min_examples(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("id,audio_path,caption\n", encoding="utf-8")
    config = _config(
        tmp_path,
        manifest,
        [{"type": "dataset_filter", "params": {"include_pattern": "*.wav", "min_examples": 0}}],
    )

    report = materialize_dataset_pipeline(config, tmp_path / "run")
    pipeline_report = json.loads((tmp_path / "run" / "dataset.pipeline.json").read_text(encoding="utf-8"))

    assert report["output_examples"] == 0
    assert pipeline_report["filter_previews"] == [
        {
            "step": 1,
            "match_mode": "glob",
            "match_column": "",
            "include_patterns": ["*.wav"],
            "exclude_patterns": [],
            "min_examples": 0,
            "input_examples": 0,
            "included_examples": 0,
            "excluded_examples": 0,
            "output_examples": 0,
            "removed_examples": 0,
        }
    ]

    failing_config = _config(
        tmp_path,
        manifest,
        [{"type": "dataset_filter", "params": {"include_pattern": "*.wav", "min_examples": 1}}],
    )
    with pytest.raises(ConfigError, match="produced 0 examples; minimum is 1"):
        materialize_dataset_pipeline(failing_config, tmp_path / "run-fail")
