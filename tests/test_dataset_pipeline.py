from __future__ import annotations

import csv
from pathlib import Path

from arrietty.config import RunConfig
from arrietty.data.pipeline import materialize_dataset_pipeline
from arrietty.data.dataset_validation import validate_canonical_dataset


def _config(tmp_path: Path, manifest: Path, steps: list[dict[str, object]]) -> RunConfig:
    return RunConfig.from_dict(
        {
            "project_name": "pipeline-test",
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


def test_filter_and_filename_captioner_materialize_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption,split\nkeep,ambient_keep.wav,,train\ndrop,drum_drop.wav,,train\n",
        encoding="utf-8",
    )
    config = _config(
        tmp_path,
        manifest,
        [
            {"type": "dataset_filter", "params": {"include_pattern": "*ambient*", "min_examples": 1}},
            {"type": "captioner", "params": {"provider": "filename", "target_column": "caption", "prompt_preset": "demo"}},
        ],
    )

    report = materialize_dataset_pipeline(config, tmp_path / "run")

    with config.dataset.manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert report["output_examples"] == 1
    assert rows[0]["id"] == "keep"
    assert rows[0]["caption"] == "demo, ambient keep"


def test_graph_compiler_keeps_connected_preprocess_steps(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "diffrhythm2")
    baseline = compile_graph_spec(graph, project_root=project_root)
    graph["nodes"].append(
        {
            "id": "filter",
            "type": "dataset_filter",
            "params": {
                "match_mode": "contains",
                "match_column": "genre",
                "include_pattern": "ambient\nnight",
                "exclude_pattern": "demo;scratch",
                "min_examples": 2,
            },
            "position": {"x": 0, "y": 0},
        }
    )
    graph["edges"] = [
        edge
        for edge in graph["edges"]
        if edge["source"] not in {"dataset-source", "dataset-validator"}
        or edge["target"] not in {"dataset-validator", "caption-policy"}
    ]
    graph["edges"].extend(
        [
            {"source": "dataset-source", "source_port": "dataset_source", "target": "filter", "target_port": "dataset_source"},
            {"source": "filter", "source_port": "dataset_source", "target": "dataset-validator", "target_port": "dataset_source"},
            {"source": "dataset-validator", "source_port": "dataset_source", "target": "caption-policy", "target_port": "dataset_source"},
        ]
    )

    compiled = compile_graph_spec(graph, project_root=project_root)

    assert compiled.config.dataset.preprocess_steps == [
        {"type": "dataset_filter", "params": {"match_mode": "contains", "match_column": "genre", "include_pattern": "ambient\nnight", "exclude_pattern": "demo;scratch", "min_examples": 2}},
        {"type": "dataset_validator", "params": {"target_backend": "diffrhythm2", "check_files": True, "fail_on_error": True, "validation_only": False}},
    ]
    assert compiled.diagnostics == baseline.diagnostics


def test_dataset_validator_reports_per_backend_remediation(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"placeholder")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,caption,duration_sec,split\ntrack,clip.wav,,42,train\n",
        encoding="utf-8",
    )

    report = validate_canonical_dataset(manifest, target_backend="all")

    by_backend = {item["backend"]: item for item in report["backends"]}
    assert not report["compatible"]
    assert by_backend["shao"]["compatible"]
    assert not by_backend["musicgen"]["compatible"]
    assert {issue["code"] for issue in by_backend["musicgen"]["issues"]} == {
        "missing_conditioning", "duration_too_long",
    }
    assert by_backend["funmusic"]["issues"][0]["suggestion"]
    assert by_backend["muse"]["issues"][0]["code"] == "preprocessing_required"


def test_connected_dataset_validator_compiles_to_trainer_backend(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "musicgen")
    validator = next(node for node in graph["nodes"] if node["id"] == "dataset-validator")
    validator["params"]["validation_only"] = True
    graph["edges"] = [
        edge for edge in graph["edges"]
    ]

    compiled = compile_graph_spec(graph, project_root=project_root)

    step = next(item for item in compiled.config.dataset.preprocess_steps if item["type"] == "dataset_validator")
    assert step["params"]["target_backend"] == "musicgen"
    assert step["params"]["validation_only"] is True
