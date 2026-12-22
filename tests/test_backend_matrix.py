from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.backend_matrix import build_inventory, write_inventory


def test_inventory_covers_every_declared_variant_and_runtime_operation(project_root: Path) -> None:
    from arrietty.graph_catalog import _backend_node_map
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends.registry import iter_backend_modules

    inventory = build_inventory(project_root)
    definitions = _backend_node_map(project_root, _default_paths(project_root))
    expected: set[tuple[str, str, str]] = set()
    for module in iter_backend_modules():
        model = definitions[str(module.MODEL_NODE_TYPE)]
        field = next(field for field in model["fields"] if field["key"] == "model_variant")
        expected.update(
            (str(module.BACKEND), variant, operation)
            for variant in field["options"]
            for operation in module.RUNTIME_CONTRACT
        )

    actual = {(row["backend"], row["variant"], row["operation"]) for row in inventory["rows"]}

    assert actual == expected
    assert inventory["counts"]["backends"] == len(tuple(iter_backend_modules()))
    assert inventory["counts"]["variants"] == sum(item["variant_count"] for item in inventory["backends"])
    assert inventory["counts"]["rows"] == len(expected)


def test_new_inventory_never_claims_execution_evidence(project_root: Path) -> None:
    inventory = build_inventory(project_root)

    assert inventory["rows"]
    for row in inventory["rows"]:
        assert row["acceptance"] == {
            "status": "not-run",
            "reason": "No execution evidence is recorded by inventory generation.",
            "command": None,
            "budget_seconds": None,
            "result": None,
            "evidence_path": None,
        }
        assert row["support"]["classification"] in {"implemented", "limited", "experimental"}
        assert row["support"]["note"]
        assert {"source-revision", "weights-revision", "execution-evidence"} <= set(row["incomplete"])


def test_missing_public_artifacts_are_explicit_instead_of_substituted(
    project_root: Path, tmp_path: Path,
) -> None:
    inventory = build_inventory(project_root)
    row = next(item for item in inventory["rows"] if item["backend"] == "acestep")
    row["configs"] = {
        "directory": None,
        "cli_configs": [],
        "workflows": [],
        "example_complete": False,
        "training_workflow_complete": False,
        "inference_workflow_complete": False,
    }
    row["incomplete"] = ["cli-example", f"{row['operation']}-workflow", "execution-evidence"]

    json_path, csv_path = write_inventory(inventory, tmp_path)
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))

    saved = next(item for item in persisted["rows"] if item["id"] == row["id"])
    csv_saved = next(item for item in csv_rows if item["id"] == row["id"])
    assert saved["configs"]["cli_configs"] == []
    assert saved["configs"]["workflows"] == []
    assert "cli-example" in csv_saved["incomplete"].split(";")
    assert csv_saved["status"] == "not-run"


def test_matrix_outputs_are_machine_readable_and_consistent(project_root: Path, tmp_path: Path) -> None:
    inventory = build_inventory(project_root)
    json_path, csv_path = write_inventory(inventory, tmp_path / "readiness")

    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert persisted["schema_version"] == 1
    assert len(rows) == persisted["counts"]["rows"]
    assert {row["id"] for row in rows} == {row["id"] for row in persisted["rows"]}
    assert all(row["status"] == "not-run" for row in rows)


def test_generated_variant_files_compile_with_exact_model_variant(
    project_root: Path, tmp_path: Path,
) -> None:
    import yaml

    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_catalog import _backend_node_map
    from arrietty.graph_paths import _default_paths
    from arrietty.model_backends.registry import get_backend_module
    from scripts.generate_backend_examples import generate

    backend = "musicgen"
    module = get_backend_module(backend)
    definitions = _backend_node_map(project_root, _default_paths(project_root))
    model = definitions[str(module.MODEL_NODE_TYPE)]
    variants = next(field for field in model["fields"] if field["key"] == "model_variant")["options"]

    counts = generate(tmp_path, backend_filter=backend)
    directory = tmp_path / "configs" / backend
    seen_configs: set[str] = set()
    seen_training: set[str] = set()
    seen_inference: set[str] = set()
    for path in directory.glob("*.yaml"):
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        seen_configs.add(payload["trainer"]["model_variant"])
    for path in directory.glob("workflow-*.json"):
        graph = json.loads(path.read_text(encoding="utf-8"))
        compiled = compile_graph_spec(graph, project_root=project_root).config
        assert compiled.trainer.model_variant in variants
        (seen_inference if compiled.run_mode == "generate" else seen_training).add(compiled.trainer.model_variant)

    assert set(variants) == seen_configs == seen_training == seen_inference
    assert counts["configs_written"] > 0


def test_portable_paths_preserve_cross_volume_targets(tmp_path: Path, monkeypatch) -> None:
    from scripts import generate_backend_examples as examples

    base = tmp_path / "source"
    target = base / "output" / "model"
    destination = tmp_path / "export" / "configs"
    expected = examples.os.path.relpath(target, destination)
    assert examples._portable(str(target), base=base, relative_to=destination) == Path(expected).as_posix()

    def different_volumes(path, start):
        assert path == target
        assert start == destination
        raise ValueError("path and start are on different mounts")

    monkeypatch.setattr(examples.os.path, "relpath", different_volumes)
    payload = {"paths": [str(target)], "model": "org/model"}
    assert examples._portable(payload, base=base, relative_to=destination) == {
        "paths": [target.as_posix()], "model": "org/model",
    }


def test_variant_generator_preserves_handwritten_example_and_sanitizes_ids(tmp_path: Path) -> None:
    from scripts.generate_backend_examples import _variant_slugs, generate

    directory = tmp_path / "configs" / "musicgen"
    directory.mkdir(parents=True)
    example = directory / "example.yaml"
    original = "# handwritten\ntrainer:\n  model_variant: musicgen-small\n"
    example.write_text(original, encoding="utf-8")

    generate(tmp_path, backend_filter="musicgen")

    assert example.read_text(encoding="utf-8") == original
    slugs = _variant_slugs(["org/model", "org-model"])
    assert slugs["org/model"].startswith("org-model-")
    assert slugs["org-model"].startswith("org-model-")
    assert slugs["org/model"] != slugs["org-model"]
