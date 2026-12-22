from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pytest

from arrietty.graph_runtime_bindings import bind_runtime_artifacts
from arrietty.training.artifact_index import build_artifact_index, load_artifact_index
from arrietty.training.package_export import create_adapter_package


def _bundle(root: Path, components: tuple[str, ...] = ("ar", "depth", "renderer")) -> None:
    root.mkdir(parents=True)
    (root / "adapter_bundle.json").write_text(json.dumps({
        "backend": "minimax_music3", "format_version": 1, "components": components,
    }), encoding="utf-8")
    for component in components:
        child = root / component
        child.mkdir()
        (child / "adapter_config.json").write_text(json.dumps({
            "backend": "minimax_music3", "format_version": 1, "rank": 64, "alpha": 64,
            "dropout": 0.0, "target_modules": [],
        }), encoding="utf-8")
        (child / "adapter_model.safetensors").write_bytes(b"weights")
    (root / "trainer_state.pt").write_bytes(b"optimizer state")


def _record(run_dir: Path) -> dict[str, str]:
    return {"run_id": "run-1", "workflow_name": "Training", "output_dir": str(run_dir)}


def _graph(path: Path, *, artifact_id: str = "") -> dict:
    return {"name": "Inference", "nodes": [{"id": "stack", "type": "checkpoint_index", "params": {
        "workflow_name": "Training", "selected_run_id": "run-1", "selected_checkpoint_id": artifact_id,
        "selected_checkpoint_path": str(path),
    }}], "edges": []}


@pytest.mark.parametrize("components", [("ar",), ("ar", "depth"), ("ar", "depth", "renderer")])
def test_minimax_bundle_is_one_loadable_adapter_and_exports_components(tmp_path: Path, components: tuple[str, ...]) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, components)
    (bundle / "ar" / "other_weights.pt").write_bytes(b"other weights")

    index = build_artifact_index(run)
    loadable = [item for item in index["artifacts"] if item["kind"] in {"adapter", "checkpoint", "weights"}]
    assert [(item["path"], item["kind"]) for item in loadable] == [(str(bundle), "adapter")]
    assert bind_runtime_artifacts(_graph(bundle), [_record(run)])["nodes"][0]["params"]["selected_checkpoint_path"] == str(bundle)

    package = create_adapter_package(
        run, artifact_id=loadable[0]["artifact_id"], package_name="bundle",
        source_run_id="run", workflow="BundleExport", sample_refs=[], sample_run_roots={},
    )
    with zipfile.ZipFile(package["package_path"]) as archive:
        names = set(archive.namelist())
    assert "adapter/final_adapter/adapter_bundle.json" in names
    assert all(f"adapter/final_adapter/{part}/adapter_model.safetensors" in names for part in components)
    assert "adapter/final_adapter/ar/other_weights.pt" in names
    assert "adapter/final_adapter/trainer_state.pt" not in names


def test_checkpoint_export_keeps_optimizer_state(tmp_path: Path) -> None:
    run = tmp_path / "run"
    checkpoint = run / "checkpoints" / "epoch-0001"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (checkpoint / "trainer_state.pt").write_bytes(b"optimizer state")
    source = next(item for item in build_artifact_index(run)["artifacts"] if item["kind"] == "checkpoint")

    package = create_adapter_package(
        run, artifact_id=source["artifact_id"], package_name="checkpoint",
        source_run_id="run", workflow="BundleExport", sample_refs=[], sample_run_roots={},
    )
    with zipfile.ZipFile(package["package_path"]) as archive:
        assert "adapter/epoch-0001/model.safetensors" in archive.namelist()
        assert "adapter/epoch-0001/trainer_state.pt" in archive.namelist()


def test_stale_index_is_rebuilt_and_explicit_bundle_path_is_preserved(tmp_path: Path) -> None:
    run = tmp_path / "run"
    checkpoint, final = run / "checkpoints" / "epoch-0001", run / "final_adapter"
    _bundle(checkpoint, ("ar", "depth"))
    _bundle(final, ("ar", "depth"))
    os.utime(checkpoint, (100, 100))
    os.utime(final, (200, 200))
    stale = json.dumps({"version": 3, "run_dir": str(run), "artifacts": [{
        "artifact_id": "stale", "kind": "adapter", "path": str(final / "trainer_state.pt"), "modified_at": 300,
    }]})
    cache = run / "artifacts.json"
    cache.write_text(stale, encoding="utf-8")

    bound = bind_runtime_artifacts(_graph(checkpoint, artifact_id="stale"), [_record(run)])
    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == str(checkpoint)
    assert load_artifact_index(run)["version"] == 4
    assert cache.read_text(encoding="utf-8") == stale


def test_training_state_never_becomes_graph_fallback_even_in_cached_index(tmp_path: Path) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, ("ar", "depth"))
    index = build_artifact_index(run)
    index["artifacts"].append({"artifact_id": "state", "kind": "adapter", "path": str(bundle / "trainer_state.pt"),
                               "modified_at": 9999999999})
    (run / "artifacts.json").write_text(json.dumps(index), encoding="utf-8")

    bound = bind_runtime_artifacts(_graph(bundle / "trainer_state.pt", artifact_id="state"), [_record(run)])
    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == str(bundle)


@pytest.mark.parametrize("damage", ["backend", "version", "unknown", "duplicate", "missing_ar", "missing_weight", "bad_config", "extra_component"])
def test_invalid_minimax_manifest_is_not_promoted(tmp_path: Path, damage: str) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, ("ar", "depth"))
    manifest = bundle / "adapter_bundle.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if damage == "backend":
        payload["backend"] = "other"
    elif damage == "version":
        payload["format_version"] = True
    elif damage == "unknown":
        payload["components"].append("other")
    elif damage == "duplicate":
        payload["components"].append("ar")
    elif damage == "missing_ar":
        payload["components"] = ["depth"]
    elif damage == "missing_weight":
        (bundle / "depth" / "adapter_model.safetensors").unlink()
    elif damage == "bad_config":
        (bundle / "depth" / "adapter_config.json").write_text("{}", encoding="utf-8")
    elif damage == "extra_component":
        (bundle / "renderer").mkdir()
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    index = build_artifact_index(run)
    loadable = [Path(item["path"]) for item in index["artifacts"] if item["kind"] in {"adapter", "checkpoint", "weights"}]
    assert str(bundle) in index["rejected_adapter_roots"]
    assert all(path != bundle and not path.is_relative_to(bundle) for path in loadable)
    bound = bind_runtime_artifacts(_graph(bundle / "ar"), [_record(run)])
    assert bound["nodes"][0]["params"]["selected_checkpoint_path"] == ""
    graph = _graph(bundle / "ar")
    graph["nodes"][0]["params"]["selected_checkpoint_path"] = ""
    assert bind_runtime_artifacts(graph, [_record(run)])["nodes"][0]["params"]["selected_checkpoint_path"] == ""


@pytest.mark.parametrize("relative", ["adapter_bundle.json", "depth/adapter_config.json", "depth/adapter_model.safetensors"])
def test_minimax_bundle_does_not_promote_linked_files(tmp_path: Path, relative: str) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, ("ar", "depth"))
    target = bundle / relative
    external = tmp_path / "external"
    external.write_bytes(target.read_bytes())
    target.unlink()
    try:
        target.symlink_to(external)
    except OSError:
        pytest.skip("Symlink creation is unavailable")

    index = build_artifact_index(run)
    loadable = [Path(item["path"]) for item in index["artifacts"] if item["kind"] in {"adapter", "checkpoint", "weights"}]
    assert str(bundle) in index["rejected_adapter_roots"]
    assert all(path != bundle and not path.is_relative_to(bundle) for path in loadable)
    assert bind_runtime_artifacts(_graph(bundle / "ar"), [_record(run)])["nodes"][0]["params"]["selected_checkpoint_path"] == ""


def test_minimax_bundle_does_not_promote_unrelated_link(tmp_path: Path) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, ("ar", "depth"))
    external = tmp_path / "external"
    external.write_text("external", encoding="utf-8")
    try:
        (bundle / "ar" / "unrelated").symlink_to(external)
    except OSError:
        pytest.skip("Symlink creation is unavailable")

    index = build_artifact_index(run)
    loadable = [Path(item["path"]) for item in index["artifacts"] if item["kind"] in {"adapter", "checkpoint", "weights"}]
    assert str(bundle) in index["rejected_adapter_roots"]
    assert all(path != bundle and not path.is_relative_to(bundle) for path in loadable)
    assert bind_runtime_artifacts(_graph(bundle / "ar"), [_record(run)])["nodes"][0]["params"]["selected_checkpoint_path"] == ""


def test_unrelated_backend_collection_is_not_hidden(tmp_path: Path) -> None:
    run = tmp_path / "run"
    bundle = run / "final_adapter"
    _bundle(bundle, ("ar", "depth"))
    for file in [bundle / "adapter_bundle.json", *(bundle / part / "adapter_config.json" for part in ("ar", "depth"))]:
        metadata = json.loads(file.read_text(encoding="utf-8"))
        metadata["backend"] = "other"
        file.write_text(json.dumps(metadata), encoding="utf-8")

    index = build_artifact_index(run)
    assert not index["rejected_adapter_roots"]
    assert {item["path"] for item in index["artifacts"] if item["kind"] == "adapter"} == {
        str(bundle / "ar"), str(bundle / "depth")
    }
