from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.model_backends import ultimate_drums


def test_conditional_training_graph_roundtrip(project_root: Path) -> None:
    graph = _template_graph(project_root, "ultimate_drums")
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert "dataset-source" not in nodes and "generation-prompt" not in nodes
    assert {"source": "pairs", "source_port": "paired_data", "target": "trainer", "target_port": "paired_data"} in graph["edges"]
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.dataset.manifest_csv == project_root / "datasets/ultimate_drums/pairs.csv"
    assert config.ultimate_drums.midi_column == "midi_path"
    assert config.ultimate_drums.condition_midi_column == "condition_midi_path"
    assert (config.trainer.batch_size, config.trainer.gradient_accumulation, config.trainer.precision) == (1, 1, "fp32")
    assert config.trainer.auto_download_checkpoints is True
    assert config.ultimate_drums.optimizer == "adamw"
    assert config.ultimate_drums.scheduler == "constant"
    assert ultimate_drums.READINESS["support"] == "implemented"


def test_base_and_adapter_inference_graph(project_root: Path) -> None:
    graph = _inference_template_graph(project_root, "ultimate_drums")
    stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    sampler = next(node for node in graph["nodes"] if node["id"] == "sampling")
    sampler["params"]["condition_midi"] = "inputs/condition.mid"
    base = compile_graph_spec(graph, project_root=project_root).config
    assert base.ultimate_drums.condition_midi == project_root / "inputs/condition.mid"
    assert base.ultimate_drums.adapter_path is None
    stack["params"]["selected_checkpoint_path"] = "output/ultimate_adapter"
    adapted = compile_graph_spec(graph, project_root=project_root).config
    assert adapted.ultimate_drums.adapter_path == project_root / "output/ultimate_adapter"


def test_generated_examples(project_root: Path) -> None:
    import json

    from arrietty.config import load_run_config

    directory = project_root / "configs/ultimate_drums"
    config = load_run_config(directory / "example.yaml")
    assert config.trainer.backend == "ultimate_drums"
    for name in ("workflow-training.json", "workflow-inference.json"):
        graph = json.loads((directory / name).read_text(encoding="utf-8"))
        assert graph["nodes"]


def test_studio_catalog_and_compile_routes_expose_both_ultimate_drums_workflows(tmp_path: Path) -> None:
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    with TestClient(create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        catalog_response = client.get("/api/graphs/catalog")
        assert catalog_response.status_code == 200
        templates = [entry for entry in catalog_response.json()["templates"] if entry["backend"] == "ultimate_drums"]
        assert len(templates) == 3
        assert {entry["name"] for entry in templates} == {
            "Ultimate Drums 4L V4 Training", "Ultimate Drums 4L V4 Inference", "Ultimate Drums 4L V4 Inference + Review",
        }
        for descriptor in templates:
            assert "graph" not in descriptor
            detail = client.get(f"/api/graphs/templates/{descriptor['id']}")
            assert detail.status_code == 200, detail.text
            entry = detail.json()
            assert {key: value for key, value in entry.items() if key != "graph"} == descriptor
            graph = entry["graph"]
            assert any(node.get("type") == "model_ultimate_drums" for node in graph["nodes"])
            if descriptor["mode"] == "inference":
                sampling = next(node for node in graph["nodes"] if node["id"] == "sampling")
                sampling["params"]["condition_midi"] = "inputs/condition.mid"
            response = client.post("/api/graphs/compile", json={"graph": graph})
            assert response.status_code == 200, (entry["name"], response.text)
            config = response.json()["config"]
            assert config["trainer"]["backend"] == "ultimate_drums"
            assert Path(config["trainer"]["precompute_cache_dir"]) == tmp_path / "cache/precompute"
            assert Path(config["output_dir"]).is_relative_to(tmp_path)
