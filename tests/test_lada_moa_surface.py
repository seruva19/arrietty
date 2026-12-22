from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml


def test_lada_moa_node_compiles_to_typed_config(tmp_path: Path, bind_lada_codec) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "lada_band")
    bind_lada_codec(graph)
    data = next(node for node in graph["nodes"] if node["id"] == "data")
    assert data["params"]["adapter_kind"] == "legacy_lora"
    data["params"].update({
        "adapter_kind": "moa",
        "objective_preset": "official",
        "moa_rank": 8,
        "moa_num_experts": 4,
        "moa_alpha": 16,
        "moa_dropout": 0.1,
        "moa_router_temperature": 0.75,
        "moa_target_modules": "q_proj,v_proj",
        "moa_last_n_layers": 0,
        "moa_layers": "1, 3,7",
    })

    section = compile_graph_spec(graph, project_root=tmp_path).config.lada_band
    assert section.adapter_kind == "moa"
    assert section.objective_preset == "official"
    assert section.moa_rank == 8 and section.moa_num_experts == 4
    assert section.moa_alpha == 16 and section.moa_dropout == 0.1
    assert section.moa_router_temperature == 0.75
    assert section.moa_target_modules == "q_proj,v_proj"
    assert section.moa_last_n_layers == 0
    assert section.moa_layers == (1, 3, 7)


def test_lada_moa_requires_official_objective(tmp_path: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "lada_band")
    data = next(node for node in graph["nodes"] if node["id"] == "data")
    data["params"]["adapter_kind"] = "moa"

    with pytest.raises(ConfigError, match="requires objective_preset=official"):
        compile_graph_spec(graph, project_root=tmp_path)


@pytest.mark.parametrize("field,value,match", [
    ("moa_last_n_layers", 17, "last_n_layers"),
    ("moa_layers", "16", "moa_layers"),
    ("moa_target_modules", "q_proj,q_proj", "target_modules"),
    ("moa_target_modules", "arbitrary", "target_modules"),
])
def test_lada_moa_rejects_settings_that_cannot_be_reloaded(
    tmp_path: Path, field: str, value, match: str,
) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "lada_band")
    data = next(node for node in graph["nodes"] if node["id"] == "data")
    data["params"].update({"adapter_kind": "moa", "objective_preset": "official", field: value})
    with pytest.raises(ConfigError, match=match):
        compile_graph_spec(graph, project_root=tmp_path)


def test_lada_example_and_generated_workflows_expose_adapter_controls() -> None:
    example = yaml.safe_load(Path("configs/lada_band/example.yaml").read_text(encoding="utf-8"))
    section = example["lada_band"]
    assert section["adapter_kind"] == "legacy_lora"
    assert section["moa_num_experts"] == 2
    assert section["moa_layers"] == []

    for name in ("workflow-training.json", "workflow-inference.json"):
        workflow = json.loads((Path("configs/lada_band") / name).read_text(encoding="utf-8"))
        data = next(node for node in workflow["nodes"] if node["id"] == "data")
        assert data["params"]["adapter_kind"] == "legacy_lora"
        assert data["params"]["moa_rank"] == 4
        assert data["params"]["moa_num_experts"] == 2
        assert data["params"]["moa_layers"] == ""
