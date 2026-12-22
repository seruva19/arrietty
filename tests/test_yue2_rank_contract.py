from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from arrietty.graph import graph_catalog
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _template_graph
from arrietty.training.yue2 import _paired_stage_config
from arrietty.training.yue2_runtime import attach_adapter


def _example_graph(root: Path) -> dict:
    graph = _template_graph(root, "yue2")
    definitions = {item["type"]: item for item in graph_catalog(root)["node_types"]}
    adapter = next(node for node in graph["nodes"] if definitions[node["type"]].get("role") == "adapter_builder")
    adapter["params"].update({"rank": 64, "alpha": 128, "dropout": 0.25, "target_modules": "v_proj, up_proj"})
    for node in graph["nodes"]:
        if definitions[node["type"]].get("role") == "adapter_targeting":
            node["params"]["target_modules"] = "v_proj, up_proj"
    recipe = next(node for node in graph["nodes"] if node["type"] == "yue2_training")
    recipe["params"].update({
        "objective": "paired", "ar_rank": 3, "ar_alpha": 9, "ar_target_modules": "q_proj, k_proj",
        "nar_rank": 5, "nar_alpha": 11, "nar_target_modules": "o_proj, down_proj",
    })
    return graph


def test_paired_graph_compiles_and_actual_stages_override_only_branch_settings(tmp_path: Path) -> None:
    compiled = compile_graph_spec(_example_graph(tmp_path), project_root=tmp_path)
    config = compiled.config
    generic_before = deepcopy(config.to_dict()["lora"])
    assert (compiled.config_payload["lora"]["rank"], compiled.config_payload["yue2"]["ar_rank"], compiled.config_payload["yue2"]["nar_rank"]) == (64, 3, 5)
    serialized = yaml.safe_load(compiled.yaml_text)
    assert (serialized["lora"]["rank"], serialized["yue2"]["ar_rank"], serialized["yue2"]["nar_rank"]) == (64, 3, 5)
    assert (config.lora.rank, config.lora.alpha, config.lora.target_modules) == (64, 128, ["v_proj", "up_proj"])

    ar = _paired_stage_config(config, "ar")
    nar = _paired_stage_config(config, "nar")
    assert (ar.yue2.objective, ar.lora.rank, ar.lora.alpha, ar.lora.target_modules) == ("semantic", 3, 9, ["q_proj", "k_proj"])
    assert (nar.yue2.objective, nar.lora.rank, nar.lora.alpha, nar.lora.target_modules) == ("acoustic", 5, 11, ["o_proj", "down_proj"])
    assert ar.lora.dropout == nar.lora.dropout == config.lora.dropout == 0.25
    assert config.yue2.objective == "paired"
    assert config.to_dict()["lora"] == generic_before
    assert config.lora.rank == 64


class _TinyModuleNames:
    def named_modules(self):
        for prefix in ("", "nar_"):
            for group, projections in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                                       ("mlp", ("gate_proj", "up_proj", "down_proj"))):
                for projection in projections:
                    yield f"model.layers.0.{prefix}{group}.{projection}", object()
        yield "vae2llm", object()
        yield "llm2vae", object()


@pytest.mark.parametrize("objective", ["semantic", "acoustic", "joint"])
def test_nonpaired_actual_adapter_attachment_uses_generic_settings(tmp_path: Path, monkeypatch, objective: str) -> None:
    graph = _example_graph(tmp_path)
    recipe = next(node for node in graph["nodes"] if node["type"] == "yue2_training")
    recipe["params"]["objective"] = objective
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert (config.yue2.ar_rank, config.yue2.nar_rank) == (3, 5)

    captured: dict = {}
    peft = ModuleType("peft")
    peft.LoraConfig = lambda **kwargs: captured.update(kwargs) or kwargs
    peft.get_peft_model = lambda model, _config: model
    monkeypatch.setitem(sys.modules, "peft", peft)
    model = _TinyModuleNames()
    assert attach_adapter(model, config) is model
    assert (captured["r"], captured["lora_alpha"], captured["lora_dropout"]) == (64, 128, 0.25)
    expected = set()
    if objective in {"semantic", "joint"}:
        expected.update({"model.layers.0.self_attn.v_proj", "model.layers.0.mlp.up_proj"})
    if objective in {"acoustic", "joint"}:
        expected.update({"model.layers.0.nar_self_attn.v_proj", "model.layers.0.nar_mlp.up_proj"})
    if objective == "acoustic":
        expected.update({"vae2llm", "llm2vae"})
    assert set(captured["target_modules"]) == expected


def test_catalog_defaults_and_precedence_help_match_compiler(tmp_path: Path) -> None:
    definition = next(item for item in graph_catalog(tmp_path)["node_types"] if item["type"] == "yue2_training")
    fields = {field["key"]: field for field in definition["fields"]}
    assert definition["summary_fields"] == ["objective"]
    assert "LoRA Adapter" in fields["objective"]["help"]
    for key in ("ar_rank", "ar_alpha", "ar_target_modules", "nar_rank", "nar_alpha", "nar_target_modules"):
        assert "paired" in fields[key]["help"].lower()

    graph = _template_graph(tmp_path, "yue2")
    recipe = next(node for node in graph["nodes"] if node["type"] == "yue2_training")
    for key in ("objective", "ar_rank", "ar_alpha", "nar_rank", "nar_alpha"):
        recipe["params"].pop(key, None)
    config = compile_graph_spec(graph, project_root=tmp_path).config
    for key in ("objective", "ar_rank", "ar_alpha", "nar_rank", "nar_alpha"):
        assert getattr(config.yue2, key) == fields[key]["default"]
