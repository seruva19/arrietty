"""Compile-time connection regressions for checkpoint audio evaluators."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest


def _training_component(project_root: Path, backend: str = "diffrhythm2"):
    from arrietty.graph_sink_select import select_graph_sink
    from arrietty.graph_templates import _template_graph

    return select_graph_sink(_template_graph(project_root, backend), "trainer")


def _prefix_graph(graph, prefix: str):
    copied = deepcopy(graph)
    id_map = {str(node["id"]): f"{prefix}-{node['id']}" for node in copied["nodes"]}
    for node in copied["nodes"]:
        node["id"] = id_map[str(node["id"])]
    for edge in copied["edges"]:
        edge["source"] = id_map[str(edge["source"])]
        edge["target"] = id_map[str(edge["target"])]
    return copied, id_map


def test_checkpoint_evaluator_catalog_documents_connections_and_ambiguity(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map

    description = _node_type_map(project_root)["evaluation_matrix"]["description"]

    assert "Checkpoint Stack" in description
    assert "Sample Plan" in description
    assert "samples output is optional" in description
    assert "rejected as ambiguous" in description


def test_connected_checkpoint_evaluator_compiles_its_policy(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_component(project_root)
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes["sample-plan"]["params"].update(
        prompt_id="connected-review",
        lyrics="connected evaluator lyrics",
        seed=73,
        duration_seconds=9,
    )
    nodes["checkpoint-audio-evaluator"]["params"].update(
        evaluate_saved_checkpoints=True,
        compare_base=False,
        compare_base_once=False,
        seeds_per_prompt=3,
    )
    assert any(
        edge["source"] == "checkpoint-audio-evaluator"
        and edge["source_port"] == "samples"
        and edge["target"] == "audio-quality"
        for edge in graph["edges"]
    )

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.trainer.backend == "diffrhythm2"
    assert config.eval.prompt_id == "connected-review"
    assert config.eval.lyrics == "connected evaluator lyrics"
    assert config.eval.seed == 73
    assert config.eval.evaluate_saved_checkpoints is True
    assert config.eval.compare_base is False
    assert config.eval.compare_base_once is False
    assert config.eval.seeds_per_prompt == 3


def test_input_only_checkpoint_evaluator_uses_its_connected_plan(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_component(project_root)
    nodes = {node["id"]: node for node in graph["nodes"]}
    evaluator_id = "checkpoint-audio-evaluator"
    evaluator_plan = deepcopy(nodes["sample-plan"])
    evaluator_plan["id"] = "checkpoint-eval-plan"
    evaluator_plan["position"] = {"x": 1780, "y": 940}
    evaluator_plan["params"].update(
        prompt_id="input-only-review",
        lyrics="input-only evaluator lyrics",
        seed=83,
        duration_seconds=7,
    )
    graph["nodes"].append(evaluator_plan)
    for edge in graph["edges"]:
        if edge["target"] == evaluator_id and edge["target_port"] == "plan":
            edge["source"] = "checkpoint-eval-plan"
            edge["source_port"] = "plan"
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != evaluator_id]
    nodes[evaluator_id]["params"].update(
        evaluate_saved_checkpoints=True,
        compare_base=False,
        compare_base_once=False,
        seeds_per_prompt=4,
    )
    assert not any(edge["source"] == evaluator_id for edge in graph["edges"])

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.trainer.backend == "diffrhythm2"
    assert config.eval.prompt_id == "input-only-review"
    assert config.eval.lyrics == "input-only evaluator lyrics"
    assert config.eval.seed == 83
    assert config.eval.duration_seconds == 7
    assert config.eval.evaluate_saved_checkpoints is True
    assert config.eval.compare_base is False
    assert config.eval.compare_base_once is False
    assert config.eval.seeds_per_prompt == 4


def test_disconnected_checkpoint_evaluator_is_rejected_by_validation(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_component(project_root)
    graph["nodes"].append(
        {
            "id": "detached-evaluator",
            "type": "evaluation_matrix",
            "params": {
                "evaluate_saved_checkpoints": False,
                "compare_base": True,
            },
        }
    )

    with pytest.raises(
        ConfigError,
        match=r"Checkpoint Audio Evaluator \(detached-evaluator\) requires input 'checkpoints'\.",
    ):
        compile_graph_spec(graph, project_root=project_root)


def test_multiple_eligible_evaluators_are_ambiguous_independent_of_node_order(project_root: Path) -> None:
    from arrietty.config import ConfigError
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_component(project_root)
    evaluator_id = "checkpoint-audio-evaluator"
    second_id = "checkpoint-audio-evaluator-2"
    evaluator = deepcopy(next(node for node in graph["nodes"] if node["id"] == evaluator_id))
    evaluator["id"] = second_id
    evaluator["position"] = {"x": 1780, "y": 940}
    graph["nodes"].append(evaluator)
    graph["edges"].extend(
        {**edge, "target": second_id}
        for edge in graph["edges"]
        if edge["target"] == evaluator_id
    )
    reversed_graph = deepcopy(graph)
    reversed_graph["nodes"].reverse()
    reversed_graph["edges"].reverse()

    messages = []
    for candidate_graph in (graph, reversed_graph):
        with pytest.raises(ConfigError, match="Ambiguous checkpoint evaluator") as exc_info:
            compile_graph_spec(candidate_graph, project_root=project_root)
        messages.append(str(exc_info.value))

    assert messages[0] == messages[1]
    assert evaluator_id in messages[0]
    assert second_id in messages[0]
    assert "Keep exactly one evaluator" in messages[0]


def test_selected_trainer_component_ignores_an_unrelated_evaluator(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_sink_select import select_graph_sink

    chosen_graph, chosen_ids = _prefix_graph(_training_component(project_root, "diffrhythm2"), "chosen")
    other_graph, other_ids = _prefix_graph(_training_component(project_root, "acestep"), "other")
    chosen_nodes = {node["id"]: node for node in chosen_graph["nodes"]}
    other_nodes = {node["id"]: node for node in other_graph["nodes"]}
    chosen_nodes[chosen_ids["checkpoint-audio-evaluator"]]["params"].update(
        evaluate_saved_checkpoints=True,
        compare_base=True,
        seeds_per_prompt=2,
    )
    chosen_nodes[chosen_ids["sample-plan"]]["params"]["seed"] = 31
    other_nodes[other_ids["checkpoint-audio-evaluator"]]["params"].update(
        evaluate_saved_checkpoints=False,
        compare_base=False,
        seeds_per_prompt=9,
    )
    other_nodes[other_ids["sample-plan"]]["params"]["seed"] = 91
    combined = {
        "version": chosen_graph["version"],
        "name": "Selected trainer isolation",
        "nodes": [*other_graph["nodes"], *chosen_graph["nodes"]],
        "edges": [*other_graph["edges"], *chosen_graph["edges"]],
    }

    selected = select_graph_sink(combined, chosen_ids["trainer"])
    selected_node_ids = {node["id"] for node in selected["nodes"]}
    assert other_ids["checkpoint-audio-evaluator"] not in selected_node_ids

    config = compile_graph_spec(selected, project_root=project_root).config

    assert config.trainer.backend == "diffrhythm2"
    assert config.eval.seed == 31
    assert config.eval.evaluate_saved_checkpoints is True
    assert config.eval.compare_base is True
    assert config.eval.seeds_per_prompt == 2


def test_no_checkpoint_evaluator_preserves_sample_plan_baseline(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = _training_component(project_root)
    evaluator_id = "checkpoint-audio-evaluator"
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != evaluator_id]
    graph["edges"] = [
        edge
        for edge in graph["edges"]
        if edge["source"] != evaluator_id and edge["target"] != evaluator_id
    ]
    plan = next(node for node in graph["nodes"] if node["id"] == "sample-plan")
    plan["params"].update(prompt_id="baseline-review", lyrics="baseline lyrics", seed=67)

    config = compile_graph_spec(graph, project_root=project_root).config

    assert config.eval.prompt_id == "baseline-review"
    assert config.eval.lyrics == "baseline lyrics"
    assert config.eval.seed == 67
    assert config.eval.evaluate_saved_checkpoints is False
    assert config.eval.compare_base is False
    assert config.eval.compare_base_once is True
