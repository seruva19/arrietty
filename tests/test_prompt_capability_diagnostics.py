"""CPU-only coverage for graph prompt capability diagnostics."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from arrietty.backend_capabilities import (
    CAPABILITY_SCHEMA_VERSION,
    UNKNOWN,
    UNSUPPORTED,
    prompt_field_capability,
)
from arrietty.config import ConfigError
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_compile_inputs import resolve_optional_sink_inputs
from arrietty.graph_shared import CompiledGraph
from arrietty.graph_templates import _inference_template_graph, _template_graph


@pytest.fixture(scope="module")
def definitions(project_root: Path) -> dict:
    from arrietty.graph_catalog import _node_type_map

    return _node_type_map(project_root)


def _node(graph: dict, node_id: str) -> dict:
    return next(node for node in graph["nodes"] if node["id"] == node_id)


def _inference_graph(root: Path, backend: str, definitions: dict) -> dict:
    graph = _inference_template_graph(root, backend, definitions)
    _node(graph, "checkpoint-stack")["params"].update(
        selected_checkpoint_path=str(root / "output" / "checkpoint"),
        selected_checkpoint_step=10,
    )
    return graph


def _reset_generation_prompt(graph: dict, definitions: dict) -> dict:
    prompt = _node(graph, "generation-prompt")
    prompt["params"].update({
        field["key"]: field["default"]
        for field in definitions["generation_prompt"]["fields"]
        if "default" in field
    })
    return prompt


def _diagnostic(compiled: CompiledGraph, field: str) -> dict:
    matches = [item for item in compiled.diagnostics if item["field"] == field]
    assert len(matches) == 1
    return matches[0]


def test_known_unsupported_controls_and_json_evidence(project_root: Path, definitions: dict) -> None:
    graph = _inference_graph(project_root, "musicgen", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["hidden_fields"] = []
    prompt["params"].update(
        style_prompt="supported text",
        lyrics="retain these lyrics",
        steps=23,
        cfg_strength=3.5,
    )

    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.style_prompt == "supported text"
    assert compiled.config.eval.lyrics == "retain these lyrics"
    assert compiled.config.eval.steps == 23
    assert compiled.config.eval.cfg_strength == 3.5
    assert all(item["field"] != "style_prompt" for item in compiled.diagnostics)
    for field in ("lyrics", "steps", "cfg_strength"):
        item = _diagnostic(compiled, field)
        assert item["code"] == "prompt_field_unsupported"
        assert item["severity"] == "warning"
        assert item["status"] == UNSUPPORTED
        assert item["backend"] == "musicgen"
        assert item["operation"] == "generate"
        assert item["node_id"] == "generation-prompt"
        assert item["node_type"] == "generation_prompt"
        assert item["config_path"] == f"eval.{field}"
        assert "unsupported" in item["message"].lower()
        assert item["capability"] == prompt_field_capability("musicgen", field)

    wire = json.loads(json.dumps(compiled.to_dict()))
    assert {"graph", "config", "yaml", "diagnostics"} <= wire.keys()
    assert wire["config"] == json.loads(json.dumps(compiled.config_payload))
    assert wire["config"] == json.loads(json.dumps(compiled.config.to_dict()))
    assert "diagnostics" not in wire["config"]
    assert wire["yaml"] == compiled.yaml_text
    lyric = next(item for item in wire["diagnostics"] if item["field"] == "lyrics")
    assert lyric["capability"]["schema_version"] == CAPABILITY_SCHEMA_VERSION
    assert lyric["capability"]["verified"] is False
    assert lyric["capability"]["evidence"][0]["source"] == "src/arrietty/inference_capabilities.py"
    assert lyric["capability"]["evidence"][0]["symbol"] == "_PROMPT_FIELDS"


def test_serialized_defaults_empty_values_and_old_constructor(project_root: Path, definitions: dict) -> None:
    graph = _inference_graph(project_root, "musicgen", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["params"].update(
        lyrics="   ",
        style_prompt=None,
        reference_audio=None,
        duration_seconds=30.0,
        seed=0,
        steps=16,
        cfg_strength=2.0,
        candidate_count=1,
    )
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.diagnostics == []
    assert compiled.config.eval.lyrics == "   "
    assert compiled.config.eval.style_prompt == ""
    assert compiled.config.eval.reference_audio is None
    assert compiled.config.eval.duration_seconds == 30.0
    assert compiled.config.eval.steps == 16
    assert compiled.to_dict()["diagnostics"] == []

    old = CompiledGraph(compiled.graph, compiled.config, compiled.config_payload, compiled.yaml_text)
    other = CompiledGraph(compiled.graph, compiled.config, compiled.config_payload, compiled.yaml_text)
    assert old.diagnostics == other.diagnostics == []
    assert {"graph", "config", "yaml"} <= old.to_dict().keys()
    old.diagnostics.append({"code": "local"})
    assert other.diagnostics == []


def test_supported_text_and_typed_reference_remain_separate(project_root: Path, definitions: dict) -> None:
    graph = _inference_graph(project_root, "songbloom", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["hidden_fields"] = []
    literal_text = "a description ending in .wav"
    prompt["params"]["style_prompt"] = literal_text
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.style_prompt == literal_text
    assert compiled.config.eval.reference_audio is None
    style = _diagnostic(compiled, "style_prompt")
    assert style["code"] == "prompt_field_unsupported"
    assert style["status"] == UNSUPPORTED
    assert style["backend"] == "songbloom"
    assert style["operation"] == "generate"
    assert style["capability"] == prompt_field_capability("songbloom", "style_prompt")
    assert "unsupported" in style["message"].lower()
    assert "unknown" not in style["message"].lower()
    assert prompt_field_capability("songbloom", "reference_audio")["status"] == "supported"
    assert all(item["field"] != "reference_audio" for item in compiled.diagnostics)

    _node(graph, "generation-prompt")["params"]["reference_audio"] = "datasets/ref.wav"
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.style_prompt == literal_text
    assert compiled.config.eval.reference_audio == (project_root / "datasets" / "ref.wav").resolve()
    style = _diagnostic(compiled, "style_prompt")
    assert style["status"] == UNSUPPORTED
    assert style["capability"] == prompt_field_capability("songbloom", "style_prompt")
    assert all(item["field"] != "reference_audio" for item in compiled.diagnostics)


def test_confirmed_unsupported_reference_still_uses_existing_validation(project_root: Path, definitions: dict) -> None:
    graph = _inference_graph(project_root, "musicgen", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["params"]["reference_audio"] = "datasets/ref.wav"
    with pytest.raises(ConfigError, match=r"musicgen does not support eval\.reference_audio"):
        compile_graph_spec(graph, project_root=project_root)


def test_training_sample_plan_reports_and_preserves_values(project_root: Path, definitions: dict) -> None:
    graph = _template_graph(project_root, "musicgen", definitions)
    plan = _node(graph, "sample-plan")
    plan["params"].update(
        lyrics="training sample lyrics",
        style_prompt="supported sample text",
        cfg_strength=3.25,
    )
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.run_mode == "train"
    assert compiled.config.eval.lyrics == "training sample lyrics"
    assert compiled.config.eval.style_prompt == "supported sample text"
    assert compiled.config.eval.cfg_strength == 3.25
    assert all(item["field"] != "style_prompt" for item in compiled.diagnostics)
    for field in ("lyrics", "cfg_strength"):
        item = _diagnostic(compiled, field)
        assert item["status"] == UNSUPPORTED
        assert item["node_id"] == "sample-plan"
        assert item["node_type"] == "sample_plan"
        assert item["operation"] == "generate"
        assert item["capability"] == prompt_field_capability("musicgen", field)


def test_unknown_backend_text_and_nondefault_control(
    project_root: Path, definitions: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.inference_capabilities import _PROMPT_FIELDS

    fields = ("style_prompt", "lyrics", "steps")
    assert set(fields) <= _PROMPT_FIELDS["yue2"]
    for field in fields:
        assert prompt_field_capability("yue2", field)["status"] == "supported"

    monkeypatch.delitem(_PROMPT_FIELDS, "yue2")
    assert all(
        prompt_field_capability("yue2", field)["status"] == UNKNOWN
        for field in fields
    )
    graph = _inference_graph(project_root, "yue2", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["params"].update(style_prompt="warm strings", lyrics="[verse] words", steps=20)

    # Use the backend's own base-generation branch when its pair is connected.
    # Its native input remains intact and must not be diagnosed as a generic prompt.
    sink = _node(graph, "inference")
    optional = resolve_optional_sink_inputs(
        sink_node=sink,
        definitions=definitions,
        node_index={node["id"]: node for node in graph["nodes"]},
        normalized_edges=graph["edges"],
    )
    pair = optional.get("adapter_pair")
    pair_params = None
    if pair is not None:
        pair["params"].update(generation_mode="base", bundle_path="", ar_adapter_path="", nar_adapter_path="")
        pair_params = dict(pair["params"])
        _node(graph, "checkpoint-stack")["params"].update(
            selected_checkpoint_path="", selected_checkpoint_step=None,
        )
        sink["params"]["compare_base"] = False

    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.style_prompt == "warm strings"
    assert compiled.config.eval.steps == 20
    assert compiled.config.eval.reference_audio is None
    serialized = json.loads(json.dumps(compiled.to_dict()))
    assert serialized["diagnostics"] == compiled.diagnostics
    for field in fields:
        item = next(
            item for item in serialized["diagnostics"] if item["field"] == field
        )
        assert item["code"] == "prompt_field_unknown"
        assert item["status"] == UNKNOWN
        assert item["capability"] == prompt_field_capability("yue2", field)
        assert item["capability"]["provenance"] == "unknown"
        assert item["capability"]["evidence"][0]["symbol"] == "_PROMPT_FIELDS"
        assert "unknown" in item["message"].lower()
        assert "unsupported" not in item["message"].lower()
        assert "supported" not in item["message"].lower()
    assert all(item["node_id"] == "generation-prompt" for item in compiled.diagnostics)
    if pair is not None:
        after = _node(compiled.graph, pair["id"])["params"]
        assert all(after.get(key) == value for key, value in pair_params.items())


def test_conflicting_reference_evidence_is_not_called_unsupported(
    project_root: Path, definitions: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty.inference_capabilities import _PROMPT_FIELDS

    monkeypatch.setitem(_PROMPT_FIELDS, "songbloom", _PROMPT_FIELDS["songbloom"] - {"reference_audio"})
    record = prompt_field_capability("songbloom", "reference_audio")
    assert record["status"] == UNKNOWN
    graph = _inference_graph(project_root, "songbloom", definitions)
    prompt = _reset_generation_prompt(graph, definitions)
    prompt["params"]["reference_audio"] = "datasets/ref.wav"
    try:
        compiled = compile_graph_spec(graph, project_root=project_root)
    except ConfigError as exc:
        message = str(exc)
        assert "unknown" in message.lower()
        assert "does not support" not in message.lower()
        assert "_PROMPT_FIELDS" in message
        assert "_REFERENCE_AUDIO_BACKENDS" in message
    else:
        item = _diagnostic(compiled, "reference_audio")
        assert item["status"] == UNKNOWN
        assert item["capability"] == record
        assert compiled.config.eval.reference_audio == (project_root / "datasets" / "ref.wav").resolve()


@pytest.mark.parametrize("code", [
    "import arrietty.config; import arrietty.prompt_diagnostics; import arrietty.graph_compile; import arrietty.graph_templates",
    "import arrietty.prompt_diagnostics; import arrietty.backend_capabilities; import arrietty.graph_compile; import arrietty.config",
])
def test_import_orders_have_no_cycle(project_root: Path, code: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
