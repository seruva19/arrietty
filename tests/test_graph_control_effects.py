from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.model_backends.registry import iter_backend_modules


BACKENDS = [str(module.BACKEND) for module in iter_backend_modules()]


def _bind_required_inference_inputs(graph: dict[str, Any], backend: str, tmp_path: Path) -> None:
    """Make the baseline runnable so this suite measures controls, not prerequisites."""
    nodes = {node["id"]: node for node in graph["nodes"]}
    if backend == "themetransformer":
        nodes["model"]["params"]["checkpoints_dir"] = str(tmp_path / "checkpoints" / backend)
    if "dataset-source" in nodes:
        nodes["dataset-source"]["params"]["manifest_csv"] = str(tmp_path / "inference.csv")

    fixture = tmp_path / "inference-input.wav"
    fixture.write_bytes(b"graph control fixture")
    if backend == "lada_band":
        nodes["condition"]["params"]["vocal_tokens_path"] = str(fixture)
    elif backend == "vidmuse":
        nodes["conditioning"]["params"]["video_path"] = str(fixture)
    elif backend == "versband":
        stems = next(node for node in graph["nodes"] if node["type"] == "versband_stems")
        stems["params"]["reference_audio_path"] = str(fixture)
    elif backend in {"yingmusic_singer", "yingmusic_singer_v1"}:
        nodes["song"]["params"].update(
            melody_path=str(fixture),
            target_text="test lyrics",
            reference_path=str(fixture),
            reference_text="reference lyrics",
        )


def test_versband_reference_fixture_preserves_required_guard(project_root: Path, tmp_path: Path) -> None:
    from arrietty.config import ConfigError

    graph = _inference_template_graph(project_root, 'versband')
    nodes = {node['id']: node for node in graph['nodes']}
    if 'dataset-source' in nodes:
        nodes['dataset-source']['params']['manifest_csv'] = str(tmp_path / 'inference.csv')
    nodes['checkpoint-stack']['params'].update(
        selected_checkpoint_path=str(project_root / 'output' / 'checkpoint'),
        selected_checkpoint_step=1,
    )
    stems = next(node for node in graph['nodes'] if node['type'] == 'versband_stems')
    assert not stems['params'].get('reference_audio_path')
    with pytest.raises(ConfigError, match='(?i)reference'):
        compile_graph_spec(graph, project_root=project_root)
    stems['params']['reference_audio_path'] = str(tmp_path / 'missing.wav')
    with pytest.raises(ConfigError, match='(?i)reference'):
        compile_graph_spec(graph, project_root=project_root)

    _bind_required_inference_inputs(graph, 'versband', tmp_path)
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.run_mode == 'generate'
    assert config.eval.reference_audio is None
    assert Path(str(config.versband.reference_audio_path)) == tmp_path / 'inference-input.wav'


def _alternate(field: dict[str, Any], old: Any) -> Any:
    kind = field.get("kind")
    if kind == "boolean":
        return not bool(old)
    if kind == "select":
        return next((option for option in field.get("options", []) if option != old), old)
    if kind == "number":
        return float(old or 0) + max(float(field.get("step", 1) or 1), 1)
    if kind == "integer":
        return int(old or 0) + max(int(field.get("step", 1) or 1), 1)
    if kind in {"string", "multiline", "path"}:
        return str(old or "") + "x"
    return old


def _ancestors(graph: dict[str, Any], sink: str) -> set[str]:
    reverse: dict[str, set[str]] = {}
    for edge in graph["edges"]:
        reverse.setdefault(edge["target"], set()).add(edge["source"])
    ancestors: set[str] = set()
    pending = [sink]
    while pending:
        current = pending.pop()
        for parent in reverse.get(current, set()):
            if parent not in ancestors:
                ancestors.add(parent)
                pending.append(parent)
    return ancestors


@pytest.mark.parametrize("backend", BACKENDS)
def test_visible_connected_controls_affect_compiled_config(project_root: Path, backend: str, bind_lada_codec) -> None:
    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    baseline = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    definitions = _node_type_map(project_root)
    ancestors = _ancestors(graph, "trainer")
    dead: list[str] = []
    for index, node in enumerate(graph["nodes"]):
        if node["id"] not in ancestors:
            continue
        hidden = set(node.get("hidden_fields", []))
        for field in definitions[node["type"]].get("fields", []):
            if field["key"] in hidden or field.get("effect") == "runtime_binding":
                continue
            old = node.get("params", {}).get(field["key"], field.get("default"))
            new = _alternate(field, old)
            if new == old:
                continue
            changed = deepcopy(graph)
            expected_baseline = baseline
            # Either connected node can enable these memory controls. Exercise
            # the optimization node independently of a legacy runtime request.
            if node["type"] == "model_optimization" and field["key"] in {"gradient_checkpointing", "offload_encoder"}:
                runtime = next((entry for entry in changed["nodes"] if entry["id"] == "runtime"), None)
                if runtime and runtime.get("params", {}).get(field["key"]):
                    runtime["params"][field["key"]] = False
                    expected_baseline = compile_graph_spec(changed, project_root=project_root).config.to_dict()
            changed["nodes"][index].setdefault("params", {})[field["key"]] = new
            try:
                compiled = compile_graph_spec(changed, project_root=project_root).config.to_dict()
            except Exception:
                continue
            if compiled == expected_baseline:
                dead.append(f"{node['id']}.{field['key']}")
    assert not dead, f"{backend} exposes controls with no compiler effect: {dead}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_visible_inference_controls_affect_compiled_config(
    project_root: Path, tmp_path: Path, backend: str, bind_lada_codec,
) -> None:
    graph = _inference_template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    _bind_required_inference_inputs(graph, backend, tmp_path)
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(project_root / "output" / "checkpoint")
    checkpoint["params"]["selected_checkpoint_step"] = 1
    baseline = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    definitions = _node_type_map(project_root)
    ancestors = _ancestors(graph, "inference")
    dead: list[str] = []
    for index, node in enumerate(graph["nodes"]):
        if node["id"] not in ancestors:
            continue
        hidden = set(node.get("hidden_fields", []))
        for field in definitions[node["type"]].get("fields", []):
            if field["key"] in hidden or field.get("effect") == "runtime_binding":
                continue
            old = node.get("params", {}).get(field["key"], field.get("default"))
            new = _alternate(field, old)
            if new == old:
                continue
            changed = deepcopy(graph)
            changed["nodes"][index].setdefault("params", {})[field["key"]] = new
            # ThemeTransformer intentionally gives the drawn score precedence
            # over the legacy MIDI path. Exercise that path control in the
            # state where it is active rather than mistaking precedence for a
            # dead compiler input.
            if node["type"] == "themetransformer_theme" and field["key"] == "theme_midi":
                changed["nodes"][index].setdefault("params", {})["score"] = ""
            try:
                compiled = compile_graph_spec(changed, project_root=project_root).config.to_dict()
            except Exception:
                continue
            if compiled == baseline:
                dead.append(f"{node['id']}.{field['key']}")
    assert not dead, f"{backend} exposes inference controls with no compiler effect: {dead}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_checkpoint_review_controls_affect_compiled_config(project_root: Path, backend: str, bind_lada_codec) -> None:
    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    baseline = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    definitions = _node_type_map(project_root)
    review_types = {"sample_plan", "evaluation_matrix", "audio_quality_gate"}
    dead: list[str] = []
    for index, node in enumerate(graph["nodes"]):
        if node["type"] not in review_types:
            continue
        for field in definitions[node["type"]].get("fields", []):
            old = node.get("params", {}).get(field["key"], field.get("default"))
            new = _alternate(field, old)
            if new == old:
                continue
            changed = deepcopy(graph)
            changed["nodes"][index].setdefault("params", {})[field["key"]] = new
            try:
                compiled = compile_graph_spec(changed, project_root=project_root).config.to_dict()
            except Exception:
                continue
            if compiled == baseline:
                dead.append(f"{node['id']}.{field['key']}")
    assert not dead, f"{backend} exposes checkpoint-review controls with no compiler effect: {dead}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_output_controls_affect_compiled_config(project_root: Path, backend: str, bind_lada_codec) -> None:
    graph = _template_graph(project_root, backend)
    if backend == "lada_band":
        bind_lada_codec(graph)
    baseline = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    definitions = _node_type_map(project_root)
    output_types = {"artifact_output", "sample_output"}
    dead: list[str] = []
    for index, node in enumerate(graph["nodes"]):
        if node["type"] not in output_types and node["id"] != "adapter-quality":
            continue
        for field in definitions[node["type"]].get("fields", []):
            old = node.get("params", {}).get(field["key"], field.get("default"))
            new = _alternate(field, old)
            if new == old:
                continue
            changed = deepcopy(graph)
            changed["nodes"][index].setdefault("params", {})[field["key"]] = new
            try:
                compiled = compile_graph_spec(changed, project_root=project_root).config.to_dict()
            except Exception:
                continue
            if compiled == baseline:
                dead.append(f"{node['id']}.{field['key']}")
    assert not dead, f"{backend} exposes output controls with no compiler effect: {dead}"
