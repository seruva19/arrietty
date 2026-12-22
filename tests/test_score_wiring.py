"""The score field on backend nodes: declared in the catalogue, materialised into the backend's existing input at
compile time, and absent from the compiled config when left empty (so existing workflows compile unchanged)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.score_model import Note, Score, Track, serialize_score

SCORE = serialize_score(Score(tempo=100, bars=2, tracks=(
    Track("Vocal", notes=tuple(Note(62 + i, i * 480, 480, 90, kana) for i, kana in enumerate("はるがき"))),
    Track("Keys", notes=(Note(50, 0, 1920),)),
)))

# backend -> (node type holding the score, compiled section, compiled key, suffix or None for inline)
WIRED = {
    "composers_assistant": ("composers_assistant_song", "composers_assistant", "midi_path", ".mid"),
    "nnsvs": ("nnsvs_score", "nnsvs", "score_path", ".musicxml"),
    "anticipatory": ("anticipatory_infill", "anticipatory", "source_midi_path", ".mid"),
}
try:
    from arrietty.model_backends import yue2 as _yue2

    if "_score_field" in Path(_yue2.__file__).read_text(encoding="utf-8"):
        WIRED["yue2"] = ("yue2_sampling", "yue2", "abc", None)
except ImportError:  # pragma: no cover - the backend is part of the tree
    pass


def _inference_graph(project_root: Path, backend: str, output_dir: Path) -> dict[str, Any]:
    graph = _inference_template_graph(project_root, backend)
    for node in graph["nodes"]:
        if node["id"] == "checkpoint-stack":
            node["params"]["selected_checkpoint_path"] = str(project_root / "output" / "checkpoint")
            node["params"]["selected_checkpoint_step"] = 1
        # Inference writes under <checkpoints_dir>/../eval-output; training under the output node's directory.
        if "checkpoints_dir" in node.get("params", {}):
            node["params"]["checkpoints_dir"] = str(output_dir.parent / "checkpoints")
        if "output_dir" in node.get("params", {}):
            node["params"]["output_dir"] = str(output_dir)
    return graph


def _node(graph: dict[str, Any], node_type: str) -> dict[str, Any]:
    return next(node for node in graph["nodes"] if node["type"] == node_type)


@pytest.mark.parametrize("backend", sorted(WIRED))
def test_the_node_declares_a_score_field(project_root: Path, backend: str) -> None:
    node_type = WIRED[backend][0]
    fields = {field["key"]: field for field in _node_type_map(project_root)[node_type]["fields"]}
    assert fields["score"]["kind"] == "score"
    assert fields["score"]["score"]["target"] == backend


@pytest.mark.parametrize("backend", sorted(WIRED))
def test_a_drawn_score_reaches_the_backend_input(project_root: Path, tmp_path: Path, backend: str) -> None:
    node_type, section, key, suffix = WIRED[backend]
    graph = _inference_graph(project_root, backend, tmp_path / "eval-output")
    if backend == "yue2":
        _node(graph, node_type)["params"]["cot"] = "full"
    _node(graph, node_type)["params"]["score"] = SCORE
    compiled = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    value = compiled[section][key]
    if suffix is None:
        assert str(value).startswith("X:1\nT:\n")
    else:
        path = Path(value)
        assert path.is_file() and path.suffix == suffix
        assert path.parent.name == "scores"


@pytest.mark.parametrize("backend", sorted(WIRED))
def test_an_empty_score_leaves_the_existing_field_in_charge(project_root: Path, tmp_path: Path, backend: str) -> None:
    node_type, section, key, _suffix = WIRED[backend]
    graph = _inference_graph(project_root, backend, tmp_path / "eval-output")
    baseline = compile_graph_spec(graph, project_root=project_root).config.to_dict()
    _node(graph, node_type)["params"]["score"] = serialize_score(Score())
    assert compile_graph_spec(graph, project_root=project_root).config.to_dict() == baseline
    assert not (tmp_path / "eval-output" / "scores").exists()


def test_training_templates_still_compile_with_the_score_field(project_root: Path) -> None:
    for backend in sorted(WIRED):
        compile_graph_spec(_template_graph(project_root, backend), project_root=project_root)
