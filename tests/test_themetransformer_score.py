"""A drawn Theme Transformer motif must satisfy its released three-track reader."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph
from arrietty.model_backends.themetransformer import EXAMPLE_THEME_SCORE
from arrietty.score_backends import materialize_score, validate_score
from arrietty.score_model import Note, ScoreError, Track, parse_score, serialize_score


ROOT = Path(__file__).resolve().parents[1]


def _graph(tmp_path: Path) -> dict:
    graph = _inference_template_graph(ROOT, "themetransformer")
    next(node for node in graph["nodes"] if node["id"] == "model")["params"]["checkpoints_dir"] = str(
        tmp_path / "checkpoints" / "themetransformer"
    )
    next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")["params"][
        "selected_checkpoint_path"
    ] = str(tmp_path / "adapter")
    return graph


def test_saved_motif_materializes_and_uses_its_tempo(tmp_path: Path) -> None:
    graph = json.loads((ROOT / "configs" / "themetransformer" / "workflow-inference.json").read_text(encoding="utf-8"))
    next(node for node in graph["nodes"] if node["id"] == "model")["params"]["checkpoints_dir"] = str(
        tmp_path / "checkpoints" / "themetransformer"
    )
    theme = next(node for node in graph["nodes"] if node["id"] == "theme")
    assert theme["params"]["score"] == EXAMPLE_THEME_SCORE
    assert theme["params"]["tempo"] == 0
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.themetransformer.tempo == 120
    assert config.themetransformer.theme_midi.is_file()
    assert config.themetransformer.theme_midi.parent.name == "scores"
    assert validate_score(EXAMPLE_THEME_SCORE, "themetransformer")["ok"]


def test_explicit_tempo_wins_and_legacy_path_still_works(tmp_path: Path) -> None:
    graph = _graph(tmp_path)
    theme = next(node for node in graph["nodes"] if node["id"] == "theme")
    theme["params"]["tempo"] = 132
    assert compile_graph_spec(graph, project_root=ROOT).config.themetransformer.tempo == 132
    legacy = Path(materialize_score(EXAMPLE_THEME_SCORE, target="themetransformer",
                                    output_dir=tmp_path, stem="legacy"))
    theme["params"].update(score="", theme_midi=str(legacy), tempo=120)
    assert compile_graph_spec(graph, project_root=ROOT).config.themetransformer.theme_midi == legacy


@pytest.mark.parametrize(("tracks", "message"), [
    ((Track("MELODY", notes=(Note(60, 0, 240),)),), "exactly three tracks"),
    ((Track("Piano", notes=(Note(60, 0, 240),)), Track("BRIDGE", notes=(Note(48, 0, 240),)),
      Track("PIANO", notes=(Note(48, 0, 240),))), "exactly three tracks"),
    ((Track("MELODY"), Track("BRIDGE", notes=(Note(48, 0, 240),)),
      Track("PIANO", notes=(Note(48, 0, 240),))), "pitched notes"),
    ((Track("MELODY", notes=(Note(60, 0, 240),)), Track("BRIDGE", notes=(Note(48, 0, 240),)),
      Track("PIANO", notes=(Note(48, 0, 240),))), "later note onset"),
])
def test_invalid_editor_score_fails_before_midi_write(tmp_path: Path, tracks: tuple[Track, ...], message: str) -> None:
    value = serialize_score(replace(parse_score(EXAMPLE_THEME_SCORE), tracks=tracks))
    with pytest.raises(ScoreError, match=message):
        materialize_score(value, target="themetransformer", output_dir=tmp_path, stem="invalid")
    assert not (tmp_path / "scores").exists()
