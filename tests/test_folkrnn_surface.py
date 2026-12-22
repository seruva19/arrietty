from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_folkrnn import FolkRNNConfig, validate_folkrnn_config


def _config(*, mode: str = "train", **section: object) -> SimpleNamespace:
    return SimpleNamespace(
        run_mode=mode,
        trainer=SimpleNamespace(model_variant="folk-rnn-v2"),
        folkrnn=FolkRNNConfig(checkpoint_path=Path("base.pkl"), abc_corpus_path=Path("tunes.txt"), **section),
    )


def test_folkrnn_config_resolves_local_paths(tmp_path: Path) -> None:
    config = FolkRNNConfig.from_dict({
        "checkpoint_path": "weights/base.pkl", "abc_corpus_path": "tunes.txt",
        "adapter_path": "adapter", "output_path": "out.abc", "max_tokens": 99,
        "temperature": 0.8, "top_k": 12,
    }, base_dir=tmp_path)
    assert config.checkpoint_path == tmp_path / "weights" / "base.pkl"
    assert config.abc_corpus_path == tmp_path / "tunes.txt"
    assert config.adapter_path == tmp_path / "adapter"
    assert config.output_path == tmp_path / "out.abc"
    assert (config.max_tokens, config.temperature, config.top_k) == (99, 0.8, 12)


def test_folkrnn_config_validation() -> None:
    validate_folkrnn_config(_config())
    validate_folkrnn_config(SimpleNamespace(
        run_mode="generate", trainer=SimpleNamespace(model_variant="folk-rnn-v2"),
        folkrnn=FolkRNNConfig(checkpoint_path=Path("base.pkl")),
    ))
    for update in ({"max_tokens": 0}, {"temperature": 0}, {"top_k": -1}):
        section = FolkRNNConfig(checkpoint_path=Path("base.pkl"), abc_corpus_path=Path("tunes.txt"))
        for key, value in update.items():
            setattr(section, key, value)
        with pytest.raises(ConfigError):
            validate_folkrnn_config(SimpleNamespace(
                run_mode="train", trainer=SimpleNamespace(model_variant="folk-rnn-v2"), folkrnn=section,
            ))
    with pytest.raises(ConfigError, match="abc_corpus_path"):
        validate_folkrnn_config(SimpleNamespace(
            run_mode="train", trainer=SimpleNamespace(model_variant="folk-rnn-v2"),
            folkrnn=FolkRNNConfig(checkpoint_path=Path("base.pkl")),
        ))


def test_folkrnn_graph_controls_round_trip(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_templates import _inference_template_graph, _template_graph

    graph = _template_graph(project_root, "folkrnn")
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert {"dataset-source", "dataset-validator", "caption-policy", "clip-window",
            "sample-plan", "checkpoint-audio-evaluator", "audio-quality", "generation-prompt"}.isdisjoint(nodes)
    assert {"source": "sample-output", "source_port": "samples", "target": "sample-stack",
            "target_port": "samples"} in graph["edges"]
    assert not any(port["key"] == "dataset" for port in
                   _node_type_map(project_root)["trainer_folkrnn"]["inputs"])
    assert nodes["model-assets"]["params"]["download_checkpoints"] is False
    assert nodes["sample-stack"]["type"] == "folkrnn_abc_review"
    nodes["model"]["params"]["checkpoint_path"] = str(project_root / "weights" / "base.pkl")
    nodes["data"]["params"].update({"abc_corpus_path": str(project_root / "tunes.txt"), "max_steps": 27})
    nodes["sampling"]["params"].update({"prompt_abc": "X:1 K:C C D", "max_tokens": 42,
                                         "temperature": 0.7, "top_k": 5})
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.folkrnn.checkpoint_path == project_root / "weights" / "base.pkl"
    assert config.folkrnn.abc_corpus_path == project_root / "tunes.txt"
    assert config.folkrnn.max_steps == 27
    assert config.folkrnn.prompt_abc == "X:1 K:C C D"
    assert (config.folkrnn.max_tokens, config.folkrnn.temperature, config.folkrnn.top_k) == (42, 0.7, 5)
    assert config.trainer.auto_download_checkpoints is False
    assert config.lora.rank == 8
    assert config.dataset.manifest_csv is None
    assert config.dataset.preprocess_steps == []

    simple = _inference_template_graph(project_root, "folkrnn")
    simple_nodes = {node["id"]: node for node in simple["nodes"]}
    assert {"data", "generation-prompt", "audio-quality", "sample-stack", "adapter-quality",
            "inference-monitor"}.isdisjoint(simple_nodes)
    assert simple_nodes["inference"]["params"]["compare_base"] is False
    assert {"source": "checkpoint-stack", "source_port": "checkpoints", "target": "inference",
            "target_port": "checkpoints"} in simple["edges"]

    review = _inference_template_graph(project_root, "folkrnn", review=True)
    review_nodes = {node["id"]: node for node in review["nodes"]}
    assert review_nodes["sample-stack"]["type"] == "folkrnn_abc_review"
    assert {"data", "generation-prompt", "audio-quality"}.isdisjoint(review_nodes)
    assert review_nodes["inference"]["params"]["compare_base"] is True
    assert {"source": "inference", "source_port": "samples", "target": "sample-stack",
            "target_port": "samples"} in review["edges"]

    for inference, compare_base in ((simple, False), (review, True)):
        stack = next(node for node in inference["nodes"] if node["id"] == "checkpoint-stack")
        stack["params"].update({"selected_checkpoint_path": str(project_root / "adapter"),
                                "selected_checkpoint_step": 1})
        infer_config = compile_graph_spec(inference, project_root=project_root).config
        assert infer_config.run_mode == "generate"
        assert infer_config.eval.adapter_path == project_root / "adapter"
        assert infer_config.eval.compare_base is compare_base
        assert infer_config.trainer.auto_download_checkpoints is False


def test_default_post_train_sampling_finds_folkrnn_adapter(tmp_path: Path) -> None:
    from arrietty.training.post_train_sample import _adapter_path

    adapter = tmp_path / "final_adapter"
    adapter.mkdir()
    config = SimpleNamespace(trainer=SimpleNamespace(backend="folkrnn"))
    assert _adapter_path(config, tmp_path) == adapter


def test_abc_is_indexed_and_cli_output_is_explicit(tmp_path: Path) -> None:
    from arrietty.cli import _apply_generate_overrides
    from arrietty.config import RunConfig
    from arrietty.training.artifact_index import artifact_path, build_artifact_index

    score = tmp_path / "run" / "comparison" / "base.abc"
    score.parent.mkdir(parents=True)
    score.write_text("M:4/4\nK:Cmaj\nC D E F\n", encoding="utf-8")
    record = next(item for item in build_artifact_index(score.parents[1])["artifacts"]
                  if item["kind"] == "score")
    assert record["relative_path"] == "comparison/base.abc"
    assert artifact_path(score.parents[1], record["artifact_id"]) == score.resolve()

    config = RunConfig.from_dict({"run_mode": "generate", "project_name": "abc", "output_dir": str(tmp_path / "run"),
                                  "trainer": {"backend": "folkrnn", "model_variant": "folk-rnn-v2",
                                               "checkpoints_dir": str(tmp_path)},
                                  "folkrnn": {"checkpoint_path": str(tmp_path / "base.pkl")}})
    output = tmp_path / "explicit.abc"
    _apply_generate_overrides(config, adapter=None, output=str(output))
    assert config.folkrnn.output_path == output


def test_folkrnn_surface_files_and_contract(project_root: Path) -> None:
    from arrietty.model_backends import folkrnn

    assert folkrnn.RUNTIME_CONTRACT["train"][2] == "train_folkrnn"
    assert folkrnn.RUNTIME_CONTRACT["generate"][2] == "generate_folkrnn"
    for name in ("example.yaml", "cpu-example.yaml", "workflow-training.json", "workflow-inference.json"):
        assert (project_root / "configs" / "folkrnn" / name).is_file()
    corpus = project_root / "datasets" / "folkrnn" / "cc0-example-v1.txt"
    assert corpus.is_file()
    assert "55d8f0b223b921037334882b357f7640d91ec3c0d356944906452e350162a7a2" in (
        (project_root / "docs" / "common" / "datasets.md").read_text(encoding="utf-8")
    )


def test_symbolic_comparison_base_and_adapter_routes(project_root: Path, monkeypatch) -> None:
    from dataclasses import replace
    from threading import Event
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph
    from arrietty.training import runtime_execute

    simple = _inference_template_graph(project_root, "folkrnn")
    review = _inference_template_graph(project_root, "folkrnn", review=True)
    for graph in (simple, review):
        stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
        stack["params"]["selected_checkpoint_path"] = str(project_root / "adapter")
    simple_config = compile_graph_spec(simple, project_root=project_root).config
    config = compile_graph_spec(review, project_root=project_root).config
    managed = SimpleNamespace(record=SimpleNamespace(output_dir=project_root / "run"), stop_event=Event())
    seen = []
    monkeypatch.setattr(runtime_execute, "_execute_single_generate", lambda _managed, variant: seen.append(variant))
    monkeypatch.setattr(runtime_execute, "_clear_generation_memory", lambda: None)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *args, **kwargs: None)

    assert simple_config.eval.compare_base is False
    runtime_execute._execute_generate(managed, simple_config)
    assert len(seen) == 1
    assert seen[0].eval.adapter_path == project_root / "adapter"
    assert seen[0].folkrnn.output_path is None

    seen.clear()
    assert config.eval.compare_base is True
    base = replace(config, eval=replace(config.eval, adapter_path=None, compare_base=True))
    runtime_execute._execute_generate(managed, base)
    assert len(seen) == 1 and seen[0].eval.adapter_path is None
    assert not seen[0].eval.compare_base

    seen.clear()
    runtime_execute._execute_generate(managed, config)
    assert [variant.folkrnn.output_path.name for variant in seen] == ["base.abc", "lora.abc"]
    assert [variant.folkrnn.adapter_path for variant in seen] == [None, project_root / "adapter"]
