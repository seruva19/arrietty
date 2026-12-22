from __future__ import annotations

from pathlib import Path

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_deepafx_st import (
    CHECKPOINT_NAME,
    DeepAFxSTConfig,
    validate_deepafx_st_config,
)


def test_paths_and_two_wav_config(tmp_path: Path) -> None:
    section = DeepAFxSTConfig.from_dict({
        "source_path": "source", "checkpoint_path": CHECKPOINT_NAME,
        "asset_manifest": "asset-manifest.json", "paired_manifest_csv": "paired.csv",
        "source_wav_path": "dry.wav", "reference_wav_path": "wet.wav", "max_steps": 3,
    }, base_dir=tmp_path)
    assert section.source_wav_path == tmp_path / "dry.wav"
    assert section.reference_wav_path == tmp_path / "wet.wav"
    assert section.max_steps == 3


def test_automatic_assets_fill_canonical_paths(tmp_path: Path) -> None:
    section = DeepAFxSTConfig.from_dict({}, base_dir=tmp_path)
    root = tmp_path / "managed-assets"
    config = type("Config", (), {
        "deepafx_st": section,
        "trainer": type("Trainer", (), {
            "model_variant": "jamendo-autodiff",
            "checkpoints_dir": root,
            "auto_download_checkpoints": True,
        })(),
        "run_mode": "inspect",
    })()

    validate_deepafx_st_config(config)

    assert section.source_path == root / "source"
    assert section.checkpoint_path == root / CHECKPOINT_NAME
    assert section.asset_manifest == root / "asset-manifest.json"


def test_manual_assets_preserve_explicit_expert_layout(tmp_path: Path) -> None:
    section = DeepAFxSTConfig.from_dict({
        "source_path": "custom/source",
        "checkpoint_path": f"custom/{CHECKPOINT_NAME}",
        "asset_manifest": "custom/provenance.json",
    }, base_dir=tmp_path)
    config = type("Config", (), {
        "deepafx_st": section,
        "trainer": type("Trainer", (), {
            "model_variant": "jamendo-autodiff",
            "checkpoints_dir": tmp_path / "managed-assets",
            "auto_download_checkpoints": False,
        })(),
        "run_mode": "inspect",
    })()

    validate_deepafx_st_config(config)

    assert section.source_path == tmp_path / "custom" / "source"
    assert section.checkpoint_path == tmp_path / "custom" / CHECKPOINT_NAME
    assert section.asset_manifest == tmp_path / "custom" / "provenance.json"


def test_graph_contract_and_roundtrip(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph
    from arrietty.model_backends import deepafx_st

    assert deepafx_st.RUNTIME_CONTRACT["generate"][2] == "generate_deepafx_st"
    graph = _template_graph(project_root, "deepafx_st")
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert "dataset-source" not in nodes and "generation-prompt" not in nodes
    assert {"source": "pairs", "source_port": "paired_data", "target": "trainer", "target_port": "paired_data"} in graph["edges"]
    config = compile_graph_spec(graph, project_root=project_root).config
    assert config.deepafx_st.paired_manifest_csv == project_root / "datasets" / "deepafx_st" / "paired.csv"
    assert config.trainer.auto_download_checkpoints is True
    assert config.lora.rank == 8

    infer = _inference_template_graph(project_root, "deepafx_st")
    assert {"source": "audio-pair", "source_port": "audio_pair", "target": "inference", "target_port": "audio_pair"} in infer["edges"]
    pair = next(node for node in infer["nodes"] if node["id"] == "audio-pair")
    pair["params"].update(source_wav_path="dry.wav", reference_wav_path="wet.wav")
    stack = next(node for node in infer["nodes"] if node["id"] == "checkpoint-stack")
    stack["params"]["selected_checkpoint_path"] = str(project_root / "adapter")
    compiled = compile_graph_spec(infer, project_root=project_root).config
    assert compiled.deepafx_st.source_wav_path == project_root / "dry.wav"
    assert compiled.deepafx_st.reference_wav_path == project_root / "wet.wav"
    assert compiled.deepafx_st.adapter_path == project_root / "adapter"
    with pytest.raises(ConfigError, match="reference_wav_path"):
        pair["params"]["reference_wav_path"] = ""
        compile_graph_spec(infer, project_root=project_root)


def test_surface_files(project_root: Path) -> None:
    for name in ("example.yaml", "workflow-training.json", "workflow-inference.json"):
        assert (project_root / "configs" / "deepafx_st" / name).is_file()


def test_post_train_sampling_requires_configured_pair_and_final_adapter(project_root: Path, tmp_path: Path) -> None:
    from dataclasses import replace
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph
    from arrietty.training.post_train_sample import build_post_train_sample_config

    config = compile_graph_spec(_template_graph(project_root, "deepafx_st"), project_root=project_root).config
    run_dir = tmp_path / "run"
    adapter = run_dir / "final_adapter"
    adapter.mkdir(parents=True)
    with pytest.raises(ConfigError, match="two distinct configured local WAV paths"):
        build_post_train_sample_config(config, run_dir, run_dir / "samples")
    source, reference = tmp_path / "source.wav", tmp_path / "reference.wav"
    source.touch()
    reference.touch()
    configured = replace(config, deepafx_st=replace(config.deepafx_st,
                         source_wav_path=source, reference_wav_path=reference))
    sample = build_post_train_sample_config(configured, run_dir, run_dir / "samples")
    assert sample.deepafx_st.adapter_path == adapter
    assert sample.deepafx_st.source_wav_path == source
    assert sample.deepafx_st.reference_wav_path == reference
