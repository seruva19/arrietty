"""MIDI-GPT symbolic workflow and local-asset product contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from arrietty.config import RunConfig
from arrietty.graph_compile import compile_graph_spec
from arrietty.model_backends import midigpt


ROOT = Path(__file__).resolve().parents[1]


def _fields(definition):
    return {field["key"]: field["default"] for field in definition["fields"]}


def test_model_node_exposes_asset_selection_not_derived_paths(tmp_path: Path) -> None:
    definition = midigpt.build_node_definitions(tmp_path, {})[midigpt.MODEL_NODE_TYPE]
    model = _fields(definition)
    assert Path(model["checkpoints_dir"]) == Path("checkpoints/midigpt")
    assert model["model_variant"] == "midigpt-yellow-small"
    assert {"source_dir", "checkpoint_path"}.isdisjoint(model)
    assert definition["summary_fields"] == ["model_variant", "checkpoints_dir"]


@pytest.mark.parametrize("variant,filename", [
    ("midigpt-yellow-small", "yellow_small-final.safetensors"),
    ("midigpt-yellow-medium", "yellow_medium-final.safetensors"),
])
def test_compile_derives_asset_paths_from_remaining_model_controls(
    tmp_path: Path, variant: str, filename: str,
) -> None:
    backend_root = tmp_path / "assets"
    payload = {
        "run_mode": "train", "dataset": {}, "quality": {},
        "trainer": {"checkpoints_dir": str(backend_root), "learning_rate": 1e-4,
                    "weight_decay": 0.0, "scheduler_type": "constant", "warmup_steps": 0},
        "lora": {"rank": 8, "alpha": 16}, "eval": {},
    }
    midigpt.extend_compile_payload(
        payload,
        model_node={"params": {"model_variant": variant, "checkpoints_dir": str(backend_root)}},
        optional_inputs={"data": {"params": {}}, "prompt": {"params": {}}},
        output_dir=tmp_path / "out",
    )
    variant_root = backend_root / variant
    assert Path(payload["midigpt"]["source_dir"]) == variant_root
    assert Path(payload["midigpt"]["checkpoint_path"]) == variant_root / "assets" / filename


def test_example_config_trains_pinned_noncommercial_midi_lora() -> None:
    payload = yaml.safe_load((ROOT / "configs/midigpt/example.yaml").read_text(encoding="utf-8"))
    config = RunConfig.from_dict(payload, base_dir=ROOT)
    assert config.run_mode == "train"
    assert config.dataset.manifest_csv == ROOT / "datasets/midigpt/manifest.csv"
    assert config.midigpt.source_dir == ROOT / "checkpoints/midigpt/midigpt-yellow-small"
    assert config.midigpt.checkpoint_path == ROOT / "checkpoints/midigpt/midigpt-yellow-small/assets/yellow_small-final.safetensors"
    assert config.trainer.auto_download_checkpoints is True
    assert (config.midigpt.rank, config.midigpt.alpha) == (config.lora.rank, config.lora.alpha)
    assert config.midigpt.bars_to_generate == 1


def test_medium_variant_uses_distinct_checkpoint_and_compiles_workflow() -> None:
    payload = yaml.safe_load((ROOT / "configs/midigpt/example.yaml").read_text(encoding="utf-8"))
    payload["trainer"]["model_variant"] = "midigpt-yellow-medium"
    payload["midigpt"]["source_dir"] = "checkpoints/midigpt-medium"
    payload["midigpt"]["checkpoint_path"] = (
        "checkpoints/midigpt-medium/assets/yellow_medium-final.safetensors"
    )
    config = RunConfig.from_dict(payload, base_dir=ROOT)
    assert config.trainer.model_variant == "midigpt-yellow-medium"
    assert config.midigpt.checkpoint_path.name == "yellow_medium-final.safetensors"


def test_saved_workflows_compile_and_preserve_local_midi_contract() -> None:
    directory = ROOT / "configs/midigpt"
    train = json.loads((directory / "workflow-training.json").read_text(encoding="utf-8"))
    infer = json.loads((directory / "workflow-inference.json").read_text(encoding="utf-8"))
    training = compile_graph_spec(train, project_root=ROOT).config
    generation = compile_graph_spec(infer, project_root=ROOT).config
    assert training.dataset.manifest_csv == ROOT / "datasets/midigpt/manifest.csv"
    assert generation.midigpt.input_midi == ROOT / "datasets/midigpt/input.mid"
    assert generation.midigpt.adapter_path == ROOT / "output/midigpt-example-lora/final_adapter"
    assert generation.midigpt.bars_to_generate == 1
    assert generation.midigpt.output_midi is None
    assert training.trainer.auto_download_checkpoints
    assert generation.trainer.auto_download_checkpoints
    for graph in (train, infer):
        assert not any(node["type"] == "generation_prompt" for node in graph["nodes"])
        assert not any(node["type"] == "audio_quality_gate" for node in graph["nodes"])
