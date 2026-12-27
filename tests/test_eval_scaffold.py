"""Tests for evaluation and generation graph contracts.

Coverage includes:
  * the graph catalog exposes evaluation node types with correct roles,
  * an eval graph compiles to run_mode=generate and round-trips through YAML,
  * LoRA checkpoint save/load round-trips,
  * a training template still compiles to run_mode=train (backward compat).
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def test_catalog_contains_eval_node_types(project_root: Path) -> None:
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_shared import (
        ROLE_ADAPTER_SOURCE,
        ROLE_EVAL_PROMPT,
        ROLE_EVAL_SINK,
        ROLE_SAMPLE_PLAN,
    )

    catalog = _node_type_map(project_root)

    assert "adapter_source" in catalog
    assert "generation_prompt" in catalog
    assert "evaluation_run" in catalog

    adapter_def = catalog["adapter_source"]
    assert adapter_def["role"] == ROLE_ADAPTER_SOURCE
    assert adapter_def["category"] == "evaluation"
    adapter_outputs = [p["key"] for p in adapter_def.get("outputs", [])]
    assert "adapter" in adapter_outputs
    adapter_output_kind = next(p["kind"] for p in adapter_def["outputs"] if p["key"] == "adapter")
    assert adapter_output_kind == "adapter_ref"

    prompt_def = catalog["generation_prompt"]
    assert prompt_def["role"] == ROLE_EVAL_PROMPT
    assert prompt_def["category"] == "evaluation"
    prompt_outputs = [p["key"] for p in prompt_def.get("outputs", [])]
    assert "prompt" in prompt_outputs
    prompt_output_kind = next(p["kind"] for p in prompt_def["outputs"] if p["key"] == "prompt")
    assert prompt_output_kind == "eval_prompt"

    eval_def = catalog["evaluation_run"]
    assert eval_def["role"] == ROLE_EVAL_SINK
    assert eval_def["category"] == "evaluation"
    assert eval_def["singleton"] is True
    prompt_suite_def = catalog["prompt_suite"]
    assert prompt_suite_def["type"] == "prompt_suite"
    assert prompt_suite_def["category"] == "evaluation"
    assert {
        adapter_def["role"],
        prompt_def["role"],
        eval_def["role"],
        prompt_suite_def["role"],
    } == {
        ROLE_ADAPTER_SOURCE,
        ROLE_EVAL_PROMPT,
        ROLE_EVAL_SINK,
        ROLE_SAMPLE_PLAN,
    }

    eval_inputs = {p["key"] for p in eval_def.get("inputs", [])}
    assert eval_inputs == {"model", "adapter", "prompt", "prompt_suite", "sweep", "search", "block_swap"}
    assert next(p for p in eval_def["inputs"] if p["key"] == "sweep")["required"] is False
    search_input = next(p for p in eval_def["inputs"] if p["key"] == "search")
    assert search_input["kind"] == "inference_search_policy"
    assert search_input["required"] is False
    prompt_suite_input = next(p for p in eval_def["inputs"] if p["key"] == "prompt_suite")
    assert prompt_suite_input["kind"] == "sample_plan"
    assert prompt_suite_input["required"] is False
    assert prompt_suite_input["allowed_source_types"] == ["prompt_suite"]
    assert prompt_suite_input["allowed_source_roles"] == [ROLE_SAMPLE_PLAN]
    assert eval_def.get("outputs") == [
        {"key": "samples", "label": "sample collection", "kind": "sample_collection"}
    ]

    adapter_field_keys = {f["key"] for f in adapter_def.get("fields", [])}
    assert "adapter_path" in adapter_field_keys
    assert "checkpoint_step" in adapter_field_keys

    prompt_field_keys = {f["key"] for f in prompt_def.get("fields", [])}
    expected_prompt_fields = {"lyrics", "style_prompt", "duration_seconds", "seed", "steps", "cfg_strength", "candidate_count"}
    assert expected_prompt_fields <= prompt_field_keys

    eval_field_keys = {f["key"] for f in eval_def.get("fields", [])}
    assert "audio_output" in eval_field_keys


def test_eval_graph_compiles_and_round_trips(project_root: Path) -> None:
    import yaml

    from arrietty.config_run import RunConfig, dump_run_config
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_shared import GRAPH_VERSION

    root = project_root
    catalog = _node_type_map(root)

    model_def = catalog["model_diffrhythm2"]
    model_params = {f["key"]: f["default"] for f in model_def.get("fields", [])}
    model_params["checkpoints_dir"] = str(root / "checkpoints" / "diffrhythm2")
    model_params["vendor_repo"] = str(root / "vendor" / "DiffRhythm2")
    model_params["model_variant"] = "diffrhythm2"

    graph = {
        "version": GRAPH_VERSION,
        "name": "eval-test-graph",
        "nodes": [
            {
                "id": "model-node",
                "type": "model_diffrhythm2",
                "params": model_params,
                "position": {"x": 320, "y": 340},
            },
            {
                "id": "adapter-node",
                "type": "adapter_source",
                "params": {
                    "adapter_path": str(root / "checkpoints" / "diffrhythm2" / "lora.pt"),
                    "checkpoint_step": 100,
                },
                "position": {"x": 640, "y": 580},
            },
            {
                "id": "prompt-node",
                "type": "generation_prompt",
                "params": {
                    "lyrics": "test lyrics",
                    "style_prompt": "jazz piano",
                    "duration_seconds": 30,
                    "seed": 42,
                    "steps": 16,
                    "cfg_strength": 2.0,
                    "candidate_count": 3,
                },
                "position": {"x": 920, "y": 580},
            },
            {
                "id": "eval-sink",
                "type": "evaluation_run",
                "params": {"audio_output": "eval"},
                "position": {"x": 1240, "y": 430},
            },
        ],
        "edges": [
            {"source": "model-node", "source_port": "model", "target": "eval-sink", "target_port": "model"},
            {"source": "adapter-node", "source_port": "adapter", "target": "eval-sink", "target_port": "adapter"},
            {"source": "prompt-node", "source_port": "prompt", "target": "eval-sink", "target_port": "prompt"},
        ],
    }

    compiled = compile_graph_spec(graph, project_root=root)
    config = compiled.config

    assert config.run_mode == "generate"
    assert config.eval.adapter_path is not None
    assert config.trainer.backend == "diffrhythm2"
    assert config.eval.candidate_count == 3

    yaml_text = dump_run_config(config)
    assert yaml_text
    reparsed_payload = yaml.safe_load(yaml_text)
    assert isinstance(reparsed_payload, dict)
    assert reparsed_payload.get("run_mode") == "generate"

    reparsed_config = RunConfig.from_dict(reparsed_payload)
    assert reparsed_config.run_mode == "generate"
    assert reparsed_config.trainer.backend == "diffrhythm2"


def test_load_lora_state_round_trip() -> None:
    import torch
    from torch import nn

    from arrietty.training.lora_utils import (
        apply_lora_adapters,
        load_lora_state,
        save_lora_checkpoint,
    )

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 16)
            self.fc2 = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.fc1(x))

    model_a = TinyModel()
    apply_lora_adapters(model_a, target_modules=["fc1", "fc2"], rank=2, alpha=4, dropout=0.0, bias_mode="none")

    with torch.no_grad():
        for _name, mod in model_a.named_modules():
            if hasattr(mod, "lora_A"):
                mod.lora_A.fill_(1.23)
                mod.lora_B.fill_(4.56)

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir)
        save_lora_checkpoint(run_dir=run_dir, model=model_a, step=5, metadata={"rank": 2})

        model_b = TinyModel()
        apply_lora_adapters(model_b, target_modules=["fc1", "fc2"], rank=2, alpha=4, dropout=0.0, bias_mode="none")

        ckpt_path = run_dir / "checkpoints" / "step-000005"
        loaded_names = load_lora_state(model_b, ckpt_path)

    assert len(loaded_names) == 2

    for _name, mod in model_b.named_modules():
        if hasattr(mod, "lora_A"):
            assert torch.allclose(mod.lora_A, torch.full_like(mod.lora_A, 1.23))
            assert torch.allclose(mod.lora_B, torch.full_like(mod.lora_B, 4.56))


def test_training_template_still_compiles_as_train(project_root: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(project_root, "diffrhythm2")
    compiled = compile_graph_spec(graph, project_root=project_root)
    config = compiled.config

    assert config.run_mode == "train"
    assert config.trainer.backend == "diffrhythm2"
