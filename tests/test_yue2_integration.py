from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from arrietty.config import ConfigError, RunConfig, Yue2Config
from arrietty.checkpoints import missing_checkpoints
from arrietty.graph import graph_catalog
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_paths import _default_paths
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.model_backends import yue2


def _payload(tmp_path: Path) -> dict:
    return {
        "project_name": "yue2-test",
        "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
        "trainer": {
            "backend": "yue2",
            "model_variant": "YuE2-3B",
            "vendor_repo": str(tmp_path / "vendor" / "YuE2"),
            "checkpoints_dir": str(tmp_path / "checkpoints" / "yue2"),
        },
    }


def test_yue2_config_defaults_and_path_coercion(tmp_path: Path) -> None:
    config = Yue2Config.from_dict({"cache_dir": "cache"}, base_dir=tmp_path)

    assert config.objective == "acoustic"
    assert config.cot == "off"
    assert config.semantic_tokens_column == "semantic_tokens_path"
    assert config.latents_column == "latents_path"
    assert config.gradient_checkpointing is True
    assert config.max_length == 4096
    assert (config.ar_rank, config.ar_alpha, config.ar_steps) == (8, 8, 1200)
    assert (config.nar_rank, config.nar_alpha, config.nar_steps) == (32, 48, 1200)
    assert (config.ar_scale, config.nar_scale) == (0.5, 1.0)
    assert config.cache_dir == (tmp_path / "cache").resolve()


def test_yue2_run_config_accepts_text_only_acoustic_defaults(tmp_path: Path) -> None:
    config = RunConfig.from_dict(_payload(tmp_path), base_dir=tmp_path)

    assert config.trainer.backend == "yue2"
    assert config.yue2.objective == "acoustic"
    assert config.yue2.max_length == 4096


def test_yue2_run_config_rejects_unknown_objective(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {"objective": "unknown"}

    with pytest.raises(ConfigError, match="yue2.objective"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


@pytest.mark.parametrize("objective", ["semantic", "acoustic", "joint", "paired"])
def test_yue2_accepts_every_explicit_training_mode(tmp_path: Path, objective: str) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {"objective": objective}

    config = RunConfig.from_dict(payload, base_dir=tmp_path)

    assert config.yue2.objective == objective


@pytest.mark.parametrize("objective,allowed", [
    ("acoustic", True), ("paired", True), ("semantic", False), ("joint", False),
])
def test_disk_ar_kv_cache_only_for_frozen_ar_training(tmp_path: Path, objective: str, allowed: bool) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {"objective": objective, "nar_disk_kv_cache": True}
    if allowed:
        assert RunConfig.from_dict(payload, base_dir=tmp_path).yue2.nar_disk_kv_cache
    else:
        with pytest.raises(ConfigError, match="nar_disk_kv_cache"):
            RunConfig.from_dict(payload, base_dir=tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ar_rank", 0),
        ("ar_alpha", 0),
        ("ar_learning_rate", float("nan")),
        ("ar_steps", 0),
        ("ar_target_modules", ["not_a_projection"]),
        ("nar_rank", 0),
        ("nar_alpha", 0),
        ("nar_learning_rate", 0),
        ("nar_steps", -1),
        ("nar_target_modules", []),
        ("ar_scale", -0.1),
        ("nar_scale", float("inf")),
    ],
)
def test_yue2_rejects_invalid_branch_controls(tmp_path: Path, field: str, value: object) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {"objective": "paired", field: value}

    with pytest.raises(ConfigError, match=field.rsplit("_", 1)[0]):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_score_mode_has_one_visible_owner_per_template(tmp_path: Path) -> None:
    training = _template_graph(tmp_path, "yue2")
    inference = _inference_template_graph(tmp_path, "yue2")
    training_sampler = next(node for node in training["nodes"] if node["id"] == "sampler")
    inference_sampler = next(node for node in inference["nodes"] if node["id"] == "sampler")
    assert "cot" in training_sampler["hidden_fields"]
    assert "cot" not in inference_sampler.get("hidden_fields", [])


def test_yue2_graph_definitions_and_compile_payload(tmp_path: Path) -> None:
    defaults = _default_paths(tmp_path)
    definitions = yue2.build_node_definitions(tmp_path, defaults)

    assert list(definitions) == yue2.NODE_TYPE_ORDER
    assert definitions["yue2_training"]["backend"] == "yue2"
    assert definitions["yue2_adapter_pair"]["role"] == "adapter_pair_policy"
    assert definitions["yue2_sampling"]["role"] == "sampler_policy"
    training_fields = {field["key"]: field for field in definitions["yue2_training"]["fields"]}
    pair_fields = {field["key"]: field for field in definitions["yue2_adapter_pair"]["fields"]}
    assert training_fields["objective"]["options"] == ["semantic", "acoustic", "joint", "paired"]
    assert {key: training_fields[key]["default"] for key in (
        "ar_rank", "ar_alpha", "ar_learning_rate", "ar_steps",
        "nar_rank", "nar_alpha", "nar_learning_rate", "nar_steps",
    )} == {
        "ar_rank": 8, "ar_alpha": 8, "ar_learning_rate": 0.0001, "ar_steps": 1200,
        "nar_rank": 32, "nar_alpha": 48, "nar_learning_rate": 0.0001, "nar_steps": 1200,
    }
    assert training_fields["ar_target_modules"]["default"] == yue2.ADAPTER_TARGETS
    assert training_fields["nar_target_modules"]["default"] == yue2.ADAPTER_TARGETS
    assert training_fields["max_length"]["default"] == 4096
    assert training_fields["nar_disk_kv_cache"]["default"] is False
    assert set(pair_fields) == {
        "generation_mode", "bundle_path", "ar_adapter_path", "nar_adapter_path", "ar_scale", "nar_scale",
    }
    assert "ar_adapter/" in definitions["yue2_adapter_pair"]["description"]
    assert "nar_adapter/" in definitions["yue2_adapter_pair"]["description"]
    runtime_fields = {field["key"]: field for field in definitions[yue2.RUNTIME_NODE_TYPE]["fields"]}
    assert runtime_fields["precision"]["options"] == ["bf16", "fp32"]
    assert "gradient_checkpointing" not in runtime_fields
    assert "offload_encoder" not in runtime_fields

    payload: dict = {"trainer": {}}
    model = {"params": {field["key"]: field["default"] for field in definitions[yue2.MODEL_NODE_TYPE]["fields"]}}
    optional = {
        "tags": {"params": {"semantic_tokens_column": "semantic_ids", "latents_column": "vae_latents"}},
        "recipe": {"params": {"objective": "paired", "cot": "melody", "ar_rank": 8, "nar_rank": 32}},
        "adapter_pair": {"params": {"ar_scale": 0.4, "nar_scale": 0.9}},
        "sampler": {"params": {"ode_steps": 24, "abc": "X:1\nK:C\nC"}},
    }
    yue2.extend_compile_payload(payload, model_node=model, optional_inputs=optional, output_dir=tmp_path)

    assert payload["trainer"]["base_model"] == "m-a-p/YuE2-3B"
    assert payload["yue2"]["vae_model"] == "m-a-p/YuE2-Vae"
    assert payload["yue2"]["objective"] == "paired"
    assert payload["yue2"]["ar_rank"] == 8
    assert payload["yue2"]["nar_rank"] == 32
    assert payload["yue2"]["ar_scale"] == 0.4
    assert payload["yue2"]["nar_scale"] == 0.9
    assert payload["yue2"]["semantic_tokens_column"] == "semantic_ids"
    assert payload["yue2"]["ode_steps"] == 24


def test_yue2_full_training_template_compiles_serializes_and_validates(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "yue2")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    serialized = config.to_dict()
    restored = RunConfig.from_dict(serialized, base_dir=tmp_path)

    assert config.trainer.backend == "yue2"
    assert config.dataset.max_duration == 60
    assert config.yue2.objective == "acoustic"
    assert restored.yue2.vae_model == "m-a-p/YuE2-Vae"
    assert restored.yue2.cache_dir == (tmp_path / "checkpoints" / "yue2" / ".hf-cache").resolve()


def test_yue2_paired_workflow_json_and_config_roundtrip(tmp_path: Path) -> None:
    graph = json.loads(json.dumps(_template_graph(tmp_path, "yue2")))
    recipe = next(node for node in graph["nodes"] if node["type"] == "yue2_training")
    pair = next(node for node in graph["nodes"] if node["type"] == "yue2_adapter_pair")
    recipe["params"].update({
        "objective": "paired",
        "ar_rank": 12,
        "ar_alpha": 16,
        "ar_learning_rate": 0.0002,
        "ar_steps": 1300,
        "ar_target_modules": "q_proj, k_proj, gate_proj",
        "ar_manifest_csv": str(tmp_path / "ar-tracks.csv"),
        "nar_rank": 40,
        "nar_alpha": 64,
        "nar_learning_rate": 0.0003,
        "nar_steps": 1400,
        "nar_target_modules": "v_proj, o_proj, up_proj, down_proj",
        "nar_manifest_csv": str(tmp_path / "nar-clips.csv"),
    })
    pair["params"].update({"ar_scale": 0.35, "nar_scale": 0.85})

    compiled = compile_graph_spec(graph, project_root=tmp_path)
    restored = RunConfig.from_dict(compiled.config.to_dict(), base_dir=tmp_path)

    assert restored.yue2.objective == "paired"
    assert (restored.yue2.ar_rank, restored.yue2.ar_alpha, restored.yue2.ar_steps) == (12, 16, 1300)
    assert (restored.yue2.nar_rank, restored.yue2.nar_alpha, restored.yue2.nar_steps) == (40, 64, 1400)
    assert (restored.yue2.ar_learning_rate, restored.yue2.nar_learning_rate) == (0.0002, 0.0003)
    assert restored.yue2.ar_target_modules == ["q_proj", "k_proj", "gate_proj"]
    assert restored.yue2.nar_target_modules == ["v_proj", "o_proj", "up_proj", "down_proj"]
    assert compiled.config.lora.target_modules == [item.strip() for item in yue2.ADAPTER_TARGETS.split(",")]
    assert restored.yue2.ar_manifest_csv == (tmp_path / "ar-tracks.csv").resolve()
    assert restored.yue2.nar_manifest_csv == (tmp_path / "nar-clips.csv").resolve()
    assert (restored.yue2.ar_scale, restored.yue2.nar_scale) == (0.35, 0.85)
    assert any(edge["source"] == "adapter-pair" and edge["target"] == "trainer" for edge in graph["edges"])


@pytest.mark.parametrize("objective", ["joint", "paired"])
def test_yue2_default_combined_workflow_fits_automatic_acoustic_window(
    tmp_path: Path, objective: str,
) -> None:
    graph = _template_graph(tmp_path, "yue2")
    recipe = next(node for node in graph["nodes"] if node["type"] == "yue2_training")
    recipe["params"]["objective"] = objective

    config = compile_graph_spec(graph, project_root=tmp_path).config

    assert config.yue2.acoustic_window_frames == 0
    assert config.yue2.max_length == 4096
    assert 2 * 1500 + 3 < config.yue2.max_length


def test_yue2_inference_accepts_explicit_adapter_pair_without_stack_selection(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "yue2")
    pair = next(node for node in graph["nodes"] if node["type"] == "yue2_adapter_pair")
    pair["params"].update({
        "ar_adapter_path": str(tmp_path / "adapters" / "ar"),
        "nar_adapter_path": str(tmp_path / "adapters" / "nar"),
        "ar_scale": 0.45,
        "nar_scale": 1.1,
    })

    config = compile_graph_spec(graph, project_root=tmp_path).config
    restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)

    assert config.eval.adapter_path is None
    assert restored.eval.ar_adapter_path == (tmp_path / "adapters" / "ar").resolve()
    assert restored.eval.nar_adapter_path == (tmp_path / "adapters" / "nar").resolve()
    assert (restored.yue2.ar_scale, restored.yue2.nar_scale) == (0.45, 1.1)


def test_yue2_inference_base_mode_needs_no_adapter_selection(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "yue2")
    pair = next(node for node in graph["nodes"] if node["type"] == "yue2_adapter_pair")
    pair["params"]["generation_mode"] = "base"

    config = compile_graph_spec(graph, project_root=tmp_path).config

    assert config.yue2.generation_mode == "base"
    assert config.eval.adapter_path is None
    assert config.eval.ar_adapter_path is None
    assert config.eval.nar_adapter_path is None


def test_yue2_paired_example_is_a_valid_roundtrippable_run_config() -> None:
    path = Path(__file__).parents[1] / "configs" / "yue2" / "paired.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))

    config = RunConfig.from_dict(payload, base_dir=path.parent)
    restored = RunConfig.from_dict(config.to_dict(), base_dir=path.parent)

    assert restored.yue2.objective == "paired"
    assert (restored.yue2.ar_rank, restored.yue2.nar_rank) == (8, 32)
    assert (restored.yue2.ar_steps, restored.yue2.nar_steps) == (1200, 1200)


def test_yue2_full_inference_template_exposes_cot_and_abc(tmp_path: Path) -> None:
    graph = _inference_template_graph(tmp_path, "yue2")
    assert all(node["type"] != "yue2_training" for node in graph["nodes"])
    sampler = next(node for node in graph["nodes"] if node["type"] == "yue2_sampling")
    sampler["params"].update({"cot": "full", "abc": "X:1\nK:C\nC"})
    checkpoint = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")

    config = compile_graph_spec(graph, project_root=tmp_path).config
    restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)

    assert config.run_mode == "generate"
    assert config.yue2.cot == "full"
    assert config.yue2.abc.startswith("X:1")
    assert restored.yue2.cot == "full"


def test_yue2_catalog_contains_backend_and_asset_nodes(tmp_path: Path) -> None:
    catalog = graph_catalog(tmp_path)
    nodes = {node["type"]: node for node in catalog["node_types"]}

    assert catalog["backend_readiness"]["yue2"]["support"] == "implemented"
    assert nodes["model_yue2"]["backend"] == "yue2"
    assert nodes["assets_yue2"]["role"] == "asset_provisioner"
    assert nodes["trainer_yue2"]["backend"] == "yue2"


def test_yue2_score_training_requires_semantic_objective_and_cot(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {"train_on_score": True}

    with pytest.raises(ConfigError, match="train_on_score"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_yue2_checkpoint_check_detects_missing_referenced_shards(tmp_path: Path) -> None:
    model = tmp_path / "YuE2-3B"
    vae = tmp_path / "YuE2-Vae"
    model.mkdir()
    vae.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "qwen.tiktoken").write_text("tokenizer", encoding="utf-8")
    (model / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )
    (model / "model-00001-of-00002.safetensors").write_bytes(b"one")
    (vae / "config.json").write_text("{}", encoding="utf-8")
    (vae / "model.safetensors").write_bytes(b"vae")

    assert missing_checkpoints(tmp_path, "YuE2-3B", backend="yue2") == [
        "YuE2-3B/model-00002-of-00002.safetensors"
    ]


@pytest.mark.parametrize(
    "field,value",
    [("temperature", float("nan")), ("repetition_penalty", float("inf")), ("guidance_scale", float("-inf")),
     ("top_p", 0.0), ("top_k", 0), ("max_length", 24577)],
)
def test_yue2_rejects_invalid_or_nonfinite_controls(tmp_path: Path, field: str, value: float) -> None:
    payload = _payload(tmp_path)
    payload["yue2"] = {field: value}

    with pytest.raises(ConfigError):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_yue2_checkpoint_index_rejects_unsafe_shard_names(tmp_path: Path) -> None:
    model = tmp_path / "YuE2-3B"
    vae = tmp_path / "YuE2-Vae"
    model.mkdir()
    vae.mkdir()
    for directory in (model, vae):
        (directory / "config.json").write_text("{}", encoding="utf-8")
    (model / "qwen.tiktoken").write_text("tokenizer", encoding="utf-8")
    (model / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"../escaped.safetensors"}}', encoding="utf-8"
    )
    (vae / "model.safetensors").write_bytes(b"vae")

    missing = missing_checkpoints(tmp_path, "YuE2-3B", backend="yue2")
    assert "YuE2-3B/model.safetensors.index.json (invalid shard reference)" in missing
    assert "YuE2-3B/model weights" in missing


def test_yue2_checkpoint_check_rejects_lone_unindexed_shard(tmp_path: Path) -> None:
    model = tmp_path / "YuE2-3B"
    vae = tmp_path / "YuE2-Vae"
    model.mkdir()
    vae.mkdir()
    for directory in (model, vae):
        (directory / "config.json").write_text("{}", encoding="utf-8")
    (model / "qwen.tiktoken").write_text("tokenizer", encoding="utf-8")
    (model / "model-00001-of-00002.safetensors").write_bytes(b"partial")
    (vae / "model.safetensors").write_bytes(b"vae")

    assert missing_checkpoints(tmp_path, "YuE2-3B", backend="yue2") == [
        "YuE2-3B/model weights"
    ]
