from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_execution import AUDIO_UTILITY_TYPES, AudioStagePlan
from arrietty.graph_layout import DEFAULT_NODE_POSITIONS
from arrietty.model_backends.registry import iter_backend_modules


GRAPH_VERSION = 8
_BACKEND_MODULES = iter_backend_modules()
_TRAINING_BACKEND_MODULES = [
    module for module in _BACKEND_MODULES
    if bool(getattr(module, "TRAINING_SUPPORTED", True)) and hasattr(module, "TRAINER_NODE_TYPE")
]
TRAINER_NODE_TYPES = {str(module.TRAINER_NODE_TYPE) for module in _TRAINING_BACKEND_MODULES}
INFERENCE_NODE_TYPES = {f"inference_{module.BACKEND}" for module in _BACKEND_MODULES}
EVAL_SINK_NODE_TYPES = {"evaluation_run", *INFERENCE_NODE_TYPES}
SINK_NODE_TYPES = {*TRAINER_NODE_TYPES, *EVAL_SINK_NODE_TYPES, *AUDIO_UTILITY_TYPES}
MODEL_NODE_TYPES = {str(module.MODEL_NODE_TYPE) for module in _BACKEND_MODULES}
RUNTIME_NODE_TYPES = {str(module.RUNTIME_NODE_TYPE) for module in _BACKEND_MODULES}
MODEL_BACKENDS = {str(module.MODEL_NODE_TYPE): str(module.BACKEND) for module in _BACKEND_MODULES}
TRAINER_BACKENDS = {str(module.TRAINER_NODE_TYPE): str(module.BACKEND) for module in _TRAINING_BACKEND_MODULES}
RUNTIME_BACKENDS = {str(module.RUNTIME_NODE_TYPE): str(module.BACKEND) for module in _BACKEND_MODULES}
ROLE_DATASET_SOURCE = "dataset_source_origin"
ROLE_REGION_EDITOR = "region_editor"
ROLE_DATASET_SOURCE_TRANSFORM = "dataset_source_transform"
ROLE_DATASET_RECIPE_POLICY = "dataset_recipe_policy"
ROLE_DATASET_RECIPE_TRANSFORM = "dataset_recipe_transform"
ROLE_DATASET_FINALIZER = "dataset_finalizer"
ROLE_MODEL_SOURCE = "model_source"
ROLE_ASSET_PROVISIONER = "asset_provisioner"
ROLE_CONDITIONING_POLICY = "conditioning_policy"
ROLE_ADAPTER_BUILDER = "adapter_builder"
ROLE_ADAPTER_TARGETING = "adapter_targeting"
ROLE_OPTIMIZER_POLICY = "optimizer_policy"
ROLE_SCHEDULER_POLICY = "scheduler_policy"
ROLE_QUANTIZATION_POLICY = "quantization_policy"
ROLE_OPTIMIZATION_POLICY = "optimization_policy"
ROLE_BLOCK_SWAP_POLICY = "block_swap_policy"
ROLE_RUNTIME_POLICY = "runtime_policy"
ROLE_RUNTIME_MODIFIER = "runtime_modifier"
ROLE_BACKEND_RECIPE = "backend_recipe"
ROLE_LOGGING_POLICY = "logging_policy"
ROLE_CACHE_POLICY = "cache_policy"
ROLE_GUIDANCE_POLICY = "guidance_policy"
ROLE_PROMPT_POLICY = "prompt_policy"
ROLE_LYRICS_POLICY = "lyrics_policy"
ROLE_SKETCH_POLICY = "sketch_policy"
ROLE_LOSS_POLICY = "loss_policy"
ROLE_DROPOUT_POLICY = "dropout_policy"
ROLE_ATTRIBUTE_POLICY = "attribute_policy"
ROLE_TIMESTEP_POLICY = "timestep_policy"
ROLE_SCHEMA_POLICY = "schema_policy"
ROLE_PREPROCESS_POLICY = "preprocess_policy"
ROLE_DATA_POLICY = "data_policy"
ROLE_TRACKING_POLICY = "tracking_policy"
ROLE_STYLE_POLICY = "style_policy"
ROLE_SAMPLER_POLICY = "sampler_policy"
ROLE_TAGS_POLICY = "tags_policy"
ROLE_GENERATION_MODE_POLICY = "generation_mode_policy"
ROLE_LORA_POLICY = "lora_policy"
ROLE_CHECKPOINT_POLICY = "checkpoint_policy"
ROLE_OUTPUT_POLICY = "output_policy"
ROLE_SAMPLE_POLICY = "sample_policy"
ROLE_TRAINING_SINK = "training_sink"
ROLE_ADAPTER_SOURCE = "adapter_source"
ROLE_EVAL_PROMPT = "eval_prompt"
ROLE_EVAL_SINK = "evaluation_sink"
ROLE_ARTIFACT_COLLECTION = "artifact_collection"
ROLE_CHECKPOINT_COLLECTION = "checkpoint_collection"
ROLE_SAMPLE_COLLECTION = "sample_collection"
ROLE_AUDIO_QUALITY_POLICY = "audio_quality_policy"
ROLE_ADAPTER_QUALITY_POLICY = "adapter_quality_policy"
ROLE_INFERENCE_SEARCH_POLICY = "inference_search_policy"
ROLE_SAMPLE_PLAN = "sample_plan"
ROLE_METRICS_VIEW = "metrics_view"
ROLE_CROSS_RUN_OBSERVER = "cross_run_observer"
ROLE_EVALUATION_COVERAGE = "evaluation_coverage_observer"
ROLE_ADAPTER_PACKAGE = "adapter_package"
ROLE_INFERENCE_SINK = "inference_sink"
ROLE_WORKSPACE_CONTROL = "workspace_control"
ROLE_CUSTOM_NODE = "custom_node"
MODEL_TO_RUNTIME_NODE_TYPE = {str(module.MODEL_NODE_TYPE): str(module.RUNTIME_NODE_TYPE) for module in _BACKEND_MODULES}
MODEL_TO_TRAINER_NODE_TYPE = {
    str(module.MODEL_NODE_TYPE): str(module.TRAINER_NODE_TYPE) for module in _TRAINING_BACKEND_MODULES
}
BACKEND_TO_RUNTIME_NODE_TYPE = {str(module.BACKEND): str(module.RUNTIME_NODE_TYPE) for module in _BACKEND_MODULES}
BACKEND_TO_RECIPE_NODE_TYPE = {
    "acestep": "acestep_recipe",
    "songbloom": "songbloom_recipe",
    "yue": "yue_recipe",
}
ROLE_LABELS = {
    ROLE_DATASET_SOURCE: "dataset source",
    ROLE_REGION_EDITOR: "region editor",
    ROLE_DATASET_SOURCE_TRANSFORM: "dataset source transform",
    ROLE_DATASET_RECIPE_POLICY: "dataset recipe policy",
    ROLE_DATASET_RECIPE_TRANSFORM: "dataset recipe transform",
    ROLE_DATASET_FINALIZER: "dataset finalizer",
    ROLE_MODEL_SOURCE: "model",
    ROLE_ASSET_PROVISIONER: "model assets",
    ROLE_CONDITIONING_POLICY: "conditioning policy",
    ROLE_ADAPTER_BUILDER: "adapter builder",
    ROLE_ADAPTER_TARGETING: "adapter targeting",
    ROLE_OPTIMIZER_POLICY: "optimizer policy",
    ROLE_SCHEDULER_POLICY: "scheduler policy",
    ROLE_QUANTIZATION_POLICY: "frozen model quantization",
    ROLE_OPTIMIZATION_POLICY: "model optimization",
    ROLE_RUNTIME_POLICY: "runtime profile",
    ROLE_RUNTIME_MODIFIER: "runtime modifier",
    ROLE_BACKEND_RECIPE: "backend recipe",
    ROLE_LOGGING_POLICY: "logging policy",
    ROLE_CACHE_POLICY: "tensor cache",
    ROLE_GUIDANCE_POLICY: "guidance",
    ROLE_TIMESTEP_POLICY: "timestep policy",
    ROLE_PROMPT_POLICY: "prompt policy",
    ROLE_LYRICS_POLICY: "lyrics policy",
    ROLE_SKETCH_POLICY: "sketch policy",
    ROLE_LOSS_POLICY: "loss policy",
    ROLE_DROPOUT_POLICY: "condition dropout",
    ROLE_ATTRIBUTE_POLICY: "attribute dropout",
    ROLE_SCHEMA_POLICY: "manifest schema",
    ROLE_PREPROCESS_POLICY: "preprocess policy",
    ROLE_DATA_POLICY: "data settings",
    ROLE_TRACKING_POLICY: "tracking",
    ROLE_STYLE_POLICY: "style prompt",
    ROLE_SAMPLER_POLICY: "sampler",
    ROLE_TAGS_POLICY: "tags",
    ROLE_GENERATION_MODE_POLICY: "generation mode",
    ROLE_LORA_POLICY: "LoRA policy",
    ROLE_CHECKPOINT_POLICY: "checkpoint policy",
    ROLE_OUTPUT_POLICY: "artifact output",
    ROLE_SAMPLE_POLICY: "sample output",
    ROLE_TRAINING_SINK: "trainer",
    ROLE_ADAPTER_SOURCE: "Adapter Source",
    ROLE_EVAL_PROMPT: "Generation Prompt",
    ROLE_EVAL_SINK: "Evaluation Run",
    ROLE_ARTIFACT_COLLECTION: "artifact collection",
    ROLE_CHECKPOINT_COLLECTION: "checkpoint collection",
    ROLE_SAMPLE_COLLECTION: "sample collection",
    ROLE_AUDIO_QUALITY_POLICY: "audio quality policy",
    ROLE_ADAPTER_QUALITY_POLICY: "adapter quality policy",
    ROLE_INFERENCE_SEARCH_POLICY: "inference search policy",
    ROLE_SAMPLE_PLAN: "sample plan",
    ROLE_METRICS_VIEW: "metrics timeline",
    ROLE_CROSS_RUN_OBSERVER: "cross-run comparison observer",
    ROLE_EVALUATION_COVERAGE: "evaluation coverage observer",
    ROLE_ADAPTER_PACKAGE: "adapter package",
    ROLE_INFERENCE_SINK: "live inference",
    ROLE_WORKSPACE_CONTROL: "workspace control",
    ROLE_CUSTOM_NODE: "custom node",
}


def _explicit_required_sink_ports(role: str | None, backend: str | None) -> set[str]:
    """Required policy connections for executable current-graph sinks."""
    required: set[str] = set()
    if role in {"training_sink", "inference_sink"}:
        required.add("assets")
    if role == "training_sink" and backend in BACKEND_TO_RECIPE_NODE_TYPE:
        required.add("recipe")
    if role == "training_sink" and backend == "heartlib":
        required.add("token_source")
    return required


@dataclass(slots=True)
class CompiledGraph:
    graph: dict[str, Any]
    config: RunConfig
    config_payload: dict[str, Any]
    yaml_text: str
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    execution: list[AudioStagePlan] = field(default_factory=list)
    workspace: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if key == "workspace":
            return self.workspace
        raise KeyError(key)

    @property
    def backend(self) -> str:
        return str(self.config.trainer.backend)

    def configs_for_execution(self) -> list[RunConfig]:
        return [child.config for stage in self.execution for child in stage.children] or [self.config]

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph,
            "config": self.config.to_dict(),
            "yaml": self.yaml_text,
            "diagnostics": self.diagnostics,
            **({"workspace": self.workspace} if self.workspace else {}),
            **({"execution": [
                {"node_id": stage.node_id, "input": stage.input_link.to_dict() if stage.input_link else None,
                 **({"inputs": [link.to_dict() for link in stage.input_links]} if len(stage.input_links) > 1 else {}),
                 **({"output_ports": list(stage.output_ports)} if len(stage.output_ports) > 1 else {}),
                 **({"utility": stage.utility.to_dict()} if stage.utility else {}), "children": [
                    {"id": child.id, "label": child.label, "values": child.values, "config": child.config.to_dict()}
                    for child in stage.children
                ]}
                for stage in self.execution
            ]} if self.execution else {}),
        }


@dataclass(slots=True)
class SavedGraphWorkflow:
    name: str
    slug: str
    path: Path
    graph: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "slug": self.slug,
            "path": str(self.path),
            "graph": self.graph,
        }


def _params(node: dict[str, Any] | None) -> dict[str, Any]:
    if node is None:
        return {}
    value = node.get("params") or {}
    if not isinstance(value, dict):
        raise ConfigError(f"Node params must be a mapping: {node.get('id')}")
    return value


def _required_param(node: dict[str, Any], key: str) -> str:
    value = str(_params(node).get(key, "")).strip()
    if not value:
        raise ConfigError(f"Node {node.get('id')} requires {key}.")
    return value


def _clean_optional(node: dict[str, Any] | None, key: str) -> str | None:
    value = str(_params(node).get(key, "")).strip()
    return value or None


def _backend_for_model_type(node_type: str) -> str:
    backend = MODEL_BACKENDS.get(node_type)
    if backend is None:
        raise ConfigError(f"Unsupported model node type: {node_type}")
    return backend


def _backend_for_trainer_type(node_type: str) -> str:
    backend = TRAINER_BACKENDS.get(node_type)
    if backend is None:
        raise ConfigError(f"Unsupported trainer node type: {node_type}")
    return backend


def _backend_for_runtime_type(node_type: str) -> str:
    if node_type not in RUNTIME_BACKENDS:
        raise ConfigError(f"Unsupported runtime node type: {node_type}")
    return RUNTIME_BACKENDS[node_type]


def _split_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "")
    return [item.strip() for item in text.replace("|", ",").split(",") if item.strip()]


def _slugify(value: str) -> str:
    import re

    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return cleaned or "graph-run"


def _normalize_position(value: Any, node_type: str) -> dict[str, float]:
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return {"x": float(x), "y": float(y)}
    default = DEFAULT_NODE_POSITIONS.get(node_type, {"x": 120, "y": 120})
    return {"x": float(default["x"]), "y": float(default["y"])}
