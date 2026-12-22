from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.midigpt import (  # noqa: F401
    MEDIUM_MODEL_VARIANT, MODEL_VARIANT, validate_midigpt_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "midigpt", "MIDI-GPT"
SYMBOLIC_DATA_ONLY = True
NO_GENERATION_PROMPT = True
ASSET_DOWNLOAD_DEFAULT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.midigpt", "train_midigpt"),
    "generate": ("native", "arrietty.training.midigpt", "generate_midigpt"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_midigpt", "runtime_midigpt", "trainer_midigpt"
OUTPUT_SUFFIX = "node-midigpt"
ADAPTER_TARGETS = "c_attn,c_proj,c_fc"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
SCHEDULER_OVERRIDES = {"scheduler_type": "constant", "warmup_steps": 0}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
OPTIMIZER_HIDDEN_FIELDS = ["optimizer_type"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "midigpt_data", "midigpt_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Pinned yellow-small and yellow-medium checkpoints support LoRA training, adapter reload, and MIDI continuation. The implementation does not claim parity with upstream infill training.",
    "terms": "MIT source; gated pretrained weights are under the Metacreation Non-Commercial Research License (non-commercial research, research-creation, and education; trained on GigaMIDI). Cite Pasquier et al. (2025), arXiv:2501.17011.",
    "non_commercial": True,
    "gated": True,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MIDI-GPT yellow family",
            description="Pinned symbolic multitrack GPT-2 MIDI score continuation (noncommercial release).",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Release", "kind": "select", "section": "Model",
                 "default": MODEL_VARIANT, "options": [MODEL_VARIANT, MEDIUM_MODEL_VARIANT]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults.get("midigpt_checkpoints", "checkpoints/midigpt")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MIDI-GPT Runtime",
            description="AdamW attention LoRA training on symbolic MIDI with pinned automatic assets.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1, grad_accum_default=1,
                                          auto_download_default=True),
        ),
        "midigpt_data": policy(
            node_type="midigpt_data", title="MIDI-GPT MIDI Data",
            description="CSV manifest of owned MIDI files, parsed by the pinned MIDI-GPT source.",
            role="data_policy", canvas_key="midigpt_data", output_key="data", output_label="MIDI scores", output_kind="data",
            summary_fields=["midi_column", "max_steps"],
            fields=[
                {"key": "manifest_csv", "label": "MIDI CSV Manifest", "kind": "path", "section": "Manifest", "default": str(_root / "datasets" / BACKEND / "manifest.csv")},
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "max_steps", "label": "Optimizer Steps", "kind": "integer", "section": "Training", "default": 100},
            ],
        ),
        "midigpt_sampling": policy(
            node_type="midigpt_sampling", title="MIDI-GPT Score Continuation",
            description="Extend an existing MIDI score and write a symbolic MIDI file, not audio.",
            role="prompt_policy", canvas_key="midigpt_sampling", output_key="prompt", output_label="score and sampling", output_kind="prompt",
            summary_fields=["input_midi", "bars_to_generate"],
            fields=[
                {"key": "input_midi", "label": "Input MIDI", "kind": "path", "section": "Score", "default": str(_root / "datasets" / BACKEND / "input.mid")},
                {"key": "output_midi", "label": "Output MIDI", "kind": "path", "section": "Output", "default": ""},
                {"key": "adapter_path", "label": "Adapter Directory", "kind": "path", "section": "Adapter", "default": ""},
                {"key": "bars_to_generate", "label": "New Bars", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K (0 = disabled)", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Output", "default": 1},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MIDI-GPT LoRA Trainer",
            description="Causal score-token cross entropy with attention projection LoRA.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            include_dataset=False,
            extra_inputs=[
                {"key": "data", "label": "MIDI scores", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "score and sampling", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["midigpt_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["midigpt_sampling"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "data", "source_port": "data", "target": "inference", "target_port": "data"},
        {"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del output_dir
    model, data, sample = params(model_node), params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    is_generate = payload.get("run_mode") == "generate"
    payload["dataset"].update(manifest_csv=str(data.get("manifest_csv", "")) or None,
                              dataset_json=None, yue_jsonl=None, preprocess_steps=[])
    payload["quality"]["audio_fail_run"] = False
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["trainer"].update(precision="fp32", auto_download_checkpoints=True,
                              gradient_checkpointing=False, num_workers=0,
                              optimizer_type="adamw")
    variant = str(model.get("model_variant", MODEL_VARIANT))
    variant_root = Path(str(model.get("checkpoints_dir", "checkpoints/midigpt"))) / variant
    filename = "yellow_medium-final.safetensors" if variant == MEDIUM_MODEL_VARIANT else "yellow_small-final.safetensors"
    payload["midigpt"] = {
        "source_dir": str(variant_root),
        "checkpoint_path": str(variant_root / "assets" / filename),
        "midi_column": str(data.get("midi_column", "midi_path")),
        "max_steps": int(data.get("max_steps", 100)),
        "rank": int(payload["lora"]["rank"]),
        "alpha": int(payload["lora"]["alpha"]),
        "input_midi": str(sample.get("input_midi", "") or "") or None,
        "output_midi": str(sample.get("output_midi", "") or "") or None,
        "adapter_path": (str(sample.get("adapter_path", "") or "") or payload.get("eval", {}).get("adapter_path")) if is_generate else None,
        "bars_to_generate": int(sample.get("bars_to_generate", 1)),
        "temperature": float(sample.get("temperature", 1.0)),
        "top_k": int(sample.get("top_k", 0)),
        "num_outputs": int(sample.get("num_outputs", 1)),
        "learning_rate": float(payload["trainer"]["learning_rate"]),
        "weight_decay": float(payload["trainer"]["weight_decay"]),
        "optimizer": str(payload["trainer"]["optimizer_type"]),
        "scheduler": str(payload["trainer"]["scheduler_type"]),
        "warmup_steps": int(payload["trainer"]["warmup_steps"]),
    }
