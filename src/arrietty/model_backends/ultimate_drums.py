"""Pinned Ultimate Drums 4L V4 conditional MIDI backend graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ultimate_drums import CHECKPOINT_FILENAME, MODEL_VARIANT, validate_ultimate_drums_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ultimate_drums", "Ultimate Drums 4L V4"
SYMBOLIC_DATA_ONLY = True
NO_GENERATION_PROMPT = True
ASSET_DOWNLOAD_DEFAULT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ultimate_drums", "train_ultimate_drums"),
    "generate": ("native", "arrietty.training.ultimate_drums", "generate_ultimate_drums"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ultimate_drums", "runtime_ultimate_drums", "trainer_ultimate_drums"
OUTPUT_SUFFIX = "node-ultimate-drums"
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
OPTIMIZER_OVERRIDES = {"optimizer_type": "adamw", "learning_rate": 0.0001, "weight_decay": 0.0}
SCHEDULER_OVERRIDES = {"scheduler_type": "constant", "warmup_steps": 0}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ultimate_drums_pairs", "ultimate_drums_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "The pinned 4L V4 checkpoint supports LoRA training and base or adapter conditional MIDI generation. The exact upstream training lineage is unavailable, and musical quality depends on the input and training data.",
    "terms": "Author source/model are Apache-2.0 tagged; preserve the modified vendored x-transformers MIT notice and review MIDI corpus rights separately.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    assets = root / "checkpoints" / BACKEND
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="Ultimate Drums 4L V4 Model",
            description="Automatic provisioning verifies the pinned source revision and 4L V4 checkpoint digest; no generic audio/text conditioning.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoint_path"], fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": MODEL_VARIANT, "options": [MODEL_VARIANT]},
                {"key": "checkpoints_dir", "label": "Assets Directory", "kind": "path", "section": "Paths", "default": str(assets)},
                {"key": "source_dir", "label": "Provisioned Assets Root", "kind": "path", "section": "Local assets", "default": str(assets)},
                {"key": "checkpoint_path", "label": "4L V4 Checkpoint", "kind": "path", "section": "Local assets", "default": str(assets / "assets" / CHECKPOINT_FILENAME)},
                {"key": "max_steps", "label": "Maximum Optimizer Steps", "kind": "integer", "section": "Training", "default": 100, "min": 1},
                {"key": "optimizer", "label": "Optimizer", "kind": "select", "section": "Training", "default": "adamw", "options": ["adamw"]},
                {"key": "scheduler", "label": "Scheduler", "kind": "select", "section": "Training", "default": "constant", "options": ["constant", "linear"]},
                {"key": "warmup_steps", "label": "Warmup Steps", "kind": "integer", "section": "Training", "default": 0},
                {"key": "learning_rate", "label": "Learning Rate", "kind": "number", "section": "Training", "default": 0.0001},
                {"key": "weight_decay", "label": "Weight Decay", "kind": "number", "section": "Training", "default": 0.0},
            ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="Ultimate Drums Runtime",
            description="Conditional MIDI adaptation on the local 4L V4 model.", backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=[{**field, "default": False} if field["key"] == "gradient_checkpointing" else field
                    for field in runtime_profile_fields(epochs_default=1, batch_size_default=1,
                    grad_accum_default=1, auto_download_default=True)]),
        "ultimate_drums_pairs": policy(node_type="ultimate_drums_pairs", title="Conditional MIDI Pairs",
            description="CSV manifest with target midi_path and condition_midi_path columns; no audio manifest processing.",
            role="paired_data_policy", canvas_key="ultimate_drums_pairs", output_key="paired_data",
            output_label="conditional MIDI pairs", output_kind="paired_data", summary_fields=["manifest_csv"], fields=[
                {"key": "manifest_csv", "label": "Paired MIDI CSV", "kind": "path", "section": "Training", "default": str(root / "datasets" / BACKEND / "pairs.csv")},
                {"key": "midi_column", "label": "Target MIDI Column", "kind": "string", "section": "Training", "default": "midi_path"},
                {"key": "condition_midi_column", "label": "Condition MIDI Column", "kind": "string", "section": "Training", "default": "condition_midi_path"},
            ]),
        "ultimate_drums_sampling": policy(node_type="ultimate_drums_sampling", title="Conditional MIDI Generation",
            description="Generate drums from a local conditioning MIDI using base weights or an optional adapter.",
            role="sampler_policy", canvas_key="ultimate_drums_sampling", output_key="sampler",
            output_label="MIDI sampling", output_kind="sampler", summary_fields=["condition_midi", "max_new_tokens"], fields=[
                {"key": "condition_midi", "label": "Condition MIDI", "kind": "path", "section": "Input", "default": str(root / "datasets" / BACKEND / "condition.mid")},
                {"key": "output_midi", "label": "Output MIDI (optional)", "kind": "path", "section": "Output", "default": ""},
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling", "default": 1024},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K (0 = disabled)", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "num_outputs", "label": "Number of Outputs", "kind": "integer", "section": "Sampling", "default": 1},
            ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="Ultimate Drums LoRA Trainer",
            description="Adapt the conditional MIDI objective; generic text/audio controls are unsupported.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            include_dataset=False, extra_inputs=[
                {"key": "paired_data", "label": "conditional MIDI pairs", "kind": "paired_data", "required": True,
                 "training_only": True, "allowed_source_roles": ["paired_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "MIDI sampling", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ultimate_drums_pairs"], "pairs"), node_payload(defs["ultimate_drums_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ultimate_drums_sampling"], "sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "pairs", "source_port": "paired_data", "target": "trainer", "target_port": "paired_data"},
            {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    model = params(model_node)
    pairs, sampling = params(optional_inputs.get("paired_data")), params(optional_inputs.get("sampler"))
    is_generate = payload.get("run_mode") == "generate"
    # Training uses the supplied optimizer/scheduler controls. Generation uses
    # the model-card values when generic training controls are absent.
    trainer = payload["trainer"]
    defaults = {
        "optimizer_type": "adamw", "scheduler_type": "constant",
        "warmup_steps": 0, "learning_rate": 0.0001, "weight_decay": 0.0,
    }
    legacy_keys = {
        "optimizer_type": "optimizer", "scheduler_type": "scheduler",
        "warmup_steps": "warmup_steps", "learning_rate": "learning_rate",
        "weight_decay": "weight_decay",
    }
    for trainer_key, model_key in legacy_keys.items():
        if is_generate or trainer.get(trainer_key) == defaults[trainer_key]:
            trainer[trainer_key] = model.get(model_key, defaults[trainer_key])
    payload["dataset"].update({"manifest_csv": None if is_generate else str(pairs.get("manifest_csv", "")),
                               "dataset_json": None, "yue_jsonl": None, "preprocess_steps": []})
    payload["trainer"].update({"auto_download_checkpoints": True, "precision": "fp32",
                               "gradient_checkpointing": False, "num_workers": 0,
                               "resume_from": None})
    payload["quality"]["audio_fail_run"] = False
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["ultimate_drums"] = {
        **{key: str(model.get(key, "")) for key in ("source_dir", "checkpoint_path")},
        "max_steps": int(model.get("max_steps", 100)),
        "optimizer": str(payload["trainer"]["optimizer_type"]),
        "scheduler": str(payload["trainer"]["scheduler_type"]),
        "warmup_steps": int(payload["trainer"]["warmup_steps"]),
        "learning_rate": payload["trainer"]["learning_rate"],
        "weight_decay": payload["trainer"]["weight_decay"],
        "rank": payload["lora"]["rank"], "alpha": payload["lora"]["alpha"],
        "midi_column": str(pairs.get("midi_column", "midi_path")),
        "condition_midi_column": str(pairs.get("condition_midi_column", "condition_midi_path")),
        "condition_midi": str(sampling.get("condition_midi", "")),
        "output_midi": str(sampling.get("output_midi", "")),
        **{key: sampling.get(key, default) for key, default in (("max_new_tokens", 1024), ("temperature", 1.0), ("top_k", 0), ("num_outputs", 1))},
        "adapter_path": payload.get("eval", {}).get("adapter_path") if is_generate else None,
    }
