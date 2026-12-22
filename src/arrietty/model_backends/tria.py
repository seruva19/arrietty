"""TRIA rhythm-conditioned, timbre-prompted audio backend graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.tria import RELEASES, validate_tria_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "tria", "TRIA"
MODEL_VARIANT = "tria-fsl"
DIRECT_DATA_ONLY = True
NO_GENERATION_PROMPT = True
ASSET_DOWNLOAD_DEFAULT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.tria", "train_tria"),
    "generate": ("native", "arrietty.training.tria", "generate_tria"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_tria", "runtime_tria", "trainer_tria"
OUTPUT_SUFFIX = "node-tria"
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
SCHEDULER_OVERRIDES = {"scheduler_type": "constant", "warmup_steps": 0}
OPTIMIZER_HIDDEN_FIELDS = ["optimizer_type"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "tria_pairs", "tria_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supports the pinned FSL, non-FSL small, and distilled tiny releases with the shared DAC. Tiny LoRA uses paired-audio cross-entropy fine-tuning rather than upstream teacher-student distillation.",
    "terms": "MIT source and DAC code/weights; selected TRIA model weights are CC BY-NC-SA 4.0. Attribution, noncommercial and share-alike terms apply to derived adapters.",
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    assets = root / "checkpoints" / BACKEND
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="TRIA Model",
            description="Pinned TRIA release, with separate rhythm and timbre conditioning.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Release", "kind": "select", "section": "Model", "default": MODEL_VARIANT, "options": list(RELEASES)},
                {"key": "checkpoints_dir", "label": "Assets Directory", "kind": "path", "section": "Paths", "default": str(assets)},
                {"key": "max_steps", "label": "Optimizer Steps", "kind": "integer", "section": "Training", "default": 100, "min": 1},
                {"key": "cfg_dropout", "label": "Conditioning Dropout", "kind": "number", "section": "Training", "default": 0.2, "min": 0, "max": 1},
            ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="TRIA Runtime",
            description="LoRA on the pinned TRIA model; base and DAC remain frozen.", backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=[{**field, "default": False} if field["key"] == "gradient_checkpointing" else field
                    for field in runtime_profile_fields(epochs_default=1, batch_size_default=1,
                    grad_accum_default=1, auto_download_default=True)]),
        "tria_pairs": policy(node_type="tria_pairs", title="TRIA Paired Audio",
            description="CSV rows with rhythm and target WAV paths; timbre prompt is inference-only.",
            role="paired_data_policy", canvas_key="tria_pairs", output_key="paired_data",
            output_label="paired audio", output_kind="paired_data", summary_fields=["manifest_csv"], fields=[
                {"key": "manifest_csv", "label": "Paired WAV CSV", "kind": "path", "section": "Training", "default": str(root / "datasets" / BACKEND / "pairs.csv")},
                {"key": "rhythm_column", "label": "Rhythm WAV Column", "kind": "string", "section": "Training", "default": "rhythm_wav_path"},
                {"key": "target_column", "label": "Target WAV Column", "kind": "string", "section": "Training", "default": "target_wav_path"},
            ]),
        "tria_sampling": policy(node_type="tria_sampling", title="TRIA Rhythm + Timbre Generation",
            description="Use separate WAVs for rhythmic structure and timbre prefix.",
            role="sampler_policy", canvas_key="tria_sampling", output_key="sampler",
            output_label="rhythm and timbre sampling", output_kind="sampler",
            summary_fields=["rhythm_wav", "timbre_wav"], fields=[
                {"key": "rhythm_wav", "label": "Rhythm WAV", "kind": "path", "section": "Input", "default": str(root / "datasets" / BACKEND / "rhythm.wav")},
                {"key": "timbre_wav", "label": "Timbre WAV", "kind": "path", "section": "Input", "default": str(root / "datasets" / BACKEND / "timbre.wav")},
                {"key": "output_wav", "label": "Output WAV (optional)", "kind": "path", "section": "Output", "default": ""},
                {"key": "sampling_steps", "label": "Sampling Steps", "kind": "integer", "section": "Sampling", "default": 8, "min": 1},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.85},
                {"key": "top_k", "label": "Top K (0 = disabled)", "kind": "integer", "section": "Sampling", "default": 0, "min": 0},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "mask_temperature", "label": "Mask Temperature", "kind": "number", "section": "Sampling", "default": 10.5},
                {"key": "guidance_scale", "label": "Guidance Scale", "kind": "number", "section": "Sampling", "default": 2.0},
                {"key": "causal_bias", "label": "Causal Bias", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "prefix_duration_seconds", "label": "Timbre Prefix Seconds", "kind": "number", "section": "Timing", "default": 1.0},
                {"key": "buffer_duration_seconds", "label": "Total Buffer Seconds", "kind": "number", "section": "Timing", "default": 7.0},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "seed", "label": "Seed", "kind": "integer", "section": "Sampling", "default": 0},
            ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="TRIA LoRA Trainer",
            description="Masked selected-codebook loss on licensed paired audio.", backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            include_dataset=False, extra_inputs=[
                {"key": "paired_data", "label": "paired audio", "kind": "paired_data", "required": True,
                 "training_only": True, "allowed_source_roles": ["paired_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "rhythm and timbre sampling", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["tria_pairs"], "pairs"), node_payload(defs["tria_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["tria_sampling"], "sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "pairs", "source_port": "paired_data", "target": "trainer", "target_port": "paired_data"},
            {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del output_dir
    model, pairs, sampling = params(model_node), params(optional_inputs.get("paired_data")), params(optional_inputs.get("sampler"))
    is_generate = payload.get("run_mode") == "generate"
    payload["dataset"].update(manifest_csv=None if is_generate else str(pairs.get("manifest_csv", "")),
                              dataset_json=None, yue_jsonl=None, preprocess_steps=[])
    payload["trainer"].update(auto_download_checkpoints=True, precision="fp32",
                              gradient_checkpointing=False, num_workers=0,
                              optimizer_type="adamw")
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    selected = str(model.get("model_variant", MODEL_VARIANT))
    upstream_variant = RELEASES[selected][0] if selected in RELEASES else selected
    selected_root = Path(payload["trainer"]["checkpoints_dir"]) / selected
    payload["tria"] = {
        "variant": upstream_variant,
        "source_dir": str(selected_root / "source"),
        "checkpoint_path": str(selected_root / "pretrained" / "tria" / upstream_variant / "latest" / "model.pt"),
        "dac_path": str(selected_root / "pretrained" / "tokenizer" / "dac" / "dac_44.1kHz_7.7kbps.pt"),
        "max_steps": int(model.get("max_steps", 100)),
        "cfg_dropout": float(model.get("cfg_dropout", 0.2)),
        "rhythm_column": str(pairs.get("rhythm_column", "rhythm_wav_path")),
        "target_column": str(pairs.get("target_column", "target_wav_path")),
        **{key: str(sampling.get(key, "") or "") or None for key in ("rhythm_wav", "timbre_wav", "output_wav")},
        "adapter_path": payload.get("eval", {}).get("adapter_path") if is_generate else None,
        "rank": int(payload["lora"]["rank"]), "alpha": int(payload["lora"]["alpha"]),
        "learning_rate": float(payload["trainer"]["learning_rate"]),
        "weight_decay": float(payload["trainer"]["weight_decay"]),
        "num_outputs": int(sampling.get("num_outputs", 1)),
        "seed": int(sampling.get("seed", 0)),
        "sampling_steps": int(sampling.get("sampling_steps", 8)),
        "top_p": float(sampling.get("top_p", 0.85)),
        "top_k": int(sampling.get("top_k", 0)) or None,
        **{key: float(sampling.get(key, default)) for key, default in (
            ("temperature", 1.0), ("mask_temperature", 10.5), ("guidance_scale", 2.0),
            ("causal_bias", 1.0), ("prefix_duration_seconds", 1.0),
            ("buffer_duration_seconds", 7.0))},
    }
