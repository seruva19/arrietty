"""Two-WAV DeepAFx-ST Jamendo autodiff effect style transfer (not synthesis)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.deepafx_st import CHECKPOINT_NAME, VARIANT, validate_deepafx_st_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "deepafx_st", "DeepAFx-ST Jamendo Autodiff"
DIRECT_DATA_ONLY = True
NO_GENERATION_PROMPT = True
ASSET_DOWNLOAD_DEFAULT = True
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.deepafx_st", "train_deepafx_st"),
    "generate": ("native", "arrietty.training.deepafx_st", "generate_deepafx_st"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_deepafx_st", "runtime_deepafx_st", "trainer_deepafx_st"
OUTPUT_SUFFIX = "node-deepafx-st"
ADAPTER_TARGETS = "controller"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "deepafx_st_pairs", "deepafx_st_audio", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Jamendo autodiff controller LoRA adapts effect transfer using source audio and a reference effect style. Synthetic corruption is narrower than upstream SoX and audio quality is unassessed. This is audio processing, not generative audio.",
    "terms": "Adobe Research License: code, model and derivatives for noncommercial research purposes only; retain license and notices.",
    "non_commercial": True,
    "commercial_tier": "restricted",
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}
RUNTIME_OVERRIDES = {"gradient_checkpointing": False}


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    assets = root / "checkpoints" / BACKEND
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="DeepAFx-ST Jamendo Autodiff",
            description="Automatic provisioning verifies the pinned source revision and Jamendo autodiff Lightning checkpoint digest.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoint_path"],
            fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model", "default": VARIANT, "options": [VARIANT]},
                {"key": "checkpoints_dir", "label": "Assets Directory", "kind": "path", "section": "Paths", "default": str(assets)},
                {"key": "source_path", "label": "Pinned Source Checkout", "kind": "path", "section": "Local assets", "default": str(assets / "source")},
                {"key": "checkpoint_path", "label": "Jamendo Autodiff Checkpoint", "kind": "path", "section": "Local assets", "default": str(assets / CHECKPOINT_NAME)},
                {"key": "asset_manifest", "label": "Source Commit and Checkpoint SHA-256 Manifest", "kind": "path", "section": "Local assets", "default": str(assets / "asset-manifest.json")},
                {"key": "max_steps", "label": "Maximum Optimizer Steps", "kind": "integer", "section": "Training", "default": 100, "min": 1},
            ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="DeepAFx-ST Runtime",
            description="Local 24 kHz effect-transfer adaptation; frozen DSP and base weights.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=[{**field, "default": False} if field["key"] == "gradient_checkpointing" else field
                    for field in runtime_profile_fields(epochs_default=1, batch_size_default=1,
                    grad_accum_default=1, auto_download_default=True)]),
        "deepafx_st_pairs": policy(node_type="deepafx_st_pairs", title="Paired Effect Audio",
            description="One-column recording_wav_path CSV of local clean recordings for paired effect adaptation.",
            role="paired_data_policy", canvas_key="deepafx_st_pairs", output_key="paired_data",
            output_label="paired audio", output_kind="paired_data", summary_fields=["paired_manifest_csv"],
            fields=[{"key": "paired_manifest_csv", "label": "Paired Audio CSV", "kind": "path", "section": "Training",
                     "default": str(root / "datasets" / BACKEND / "paired.csv")}]),
        "deepafx_st_audio": policy(node_type="deepafx_st_audio", title="Source + Style Reference WAV",
            description="Process source WAV with effects inferred from a separate style-reference WAV.",
            role="audio_pair_policy", canvas_key="deepafx_st_audio", output_key="audio_pair",
            output_label="source and reference", output_kind="audio_pair",
            summary_fields=["source_wav_path", "reference_wav_path"], fields=[
                {"key": "source_wav_path", "label": "Source WAV (audio to process)", "kind": "path", "section": "Input", "default": str(root / "datasets" / BACKEND / "example-source.wav")},
                {"key": "reference_wav_path", "label": "Style Reference WAV (effect controls)", "kind": "path", "section": "Input", "default": str(root / "datasets" / BACKEND / "example-style-reference.wav")},
                {"key": "output_path", "label": "Processed WAV Output (optional)", "kind": "path", "section": "Output", "default": ""},
            ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="DeepAFx-ST Controller LoRA",
            description="Adapt controller projections with paired effect-audio objective; does not generate music.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            include_dataset=False, extra_inputs=[
                {"key": "paired_data", "label": "paired audio", "kind": "paired_data", "required": True,
                 "training_only": True, "allowed_source_roles": ["paired_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "audio_pair", "label": "source and style-reference WAV", "kind": "audio_pair", "required": False,
                 "allowed_source_roles": ["audio_pair_policy"], "allowed_source_backends": [BACKEND]},
            ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["deepafx_st_pairs"], "pairs"), node_payload(defs["deepafx_st_audio"], "audio-pair")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["deepafx_st_audio"], "audio-pair")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "pairs", "source_port": "paired_data", "target": "trainer", "target_port": "paired_data"},
            {"source": "audio-pair", "source_port": "audio_pair", "target": "trainer", "target_port": "audio_pair"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "audio-pair", "source_port": "audio_pair", "target": "inference", "target_port": "audio_pair"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    model = params(model_node)
    pairs, audio = params(optional_inputs.get("paired_data")), params(optional_inputs.get("audio_pair"))
    payload["dataset"].update({"manifest_csv": None, "dataset_json": None, "yue_jsonl": None, "preprocess_steps": []})
    payload["trainer"].update({"auto_download_checkpoints": True, "precision": "fp32"})
    payload["quality"]["audio_fail_run"] = False
    payload["deepafx_st"] = {
        **{key: str(model.get(key, "")) for key in ("source_path", "checkpoint_path", "asset_manifest")},
        "max_steps": int(model.get("max_steps", 100)),
        "paired_manifest_csv": str(pairs.get("paired_manifest_csv", "")),
        **{key: str(audio.get(key, "")) for key in ("source_wav_path", "reference_wav_path", "output_path")},
        "adapter_path": payload.get("eval", {}).get("adapter_path") if payload.get("run_mode") == "generate" else None,
    }
