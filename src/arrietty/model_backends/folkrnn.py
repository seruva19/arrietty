from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.folkrnn import validate_folkrnn_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "folkrnn", "folk-rnn v2"
SYMBOLIC_DATA_ONLY = True
SAMPLE_REVIEW_NODE_TYPE = "folkrnn_abc_review"
ASSET_DOWNLOAD_DEFAULT = False
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.folkrnn", "train_folkrnn"),
    "generate": ("native", "arrietty.training.folkrnn", "generate_folkrnn"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_folkrnn", "runtime_folkrnn", "trainer_folkrnn"
OUTPUT_SUFFIX = "node-folkrnn"
ADAPTER_TARGETS = "linear"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["manifest_csv", "dataset_json", "yue_jsonl", "audio_dir", "audio_path_column"]
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "folkrnn_data",
    "folkrnn_sampling",
    TRAINER_NODE_TYPE,
    SAMPLE_REVIEW_NODE_TYPE,
]
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training, adapter save/reload, and ABC generation with the pinned v2 checkpoint. Output quality depends on the training corpus.",
    "terms": "MIT source (folk-rnn v2); checkpoint terms depend on the repository-committed artifact and must be checked before distribution.",
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False, "unsupported": {"precision"}}


def build_node_definitions(root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="folk-rnn v2 Model",
            description="ABC-token autoregressive LSTM; supply a local original v2 checkpoint.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoint_path"], fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model",
                 "default": "folk-rnn-v2", "options": ["folk-rnn-v2"]},
                {"key": "checkpoints_dir", "label": "Checkpoint Directory", "kind": "path", "section": "Paths",
                 "default": str((root / "checkpoints" / "folkrnn").resolve())},
                {"key": "checkpoint_path", "label": "v2 Checkpoint (.pkl)", "kind": "path", "section": "Paths",
                 "default": str((root / "checkpoints" / "folkrnn" / "folk-rnn-v2.pkl").resolve())},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="folk-rnn v2 Runtime",
            description="Local ABC-token fine-tuning and continuation. No checkpoint download.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=8,
                                          grad_accum_default=1, auto_download_default=False),
        ),
        "folkrnn_data": policy(
            node_type="folkrnn_data", title="folk-rnn ABC Corpus",
            description="UTF-8 upstream-tokenized ABC text; tunes separated by a blank line.",
            role="symbolic_data_policy", canvas_key="folkrnn_data", output_key="symbolic_data",
            output_label="ABC tunes", output_kind="symbolic_data", summary_fields=["abc_corpus_path", "max_steps"],
            fields=[{"key": "abc_corpus_path", "label": "ABC Token Corpus", "kind": "path",
                     "section": "Training", "default": str((root / "datasets" / "folkrnn" / "train.txt").resolve())},
                    {"key": "max_steps", "label": "Training Steps", "kind": "integer",
                     "section": "Training", "default": 100}],
        ),
        "folkrnn_sampling": policy(
            node_type="folkrnn_sampling", title="folk-rnn ABC Continuation",
            description="Prompt and sampling over the checkpoint's own token vocabulary; writes ABC text.",
            role="sampler_policy", canvas_key="folkrnn_sampling", output_key="sampler",
            output_label="continuation", output_kind="sampler",
            summary_fields=["prompt_abc", "max_tokens"], fields=[
                {"key": "prompt_abc", "label": "ABC Token Prefix", "kind": "text", "section": "Prompt", "default": ""},
                {"key": "max_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "Sampling", "default": 256},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K (0 = disabled)", "kind": "integer", "section": "Sampling", "default": 0},
                {"key": "output_path", "label": "ABC Output (optional)", "kind": "path", "section": "Output", "default": ""},
            ],
        ),
        SAMPLE_REVIEW_NODE_TYPE: {
            "type": SAMPLE_REVIEW_NODE_TYPE,
            "title": "ABC Review",
            "category": "evaluation",
            "description": "Inspect and download generated ABC notation from base and LoRA runs.",
            "role": "sample_collection",
            "backend": BACKEND,
            "singleton": False,
            "canvas": {"x": 2320, "y": 420},
            "inputs": [{"key": "samples", "label": "ABC samples", "kind": "sample_collection",
                        "required": False, "multi": True,
                        "allowed_source_roles": ["sample_policy", "inference_sink"]}],
            "outputs": [],
            "summary_fields": ["workflow_name", "run_scope"],
            "fields": [
                {"key": "workflow_name", "label": "Workflow", "kind": "string", "section": "Binding", "default": ""},
                {"key": "run_scope", "label": "Runs", "kind": "select", "section": "Binding",
                 "default": "all", "options": ["all", "latest"]},
            ],
        },
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="folk-rnn v2 LoRA Trainer",
            description="Adapt the original v2 next-token objective on a tokenized ABC corpus.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"], include_dataset=False, extra_inputs=[
                {"key": "symbolic_data", "label": "ABC tunes", "kind": "symbolic_data", "required": True,
                 "training_only": True,
                 "allowed_source_roles": ["symbolic_data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "continuation", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["folkrnn_data"], "data"), node_payload(defs["folkrnn_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["folkrnn_sampling"], "sampling")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "symbolic_data", "target": "trainer", "target_port": "symbolic_data"},
            {"source": "sampling", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": "sampling", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    model = model_node.get("params", {})
    data = params(optional_inputs.get("symbolic_data"))
    sampler = params(optional_inputs.get("sampler"))
    # The generic Arrietty dataset branch is audio-manifest oriented; this model
    # reads its ABC corpus directly and must not run audio path materialization.
    payload["dataset"].update({"manifest_csv": None, "dataset_json": None,
                               "yue_jsonl": None, "preprocess_steps": []})
    payload["trainer"]["precision"] = "fp32"
    payload["trainer"]["auto_download_checkpoints"] = False
    payload["quality"]["audio_fail_run"] = False
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["folkrnn"] = {
        "checkpoint_path": str(model.get("checkpoint_path", "")),
        "abc_corpus_path": str(data.get("abc_corpus_path", "")),
        "max_steps": int(data.get("max_steps", 100)),
        "prompt_abc": str(sampler.get("prompt_abc", "")),
        "max_tokens": int(sampler.get("max_tokens", 256)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "top_k": int(sampler.get("top_k", 0)),
        "output_path": str(sampler.get("output_path", "")),
    }
