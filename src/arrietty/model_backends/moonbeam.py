from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.moonbeam import GENERATION_MODES, VARIANTS, validate_moonbeam_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "moonbeam", "Moonbeam"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.moonbeam", "train_moonbeam"),
    "generate": ("native", "arrietty.training.moonbeam", "generate_moonbeam"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_moonbeam", "runtime_moonbeam", "trainer_moonbeam"
OUTPUT_SUFFIX = "node-moonbeam"
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj,decoder_embedding,summary_projection,lm_head,fc_out"
LORA_OVERRIDES = {"rank": 8, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "moonbeam_data", "moonbeam_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training, adapter reload, and MIDI/WAV generation with the pinned 309M release. Conditional and infill artifacts are unavailable upstream.",
    "terms": "Conditional: mixed upstream metadata/file-level licensing; see the backend page.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": set()}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="Moonbeam Model",
            description="Absolute/relative compound-event MIDI transformer with an autoregressive GRU subdecoder.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": "moonbeam-309m", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["moonbeam_checkpoints"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="Moonbeam Runtime",
            description="AdamW LoRA training over the exact compound-event cross-entropy objective.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=3, batch_size_default=1, grad_accum_default=8,
                                          auto_download_default=True),
        ),
        "moonbeam_data": policy(
            node_type="moonbeam_data", title="Moonbeam MIDI Data",
            description="General MIDI files encoded as onset, duration, octave, pitch, instrument and velocity tuples.",
            role="data_policy", canvas_key="moonbeam_data", output_key="data",
            output_label="Moonbeam event sequences", output_kind="data",
            summary_fields=["midi_column", "max_seq_len"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "max_seq_len", "label": "Training Events", "kind": "integer", "section": "Windows", "default": 1024},
            ],
        ),
        "moonbeam_sampling": policy(
            node_type="moonbeam_sampling", title="Moonbeam Generation",
            description="Continuation, or user-supplied conditional/infill controls with fail-closed release checks.",
            role="prompt_policy", canvas_key="moonbeam_sampling", output_key="prompt",
            output_label="Moonbeam generation settings", output_kind="prompt",
            summary_fields=["generation_mode", "prompt_midi", "max_new_events"],
            fields=[
                {"key": "generation_mode", "label": "Mode", "kind": "select", "section": "Mode",
                 "default": "continuation", "options": list(GENERATION_MODES)},
                {"key": "prompt_midi", "label": "Prompt MIDI", "kind": "path", "section": "Prompt", "default": ""},
                {"key": "prompt_events", "label": "Prompt Events", "kind": "integer", "section": "Prompt", "default": 64},
                {"key": "max_new_events", "label": "New Events", "kind": "integer", "section": "Sampling", "default": 256},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 0.9},
                {"key": "top_p", "label": "Top-p", "kind": "number", "section": "Sampling", "default": 0.95},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Output", "default": 1},
                {"key": "infill_start_seconds", "label": "Infill Start (s)", "kind": "number", "section": "Infill", "default": None},
                {"key": "infill_end_seconds", "label": "Infill End (s)", "kind": "number", "section": "Infill", "default": None},
                {"key": "conditional_adapter_path", "label": "Conditional Adapter", "kind": "path", "section": "Conditional", "default": ""},
                {"key": "indexed_tokens_path", "label": "Condition Token Dictionary", "kind": "path", "section": "Conditional", "default": ""},
                {"key": "metadata_json", "label": "Metadata JSON", "kind": "multiline", "section": "Conditional", "default": ""},
                {"key": "chord_midi", "label": "Chord MIDI", "kind": "path", "section": "Conditional", "default": ""},
                {"key": "soundfont_path", "label": "SoundFont", "kind": "path", "section": "Output", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Moonbeam Trainer",
            description="Teacher-forced CE over six sequentially decoded attributes with upstream LoRA targets.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "Moonbeam event sequences", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "Moonbeam generation settings", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["moonbeam_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["moonbeam_sampling"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": "data", "source_port": "data", "target": "trainer", "target_port": "data"}]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "data", "source_port": "data", "target": "inference", "target_port": "data"},
        {"source": "prompt", "source_port": "prompt", "target": "inference", "target_port": "prompt"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    del model_node, output_dir
    data, sample = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["moonbeam"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "max_seq_len": int(data.get("max_seq_len", 1024)),
        "prompt_midi": str(sample.get("prompt_midi", "") or "") or None,
        "prompt_events": int(sample.get("prompt_events", 64)),
        "max_new_events": int(sample.get("max_new_events", 256)),
        "temperature": float(sample.get("temperature", 0.9)),
        "top_p": float(sample.get("top_p", 0.95)),
        "num_outputs": int(sample.get("num_outputs", 1)),
        "generation_mode": str(sample.get("generation_mode", "continuation")),
        "infill_start_seconds": sample.get("infill_start_seconds"),
        "infill_end_seconds": sample.get("infill_end_seconds"),
        "conditional_adapter_path": str(sample.get("conditional_adapter_path", "") or "") or None,
        "indexed_tokens_path": str(sample.get("indexed_tokens_path", "") or "") or None,
        "metadata_json": str(sample.get("metadata_json", "") or ""),
        "chord_midi": str(sample.get("chord_midi", "") or "") or None,
        "soundfont_path": str(sample.get("soundfont_path", "") or "") or None,
    }
