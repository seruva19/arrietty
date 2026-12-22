"""Original DiffSinger OpenCpop MIDI-B e2e backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.diffsinger import validate_diffsinger_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "diffsinger", "DiffSinger (original)"
DIRECT_DATA_ONLY = True  # OpenCpop raw_data_dir, not a generic audio CSV.
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.diffsinger", "train_diffsinger"),
    "generate": ("native", "arrietty.training.diffsinger", "generate_diffsinger"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_diffsinger", "runtime_diffsinger", "trainer_diffsinger"
OUTPUT_SUFFIX = "node-diffsinger"
ADAPTER_TARGETS = "denoise_fn,fs2"
LORA_OVERRIDES = {"rank": 8, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "diffsinger_data", "diffsinger_prompt", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supports LoRA training and 24 kHz adapter WAV generation with the pinned official release. Users must establish dataset and weight usage rights; output quality depends on data and training.",
    "terms": "MIT source; released-weight redistribution, commercial-use rights, and training-data permissions are unknown.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": set()}
ASSET_DOWNLOAD_DEFAULT = True


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    runtime_fields = runtime_profile_fields(epochs_default=1, batch_size_default=1,
                                            grad_accum_default=1, auto_download_default=True)
    for field in runtime_fields:
        if field["key"] == "precision":
            field["default"], field["options"] = "fp32", ["fp32"]
        elif field["key"] == "gradient_accumulation":
            field["help"] = "Original DiffSinger bridge currently supports 1 only."
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Original DiffSinger Model",
            description="OpenCpop MIDI-B end-to-end acoustic model with pinned official release assets.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Variant", "kind": "select", "section": "Model",
                 "default": "opencpop-midi-b-e2e", "options": ["opencpop-midi-b-e2e"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults.get("diffsinger_checkpoints", "checkpoints/diffsinger")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="DiffSinger Runtime",
            description="LoRA on original diffusion denoiser and MIDI duration frontend.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_fields,
        ),
        "diffsinger_data": policy(
            node_type="diffsinger_data", title="OpenCpop Data and Assets",
            description="Raw OpenCpop segments with transcriptions/wavs; pinned release assets publish automatically.",
            role="data_policy", canvas_key="diffsinger_data", output_key="data",
            output_label="OpenCpop data", output_kind="data",
            summary_fields=["source_dir", "raw_data_dir", "max_steps"], fields=[
                {"key": "source_dir", "label": "Official Source", "kind": "path", "section": "Assets",
                 "default": ""},
                {"key": "raw_data_dir", "label": "OpenCpop Segments", "kind": "path", "section": "Data", "default": "datasets/opencpop/segments"},
                {"key": "acoustic_checkpoint", "label": "DS100 Acoustic .ckpt", "kind": "path", "section": "Assets", "default": ""},
                {"key": "pitch_checkpoint", "label": "Pitch Extractor .ckpt", "kind": "path", "section": "Assets", "default": ""},
                {"key": "vocoder_checkpoint", "label": "NSF-HiFiGAN .ckpt", "kind": "path", "section": "Assets", "default": ""},
                {"key": "vocoder_config", "label": "Vocoder config.yaml", "kind": "path", "section": "Assets", "default": ""},
                {"key": "max_steps", "label": "LoRA Steps", "kind": "integer", "section": "Training", "default": 100},
            ],
        ),
        "diffsinger_prompt": policy(
            node_type="diffsinger_prompt", title="DiffSinger Phoneme/MIDI Input",
            description="JSON with text, ph_seq, note_seq, note_dur_seq and is_slur_seq.",
            role="prompt_policy", canvas_key="diffsinger_prompt", output_key="prompt",
            output_label="phoneme and MIDI prompt", output_kind="prompt",
            summary_fields=["input_json"], fields=[
                {"key": "input_json", "label": "Input JSON", "kind": "path", "section": "Prompt", "default": "configs/diffsinger/phoneme-input.json"},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="DiffSinger LoRA Trainer",
            description="Native diffusion and duration losses on OpenCpop raw WAV/transcriptions.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"], include_dataset=False, extra_inputs=[
                {"key": "data", "label": "OpenCpop data", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "phoneme and MIDI prompt", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["diffsinger_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["diffsinger_prompt"], "prompt")]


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
    data, prompt = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["diffsinger"] = {
        key: str(data.get(key, "") or "") or None
        for key in ("source_dir", "raw_data_dir", "acoustic_checkpoint", "pitch_checkpoint",
                    "vocoder_checkpoint", "vocoder_config")
    }
    payload["diffsinger"]["max_steps"] = int(data.get("max_steps", 100))
    payload["diffsinger"]["input_json"] = str(prompt.get("input_json", "") or "") or None
