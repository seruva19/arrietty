from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musicon_gen import validate_musicon_gen_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


BACKEND = "musicon_gen"
GRAPH_NAME = "MusiConGen"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musicon_gen", "train_musicon_gen_lora"),
    "generate": ("native", "arrietty.training.musicon_gen", "generate_musicon_gen"),
}
MODEL_NODE_TYPE = "model_musicon_gen"
TRAINER_NODE_TYPE = "trainer_musicon_gen"
RUNTIME_NODE_TYPE = "runtime_musicon_gen"
OUTPUT_SUFFIX = "node-musicon-gen"
CLIP_WINDOW_OVERRIDES = {"max_duration": 30.0}
ADAPTER_TARGETS = "self_attn.in_proj_weight,self_attn.out_proj,linear1,linear2"
LORA_OVERRIDES = {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musicon_gen_controls", "musicon_gen_sampling", TRAINER_NODE_TYPE]
RUNTIME_FLAGS = {"num_workers": False}

READINESS = {
    "support": "implemented",
    "note": (
        "MusicGen-Melody 1.5B with framewise 12-bin chord and rhythm controls. "
        "Low-memory training uses rank-8 parametrizations on packed attention and feed-forward weights "
        "at layers 0, 4, ..., 44. The released checkpoint supports LoRA training and adapter generation."
    ),
    "terms": "MIT source code; MusicGen-derived weights are treated as CC-BY-NC-4.0.",
    "non_commercial": True,
}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    project_root = Path(defaults["dataset_manifest"]).parents[1]
    vendor_default = str((project_root / "vendor" / "MusiConGen").resolve())
    checkpoint_default = str((project_root / "checkpoints" / "musicon_gen").resolve())
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE,
            title="MusiConGen Model",
            description="Pinned MusicGen-Melody 1.5B with chord and rhythm conditioning.",
            backend=BACKEND,
            canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir", "vendor_repo"],
            fields=[
                {
                    "key": "model_variant",
                    "label": "Variant",
                    "kind": "select",
                    "section": "Model",
                    "default": "musicongen",
                    "options": ["musicongen"],
                },
                {
                    "key": "checkpoints_dir",
                    "label": "Checkpoints",
                    "kind": "path",
                    "section": "Paths",
                    "default": checkpoint_default,
                },
                {
                    "key": "vendor_repo",
                    "label": "Pinned Source",
                    "kind": "path",
                    "section": "Paths",
                    "default": vendor_default,
                },
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE,
            title="MusiConGen Runtime",
            description="Native EnCodec-token training with packed-projection LoRA parametrizations.",
            backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(
                epochs_default=8,
                batch_size_default=1,
                grad_accum_default=8,
                auto_download_default=True,
            ),
        ),
        "musicon_gen_controls": policy_node_spec(
            node_type="musicon_gen_controls",
            title="MusiConGen Controls",
            description="Caption, chord progression, tempo/meter, and optional frame-annotation columns.",
            backend=BACKEND,
            role="conditioning_policy",
            canvas_key="musicon_gen_controls",
            output_key="conditioning",
            output_label="chord + rhythm",
            output_kind="conditioning",
            summary_fields=["chord_column", "bpm_column", "meter_column"],
            fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Manifest", "default": "caption"},
                {"key": "chord_column", "label": "Chord Text Column", "kind": "string", "section": "Manifest", "default": "chords"},
                {"key": "chord_path_column", "label": "Chord Lab Column", "kind": "string", "section": "Manifest", "default": "chord_path"},
                {"key": "beat_path_column", "label": "Beat NPY Column", "kind": "string", "section": "Manifest", "default": "beats_path"},
                {"key": "bpm_column", "label": "BPM Column", "kind": "string", "section": "Manifest", "default": "bpm"},
                {"key": "meter_column", "label": "Meter Column", "kind": "string", "section": "Manifest", "default": "meter"},
            ],
        ),
        "musicon_gen_sampling": policy_node_spec(
            node_type="musicon_gen_sampling",
            title="MusiConGen Sampler",
            description="Autoregressive sampling controls for chord-and-rhythm conditioned generation.",
            backend=BACKEND,
            role="sampler_policy",
            canvas_key="musicon_gen_sampling",
            output_key="sampler",
            output_label="sampler",
            output_kind="sampler",
            summary_fields=["duration_seconds", "temperature", "top_k"],
            fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 30.0},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "Sampling", "default": 250},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "Sampling", "default": 0.0},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE,
            title="MusiConGen LoRA Trainer",
            description=(
                "Rank-8 adapters on packed QKV, attention output, and FFN weights at every fourth decoder layer."
            ),
            backend=BACKEND,
            canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {
                    "key": "conditioning",
                    "label": "chord + rhythm",
                    "kind": "conditioning",
                    "required": True,
                    "allowed_source_roles": ["conditioning_policy"],
                    "allowed_source_backends": [BACKEND],
                },
                {
                    "key": "sampler",
                    "label": "sampler",
                    "kind": "sampler",
                    "required": False,
                    "allowed_source_roles": ["sampler_policy"],
                    "allowed_source_backends": [BACKEND],
                },
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["musicon_gen_controls"], "conditioning"),
        node_payload(definitions["musicon_gen_sampling"], "sampler"),
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"},
        {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(definitions, root)


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "conditioning", "source_port": "conditioning", "target": "inference", "target_port": "conditioning"},
        {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(
    payload: dict[str, Any],
    *,
    model_node: dict[str, Any],
    optional_inputs: dict[str, dict[str, Any] | None],
    output_dir: Path,
) -> None:
    del output_dir
    controls = _params(optional_inputs.get("conditioning"))
    sampler = _params(optional_inputs.get("sampler"))
    payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    # The connected Clip Window owns dataset.max_duration.  The backend
    # validator enforces the released 30-second chord-prefix contract instead
    # of silently replacing an incompatible graph value.
    payload["lora"].update({"rank": 8, "dropout": 0.0, "target_modules": ADAPTER_TARGETS})
    payload["musicon_gen"] = {
        "caption_column": str(controls.get("caption_column", "caption")),
        "chord_column": str(controls.get("chord_column", "chords")),
        "chord_path_column": str(controls.get("chord_path_column", "chord_path")),
        "beat_path_column": str(controls.get("beat_path_column", "beats_path")),
        "bpm_column": str(controls.get("bpm_column", "bpm")),
        "meter_column": str(controls.get("meter_column", "meter")),
        "duration_seconds": float(sampler.get("duration_seconds", 30.0)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "top_k": int(sampler.get("top_k", 250)),
        "top_p": float(sampler.get("top_p", 0.0)),
        "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
    }
