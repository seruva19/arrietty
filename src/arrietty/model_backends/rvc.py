from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.rvc import F0_METHODS, SLICE_SECONDS, VARIANTS, validate_rvc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "rvc", "RVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.rvc", "train_rvc"),
    "generate": ("native", "arrietty.training.rvc", "generate_rvc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_rvc", "runtime_rvc", "trainer_rvc"
OUTPUT_SUFFIX = "node-rvc"
# The generator (including posterior encoder) and discriminator train whole from the pretrained_v2 files,
# as in upstream's train.py.
ADAPTER_TARGETS = "enc_p,enc_q,flow,dec,emb_g"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "rvc_data", "rvc_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Retrieval-based voice conversion (RVC v2, 40 kHz): ContentVec content, a harvest or CREPE pitch track and a learnt "
        "speaker embedding drive a VITS prior, flow and NSF-HiFiGAN decoder. A voice is learnt by fine-tuning the released "
        "generator and discriminator with upstream's GAN objective; conversion pulls the source's content towards the "
        "voice's training features through a faiss index. RMVPE is replaced by harvest."
    ),
    "terms": (
        "Code MIT (RVC-Project). The pretrained_v2 weights are tagged MIT on lj1995/VoiceConversionWebUI, whose terms file "
        "adds 'for research use only; users bear full responsibility'. ContentVec (lengyue233/content-vec-best) MIT; "
        "pyworld, torchcrepe, faiss MIT. The weights' training data is not stated."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="RVC Model",
            description="RVC v2 (40 kHz): ContentVec content, harvest/CREPE pitch, learnt speaker embedding, VITS + NSF-HiFiGAN, faiss retrieval.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["rvc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["rvc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="RVC Runtime",
            description="Pieces, ContentVec, pitch and spectrograms are computed once; each step is a discriminator and a generator update, float32.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=20, batch_size_default=4, grad_accum_default=1, auto_download_default=True),
        ),
        "rvc_data": policy(
            node_type="rvc_data", title="RVC Voice Clips",
            description="Clean singing of the target voice; clips are cut at silences into 3.7 s pieces as upstream's preprocess does.",
            role="data_policy", canvas_key="rvc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["f0_method", "slice_seconds"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "f0_method", "label": "Pitch Extractor", "kind": "select", "section": "Features", "default": "harvest", "options": list(F0_METHODS)},
                {"key": "slice_seconds", "label": "Piece Length (s)", "kind": "number", "section": "Features", "default": SLICE_SECONDS},
            ],
        ),
        "rvc_source": policy(
            node_type="rvc_source", title="RVC Source and Voice",
            description="The recording to convert, the adapter voice to convert it into, and upstream's retrieval and protection settings.",
            role="prompt_policy", canvas_key="rvc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "speaker", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "speaker", "label": "Adapter Voice", "kind": "string", "section": "Target", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
                {"key": "index_rate", "label": "Retrieval Rate", "kind": "number", "section": "Retrieval", "default": 0.75},
                {"key": "protect", "label": "Protect Unvoiced (0.5 = off)", "kind": "number", "section": "Retrieval", "default": 0.33},
                {"key": "rms_mix_rate", "label": "Output Envelope Rate (1 = off)", "kind": "number", "section": "Output", "default": 1.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="RVC Trainer",
            description="Upstream's objective: LSGAN + feature matching + 45 x mel + KL; generator and discriminator trained whole, then a faiss index per voice.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "source", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["rvc_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["rvc_source"], "source")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    source = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["rvc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "f0_method": str(data.get("f0_method", "harvest")),
        "slice_seconds": float(data.get("slice_seconds", SLICE_SECONDS)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
        "index_rate": float(source.get("index_rate", 0.75)),
        "protect": float(source.get("protect", 0.33)),
        "rms_mix_rate": float(source.get("rms_mix_rate", 1.0)),
    }
