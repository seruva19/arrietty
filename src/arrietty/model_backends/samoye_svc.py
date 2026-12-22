from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.samoye_svc import MAX_FRAMES, VARIANTS, validate_samoye_svc_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "samoye_svc", "SaMoye-SVC"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.samoye_svc", "train_samoye_svc"),
    "generate": ("native", "arrietty.training.samoye_svc", "generate_samoye_svc"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_samoye_svc", "runtime_samoye_svc", "trainer_samoye_svc"
OUTPUT_SUFFIX = "node-samoye-svc"
# The generator (speaker encoder included) and discriminator train whole, as in upstream's fine-tune configs.
ADAPTER_TARGETS = "enc_p,enc_q,flow,dec,emb_g,speaker_classifier,spk_encoder_helper"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "samoye_svc_data", "samoye_svc_source", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Zero-shot singing voice conversion with SaMoye-SVC, a whisper-vits-svc model trained on 1700 h: Whisper large-v2 "
        "and HuBERT-Soft content, CREPE pitch and an LSTM speaker embedding of a target recording drive a VITS prior, flow "
        "and BigVGAN-NSF decoder at 32 kHz. Fine-tuning is upstream's own GAN objective on the released generator and "
        "discriminator. The model card's MIT tag is the only statement of terms for the weights."
    ),
    "terms": (
        "MIT per the SaMoye model card tag and SaMoye-Model/LICENSE (PlayVoice); Whisper large-v2, HuBERT-Soft and torchcrepe "
        "MIT. The weights' own provenance is unstated: 1700 h of undocumented training data, and a speaker encoder fine-tuned "
        "from a Mozilla TTS community release that states no licence."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("source", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="SaMoye-SVC Model",
            description="SaMoye-SVC (IJCAI 2025): whisper-vits-svc on 1700 h; Whisper + HuBERT-Soft content, CREPE pitch, 32 kHz BigVGAN-NSF.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["samoye_svc_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["samoye_svc_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="SaMoye-SVC Runtime",
            description="Whisper, HuBERT, CREPE and spectrograms are computed once per clip; each step is a generator and a discriminator update.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=20, batch_size_default=16, grad_accum_default=1, auto_download_default=True),
        ),
        "samoye_svc_data": policy(
            node_type="samoye_svc_data", title="SaMoye-SVC Voice Clips",
            description="Clean singing of the target voice, clips longer than 1.5 s (upstream's sampler drops shorter ones).",
            role="data_policy", canvas_key="samoye_svc_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["max_frames"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "speaker_column", "label": "Speaker Column", "kind": "string", "section": "Manifest", "default": "speaker"},
                {"key": "max_frames", "label": "Training Window (10 ms frames)", "kind": "integer", "section": "Training", "default": MAX_FRAMES},
            ],
        ),
        "samoye_svc_source": policy(
            node_type="samoye_svc_source", title="SaMoye-SVC Source and Target",
            description="The recording to convert, and the target voice: reference recordings, or a voice the adapter was trained on.",
            role="prompt_policy", canvas_key="samoye_svc_source", output_key="prompt", output_label="source", output_kind="prompt",
            summary_fields=["source_path", "reference_path", "key_shift"],
            fields=[
                {"key": "source_path", "label": "Source Recording", "kind": "path", "section": "Source", "default": ""},
                {"key": "reference_path", "label": "Target Reference (file or folder)", "kind": "path", "section": "Target", "default": ""},
                {"key": "speaker", "label": "Adapter Voice", "kind": "string", "section": "Target", "default": ""},
                {"key": "key_shift", "label": "Key Shift (semitones)", "kind": "number", "section": "Pitch", "default": 0.0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="SaMoye-SVC Trainer",
            description="Upstream's objective: LSGAN + feature matching + mel + 9 x STFT + KL + speaker GRL; generator and discriminator trained whole.",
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
    return [node_payload(defs["samoye_svc_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["samoye_svc_source"], "source")]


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
    payload["samoye_svc"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "speaker_column": str(data.get("speaker_column", "speaker")),
        "max_frames": int(data.get("max_frames", MAX_FRAMES)),
        "source_path": str(source.get("source_path", "") or "") or None,
        "reference_path": str(source.get("reference_path", "") or "") or None,
        "speaker": str(source.get("speaker", "") or ""),
        "key_shift": float(source.get("key_shift", 0.0)),
    }
