from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musecoco import (  # noqa: F401
    BARS,
    GENRES,
    INSTRUMENTS,
    KEYS,
    POSITION_CONVENTIONS,
    RHYTHM_INTENSITIES,
    TEMPOS,
    TIME_SIGNATURES,
    VARIANTS,
    validate_musecoco_config as CONFIG_VALIDATOR,
)
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "musecoco", "MuseCoco"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musecoco", "train_musecoco_lora"),
    "generate": ("native", "arrietty.training.musecoco", "generate_musecoco"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musecoco", "runtime_musecoco", "trainer_musecoco"
OUTPUT_SUFFIX = "node-musecoco"
# PEFT LoRA on the linear attention's projections in all 24 layers of the attribute-to-music transformer
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,out_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musecoco_data", "musecoco_attributes", "musecoco_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Text to multitrack MIDI through musical attributes: a BERT-large classifier reads an English description as 60 "
        "attribute labels (instruments, genre, tempo, meter, key, bars, ...), which a 1.2 B linear-attention transformer "
        "turns into REMIGEN2 tokens decoded to MIDI; attributes can also be set directly. Both models run without fairseq "
        "or fast-transformers, restated and matched to upstream's own code. Training LoRA-adapts the music transformer on "
        "MIDI files described by upstream's attribute extractor; the classifier is not trained."
    ),
    "terms": (
        "Weights: Apache-2.0 only as the licence tag on both Hugging Face model cards - neither repository has a licence "
        "file; the paper's training MIDI sources (Lakh MIDI, MetaMIDI and others) may be unlicensed. Code: MIT (microsoft/muzic)."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("attributes", "prompt"),)


def _select(key: str, label: str, options: tuple[str, ...], *, default: str = "") -> dict[str, Any]:
    return {"key": key, "label": label, "kind": "select", "section": "Attributes", "default": default, "options": ["", *options]}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MuseCoco Model",
            description="MuseCoco (Microsoft Muzic): BERT-large text-to-attribute classifier and 1.2 B attribute-to-music transformer.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["musecoco_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["musecoco_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MuseCoco Runtime",
            description="MIDI is cut and described once; which attributes each piece gives is drawn again every epoch.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=4, batch_size_default=2, grad_accum_default=1, auto_download_default=True),
        ),
        "musecoco_data": policy(
            node_type="musecoco_data", title="MuseCoco MIDI Songs",
            description="MIDI files; upstream's extractor cuts them into pieces of up to 16 bars and reads 15 attributes from each.",
            role="data_policy", canvas_key="musecoco_data", output_key="data", output_label="songs", output_kind="data",
            summary_fields=["midi_column"],
            fields=[{"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"}],
        ),
        "musecoco_attributes": policy(
            node_type="musecoco_attributes", title="MuseCoco Description and Attributes",
            description="An English description read by the classifier; attributes named here override what it reads.",
            role="prompt_policy", canvas_key="musecoco_attributes", output_key="prompt", output_label="attributes", output_kind="prompt",
            summary_fields=["prompt", "instruments", "tempo"],
            fields=[
                {"key": "prompt", "label": "Description", "kind": "text", "section": "Description", "default": "A gentle piano waltz."},
                {"key": "instruments", "label": f"Instruments (comma-separated: {', '.join(INSTRUMENTS)})", "kind": "string", "section": "Attributes", "default": "piano"},
                {"key": "genres", "label": "Genres (comma-separated)", "kind": "string", "section": "Attributes", "default": ""},
                _select("tempo", "Tempo", TEMPOS, default="moderate"),
                _select("time_signature", "Time Signature", TIME_SIGNATURES, default="3/4"),
                _select("key", "Mode", KEYS),
                _select("bars", "Bars", BARS),
                _select("rhythm_intensity", "Rhythm Intensity", RHYTHM_INTENSITIES),
                {"key": "num_samples", "label": "Samples", "kind": "integer", "section": "Output", "default": 1},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        "musecoco_sampling": policy(
            node_type="musecoco_sampling", title="MuseCoco Sampler",
            description="Top-k 15 at temperature 1.0, between 512 and 2,560 tokens, as upstream's generation script samples.",
            role="sampler_policy", canvas_key="musecoco_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["top_k", "temperature"],
            fields=[
                {"key": "top_k", "label": "Top-k", "kind": "integer", "section": "Sampling", "default": 15},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Sampling", "default": 1.0},
                {"key": "min_length", "label": "Minimum Tokens", "kind": "integer", "section": "Sampling", "default": 512},
                {"key": "max_length", "label": "Maximum Tokens", "kind": "integer", "section": "Sampling", "default": 2560},
                {"key": "positions", "label": "Position Convention", "kind": "select", "section": "Sampling",
                 "default": POSITION_CONVENTIONS[0], "options": list(POSITION_CONVENTIONS)},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MuseCoco LoRA Trainer",
            description="The attribute-to-music transformer's own cross-entropy on the music after a drawn attribute prefix.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "songs", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "attributes", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["musecoco_data"], "data"), node_payload(defs["musecoco_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["musecoco_attributes"], "attributes")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    attributes = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    text = lambda source, key: str(source.get(key, "") or "")  # noqa: E731
    payload["musecoco"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "prompt": text(attributes, "prompt"),
        "instruments": text(attributes, "instruments"),
        "genres": text(attributes, "genres"),
        "tempo": text(attributes, "tempo"),
        "time_signature": text(attributes, "time_signature"),
        "key": text(attributes, "key"),
        "bars": text(attributes, "bars"),
        "rhythm_intensity": text(attributes, "rhythm_intensity"),
        "num_samples": int(attributes.get("num_samples", 1) or 1),
        "top_k": int(sampler.get("top_k", 15)),
        "temperature": float(sampler.get("temperature", 1.0)),
        "min_length": int(sampler.get("min_length", 512)),
        "max_length": int(sampler.get("max_length", 2560)),
        "positions": str(sampler.get("positions", POSITION_CONVENTIONS[0]) or POSITION_CONVENTIONS[0]),
        "soundfont_path": text(attributes, "soundfont_path") or None,
    }
