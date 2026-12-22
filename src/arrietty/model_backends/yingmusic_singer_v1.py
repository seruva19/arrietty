from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.yingmusic_singer_v1 import VARIANTS, validate_yingmusic_singer_v1_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "yingmusic_singer_v1", "YingMusic-Singer"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.yingmusic_singer_v1", "train_yingmusic_singer_v1"),
    "generate": ("native", "arrietty.training.yingmusic_singer_v1", "generate_yingmusic_singer_v1"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_yingmusic_singer_v1", "runtime_yingmusic_singer_v1", "trainer_yingmusic_singer_v1"
OUTPUT_SUFFIX = "node-yingmusic-singer-v1"
# PEFT LoRA on the DiT's self-attention projections (24 Wan blocks, 1024 wide); names as `decoder/modules.py` declares them.
ADAPTER_TARGETS = "self_attn.q,self_attn.k,self_attn.v,self_attn.o"
_DIT_LINEARS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "ffn.0", "ffn.2", "q", "k", "v", "o"}
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "yingmusic_singer_v1_data", "yingmusic_singer_v1_song", "yingmusic_singer_v1_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Sings new lyrics, Chinese or English, to a melody taken from a sung recording or a MIDI file, in a reference singer's "
        "timbre, at 48 kHz stereo: GiantAILab's V1 flow-matching DiT over a 48 kHz VAE, reading MIDI notes that SOME "
        "extracts on voiced frames (pyworld's harvest in place of upstream's RMVPE weights, whose terms are unpublished), with no timestamps or phone annotation. Training rows are solo vocal recordings with their lyrics; the DiT is "
        "adapted with LoRA, and long adaptation measurably weakens melody following (keep it to tens of steps). Output keeps the melody's length, and the pitch shift moves the sung pitch with it. The lyric front "
        "end uses the packaged eSpeak NG dependency. A different model from YingMusic-Singer-Plus."
    ),
    "terms": (
        "Non-commercial: CC BY-NC 4.0 weights (GiantAILab model card; the code README says MIT but ships no licence file), and the "
        "VAE is the one Tencent released with SongBloom, whose licence allows academic use only."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("song", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="YingMusic-Singer Model",
            description="GiantAILab's melody-guided singing synthesis (V1): 24-layer flow-matching DiT, 48 kHz VAE, SOME note extraction on harvest-voiced frames.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["yingmusic_singer_v1_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["yingmusic_singer_v1_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="YingMusic-Singer Runtime",
            description="Latents, phone tokens and notes are computed once per clip; every epoch visits every clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=5, batch_size_default=4, grad_accum_default=1, auto_download_default=True),
        ),
        "yingmusic_singer_v1_data": policy(
            node_type="yingmusic_singer_v1_data", title="YingMusic-Singer Vocal Clips",
            description="2-30 s solo singing with the lyrics sung in it; no timestamps, notes or phone durations.",
            role="data_policy", canvas_key="yingmusic_singer_v1_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["lyrics_column"],
            fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Manifest", "default": "lyrics"},
                {"key": "condition_dropout", "label": "Condition Dropout (CFG)", "kind": "boolean", "section": "Objective", "default": True},
            ],
        ),
        "yingmusic_singer_v1_song": policy(
            node_type="yingmusic_singer_v1_song", title="YingMusic-Singer Melody, Lyrics and Voice",
            description="The melody to sing (a sung recording or a MIDI file), the lyrics, and the reference singer with its lyrics.",
            role="prompt_policy", canvas_key="yingmusic_singer_v1_song", output_key="prompt", output_label="song", output_kind="prompt",
            summary_fields=["melody_path", "target_text"],
            fields=[
                {"key": "melody_path", "label": "Melody (recording or MIDI)", "kind": "path", "section": "Melody", "default": ""},
                {"key": "target_text", "label": "Lyrics to Sing", "kind": "string", "section": "Melody", "default": ""},
                {"key": "reference_path", "label": "Timbre Reference (about 5-7 s)", "kind": "path", "section": "Voice", "default": ""},
                {"key": "reference_text", "label": "Lyrics Sung in the Reference", "kind": "string", "section": "Voice", "default": ""},
            ],
        ),
        "yingmusic_singer_v1_sampling": policy(
            node_type="yingmusic_singer_v1_sampling", title="YingMusic-Singer Sampler",
            description="Upstream's Euler sampler on a cosine schedule with guidance on the lyrics; optional SDE noise and pitch shift.",
            role="sampler_policy", canvas_key="yingmusic_singer_v1_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["nfe_steps", "cfg_strength", "pitch_shift"],
            fields=[
                {"key": "nfe_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 32},
                {"key": "cfg_strength", "label": "CFG Strength", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "sde_strength", "label": "SDE Strength", "kind": "number", "section": "Sampling", "default": 0.0},
                {"key": "pitch_shift", "label": "Pitch Shift (semitones)", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="YingMusic-Singer LoRA Trainer",
            description="Flow matching on a 70-100 % target span with 20 % dropouts of lyrics, prompt and melody; LoRA on the DiT.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "song", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["yingmusic_singer_v1_data"], "data"), node_payload(defs["yingmusic_singer_v1_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["yingmusic_singer_v1_song"], "song")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    song = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    targets = payload.get("lora", {}).get("target_modules")
    names = set(targets if isinstance(targets, list) else str(targets or "").split(","))
    if not names & _DIT_LINEARS:
        payload.setdefault("lora", {})["target_modules"] = ADAPTER_TARGETS
    payload["yingmusic_singer_v1"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "lyrics_column": str(data.get("lyrics_column", "lyrics")),
        "condition_dropout": bool(data.get("condition_dropout", True)),
        "melody_path": str(song.get("melody_path", "") or "") or None,
        "target_text": str(song.get("target_text", "") or ""),
        "reference_path": str(song.get("reference_path", "") or "") or None,
        "reference_text": str(song.get("reference_text", "") or ""),
        "nfe_steps": int(sampler.get("nfe_steps", 32)),
        "cfg_strength": float(sampler.get("cfg_strength", 3.0)),
        "sde_strength": float(sampler.get("sde_strength", 0.0)),
        "pitch_shift": int(sampler.get("pitch_shift", 0)),
    }
