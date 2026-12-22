from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.yingmusic_singer import LRC_ALIGN_MODES, VARIANTS, validate_yingmusic_singer_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "yingmusic_singer", "YingMusic-Singer-Plus"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.yingmusic_singer", "train_yingmusic_singer"),
    "generate": ("native", "arrietty.training.yingmusic_singer", "generate_yingmusic_singer"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_yingmusic_singer", "runtime_yingmusic_singer", "trainer_yingmusic_singer"
OUTPUT_SUFFIX = "node-yingmusic-singer"
# PEFT LoRA on the DiT's attention projections (22 blocks, 1024 wide); names as `models/modules.py` declares them.
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
_DIT_LINEARS = {"to_q", "to_k", "to_v", "to_out.0", "ff.ff.0.0", "ff.ff.2"}
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
CLIP_WINDOW_OVERRIDES = {"max_duration": 30}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "yingmusic_singer_data", "yingmusic_singer_song", "yingmusic_singer_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Sings new lyrics, Chinese or English, to the melody of a sung recording in a reference singer's timbre, at 44.1 kHz "
        "stereo: a flow-matching DiT over Stable Audio 2 VAE latents, guided by SOME's melody encoder, with no note or phone "
        "annotation. Training rows are solo vocal recordings with lyric lines and line onsets; the DiT is adapted with LoRA. "
        "Output keeps the melody recording's length, and transposing the melody moves the sung pitch with it. The lyric "
        "front end uses the packaged eSpeak NG dependency."
    ),
    "terms": "CC BY 4.0 code and weights (ASLP-lab); the Stable Audio 2 VAE weights and code stay under the Stability AI Community License.",
}
RUNTIME_FLAGS = {"num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("song", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="YingMusic-Singer-Plus Model",
            description="ASLP-lab's melody-guided singing synthesis: 22-layer flow-matching DiT, Stable Audio 2 VAE and SOME melody encoder.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["yingmusic_singer_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["yingmusic_singer_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="YingMusic-Singer-Plus Runtime",
            description="Latents, lyric tokens and melody latents are computed once per clip; every epoch visits every clip.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=4, grad_accum_default=1, auto_download_default=True),
        ),
        "yingmusic_singer_data": policy(
            node_type="yingmusic_singer_data", title="YingMusic-Singer Vocal Clips",
            description="2-30 s solo singing with its lyric lines, separated by a vertical bar, and each line's onset in seconds.",
            role="data_policy", canvas_key="yingmusic_singer_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["lyrics_column", "line_starts_column"],
            fields=[
                {"key": "engine", "label": "Engine", "kind": "select", "section": "Runtime",
                 "default": "native", "options": ["native", "cpu"]},
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Manifest", "default": "lyrics"},
                {"key": "line_starts_column", "label": "Line Onsets Column", "kind": "string", "section": "Manifest", "default": "line_starts"},
                {"key": "cka_weight", "label": "CKA Melody Loss Weight", "kind": "number", "section": "Objective", "default": 0.01},
                {"key": "condition_dropout", "label": "Condition Dropout (CFG)", "kind": "boolean", "section": "Objective", "default": True},
            ],
        ),
        "yingmusic_singer_song": policy(
            node_type="yingmusic_singer_song", title="YingMusic-Singer Melody, Lyrics and Voice",
            description="The sung recording whose melody to keep, the lyrics to sing to it, and the singer whose timbre to use.",
            role="prompt_policy", canvas_key="yingmusic_singer_song", output_key="prompt", output_label="song", output_kind="prompt",
            summary_fields=["melody_path", "target_text"],
            fields=[
                {"key": "melody_path", "label": "Melody Recording", "kind": "path", "section": "Melody", "default": ""},
                {"key": "target_text", "label": "Lyrics to Sing (lines separated by a vertical bar)", "kind": "string", "section": "Melody", "default": ""},
                {"key": "reference_path", "label": "Timbre Reference (empty: the melody recording)", "kind": "path", "section": "Voice", "default": ""},
                {"key": "reference_text", "label": "Lyrics Sung in the Reference", "kind": "string", "section": "Voice", "default": ""},
            ],
        ),
        "yingmusic_singer_sampling": policy(
            node_type="yingmusic_singer_sampling", title="YingMusic-Singer Sampler",
            description="Upstream's Euler sampler with classifier-free guidance and time shift; optional transposition of the melody.",
            role="sampler_policy", canvas_key="yingmusic_singer_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["nfe_steps", "cfg_strength", "melody_pitch_shift"],
            fields=[
                {"key": "nfe_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 32},
                {"key": "cfg_strength", "label": "CFG Strength", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "t_shift", "label": "Time Shift", "kind": "number", "section": "Sampling", "default": 0.5},
                {"key": "reference_silence", "label": "Silence After Reference (s)", "kind": "number", "section": "Sampling", "default": 0.5},
                {"key": "lrc_align_mode", "label": "Lyric Placement", "kind": "select", "section": "Sampling", "default": LRC_ALIGN_MODES[0], "options": list(LRC_ALIGN_MODES)},
                {"key": "melody_pitch_shift", "label": "Melody Transposition (semitones)", "kind": "integer", "section": "Sampling", "default": 0},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="YingMusic-Singer-Plus LoRA Trainer",
            description="Flow matching on a 70-100 % target span with upstream's condition dropouts and the CKA melody term; LoRA on the DiT.",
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
    return [node_payload(defs["yingmusic_singer_data"], "data"), node_payload(defs["yingmusic_singer_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["yingmusic_singer_song"], "song")]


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
    payload["yingmusic_singer"] = {
        "engine": data.get("engine", "native"),
        "audio_column": str(data.get("audio_column", "audio_path")),
        "lyrics_column": str(data.get("lyrics_column", "lyrics")),
        "line_starts_column": str(data.get("line_starts_column", "line_starts")),
        "cka_weight": float(data.get("cka_weight", 0.01)),
        "condition_dropout": bool(data.get("condition_dropout", True)),
        "melody_path": str(song.get("melody_path", "") or "") or None,
        "target_text": str(song.get("target_text", "") or ""),
        "reference_path": str(song.get("reference_path", "") or "") or None,
        "reference_text": str(song.get("reference_text", "") or ""),
        "nfe_steps": int(sampler.get("nfe_steps", 32)),
        "cfg_strength": float(sampler.get("cfg_strength", 3.0)),
        "t_shift": float(sampler.get("t_shift", 0.5)),
        "reference_silence": float(sampler.get("reference_silence", 0.5)),
        "lrc_align_mode": str(sampler.get("lrc_align_mode", "sentence_level")),
        "melody_pitch_shift": int(sampler.get("melody_pitch_shift", 0)),
    }
