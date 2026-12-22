from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.ming_omni_tts import TASKS, VARIANTS, validate_ming_omni_tts_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "ming_omni_tts", "Ming-omni-tts"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.ming_omni_tts", "train_ming_omni_tts"),
    "generate": ("native", "arrietty.training.ming_omni_tts", "generate_ming_omni_tts"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_ming_omni_tts", "runtime_ming_omni_tts", "trainer_ming_omni_tts"
OUTPUT_SUFFIX = "node-ming-omni-tts"
# PEFT LoRA on the attention of the Qwen2.5 LLM (q/k/v/o_proj) and of the DiT flow head and patch aggregator
# (to_q/to_k/to_v/to_out.0); the audio VAE's Qwen2 backbones are excluded by scope.
ADAPTER_TARGETS = "q_proj,k_proj,v_proj,o_proj,to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "ming_omni_tts_data", "ming_omni_tts_prompt", "ming_omni_tts_sampling", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "Text-to-music (upstream's structured background-music descriptions: genre, mood, instrument, theme, duration) and "
        "text-to-audio from Ming-omni-tts-0.5B: Qwen2.5-0.5B writes continuous 12.5 Hz VAE latents four at a time, a DiT "
        "flow-matching head samples each patch, a stop head ends the piece; 44.1 kHz mono. Instrumental only - no singing. "
        "Upstream's speech tasks are not exposed. Short requested durations may overrun substantially. Decoder samples "
        "are not amplitude-limited, so 16-bit WAV export may clip high-amplitude material. LoRA adapts the LLM, flow "
        "head, and aggregator."
    ),
    "terms": "Apache-2.0 weights (Ming-omni-tts-0.5B model card; Qwen2.5-0.5B base Apache-2.0); MIT code (inclusionAI/Ming-omni-tts).",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": True, "num_workers": False}

_TRAINING_PORTS = (("data", "data"), ("sampling", "sampler"))
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)
_COLUMN_FIELDS = ("audio_column", "caption_column", "genre_column", "mood_column", "instrument_column", "theme_column", "task_column")


def _column_default(key: str) -> str:
    return "audio_path" if key == "audio_column" else key[: -len("_column")]


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Ming-omni-tts Model",
            description="Ming-omni-tts-0.5B: Qwen2.5-0.5B over 12.5 Hz audio latents, DiT flow head, 44.1 kHz VAE.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["ming_omni_tts_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["ming_omni_tts_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Ming-omni-tts Runtime",
            description="Recordings are encoded once by the frozen VAE; a fresh latent is drawn from its posterior every step.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=2, grad_accum_default=1, auto_download_default=True),
        ),
        "ming_omni_tts_data": policy(
            node_type="ming_omni_tts_data", title="Ming-omni-tts Described Recordings",
            description="Music with genre/mood/instrument/theme (upstream's structured form) or a caption; sound with a caption.",
            role="data_policy", canvas_key="ming_omni_tts_data", output_key="data", output_label="clips", output_kind="data",
            summary_fields=["caption_column", "default_task"],
            fields=[{"key": key, "label": key.replace("_", " ").title(), "kind": "string", "section": "Manifest",
                     "default": _column_default(key)} for key in _COLUMN_FIELDS]
            + [{"key": "default_task", "label": "Task When Unmarked", "kind": "select", "section": "Manifest", "default": "music", "options": list(TASKS)},
               {"key": "max_seconds", "label": "Max Seconds per Clip", "kind": "number", "section": "Training", "default": 30.0},
               {"key": "stop_loss_weight", "label": "Stop-Head Loss Weight", "kind": "number", "section": "Training", "default": 1.0}],
        ),
        "ming_omni_tts_prompt": policy(
            node_type="ming_omni_tts_prompt", title="Ming-omni-tts Description",
            description="Music: genre, mood, instrument, theme and duration (Chinese categories as upstream), or a caption. Sound: a caption.",
            role="prompt_policy", canvas_key="ming_omni_tts_prompt", output_key="prompt", output_label="description", output_kind="prompt",
            summary_fields=["task", "instrument", "caption"],
            fields=[
                {"key": "task", "label": "Task", "kind": "select", "section": "Description", "default": "music", "options": list(TASKS)},
                {"key": "genre", "label": "Genre", "kind": "string", "section": "Description", "default": "电子舞曲"},
                {"key": "mood", "label": "Mood", "kind": "string", "section": "Description", "default": "自信 / 坚定"},
                {"key": "instrument", "label": "Instrument", "kind": "string", "section": "Description", "default": "架子鼓"},
                {"key": "theme", "label": "Theme", "kind": "string", "section": "Description", "default": "节日"},
                {"key": "seconds", "label": "Duration (s)", "kind": "number", "section": "Description", "default": 30.0},
                {"key": "caption", "label": "Caption (instead of the fields; required for sound)", "kind": "string", "section": "Description", "default": ""},
            ],
        ),
        "ming_omni_tts_sampling": policy(
            node_type="ming_omni_tts_sampling", title="Ming-omni-tts Sampler",
            description="Upstream's flow sampler; empty values take its per-task defaults (music cfg 2 / sigma 0.25 / temperature 0).",
            role="sampler_policy", canvas_key="ming_omni_tts_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["cfg", "max_steps"],
            fields=[
                {"key": "cfg", "label": "Guidance (empty: task default)", "kind": "string", "section": "Sampling", "default": ""},
                {"key": "sigma", "label": "Sigma (empty: task default)", "kind": "string", "section": "Sampling", "default": ""},
                {"key": "temperature", "label": "Temperature (empty: task default)", "kind": "string", "section": "Sampling", "default": ""},
                {"key": "max_steps", "label": "Max LLM Steps (0.32 s each)", "kind": "integer", "section": "Sampling", "default": 400},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Ming-omni-tts LoRA Trainer",
            description="Upstream's flow-matching loss per patch plus stop-head cross-entropy; LoRA on the LLM, flow head and aggregator.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "clips", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False,
                 "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "description", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["ming_omni_tts_data"], "data"), node_payload(defs["ming_omni_tts_sampling"], "sampling")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["ming_omni_tts_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def _optional_float(value: Any) -> float | None:
    return None if value is None or str(value).strip() == "" else float(value)


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    prompt = params(optional_inputs.get("prompt"))
    sampler = params(optional_inputs.get("sampler"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload.setdefault("lora", {})["target_modules"] = payload.get("lora", {}).get("target_modules") or ADAPTER_TARGETS
    section: dict[str, Any] = {key: str(data.get(key, _column_default(key)) or _column_default(key)) for key in _COLUMN_FIELDS}
    section["default_task"] = str(data.get("default_task", "music") or "music")
    section["max_seconds"] = float(data.get("max_seconds", 30.0))
    section["stop_loss_weight"] = float(data.get("stop_loss_weight", 1.0))
    section.update({key: str(prompt.get(key, "") or "") for key in ("genre", "mood", "instrument", "theme", "caption")})
    section["task"] = str(prompt.get("task", "music") or "music")
    section["seconds"] = float(prompt.get("seconds", 30.0))
    section["max_steps"] = int(sampler.get("max_steps", 400))
    for key in ("cfg", "sigma", "temperature"):
        section[key] = _optional_float(sampler.get(key))
    payload["ming_omni_tts"] = section
