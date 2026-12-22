from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.musicvae import MODES, VARIANTS, validate_musicvae_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "musicvae", "MusicVAE"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.musicvae", "train_musicvae"),
    "generate": ("native", "arrietty.training.musicvae", "generate_musicvae"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_musicvae", "runtime_musicvae", "trainer_musicvae"
OUTPUT_SUFFIX = "node-musicvae"
# The recurrent VAE trains whole, as upstream trains it.
ADAPTER_TARGETS = "enc_fw,enc_bw,mu,sigma,z_to_initial_state,dec,output_projection"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "musicvae_data", "musicvae_prompt", TRAINER_NODE_TYPE]

READINESS = {
    "support": "implemented",
    "note": (
        "MusicVAE handles two-bar melodies and GrooVAE handles two-bar drum grooves. The backend can sample, "
        "re-voice, and interpolate MIDI phrases, and supports adapter save/reload plus MIDI and audio generation."
    ),
    "terms": (
        "Apache-2.0 code (magenta/magenta). The checkpoints ship without a licence file of their own; only the "
        "repository-wide Apache-2.0 licence and README cover them. GrooVAE was trained on the CC BY 4.0 Groove MIDI Dataset."
    ),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}

_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731 - matches sibling backends
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="MusicVAE Model",
            description="Magenta MusicVAE: 2-bar melodies (cat-mel_2bar_big) or GrooVAE 2-bar drum humanization.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["musicvae_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["musicvae_vendor"]},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="MusicVAE Runtime",
            description="MIDI files are converted to 2-bar windows once; batches are drawn from a reshuffled stream. Always fp32.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=10, batch_size_default=64, grad_accum_default=1, auto_download_default=True),
        ),
        "musicvae_data": policy(
            node_type="musicvae_data", title="MusicVAE MIDI Phrases",
            description="MIDI files in 4/4: melodies (programs 0-31) or drum performances, cut into 2-bar windows.",
            role="data_policy", canvas_key="musicvae_data", output_key="data", output_label="phrases", output_kind="data",
            summary_fields=["midi_column"],
            fields=[
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "transpose_augmentation", "label": "Random Transposition (-5..+5, melodies)", "kind": "boolean",
                 "section": "Training", "default": True},
                {"key": "schedule_start_step", "label": "Schedule Start Step (-1 = continue the checkpoint's)", "kind": "integer",
                 "section": "Training", "default": -1},
                {"key": "dropout_placement", "label": "Dropout (release = as the checkpoint was trained)", "kind": "select",
                 "section": "Training", "default": "release", "options": ["release", "code"]},
            ],
        ),
        "musicvae_prompt": policy(
            node_type="musicvae_prompt", title="MusicVAE Generation",
            description="Sample new 2-bar phrases, reconstruct (humanize) a MIDI phrase, or interpolate between two.",
            role="prompt_policy", canvas_key="musicvae_prompt", output_key="prompt", output_label="phrases", output_kind="prompt",
            summary_fields=["mode", "num_outputs"],
            fields=[
                {"key": "mode", "label": "Mode", "kind": "select", "section": "Generation", "default": "sample", "options": list(MODES)},
                {"key": "input_midi", "label": "Input MIDI", "kind": "path", "section": "Generation", "default": ""},
                {"key": "input_midi_end", "label": "Second MIDI (interpolate)", "kind": "path", "section": "Generation", "default": ""},
                {"key": "num_outputs", "label": "Outputs (sample / reconstruct)", "kind": "integer", "section": "Generation", "default": 4},
                {"key": "interpolation_steps", "label": "Interpolation Steps", "kind": "integer", "section": "Generation", "default": 5},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "Generation", "default": 0.5},
                {"key": "soundfont_path", "label": "SoundFont (.sf2, optional)", "kind": "path", "section": "Playback", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="MusicVAE Trainer",
            description="Upstream's objective: reconstruction + annealed KL with free bits, TF1 Adam with decaying lr, clipping.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "phrases", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                # Inference-only: declared here because inference inputs derive from the trainer's.
                {"key": "prompt", "label": "phrases", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["musicvae_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["musicvae_prompt"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "trainer", "target_port": p} for s, p in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": s, "source_port": p, "target": "inference", "target_port": p} for s, p in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data = params(optional_inputs.get("data"))
    prompt = params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["musicvae"] = {
        "midi_column": str(data.get("midi_column", "midi_path")),
        "transpose_augmentation": bool(data.get("transpose_augmentation", True)),
        "schedule_start_step": int(data.get("schedule_start_step", -1)),
        "dropout_placement": str(data.get("dropout_placement", "release") or "release"),
        "mode": str(prompt.get("mode", "sample") or "sample"),
        "input_midi": str(prompt.get("input_midi", "") or "") or None,
        "input_midi_end": str(prompt.get("input_midi_end", "") or "") or None,
        "num_outputs": int(prompt.get("num_outputs", 4)),
        "interpolation_steps": int(prompt.get("interpolation_steps", 5)),
        "temperature": float(prompt.get("temperature", 0.5)),
        "soundfont_path": str(prompt.get("soundfont_path", "") or "") or None,
    }
