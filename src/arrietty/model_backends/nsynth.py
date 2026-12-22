from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.nsynth import VARIANTS, validate_nsynth_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "nsynth", "NSynth Baseline"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.nsynth", "train_nsynth"),
                    "generate": ("native", "arrietty.training.nsynth", "generate_nsynth")}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_nsynth", "runtime_nsynth", "trainer_nsynth"
OUTPUT_SUFFIX = "node-nsynth"
# This is a complete-model fine-tune, not LoRA.
ADAPTER_TARGETS = "encoder,pitch_embedding,decoder,magnitude"
LORA_OVERRIDES = {"rank": 16, "alpha": 16, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["caption_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "nsynth_data", "nsynth_reconstruction", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": ("Magenta's released spectral NSynth baseline is implemented in PyTorch for full fine-tuning, reference-note "
             "reconstruction, pitch transfer, and latent interpolation. The separate autoregressive WaveNet checkpoint "
             "is unsupported."),
    "terms": ("Apache-2.0 code. The checkpoint has no separate licence file and is conditional under Magenta's "
              "repository-wide Apache-2.0 terms."),
    "non_commercial": False,
}
RUNTIME_FLAGS = {"gradient_checkpointing": False, "num_workers": False, "unsupported": {"precision"}}
_TRAINING_PORTS = (("data", "data"),)
_INFERENCE_PORTS = _TRAINING_PORTS + (("prompt", "prompt"),)


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(node_type=MODEL_NODE_TYPE, title="NSynth Baseline Model",
            description="Magenta's spectral, pitch-conditioned NSynth autoencoder.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model",
                 "default": VARIANTS[0], "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults["nsynth_checkpoints"]},
                {"key": "vendor_repo", "label": "Vendored Source", "kind": "path", "section": "Paths",
                 "default": defaults["nsynth_vendor"]},
            ]),
        RUNTIME_NODE_TYPE: runtime_node_spec(node_type=RUNTIME_NODE_TYPE, title="NSynth Runtime",
            description="Full-model fp32 fine-tuning of four-second, 16 kHz note spectrograms.", backend=BACKEND,
            canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1, grad_accum_default=1,
                                          auto_download_default=True)),
        "nsynth_data": policy(node_type="nsynth_data", title="NSynth Notes",
            description="Mono instrument notes with an integer MIDI pitch; audio is normalized to four seconds at 16 kHz.",
            role="data_policy", canvas_key="nsynth_data", output_key="data", output_label="notes", output_kind="data",
            summary_fields=["audio_column", "pitch_column"], fields=[
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Manifest", "default": "audio_path"},
                {"key": "pitch_column", "label": "Pitch Column", "kind": "string", "section": "Manifest", "default": "pitch"},
                {"key": "restore_optimizer", "label": "Continue Released Optimiser", "kind": "boolean",
                 "section": "Training", "default": True},
            ]),
        "nsynth_reconstruction": policy(node_type="nsynth_reconstruction", title="NSynth Reconstruction",
            description="Encode a reference note, optionally interpolate toward a second, and decode at a target pitch.",
            role="prompt_policy", canvas_key="nsynth_reconstruction", output_key="prompt", output_label="reference",
            output_kind="prompt", summary_fields=["target_pitch", "griffin_lim_iters"], fields=[
                {"key": "source_audio", "label": "Source Audio", "kind": "path", "section": "Reconstruction",
                 "default": "vendor/NSynth/example/bass_synthetic_033-022-050.wav"},
                {"key": "source_audio_end", "label": "Second Source (optional)", "kind": "path", "section": "Reconstruction", "default": ""},
                {"key": "target_pitch", "label": "Target MIDI Pitch", "kind": "integer", "section": "Reconstruction", "default": 22},
                {"key": "interpolation_alpha", "label": "Interpolation Alpha", "kind": "number", "section": "Reconstruction", "default": 0.5},
                {"key": "griffin_lim_iters", "label": "Griffin-Lim Iterations", "kind": "integer", "section": "Reconstruction", "default": 64},
            ]),
        TRAINER_NODE_TYPE: trainer_node_spec(node_type=TRAINER_NODE_TYPE, title="NSynth Baseline Trainer",
            description="Frequency-weighted magnitude MSE with TensorFlow Adam and the released optimiser state.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"],
            extra_inputs=[
                {"key": "data", "label": "notes", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "reference", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ]),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["nsynth_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["nsynth_reconstruction"], "prompt")]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "trainer", "target_port": port}
            for source, port in _TRAINING_PORTS]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [{"source": source, "source_port": port, "target": "inference", "target_port": port}
            for source, port in _INFERENCE_PORTS]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any],
                           optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    data, prompt = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    vendor = model_node.get("params", {}).get("vendor_repo")
    if vendor:
        payload["trainer"]["vendor_repo"] = str(vendor)
    payload["trainer"]["precision"] = "fp32"
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["nsynth"] = {
        "audio_column": str(data.get("audio_column", "audio_path")),
        "pitch_column": str(data.get("pitch_column", "pitch")),
        "restore_optimizer": bool(data.get("restore_optimizer", True)),
        "source_audio": str(prompt.get("source_audio", "") or "") or None,
        "source_audio_end": str(prompt.get("source_audio_end", "") or "") or None,
        "target_pitch": int(prompt.get("target_pitch", 60)),
        "interpolation_alpha": float(prompt.get("interpolation_alpha", 0.5)),
        "griffin_lim_iters": int(prompt.get("griffin_lim_iters", 64)),
    }
