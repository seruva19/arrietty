"""Graph surface for Rule-Guided Music Diffusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.rule_guided_music import validate_rule_guided_music_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "rule_guided_music", "Rule-Guided Music Diffusion"
DIRECT_DATA_ONLY = True  # Separate piano-roll train_csv/test_csv, not dataset.manifest_csv.
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.rule_guided_music", "train_rule_guided_music"),
    "generate": ("native", "arrietty.training.rule_guided_music", "generate_rule_guided_music"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = (
    "model_rule_guided_music", "runtime_rule_guided_music", "trainer_rule_guided_music",
)
OUTPUT_SUFFIX = "node-rule-guided-music"
ADAPTER_TARGETS = "attn.qkv,attn.proj,mlp.fc1,mlp.fc2,adaLN_modulation.1,final_layer.linear,final_layer.adaLN_modulation.1"
LORA_OVERRIDES = {"rank": 8, "alpha": 32, "dropout": 0.0, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "rule_guided_music_data",
                   "rule_guided_music_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": (
        "The pinned DiT/VAE supports LoRA training, adapter reload, and rule-guided MIDI generation. "
        "Musical quality depends on the rules, data, and training configuration."
    ),
    "terms": (
        "Mixed-license source: original Rule-Guided Music contributions and reviewed OpenAI/CompVis "
        "components are MIT; the bundled Meta DiT-derived component is CC BY-NC 4.0. The separate "
        "checkpoint repository metadata declares MIT; dataset terms remain separate."
    ),
    "non_commercial": True,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": set()}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="Rule-Guided Music DiT",
            description="Released 28-block DiTRotary XL/8 symbolic diffusion backbone.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"],
            fields=[
                {"key": "model_variant", "label": "Model", "kind": "select", "section": "Model",
                 "default": "dit-rotary-xl-8", "options": ["dit-rotary-xl-8"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults.get("rule_guided_music_checkpoints", "checkpoints/rule_guided_music")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="Rule-Guided Runtime",
            description="LoRA-only diffusion denoising; rules guide SCG sampling, not training.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=1, batch_size_default=1,
                                          grad_accum_default=1, auto_download_default=False),
        ),
        "rule_guided_music_data": policy(
            node_type="rule_guided_music_data", title="Rule-Guided Piano Rolls",
            description="Pinned source/checkpoints and 3×128 NumPy training arrays of at least 2689 frames, cropped to 2560 frames.",
            role="data_policy", canvas_key="rule_guided_music_data", output_key="data",
            output_label="Symbolic data and assets", output_kind="data",
            summary_fields=["source_dir", "train_csv"],
            fields=[
                {"key": key, "label": label, "kind": "path", "section": "Assets", "default": default}
                for key, label, default in (
                    ("source_dir", "Pinned Source", "vendor/rule-guided-music"),
                    ("vae_checkpoint", "VAE Checkpoint", "checkpoints/rule_guided_music/epoch_14.ckpt"),
                    ("diffusion_checkpoint", "Diffusion Checkpoint", "checkpoints/rule_guided_music/ema_0.9999_1200000.pt"),
                    ("train_csv", "Train CSV", "datasets/rule_guided_music_train.csv"),
                    ("test_csv", "Test CSV", "datasets/rule_guided_music_test.csv"),
                )
            ] + [{"key": "train_steps", "label": "Optimizer Steps", "kind": "integer",
                  "section": "Training", "default": 100}],
        ),
        "rule_guided_music_sampling": policy(
            node_type="rule_guided_music_sampling", title="Rule-Guided SCG",
            description="Explicit non-differentiable target rules and stochastic-control proposal selection.",
            role="prompt_policy", canvas_key="rule_guided_music_sampling", output_key="prompt",
            output_label="SCG rule targets", output_kind="prompt",
            summary_fields=["target_rules_json", "num_candidates"],
            fields=[
                {"key": "target_rules_json", "label": "Target Rules JSON", "kind": "multiline", "section": "Rules",
                 "default": '{"pitch_hist": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}'},
                {"key": "rule_weights_json", "label": "Rule Weights JSON", "kind": "multiline", "section": "Rules", "default": "{}"},
                {"key": "class_label", "label": "Dataset Class", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "num_candidates", "label": "SCG Proposals", "kind": "integer", "section": "Sampling", "default": 8},
                {"key": "guidance_start", "label": "Guidance Start", "kind": "integer", "section": "Schedule", "default": 750},
                {"key": "guidance_end", "label": "Guidance End", "kind": "integer", "section": "Schedule", "default": 0},
                {"key": "guidance_interval", "label": "Guidance Interval", "kind": "integer", "section": "Schedule", "default": 1},
                {"key": "scale_factor", "label": "Latent Scale", "kind": "number", "section": "Sampling", "default": 1.2465},
                {"key": "adapter_path", "label": "Adapter", "kind": "path", "section": "Sampling", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="Rule-Guided Trainer", backend=BACKEND,
            description="Frozen-base LoRA with the released diffusion denoising objective.",
            canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], include_dataset=False,
            extra_inputs=[
                {"key": "data", "label": "Symbolic data and assets", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "SCG rule targets", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["rule_guided_music_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["rule_guided_music_sampling"], "prompt")]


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
    data, sample = params(optional_inputs.get("data")), params(optional_inputs.get("prompt"))
    payload["lora"]["target_modules"] = ADAPTER_TARGETS
    payload["rule_guided_music"] = {
        **{key: str(data.get(key, "") or "") or None for key in
           ("source_dir", "vae_checkpoint", "diffusion_checkpoint", "train_csv", "test_csv")},
        "train_steps": int(data.get("train_steps", 100)),
        **{key: sample.get(key, default) for key, default in (
            ("target_rules_json", '{"pitch_hist": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}'),
            ("rule_weights_json", "{}"), ("class_label", 1), ("num_outputs", 1),
            ("num_candidates", 8), ("guidance_start", 750), ("guidance_end", 0),
            ("guidance_interval", 1), ("scale_factor", 1.2465), ("adapter_path", None),
        )},
    }
