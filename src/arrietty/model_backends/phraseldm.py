"""PhraseLDM gated symbolic full-song backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.configs.phraseldm import VARIANTS, validate_phraseldm_config as CONFIG_VALIDATOR  # noqa: F401
from arrietty.graph_backend_helpers import params
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload

BACKEND, GRAPH_NAME = "phraseldm", "PhraseLDM"
RUNTIME_CONTRACT = {
    "train": ("native", "arrietty.training.phraseldm", "train_phraseldm"),
    "generate": ("native", "arrietty.training.phraseldm", "generate_phraseldm"),
}
MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, TRAINER_NODE_TYPE = "model_phraseldm", "runtime_phraseldm", "trainer_phraseldm"
OUTPUT_SUFFIX = "node-phraseldm"
ADAPTER_TARGETS = "to_q,to_k,to_v,to_out.0"
LORA_OVERRIDES = {"rank": 8, "alpha": 32, "dropout": 0.05, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
DATASET_SOURCE_HIDDEN_FIELDS = ["audio_path_column"]
NODE_TYPE_ORDER = [MODEL_NODE_TYPE, RUNTIME_NODE_TYPE, "phraseldm_data", "phraseldm_sampling", TRAINER_NODE_TYPE]
READINESS = {
    "support": "implemented",
    "note": "Supply PhraseVAE, PhraseLDM, tokenizer assets, and source locally after checking their terms. The official source is Apache-2.0, but the official LongshenOu model and tokenizer repositories currently publish no license metadata, so automatic weight download fails before network access rather than assuming redistribution or use terms.",
    "terms": "Source Apache-2.0; separately hosted VAE/LDM/tokenizer weight terms are unspecified.",
    "non_commercial": False,
}
RUNTIME_FLAGS = {"num_workers": False, "unsupported": set()}


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    policy = lambda **kw: policy_node_spec(backend=BACKEND, **kw)  # noqa: E731
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="PhraseLDM Model",
            description="Phrase-level latent DiT and PhraseVAE, with user-supplied local assets only.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE,
            summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Conditioning", "kind": "select", "section": "Model",
                 "default": "uncond", "options": list(VARIANTS)},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths",
                 "default": defaults.get("phraseldm_checkpoints", "checkpoints/phraseldm")},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="PhraseLDM Runtime",
            description="Native epsilon-prediction LoRA over the upstream DiT architecture.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=runtime_profile_fields(epochs_default=3, batch_size_default=1,
                                          grad_accum_default=4, auto_download_default=False),
        ),
        "phraseldm_data": policy(
            node_type="phraseldm_data", title="PhraseLDM Latents",
            description="Phrase-segmented, key-normalized MIDI or precomputed 64-D phrase latents, with local model assets.",
            role="data_policy", canvas_key="phraseldm_data", output_key="data",
            output_label="phrase latents", output_kind="data",
            summary_fields=["source_dir", "model_dir", "midi_column", "latent_column"], fields=[
                {"key": "source_dir", "label": "Upstream Source", "kind": "path", "section": "Assets", "default": "vendor/PhraseLDM_code"},
                {"key": "model_dir", "label": "Local LDM", "kind": "path", "section": "Assets", "default": "checkpoints/phraseldm/phrase-ldm-uncond"},
                {"key": "vae_dir", "label": "Local PhraseVAE", "kind": "path", "section": "Assets", "default": "checkpoints/phraseldm/phrase-vae"},
                {"key": "tokenizer_dir", "label": "Local Tokenizer", "kind": "path", "section": "Assets", "default": "checkpoints/phraseldm/phrase-vae-tokenizer"},
                {"key": "latent_column", "label": "Latent Column", "kind": "string", "section": "Manifest", "default": "latent_path"},
                {"key": "midi_column", "label": "MIDI Column", "kind": "string", "section": "Manifest", "default": "midi_path"},
                {"key": "midi_key_normalized", "label": "MIDI Is C/A-minor Normalized", "kind": "boolean", "section": "Manifest", "default": False},
                {"key": "latent_scale", "label": "VAE Latent Std", "kind": "number", "section": "Training", "default": 0.7590118646621704},
            ],
        ),
        "phraseldm_sampling": policy(
            node_type="phraseldm_sampling", title="PhraseLDM Generation",
            description="Unconditional generation or released length conditioning; section control is unsupported because its token map is not reproducible.",
            role="prompt_policy", canvas_key="phraseldm_sampling", output_key="prompt",
            output_label="generation controls", output_kind="prompt",
            summary_fields=["bars", "inference_steps"], fields=[
                {"key": "bars", "label": "Bars", "kind": "integer", "section": "Structure", "default": 64},
                {"key": "inference_steps", "label": "Diffusion Steps", "kind": "integer", "section": "Sampling", "default": 1000},
                {"key": "num_outputs", "label": "Outputs", "kind": "integer", "section": "Sampling", "default": 1},
                {"key": "soundfont_path", "label": "SoundFont", "kind": "path", "section": "Output", "default": ""},
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="PhraseLDM LoRA Trainer",
            description="Frozen-base attention LoRA on precomputed phrase latents.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE,
            runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "data", "label": "phrase latents", "kind": "data", "required": True,
                 "allowed_source_roles": ["data_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "prompt", "label": "generation controls", "kind": "prompt", "required": False,
                 "allowed_source_roles": ["prompt_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(defs: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [node_payload(defs["phraseldm_data"], "data")]


def build_inference_extra_nodes(defs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    return build_template_extra_nodes(defs, root) + [node_payload(defs["phraseldm_sampling"], "prompt")]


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
    payload["phraseldm"] = {
        "source_dir": str(data.get("source_dir", "") or "") or None,
        "model_dir": str(data.get("model_dir", "") or "") or None,
        "vae_dir": str(data.get("vae_dir", "") or "") or None,
        "tokenizer_dir": str(data.get("tokenizer_dir", "") or "") or None,
        "latent_column": str(data.get("latent_column", "latent_path")),
        "midi_column": str(data.get("midi_column", "midi_path")),
        "midi_key_normalized": bool(data.get("midi_key_normalized", False)),
        "latent_scale": float(data.get("latent_scale", 0.7590118646621704)),
        "bars": int(sample.get("bars", 64)),
        "section_string": str(sample.get("section_string", "") or ""),
        "inference_steps": int(sample.get("inference_steps", 1000)),
        "num_outputs": int(sample.get("num_outputs", 1)),
        "soundfont_path": str(sample.get("soundfont_path", "") or "") or None,
    }
