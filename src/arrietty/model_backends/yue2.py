from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param, split_list as _split_list
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload
from arrietty.score_backends import resolve_score_source as _resolve_score_source, score_field as _score_field
from arrietty.graph_backend_helpers import params as _score_params

BACKEND = "yue2"
GRAPH_NAME = "YuE2"
RUNTIME_CONTRACT = {"train": ("native", "arrietty.training.yue2", "train_yue2_lora"), "generate": ("native", "arrietty.training.yue2", "generate_yue2")}
MODEL_NODE_TYPE = "model_yue2"
TRAINER_NODE_TYPE = "trainer_yue2"
RUNTIME_NODE_TYPE = "runtime_yue2"
OUTPUT_SUFFIX = "node-yue2"
CLIP_WINDOW_OVERRIDES = {"max_duration": 60}
ADAPTER_TARGETS = "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"
LORA_OVERRIDES = {"rank": 16, "alpha": 32, "target_modules": ADAPTER_TARGETS}
CHECKPOINT_OVERRIDES = {"save_every": 1}
SAMPLE_OVERRIDES = {"sample_every_n_epochs": 1, "sample_subdir": "samples"}
NODE_TYPE_ORDER = [
    MODEL_NODE_TYPE,
    RUNTIME_NODE_TYPE,
    "yue2_conditioning",
    "yue2_training",
    "yue2_adapter_pair",
    "yue2_sampling",
    TRAINER_NODE_TYPE,
]
REALAUDIO_OPTIONS = ["none", "mothersuperior-v4", "mothersuperior-v9"]
OPTIMIZATION_CAPABILITIES = {
    "frozen_int8": True,
    "frozen_nf4": True,
    "frozen_quantization_modes": ("train", "generate"),
    "gradient_checkpointing": True,
    "phase_cpu_offload_modes": ("generate",),
    "transformer_block_swap_modes": ("train",),
}


def _runtime_fields() -> list[dict[str, Any]]:
    fields = runtime_profile_fields(
        epochs_default=5, batch_size_default=1, grad_accum_default=8,
        include_memory=False, auto_download_default=True,
    )
    precision = next(field for field in fields if field["key"] == "precision")
    precision["options"] = ["bf16", "fp32"]
    return fields


def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        MODEL_NODE_TYPE: model_node_spec(
            node_type=MODEL_NODE_TYPE, title="YuE2 Model", description="YuE2 3B AR/NAR song model and acoustic VAE.",
            backend=BACKEND, canvas_key=MODEL_NODE_TYPE, summary_fields=["model_variant", "checkpoints_dir"], fields=[
                {"key": "model_variant", "label": "Model", "kind": "select", "section": "Model", "default": "YuE2-3B", "options": ["YuE2-3B"]},
                {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults["yue2_checkpoints"]},
                {"key": "vendor_repo", "label": "YuE2 Source", "kind": "path", "section": "Paths", "default": defaults["yue2_vendor"]},
                {"key": "vae_model", "label": "VAE Model", "kind": "string", "section": "Model", "default": "m-a-p/YuE2-Vae"},
                {"key": "cache_dir", "label": "Model Download Cache", "kind": "path", "section": "Paths", "default": defaults["yue2_cache"]},
                {"key": "nar_companion", "label": "NAR Companion Adapter", "kind": "select", "section": "Real Audio",
                 "default": "none", "options": REALAUDIO_OPTIONS,
                 "help": "Community rank-32 NAR LoRA (CC BY-NC 4.0) merged into the acoustic branch for training and generation."},
            ],
        ),
        RUNTIME_NODE_TYPE: runtime_node_spec(
            node_type=RUNTIME_NODE_TYPE, title="YuE2 Runtime", description="Execution policy for YuE2 LoRA training and synthesis.",
            backend=BACKEND, canvas_key=RUNTIME_NODE_TYPE,
            fields=_runtime_fields(),
        ),
        "yue2_conditioning": policy_node_spec(
            node_type="yue2_conditioning", title="YuE2 Conditioning", description="Manifest mappings for text, audio, cached tokens, latents, and ABC score.",
            backend=BACKEND, role="tags_policy", canvas_key="yue2_conditioning", output_key="tags", output_label="conditioning", output_kind="tags",
            summary_fields=["caption_column", "lyrics_column", "semantic_tokens_column"], fields=[
                {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Text", "default": "caption"},
                {"key": "lyrics_column", "label": "Lyrics Column", "kind": "string", "section": "Text", "default": "lyrics"},
                {"key": "audio_column", "label": "Audio Column", "kind": "string", "section": "Audio", "default": "audio_path"},
                {"key": "semantic_tokens_column", "label": "Semantic Tokens Column", "kind": "string", "section": "Cached Features", "default": "semantic_tokens_path"},
                {"key": "latents_column", "label": "VAE Latents Column", "kind": "string", "section": "Cached Features", "default": "latents_path"},
                {"key": "abc_column", "label": "ABC Score Column", "kind": "string", "section": "Score", "default": "abc"},
                {"key": "group_column", "label": "Source Group Column", "kind": "string", "section": "Validation", "default": "source_track"},
                {"key": "split_column", "label": "Split Column", "kind": "string", "section": "Validation", "default": "split"},
            ],
        ),
        "yue2_training": policy_node_spec(
            node_type="yue2_training", title="YuE2 Training Objective",
            description=(
                "Choose AR-only semantic planning, NAR-only acoustic timbre, simultaneous joint training, "
                "or sequential paired training that writes separate ar_adapter/ and nar_adapter/ outputs. "
                "Only paired stages use branch rank, alpha, and targets; other modes use their generic LoRA counterparts."
            ),
            backend=BACKEND, role="backend_recipe", canvas_key="yue2_training", output_key="recipe", output_label="training", output_kind="recipe",
            summary_fields=["objective"], fields=[
                {"key": "objective", "label": "Training Mode", "kind": "select", "section": "Training", "default": "acoustic",
                 "options": ["semantic", "acoustic", "joint", "paired"],
                 "help": "semantic trains AR; acoustic trains NAR; joint trains one shared adapter. All three use LoRA Adapter rank/alpha and generic targets (LoRA Adapter or Adapter Targeting). Paired trains AR then NAR using the branch rank/alpha/targets and saves two adapters."},
                {"key": "ar_rank", "label": "AR Rank", "kind": "integer", "section": "AR Planning", "default": 8, "min": 1,
                 "help": "Paired only: AR semantic rank replaces LoRA Adapter rank for the AR stage. Other modes use LoRA Adapter rank."},
                {"key": "ar_alpha", "label": "AR Alpha", "kind": "integer", "section": "AR Planning", "default": 8, "min": 1,
                 "help": "Paired only: AR alpha replaces LoRA Adapter alpha for the AR stage. Other modes use LoRA Adapter alpha."},
                {"key": "ar_learning_rate", "label": "AR Learning Rate", "kind": "number", "section": "AR Planning", "default": 0.0001, "min": 0.0000001,
                 "help": "Paired only: AR phase LoRA learning rate; other modes use the connected Optimizer learning rate."},
                {"key": "ar_steps", "label": "AR Train Steps", "kind": "integer", "section": "AR Planning", "default": 1200, "min": 1,
                 "help": "Paired only: AR phase step budget. Semantic mode uses Maximum Train Steps or runtime epochs."},
                {"key": "ar_target_modules", "label": "AR Target Modules", "kind": "multiline", "section": "AR Planning", "default": ADAPTER_TARGETS,
                 "help": "Paired only: AR phase targets replace generic LoRA Adapter or Adapter Targeting targets. The default covers all seven YuE2 projection families."},
                {"key": "ar_manifest_csv", "label": "AR Manifest Override", "kind": "path", "section": "AR Planning", "default": "",
                 "help": "Paired only: optional track-level manifest for the AR phase. Empty reuses the main Dataset Source manifest."},
                {"key": "nar_rank", "label": "NAR Rank", "kind": "integer", "section": "NAR Timbre", "default": 32, "min": 1,
                 "help": "Paired only: NAR acoustic rank replaces LoRA Adapter rank for the NAR stage. Other modes use LoRA Adapter rank."},
                {"key": "nar_alpha", "label": "NAR Alpha", "kind": "integer", "section": "NAR Timbre", "default": 48, "min": 1,
                 "help": "Paired only: NAR alpha replaces LoRA Adapter alpha for the NAR stage. Other modes use LoRA Adapter alpha."},
                {"key": "nar_learning_rate", "label": "NAR Learning Rate", "kind": "number", "section": "NAR Timbre", "default": 0.0001, "min": 0.0000001,
                 "help": "Paired only: NAR phase LoRA learning rate; other modes use the connected Optimizer learning rate."},
                {"key": "nar_steps", "label": "NAR Train Steps", "kind": "integer", "section": "NAR Timbre", "default": 1200, "min": 1,
                 "help": "Paired only: NAR phase step budget. Acoustic mode uses Maximum Train Steps or runtime epochs."},
                {"key": "nar_target_modules", "label": "NAR Target Modules", "kind": "multiline", "section": "NAR Timbre", "default": ADAPTER_TARGETS,
                 "help": "Paired only: NAR phase targets replace generic LoRA Adapter or Adapter Targeting targets. The default covers all seven YuE2 projection families."},
                {"key": "nar_manifest_csv", "label": "NAR Manifest Override", "kind": "path", "section": "NAR Timbre", "default": "",
                 "help": "Paired only: optional clip-level manifest for the NAR phase. Empty reuses the main Dataset Source manifest."},
                {"key": "cot", "label": "Chain of Thought", "kind": "select", "section": "Training", "default": "off", "options": ["off", "melody", "full"]},
                {"key": "train_on_score", "label": "Train on ABC Score", "kind": "boolean", "section": "Training", "default": False},
                {"key": "ar_loss_weight", "label": "AR Loss Weight", "kind": "number", "section": "Training", "default": 1.0, "min": 0.01, "step": 0.05,
                 "help": "Weight for semantic autoregressive loss (and minted regularizer loss)."},
                {"key": "nar_loss_weight", "label": "NAR Loss Weight", "kind": "number", "section": "Training", "default": 1.0, "min": 0.01, "step": 0.05,
                 "help": "Weight for acoustic flow-matching loss."},
                {"key": "score_dropout", "label": "Score Dropout", "kind": "number", "section": "Training", "default": 0.0, "min": 0, "max": 0.95, "step": 0.05,
                 "help": "Probability of removing the ABC payload while training, improving robustness to missing scores."},
                {"key": "ar_kl_weight", "label": "Base KL Weight", "kind": "number", "section": "Training", "default": 0.2, "min": 0, "step": 0.05,
                 "help": "Joint-training preservation loss against the frozen base model."},
                {"key": "nar_timestep_sampler", "label": "NAR Timestep Sampling", "kind": "select", "section": "Training", "default": "auto", "options": ["auto", "uniform", "sigmoid_normal", "beta"]},
                {"key": "acoustic_window_frames", "label": "Acoustic Window Frames", "kind": "integer", "section": "Memory", "default": 0, "min": 0,
                 "help": "0 selects the objective-tuned window (512 acoustic, 1500 joint)."},
                {"key": "nar_disk_kv_cache", "label": "Disk AR KV Cache", "kind": "boolean", "section": "Memory", "default": False,
                 "help": "NAR-only: persist frozen AR attention keys/values by exact conditioning tokens and model identity; reuses matching windows and reduces live AR memory."},
                {"key": "projection_learning_rate", "label": "Projection Learning Rate", "kind": "number", "section": "Training", "default": 0.00002, "min": 0.0000001},
                {"key": "max_train_steps", "label": "Maximum Train Steps", "kind": "integer", "section": "Training", "default": 0, "min": 0,
                 "help": "Semantic, acoustic, and joint step budget; 0 uses runtime epochs. Paired stages use AR and NAR Train Steps instead."},
                {"key": "save_every_steps", "label": "Save Every Steps", "kind": "integer", "section": "Checkpoints", "default": 0, "min": 0},
                {"key": "max_length", "label": "Maximum Tokens", "kind": "integer", "section": "Training", "default": 4096, "min": 1,
                 "help": "4096 accommodates the automatic 1500-frame joint/paired acoustic window (about 3003 positions plus prompt tokens)."},
                {"key": "gradient_checkpointing", "label": "Gradient Checkpointing", "kind": "boolean", "section": "Memory", "default": True},
                {"key": "semantic_encoder", "label": "Semantic Encoder", "kind": "select", "section": "Real Audio", "default": "none",
                 "options": REALAUDIO_OPTIONS,
                 "help": "Approximate YuE2 tokens for audio rows without token files (MERT-v2 + community head, CC BY-NC 4.0)."},
                {"key": "regularizer_fraction", "label": "Minted Regularizer Fraction", "kind": "number", "section": "Real Audio",
                 "default": 0.0, "min": 0, "max": 0.95, "step": 0.05,
                 "help": "Share of semantic training items drawn from YuE2-generated songs; minted_val loss is logged at checkpoints."},
                {"key": "validation_rows", "label": "Validation Rows", "kind": "integer", "section": "Validation", "default": 0, "min": 0,
                 "help": "Hold out whole source groups; requires the manifest group column."},
                {"key": "validation_fraction", "label": "Validation Fraction", "kind": "number", "section": "Validation", "default": 0.0, "min": 0, "max": 0.95, "step": 0.05},
            ],
        ),
        "yue2_adapter_pair": policy_node_spec(
            node_type="yue2_adapter_pair", title="YuE2 AR + NAR Adapter Pair",
            description=(
                "Select a paired adapter package for generation and tune each branch independently. "
                "Paired training always writes fixed ar_adapter/ and nar_adapter/ members inside every checkpoint/final package."
            ),
            backend=BACKEND, role="adapter_pair_policy", canvas_key="yue2_adapter_pair",
            output_key="adapter_pair", output_label="AR + NAR adapters", output_kind="adapter_pair",
            summary_fields=["generation_mode", "ar_scale", "nar_scale"], fields=[
                {"key": "generation_mode", "label": "Generation Mode", "kind": "select", "section": "Loading", "default": "adapter", "options": ["adapter", "base"],
                 "help": "adapter loads a legacy/bundle checkpoint or explicit branch paths; base ignores adapters for a baseline render."},
                {"key": "bundle_path", "label": "Adapter Bundle", "kind": "path", "section": "Loading", "default": "",
                 "help": "Optional package/checkpoint root. Paired packages contain fixed ar_adapter/ and nar_adapter/ members; a legacy single-adapter path remains supported."},
                {"key": "ar_adapter_path", "label": "AR Adapter Override", "kind": "path", "section": "Loading", "default": "",
                 "help": "Optional explicit AR planning adapter. Overrides the ar_adapter/ member discovered under Adapter Bundle."},
                {"key": "nar_adapter_path", "label": "NAR Adapter Override", "kind": "path", "section": "Loading", "default": "",
                 "help": "Optional explicit NAR timbre adapter. Overrides the nar_adapter/ member discovered under Adapter Bundle."},
                {"key": "ar_scale", "label": "AR Inference Scale", "kind": "number", "section": "Mix", "default": 0.5, "min": 0, "step": 0.05,
                 "help": "Independent influence of the AR planning adapter. Set to 0 to disable AR without changing paths."},
                {"key": "nar_scale", "label": "NAR Inference Scale", "kind": "number", "section": "Mix", "default": 1.0, "min": 0, "step": 0.05,
                 "help": "Independent influence of the NAR timbre adapter. Set to 0 to disable NAR without changing paths."},
            ],
        ),
        "yue2_sampling": policy_node_spec(
            node_type="yue2_sampling", title="YuE2 Sampling", description="AR token sampling and acoustic ODE decoding controls.",
            backend=BACKEND, role="sampler_policy", canvas_key="yue2_sampling", output_key="sampler", output_label="sampler", output_kind="sampler",
            summary_fields=["max_new_tokens", "temperature", "ode_steps"], fields=[
                {"key": "max_new_tokens", "label": "Maximum New Tokens", "kind": "integer", "section": "AR Sampling", "default": 1500},
                {"key": "min_new_tokens", "label": "Minimum New Tokens", "kind": "integer", "section": "AR Sampling", "default": 200},
                {"key": "temperature", "label": "Temperature", "kind": "number", "section": "AR Sampling", "default": 1.0},
                {"key": "top_p", "label": "Top P", "kind": "number", "section": "AR Sampling", "default": 0.95},
                {"key": "top_k", "label": "Top K", "kind": "integer", "section": "AR Sampling", "default": 100},
                {"key": "repetition_penalty", "label": "Repetition Penalty", "kind": "number", "section": "AR Sampling", "default": 1.2},
                {"key": "ode_steps", "label": "ODE Steps", "kind": "integer", "section": "Acoustic Decode", "default": 32},
                {"key": "guidance_scale", "label": "Guidance Scale", "kind": "number", "section": "AR Sampling", "default": 1.01},
                {"key": "cot", "label": "Chain of Thought", "kind": "select", "section": "Conditioning", "default": "off", "options": ["off", "melody", "full"]},
                {"key": "abc", "label": "ABC Score", "kind": "multiline", "section": "Inference", "default": ""},
                _score_field("yue2", section="Inference", label="Score Editor", help="Draw two melodies (Vocal and Ins) and chords instead of typing ABC; a non-empty score is sent as YuE2's native ABC and takes precedence over the text above. Needs Chain of Thought melody or full."),
            ],
        ),
        TRAINER_NODE_TYPE: trainer_node_spec(
            node_type=TRAINER_NODE_TYPE, title="YuE2 Trainer", description="LoRA training across YuE2 semantic and acoustic objectives.",
            backend=BACKEND, canvas_key=TRAINER_NODE_TYPE, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "tags", "label": "conditioning", "kind": "tags", "required": False, "training_only": True, "allowed_source_roles": ["tags_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "recipe", "label": "training", "kind": "recipe", "required": False, "training_only": True, "allowed_source_roles": ["backend_recipe"], "allowed_source_backends": [BACKEND]},
                {"key": "adapter_pair", "label": "AR + NAR adapters", "kind": "adapter_pair", "required": False, "allowed_source_roles": ["adapter_pair_policy"], "allowed_source_backends": [BACKEND]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [BACKEND]},
            ],
        ),
    }


def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    # The training objective owns score conditioning for training and its samples.
    sampler = node_payload(definitions["yue2_sampling"], "sampler", hidden_fields=["cot"])
    return [
        node_payload(definitions["yue2_conditioning"], "tags"),
        node_payload(definitions["yue2_training"], "recipe"),
        node_payload(definitions["yue2_adapter_pair"], "adapter-pair"),
        sampler,
    ]


def build_template_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "tags", "source_port": "tags", "target": "trainer", "target_port": "tags"},
        {"source": "recipe", "source_port": "recipe", "target": "trainer", "target_port": "recipe"},
        {"source": "adapter-pair", "source_port": "adapter_pair", "target": "trainer", "target_port": "adapter_pair"},
        {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"},
    ]


def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
    return [
        node_payload(definitions["yue2_adapter_pair"], "adapter-pair"),
        node_payload(definitions["yue2_sampling"], "sampler"),
    ]


def build_inference_extra_edges() -> list[dict[str, str]]:
    return [
        {"source": "adapter-pair", "source_port": "adapter_pair", "target": "inference", "target_port": "adapter_pair"},
        {"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"},
    ]


def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
    def value(port: str, key: str, default: Any) -> Any:
        return _params(optional_inputs.get(port)).get(key, default)

    trainer = payload.setdefault("trainer", {})
    trainer["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
    trainer["base_model"] = "m-a-p/YuE2-3B"
    recipe_params = _params(optional_inputs.get("recipe"))
    pair_params = _params(optional_inputs.get("adapter_pair"))
    sampler_params = _params(optional_inputs.get("sampler"))
    payload["yue2"] = {
        "vae_model": str(_required_param(model_node, "vae_model")),
        "cache_dir": str(_required_param(model_node, "cache_dir")),
        "nar_companion": str(_params(model_node).get("nar_companion", "none") or "none"),
        "caption_column": str(value("tags", "caption_column", "caption")),
        "lyrics_column": str(value("tags", "lyrics_column", "lyrics")),
        "audio_column": str(value("tags", "audio_column", "audio_path")),
        "semantic_tokens_column": str(value("tags", "semantic_tokens_column", "semantic_tokens_path")),
        "latents_column": str(value("tags", "latents_column", "latents_path")),
        "abc_column": str(value("tags", "abc_column", "abc")),
        "group_column": str(value("tags", "group_column", "source_track")),
        "split_column": str(value("tags", "split_column", "split")),
        "objective": str(value("recipe", "objective", "acoustic")),
        "ar_manifest_csv": str(value("recipe", "ar_manifest_csv", "") or "") or None,
        "nar_manifest_csv": str(value("recipe", "nar_manifest_csv", "") or "") or None,
        "ar_rank": int(value("recipe", "ar_rank", 8)),
        "ar_alpha": int(value("recipe", "ar_alpha", 8)),
        "ar_learning_rate": float(value("recipe", "ar_learning_rate", 0.0001)),
        "ar_steps": int(value("recipe", "ar_steps", 1200)),
        "ar_target_modules": _split_list(value("recipe", "ar_target_modules", ADAPTER_TARGETS)),
        "nar_rank": int(value("recipe", "nar_rank", 32)),
        "nar_alpha": int(value("recipe", "nar_alpha", 48)),
        "nar_learning_rate": float(value("recipe", "nar_learning_rate", 0.0001)),
        "nar_steps": int(value("recipe", "nar_steps", 1200)),
        "nar_target_modules": _split_list(value("recipe", "nar_target_modules", ADAPTER_TARGETS)),
        "ar_scale": float(value("adapter_pair", "ar_scale", 0.5)),
        "nar_scale": float(value("adapter_pair", "nar_scale", 1.0)),
        "cot": str(recipe_params.get("cot", sampler_params.get("cot", "off"))),
        "train_on_score": bool(value("recipe", "train_on_score", False)),
        "ar_loss_weight": float(value("recipe", "ar_loss_weight", 1.0)),
        "nar_loss_weight": float(value("recipe", "nar_loss_weight", 1.0)),
        "score_dropout": float(value("recipe", "score_dropout", 0.0)),
        "ar_kl_weight": float(value("recipe", "ar_kl_weight", 0.2)),
        "nar_timestep_sampler": str(value("recipe", "nar_timestep_sampler", "auto")),
        "acoustic_window_frames": int(value("recipe", "acoustic_window_frames", 0)),
        "nar_disk_kv_cache": bool(value("recipe", "nar_disk_kv_cache", False)),
        "projection_learning_rate": float(value("recipe", "projection_learning_rate", 0.00002)),
        "max_train_steps": int(value("recipe", "max_train_steps", 0)),
        "save_every_steps": int(value("recipe", "save_every_steps", 0)),
        "max_length": int(value("recipe", "max_length", 4096)),
        "gradient_checkpointing": bool(
            value("optimization", "gradient_checkpointing", False)
            or value("runtime", "gradient_checkpointing", False)
            or value("recipe", "gradient_checkpointing", True)
        ),
        "semantic_encoder": str(value("recipe", "semantic_encoder", "none")),
        "regularizer_fraction": float(value("recipe", "regularizer_fraction", 0.0)),
        "validation_rows": int(value("recipe", "validation_rows", 0)),
        "validation_fraction": float(value("recipe", "validation_fraction", 0.0)),
        "max_new_tokens": int(value("sampler", "max_new_tokens", 1500)),
        "min_new_tokens": int(value("sampler", "min_new_tokens", 200)),
        "temperature": float(value("sampler", "temperature", 1.0)),
        "top_p": float(value("sampler", "top_p", 0.95)),
        "top_k": int(value("sampler", "top_k", 100)),
        "repetition_penalty": float(value("sampler", "repetition_penalty", 1.2)),
        "ode_steps": int(value("sampler", "ode_steps", 32)),
        "guidance_scale": float(value("sampler", "guidance_scale", 1.01)),
        "generation_mode": str(value("adapter_pair", "generation_mode", "adapter")),
        "abc": _resolve_score_source(_score_params(optional_inputs.get("sampler")), target="yue2", output_dir=output_dir,
            stem="yue2_sampling", fallback=str(value("sampler", "abc", ""))) or "",
    }
    eval_payload = payload.setdefault("eval", {})
    if payload["yue2"]["generation_mode"] == "base":
        eval_payload.update({"adapter_path": None, "ar_adapter_path": None, "nar_adapter_path": None})
    else:
        bundle_path = str(pair_params.get("bundle_path", "") or "").strip()
        ar_adapter_path = str(pair_params.get("ar_adapter_path", "") or "").strip()
        nar_adapter_path = str(pair_params.get("nar_adapter_path", "") or "").strip()
        if bundle_path:
            eval_payload["adapter_path"] = bundle_path
        if ar_adapter_path:
            eval_payload["ar_adapter_path"] = ar_adapter_path
        if nar_adapter_path:
            eval_payload["nar_adapter_path"] = nar_adapter_path
