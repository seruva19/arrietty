from __future__ import annotations

from dataclasses import fields
from typing import Any

from arrietty.configs.few_shot import FEW_SHOT_PRESETS
from arrietty.configs.music_policies import VOCAL_BACKENDS, MUSIC_POLICIES, FLOW_BACKENDS, DIFFUSION_BACKENDS, VENDOR_BRIDGES, FlowOptions, HostPreparation
from arrietty.configs.training import LoraConfig

from arrietty.graph_node_fields import (
    adapter_targeting_fields,
    checkpoint_fields,
    logging_fields,
)
from arrietty.graph_shared import (
    DEFAULT_NODE_POSITIONS,
    ROLE_ADAPTER_BUILDER,
    ROLE_ADAPTER_QUALITY_POLICY,
    ROLE_ADAPTER_TARGETING,
    ROLE_CHECKPOINT_POLICY,
    ROLE_LOGGING_POLICY,
    ROLE_MODEL_SOURCE,
    ROLE_OPTIMIZER_POLICY,
    ROLE_OUTPUT_POLICY,
    ROLE_RUNTIME_MODIFIER,
    ROLE_RUNTIME_POLICY,
    ROLE_SCHEDULER_POLICY,
    ROLE_TRAINING_SINK,
)


_OPTIONS = {
    "grpo_mode": ["legacy_single_step", "mix_grpo", "tempflow_grpo"],
    "grpo_ode_solver": ["euler", "midpoint"],
    "self_flow_loss_mode": ["cosine", "mse"],
    "preset": ["none", *FEW_SHOT_PRESETS],
    "few_shot_preset": ["none", *FEW_SHOT_PRESETS],
    "loraplus_scope": ["lora_ab", "all_b_factors"],
    "repa_schedule_mode": ["constant", "haste_stop", "cosine_decay"],
    "timestep_sampling": ["uniform", "logit_normal", "mode"],
    "timestep_mode": ["continuous", "discrete"],
    "adapter_kind": ["lora", "dora", "lokr", "loha", "oft", "lora_xs"],
    "init_mode": ["default", "pissa"],
    "block_scope": ["all", "style", "timbre"],
    "ema_mode": ["none", "power", "exp"],
    "optimizer_type": ["adamw", "adafactor", "adamw8bit", "muon", "came", "prodigy"],
    "multilora_merge_method": ["linear", "slerp", "ties", "dare", "svd_orthogonal"],
    "multilora_export_format": ["arrietty", "comfyui_acestep", "kohya_lora"],
    "preference_source": ["hybrid", "auto", "reviews"],
    "lm_preference_algo": ["none", "dpo", "simpo", "orpo", "kto", "tkto"],
    "dit_preference_algo": ["none", "flow_dpo", "mr_flow_dpo", "crpo", "spo", "flow_grpo"],
}
_MUSIC_NODES = {
    "music_flow": ("Music Flow", "Select timestep sampling, loss weights, metrics and projected guidance."),
    "music_preparation": ("Music Dataset Preparation", "Prepare stereo training clips before vendor training."),
    "vocal_options": ("Vocal Training", "Prepare vocal recordings and configure Seed-VC and YingMusic flow losses."),
    "multilora_stack": ("Multi-LoRA Stack", "Compose up to 16 adapters with separate text and flow strengths."),
    "reward_scorer": ("Reward Scorer", "Score audio candidates with DSP and optional neural signals."),
    "preference_rl": ("Preference RL", "Configure token and flow objectives for preference training."),
    "few_shot": ("Few-Shot", "Choose training settings and diagnostics for small datasets."),
}


_LABELS = {
    "grpo_mode": "GRPO mode",
    "grpo_ode_solver": "GRPO ODE solver",
    "lora_pro_enabled": "Enable LoRA-Pro",
    "lora_pro_eps": "LoRA-Pro epsilon",
    "lora_pro_allow_loraplus_compose": "Allow LoRA-Pro with LoRA+",
    "midi_repa_weight": "MIDI-REPA weight",
    "self_flow_t_gap": "Self-Flow timestep gap",
    "vram_budget_gb": "VRAM budget (GB)",
    "freeze_ar_branch": "Freeze autoregressive branch",
    "spectral_delta_w_diagnostics": "Spectral diagnostics for weight changes",
    "multilora_merge_method": "Merge method",
    "multilora_export_path": "Export merged weights",
    "multilora_export_format": "Export format",
    "block_eq_bands": "Model EQ bands (JSON)",
    "timestep_mode": "Timestep mode",
    "num_timestep_buckets": "Timestep buckets",
    "min_snr_gamma": "Min-SNR gamma",
    "reward_components": "Reward components (comma-separated)",
    "eval_reward_components": "Evaluation rewards (comma-separated)",
    "audiobox_chunk_seconds": "Audiobox chunk seconds (0 disables)",
    "allow_circular_eval": "Allow circular evaluation",
    "reward_auto_neural": "Include available neural scorers",
    "preference_rl_enabled": "Enable preference training",
    "lm_preference_algo": "LM objective",
    "dit_preference_algo": "DiT objective",
    "simpo_beta": "SimPO beta",
    "simpo_gamma": "SimPO margin",
    "orpo_lambda": "ORPO lambda",
    "kto_beta": "KTO beta",
    "crpo_beta": "CRPO beta",
    "crpo_sft_weight": "CRPO supervised loss weight",
    "iterative_dpo_enabled": "Enable Iterative Multi-Reward DPO",
    "iterative_dpo_rounds": "Iterative DPO rounds",
    "iterative_dpo_candidates_per_prompt": "Iterative DPO candidates per prompt",
    "iterative_dpo_min_margin": "Iterative DPO minimum margin",
    "dpo_beta": "DPO beta",
    "kl_anchor_weight": "KL anchor weight",
    "commercial_profile": "Commercial license firewall",
    "cache_reference_predictions": "Cache reference predictions",
    "use_rslora": "Use rank-stabilized LoRA",
    "init_mode": "Initialization",
    "block_scope": "B-LoRA block scope",
    "fisher_ppx_enabled": "Enable Fisher PP++ rank allocation",
    "ema_mode": "EMA mode",
    "ema_power": "EMA power",
    "dop_enabled": "Enable output preservation (DOP)",
}


def _field(key, label, default, section):
    field = dict(key=key, label=_LABELS.get(key, label), default=default, section=section)
    if key in _OPTIONS:
        field.update(kind="select", options=_OPTIONS[key])
    elif default is None:
        field.update(kind="path", default="")
    elif isinstance(default, tuple):
        field.update(kind="string", default=", ".join(default))
    elif isinstance(default, bool):
        field.update(kind="boolean")
    else:
        int_keys = {
            "repa_grad_cos_every",
            "num_timestep_buckets",
            "grpo_group_size",
            "grpo_branch_steps",
            "iterative_dpo_rounds",
            "iterative_dpo_candidates_per_prompt",
        }
        field.update(kind="number", step=1 if key in int_keys else 0.01)
    if key == "audiobox_chunk_seconds":
        field["min"] = 0
    elif key == "lora_pro_eps":
        field.update(min=1e-8, step=1e-8)
    elif key == "grpo_branch_steps":
        field["min"] = 1
    return field


def music_policy_ports(backend=None, *, training=True):
    return [{"key": key, "kind": key, "label": title, "required": False,
             "allowed_source_roles": ["conditioning_policy"]} for key, (title, _) in _MUSIC_NODES.items()
            if (key in MUSIC_POLICIES and (key != "few_shot" or training)
                and (key != "vocal_options" or (training and backend in VOCAL_BACKENDS)))
            or (key == "music_flow" and backend in FLOW_BACKENDS | DIFFUSION_BACKENDS)
            or (key == "music_preparation" and training and backend in VENDOR_BRIDGES)]


def _music_nodes():
    for key, policy in dict(MUSIC_POLICIES, music_flow=FlowOptions, music_preparation=HostPreparation).items():
        title, description = _MUSIC_NODES[key]
        controls = [_field("few_shot_preset" if key == "few_shot" and f.name == "preset" else f.name,
                           f.name.replace("_", " ").capitalize(), f.default, title)
                    for f in fields(policy) if f.name != "multilora_slots"]
        if key == "multilora_stack":
            from arrietty.configs.music_policies import MAX_MULTILORA_SLOTS

            for i in range(1, MAX_MULTILORA_SLOTS + 1):
                for name, label, default in (("adapter_path", "Adapter path", None), ("lm_scale", "LM scale", 1.0),
                                             ("dit_scale", "DiT scale", 1.0), ("step_interval_start", "Start", 0.0),
                                             ("step_interval_end", "End", 1.0)):
                    entry = _field(f"slot_{i}_{name}", label, default, f"Adapter {i}")
                    if name in ("lm_scale", "dit_scale"):
                        entry.update(min=-2.0, max=2.0, step=0.05)
                    controls.append(entry)
        yield key, {
            "type": key, "title": title, "description": description, "category": "training",
            "role": "conditioning_policy", "singleton": False, "canvas": DEFAULT_NODE_POSITIONS["lora_adapter"],
            "inputs": [], "outputs": [{"key": key, "kind": key, "label": title}],
            "fields": controls, "summary_fields": [controls[0]["key"]],
        }


def training_node_definitions(defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        **dict(_music_nodes()),
        "lora_adapter": {
            "type": "lora_adapter",
            "title": "LoRA Adapter",
            "category": "training",
            "description": "Trainable adapter shape. Targeting can stay on the adapter or be split into Adapter Targeting.",
            "role": ROLE_ADAPTER_BUILDER,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["lora_adapter"],
            "inputs": [
                {
                    "key": "model",
                    "label": "model",
                    "kind": "model",
                    "allowed_source_roles": [ROLE_MODEL_SOURCE],
                },
            ],
            "outputs": [{"key": "adapter", "label": "adapter", "kind": "adapter"}],
            "summary_fields": ["rank", "alpha", "dropout"],
            "fields": [
                {
                    "key": "rank",
                    "label": "Rank",
                    "kind": "number",
                    "section": "LoRA",
                    "default": 64,
                    "min": 1,
                    "step": 1,
                },
                {
                    "key": "alpha",
                    "label": "Alpha",
                    "kind": "number",
                    "section": "LoRA",
                    "default": 128,
                    "min": 1,
                    "step": 1,
                },
                {
                    "key": "dropout",
                    "label": "Dropout",
                    "kind": "number",
                    "section": "LoRA",
                    "default": 0.1,
                    "min": 0,
                    "max": 1,
                    "step": 0.01,
                },
                *[_field(f.name, f.name.replace("_", " ").capitalize(), f.default, "Native adapters")
                  for f in fields(LoraConfig) if f.name in (
                      "adapter_kind", "use_rslora", "init_mode", "block_scope", "fisher_ppx_enabled",
                      "ema_mode", "ema_power", "dop_enabled", "anchor_alpha",
                      "lora_pro_enabled", "lora_pro_eps", "lora_pro_allow_loraplus_compose",
                  )],
                {"key": "fisher_rank_map", "kind": "multiline", "label": "Fisher rank map (JSON)",
                 "section": "Native adapters", "default": ""},
            ],
        },
        "adapter_targeting": {
            "type": "adapter_targeting",
            "title": "Adapter Targeting",
            "category": "training",
            "description": "Refines a trainable adapter branch with target-module scope and attention coverage before optimization.",
            "role": ROLE_ADAPTER_TARGETING,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["adapter_targeting"],
            "inputs": [{"key": "adapter", "label": "adapter", "kind": "adapter", "allowed_source_roles": [ROLE_ADAPTER_BUILDER]}],
            "outputs": [{"key": "adapter", "label": "adapter", "kind": "adapter"}],
            "summary_fields": ["target_modules", "attention_type"],
            "fields": adapter_targeting_fields("q_proj, k_proj, v_proj, o_proj"),
        },
        "optimizer": {
            "type": "optimizer",
            "title": "Optimizer",
            "category": "training",
            "description": "Choose an optimizer, learning rate and weight decay. Native adapters support separate LoRA+ rates.",
            "role": ROLE_OPTIMIZER_POLICY,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["optimizer"],
            "inputs": [
                {
                    "key": "adapter",
                    "label": "adapter",
                    "kind": "adapter",
                    "allowed_source_roles": [ROLE_ADAPTER_BUILDER, ROLE_ADAPTER_TARGETING],
                },
            ],
            "outputs": [{"key": "optimizer", "label": "optimizer", "kind": "optimizer"}],
            "summary_fields": ["learning_rate", "weight_decay"],
            "fields": [
                _field("optimizer_type", "Optimizer", "adamw", "Optimizer"),
                _field("loraplus_scope", "LoRA+ scope", "lora_ab", "Optimizer"),
                _field("loraplus_lr_embedding", "LoRA+ embedding learning rate", 0.0, "Optimizer"),
                _field("loraplus_fail_if_unsupported", "Require LoRA+ support", True, "Optimizer"),
                _field("loraplus_lr_ratio", "LoRA+ learning rate ratio", 1.0, "Optimizer"),
                {
                    "key": "learning_rate",
                    "label": "Learning Rate",
                    "kind": "number",
                    "section": "Optimizer",
                    "default": 0.0001,
                    "min": 0,
                    "step": 0.000001,
                },
                {
                    "key": "weight_decay",
                    "label": "Weight Decay",
                    "kind": "number",
                    "section": "Optimizer",
                    "default": 0.01,
                    "min": 0,
                    "step": 0.001,
                },
            ],
        },
        "lr_scheduler": {
            "type": "lr_scheduler",
            "title": "LR Scheduler",
            "category": "training",
            "description": "Learning-rate plan applied on top of the optimizer.",
            "role": ROLE_SCHEDULER_POLICY,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["lr_scheduler"],
            "inputs": [{"key": "optimizer", "label": "optimizer", "kind": "optimizer", "allowed_source_roles": [ROLE_OPTIMIZER_POLICY]}],
            "outputs": [{"key": "scheduler", "label": "scheduler", "kind": "scheduler"}],
            "summary_fields": ["scheduler_type", "warmup_steps"],
            "fields": [
                {
                    "key": "scheduler_type",
                    "label": "Scheduler",
                    "kind": "select",
                    "section": "Scheduler",
                    "default": "cosine",
                    "options": ["cosine", "linear", "constant"],
                },
                {
                    "key": "warmup_steps",
                    "label": "Warmup Steps",
                    "kind": "number",
                    "section": "Scheduler",
                    "default": 100,
                    "min": 0,
                    "step": 1,
                },
            ],
        },
        "distributed_runtime": {
            "type": "distributed_runtime",
            "title": "Distributed Runtime",
            "category": "execution",
            "description": "Number of local accelerator processes used by trainers with distributed launch support.",
            "role": ROLE_RUNTIME_MODIFIER,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["distributed_runtime"],
            "inputs": [],
            "outputs": [{"key": "distributed", "label": "distributed runtime", "kind": "distributed_runtime"}],
            "summary_fields": ["num_processes"],
            "fields": [
                {
                    "key": "num_processes",
                    "label": "GPU Processes",
                    "kind": "number",
                    "section": "Distributed Runtime",
                    "default": 1,
                    "min": 1,
                    "step": 1,
                },
            ],
        },
        "training_log": {
            "type": "training_log",
            "title": "Training Log",
            "category": "execution",
            "description": "Trainer telemetry and runtime logging policy kept separate from checkpoint saves.",
            "role": ROLE_LOGGING_POLICY,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["training_log"],
            "inputs": [
                {
                    "key": "runtime",
                    "label": "runtime",
                    "kind": "runtime",
                    "allowed_source_roles": [ROLE_RUNTIME_POLICY],
                },
            ],
            "outputs": [{"key": "runtime", "label": "runtime", "kind": "runtime"}],
            "summary_fields": ["scalar_every", "log_heavy_every"],
            "fields": logging_fields(),
        },
        "checkpointing": {
            "type": "checkpointing",
            "title": "Checkpointing",
            "category": "execution",
            "description": "Checkpoint cadence and resume wiring for the run.",
            "role": ROLE_CHECKPOINT_POLICY,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["checkpointing"],
            "inputs": [],
            "outputs": [{"key": "checkpointing", "label": "checkpointing", "kind": "checkpointing"}],
            "summary_fields": ["save_every", "resume_from"],
            "fields": checkpoint_fields(),
        },
        "output_target": {
            "type": "output_target",
            "title": "Artifact Output",
            "category": "execution",
            "description": "Where resolved configs, logs, checkpoints, and trained adapters are written after the trainer runs.",
            "role": ROLE_OUTPUT_POLICY,
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["output_target"],
            "inputs": [{"key": "artifacts", "label": "artifacts", "kind": "artifacts", "multi": True, "allowed_source_roles": [ROLE_TRAINING_SINK, ROLE_ADAPTER_QUALITY_POLICY]}],
            "outputs": [{"key": "artifacts", "label": "artifact collection", "kind": "artifact_collection"}],
            "summary_fields": ["output_dir", "tensor_dir"],
            "fields": [
                {
                    "key": "output_dir",
                    "label": "Output Dir",
                    "kind": "path",
                    "section": "Paths",
                    "default": defaults["output_dir"],
                },
                {
                    "key": "tensor_dir",
                    "label": "Tensor Dir Override",
                    "kind": "path",
                    "section": "Paths",
                    "default": "",
                },
            ],
        },
        "concept_steering_extractor": {
            "type": "concept_steering_extractor",
            "title": "Concept Steering Extractor",
            "category": "training",
            "description": "Zero-train MusicRFM forward-only activation steering vector extractor (RFM/AGOP or mean_diff_pca).",
            "role": "conditioning_policy",
            "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS.get("lora_adapter", {"x": 360, "y": 240}),
            "inputs": [
                {
                    "key": "model",
                    "label": "model",
                    "kind": "model",
                    "required": False,
                    "allowed_source_roles": [ROLE_MODEL_SOURCE],
                },
            ],
            "outputs": [{"key": "steering_vector", "label": "steering vector", "kind": "steering_vector"}],
            "summary_fields": ["concept_name", "method", "top_k_layers", "scale"],
            "fields": [
                {"key": "concept_name", "label": "Concept name", "kind": "string", "section": "MusicRFM", "default": "warm_vocal"},
                {"key": "method", "label": "Extraction method", "kind": "select", "options": ["auto", "rfm_agop", "mean_diff_pca"], "section": "MusicRFM", "default": "auto"},
                {"key": "top_k_layers", "label": "Top-K layers", "kind": "number", "section": "MusicRFM", "default": 8, "min": 1, "max": 64, "step": 1},
                {"key": "scale", "label": "Steering scale", "kind": "number", "section": "MusicRFM", "default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05},
                {"key": "orthogonalize", "label": "Orthogonalize multi-slot", "kind": "boolean", "section": "MusicRFM", "default": True},
                {"key": "positive_prompts", "label": "Positive contrast prompts", "kind": "multiline", "section": "Contrast pairs", "default": ""},
                {"key": "negative_prompts", "label": "Negative contrast prompts", "kind": "multiline", "section": "Contrast pairs", "default": ""},
                {"key": "vector_output_path", "label": "Vector .safetensors path", "kind": "path", "section": "Output", "default": ""},
            ],
        },
    }
