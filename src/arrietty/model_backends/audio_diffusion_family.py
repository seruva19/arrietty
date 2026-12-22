from __future__ import annotations

from pathlib import Path
from typing import Any

from arrietty.graph_backend_helpers import params as _params, required_param as _required_param
from arrietty.graph_node_fields import runtime_profile_fields
from arrietty.model_backends.node_specs import model_node_spec, policy_node_spec, runtime_node_spec, trainer_node_spec
from arrietty.model_backends.template_helpers import node_payload


def backend_exports(*, backend: str, title: str, variants: list[str], default_variant: str, needs_vendor: bool = False, dpo: bool = False) -> dict[str, Any]:
    model_type, runtime_type, trainer_type = f"model_{backend}", f"runtime_{backend}", f"trainer_{backend}"
    conditioning_type, sampling_type = f"{backend}_conditioning", f"{backend}_sampling"
    adapter_targets = "to_q,to_k,to_v,to_out.0"

    def build_node_definitions(_root: Path, defaults: dict[str, str]) -> dict[str, dict[str, Any]]:
        model_fields = [
            {"key": "model_variant", "label": "Checkpoint", "kind": "select", "section": "Model", "default": default_variant, "options": variants},
            {"key": "checkpoints_dir", "label": "Checkpoints", "kind": "path", "section": "Paths", "default": defaults[f"{backend}_checkpoints"]},
        ]
        if needs_vendor:
            model_fields.append({"key": "vendor_repo", "label": f"{title} Source", "kind": "path", "section": "Paths", "default": defaults[f"{backend}_vendor"]})
        condition_fields = [
            {"key": "caption_column", "label": "Caption Column", "kind": "string", "section": "Dataset", "default": "caption"},
            {"key": "objective", "label": "Objective", "kind": "select", "section": "Training", "default": "sft", "options": ["sft", "dpo"] if dpo else ["sft"]},
        ]
        if dpo:
            condition_fields += [
                {"key": "chosen_audio_column", "label": "Chosen Audio", "kind": "string", "section": "DPO", "default": "chosen_audio_path"},
                {"key": "rejected_audio_column", "label": "Rejected Audio", "kind": "string", "section": "DPO", "default": "rejected_audio_path"},
                {"key": "dpo_beta", "label": "DPO Beta", "kind": "number", "section": "DPO", "default": 2000.0},
            ]
        return {
            model_type: model_node_spec(node_type=model_type, title=f"{title} Model", description=f"{title} latent diffusion checkpoint.", backend=backend, canvas_key=model_type, summary_fields=["model_variant", "checkpoints_dir"], fields=model_fields),
            runtime_type: runtime_node_spec(node_type=runtime_type, title=f"{title} Runtime", description="Shared AudioLDM-family LoRA runtime.", backend=backend, canvas_key=runtime_type, fields=runtime_profile_fields(epochs_default=10, batch_size_default=1, grad_accum_default=4, auto_download_default=True)),
            conditioning_type: policy_node_spec(node_type=conditioning_type, title=f"{title} Conditioning", description="Text and optional preference conditioning.", backend=backend, role="conditioning_policy", canvas_key=conditioning_type, output_key="conditioning", output_label="conditioning", output_kind="conditioning", summary_fields=["caption_column", "objective"], fields=condition_fields),
            sampling_type: policy_node_spec(node_type=sampling_type, title=f"{title} Sampler", description="Latent diffusion sampling controls.", backend=backend, role="sampler_policy", canvas_key=sampling_type, output_key="sampler", output_label="sampler", output_kind="sampler", summary_fields=["inference_steps", "guidance_scale"], fields=[
                {"key": "duration_seconds", "label": "Duration", "kind": "number", "section": "Sampling", "default": 10.0},
                {"key": "inference_steps", "label": "Steps", "kind": "integer", "section": "Sampling", "default": 100},
                {"key": "guidance_scale", "label": "Guidance", "kind": "number", "section": "Sampling", "default": 3.0},
                {"key": "candidates", "label": "Candidates", "kind": "integer", "section": "Sampling", "default": 1},
            ]),
            trainer_type: trainer_node_spec(node_type=trainer_type, title=f"{title} Trainer", description="LoRA fine-tuning of the latent diffusion denoiser.", backend=backend, canvas_key=trainer_type, runtime_stage=["runtime_policy", "runtime_modifier"], extra_inputs=[
                {"key": "conditioning", "label": "conditioning", "kind": "conditioning", "required": False, "training_only": True, "allowed_source_roles": ["conditioning_policy"], "allowed_source_backends": [backend]},
                {"key": "sampler", "label": "sampler", "kind": "sampler", "required": False, "allowed_source_roles": ["sampler_policy"], "allowed_source_backends": [backend]},
            ]),
        }

    def build_template_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
        return [node_payload(definitions[conditioning_type], "conditioning"), node_payload(definitions[sampling_type], "sampler")]

    def build_template_extra_edges() -> list[dict[str, str]]:
        return [{"source": "conditioning", "source_port": "conditioning", "target": "trainer", "target_port": "conditioning"}, {"source": "sampler", "source_port": "sampler", "target": "trainer", "target_port": "sampler"}]

    def build_inference_extra_nodes(definitions: dict[str, dict[str, Any]], _root: Path) -> list[dict[str, Any]]:
        return [node_payload(definitions[sampling_type], "sampler")]

    def build_inference_extra_edges() -> list[dict[str, str]]:
        return [{"source": "sampler", "source_port": "sampler", "target": "inference", "target_port": "sampler"}]

    def extend_compile_payload(payload: dict[str, Any], *, model_node: dict[str, Any], optional_inputs: dict[str, dict[str, Any] | None], output_dir: Path) -> None:
        conditioning, sampler = _params(optional_inputs.get("conditioning")), _params(optional_inputs.get("sampler"))
        if needs_vendor:
            payload.setdefault("trainer", {})["vendor_repo"] = str(_required_param(model_node, "vendor_repo"))
        payload["audio_diffusion"] = {
            "caption_column": str(conditioning.get("caption_column", "caption")),
            "chosen_audio_column": str(conditioning.get("chosen_audio_column", "chosen_audio_path")),
            "rejected_audio_column": str(conditioning.get("rejected_audio_column", "rejected_audio_path")),
            "objective": str(conditioning.get("objective", "sft")),
            "dpo_beta": float(conditioning.get("dpo_beta", 2000.0)),
            "duration_seconds": float(sampler.get("duration_seconds", 10.0)),
            "inference_steps": int(sampler.get("inference_steps", 100)),
            "guidance_scale": float(sampler.get("guidance_scale", 3.0)),
            "candidates": int(sampler.get("candidates", 1)),
        }

    return {
        "BACKEND": backend, "GRAPH_NAME": title,
        "OPTIMIZATION_CAPABILITIES": {"frozen_int8": True, "frozen_nf4": True,
                                      "frozen_quantization_modes": ("train", "generate"),
                                      "gradient_checkpointing": True,
                                      "transformer_block_swap_modes": ("train", "generate")},
        "RUNTIME_CONTRACT": {"train": ("native", "arrietty.training.audio_diffusion", "train_audio_diffusion_lora"), "generate": ("native", "arrietty.training.audio_diffusion", "generate_audio_diffusion")},
        "MODEL_NODE_TYPE": model_type, "RUNTIME_NODE_TYPE": runtime_type, "TRAINER_NODE_TYPE": trainer_type,
        "OUTPUT_SUFFIX": f"node-{backend}", "CLIP_WINDOW_OVERRIDES": {"max_duration": 10.0},
        "ADAPTER_TARGETS": adapter_targets, "LORA_OVERRIDES": {"rank": 16, "alpha": 32, "target_modules": adapter_targets},
        "CHECKPOINT_OVERRIDES": {"save_every": 1}, "SAMPLE_OVERRIDES": {"sample_every_n_epochs": 1, "sample_subdir": "samples"},
        "NODE_TYPE_ORDER": [model_type, runtime_type, conditioning_type, sampling_type, trainer_type],
        "build_node_definitions": build_node_definitions, "build_template_extra_nodes": build_template_extra_nodes,
        "build_template_extra_edges": build_template_extra_edges, "build_inference_extra_nodes": build_inference_extra_nodes,
        "build_inference_extra_edges": build_inference_extra_edges, "extend_compile_payload": extend_compile_payload,
    }
